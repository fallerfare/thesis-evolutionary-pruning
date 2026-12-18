"""Configuration schema, validation, and hashes.

A configuration has three logical categories (``build``, ``search``,
``evaluation``) and an optional ``runtime`` section.  The database hash covers
only the build category, so search- or evaluation-only changes reuse a built
database while remaining visible in result JSONs.

Every configuration carries the geometry of the model it targets.  It is read
from ``model.dims`` when present, otherwise from the cached Hugging Face config
of ``model.id``.  The resolved :class:`~evohybrid.contract.ModelDims` is part of
``build_hash`` and of every budget conversion in validation, so a 1.5B ladder
can never be validated against 0.5B numbers.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

from . import contract


class ConfigError(ValueError):
    """Raised when a configuration violates the plan's validation rules."""


SCHEMA_VERSION = 2

# Bumped whenever the *code* that turns a build config into a database changes
# the stored tensors without any change to the config itself.  It is folded into
# ``build_hash`` so a stale database can never be mistaken for a fresh one.
#   2: MLP SVD/OBS whitening switched from the attention-input covariance to the
#      MLP input (audit C1).
BUILD_CODE_VERSION = 3
#   3: the diagnostic split and the analytic proxy were retired (2026-12-13):
#      entries no longer carry the analytic reconstruction error, no second
#      covariance is collected, and local errors are measured in-sample on cov.

ATTENTION_MATRICES = ("q_proj", "o_proj")
ATTENTION_FIXED = ("k_proj", "v_proj")
MLP_MATRICES = ("gate_proj", "up_proj", "down_proj")


def resolve_dims(raw: Dict[str, Any],
                 dims: contract.ModelDims | None = None) -> contract.ModelDims:
    """Resolve the geometry of the configured model.

    Priority: explicit argument, then ``model.dims`` in the config, then the
    cached Hugging Face config of ``model.id``.  Declaring ``model.dims`` keeps
    configuration loading offline; the two are cross-checked against the real
    checkpoint when the model is loaded.
    """
    if dims is not None:
        return dims
    model = raw.get("model") or {}
    declared = model.get("dims")
    if declared:
        return contract.ModelDims.from_dict(declared)
    model_id = model.get("id")
    if not model_id:
        raise ConfigError("model.id is required")
    try:
        from transformers import AutoConfig
        hf = AutoConfig.from_pretrained(model_id, revision=model.get("revision"),
                                        local_files_only=True)
    except Exception as exc:  # not cached / unreadable
        raise ConfigError(
            f"model.dims is missing and the checkpoint config for {model_id!r} could not be "
            f"read offline ({type(exc).__name__}). Add model.dims to the config, for example "
            f"Qwen2.5-0.5B: {contract.QWEN25_05B.as_dict()} or "
            f"Qwen2.5-1.5B: {contract.QWEN25_15B.as_dict()}."
        ) from exc
    return contract.ModelDims.from_config(hf)


@dataclass
class Config:
    raw: Dict[str, Any]
    path: Path | None = None
    dims: contract.ModelDims | None = None
    _build_hash: str = field(init=False, repr=False, default="")
    _search_hash: str = field(init=False, repr=False, default="")
    _eval_hash: str = field(init=False, repr=False, default="")

    def __post_init__(self):
        if self.dims is None:
            self.dims = resolve_dims(self.raw)
        elif isinstance(self.dims, dict):
            self.dims = contract.ModelDims.from_dict(self.dims)
        self._build_hash = _hash({"schema_version": self.raw.get("schema_version"),
                                  "build_code_version": BUILD_CODE_VERSION,
                                  "model": self.raw.get("model"),
                                  "model_dims": self.dims.as_dict(),
                                  "accounting": self.raw.get("accounting"),
                                  "build": self.raw.get("build")})
        self._search_hash = _hash(self.raw.get("search"))
        self._eval_hash = _hash(self.raw.get("evaluation"))

    # -- sections ----------------------------------------------------------
    @property
    def build(self) -> Dict[str, Any]:
        return self.raw["build"]

    @property
    def search(self) -> Dict[str, Any]:
        return self.raw.get("search", {})

    @property
    def evaluation(self) -> Dict[str, Any]:
        return self.raw.get("evaluation", {})

    @property
    def runtime(self) -> Dict[str, Any]:
        return self.raw.get("runtime", {})

    @property
    def model(self) -> Dict[str, Any]:
        return self.raw["model"]

    @property
    def build_hash(self) -> str:
        return self._build_hash

    @property
    def search_hash(self) -> str:
        return self._search_hash

    @property
    def eval_hash(self) -> str:
        return self._eval_hash

    # -- build helpers -----------------------------------------------------
    @property
    def calibration(self) -> Dict[str, Any]:
        return self.build["calibration"]

    @property
    def ladder(self) -> Dict[str, Any]:
        return self.build["ladder"]

    @property
    def mlp_rungs(self) -> List[int]:
        return [int(v) for v in self.ladder["mlp_prune"]["rungs"]]

    @property
    def attention_rungs(self) -> List[int]:
        return [int(v) for v in self.ladder["attention_prune"]["rungs"]]

    @property
    def layers(self) -> List[int] | None:
        layers = self.build.get("layers")
        return None if layers in (None, "all") else sorted(int(v) for v in layers)

    def max_whole_reduction(self, dims: contract.ModelDims | None = None) -> float:
        dims = dims or self.dims
        attn_saved = (self.attention_rungs[-1] * 2 * dims.head_dim * dims.hidden
                      / dims.attention_block)
        mlp_saved = self.mlp_rungs[-1] / dims.intermediate
        return contract.max_whole_reduction(attn_saved, mlp_saved, dims)

    @property
    def svd_min_rank(self) -> int:
        """Floor on every solved SVD rank, from `build.ladder.svd.min_rank` (C57).

        The field is read here and nowhere else, so it is a real constraint rather
        than a validated decoration.  It never binds at the registered ladders —
        rung 1 solves to 416 (attention, 0.5B) and 682 (MLP), far above 8, and the
        deepest attention rung solves to 64 — so reading it changes no stored
        tensor and no `build_hash` for the configs on disk.
        """
        return int(self.build["ladder"]["svd"].get("min_rank", 1))

    def svd_ranks(self, block_type: str,
                  dims: contract.ModelDims | None = None) -> List[int | None]:
        """Rank per prune rung, solved from the prune rung's actual block MACs."""
        dims = dims or self.dims
        if dims is None:  # pragma: no cover - __post_init__ resolves the geometry
            raise ConfigError("model geometry is unresolved")
        rungs = self.attention_rungs if block_type == "attention" else self.mlp_rungs
        floor = self.svd_min_rank
        out: List[int | None] = [None]  # rung 0 is dense
        for removed in rungs[1:]:
            target = (contract.attention_prune_macs(removed, dims) if block_type == "attention"
                      else contract.mlp_prune_macs(removed, dims))
            out.append(max(contract.rank_for_macs(block_type, target, dims), floor))
        return out


def _hash(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                         default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_config(source: str | Path | Dict[str, Any],
                dims: contract.ModelDims | None = None) -> Config:
    if isinstance(source, (str, Path)):
        path = Path(source)
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
    else:
        raw = dict(source)
        path = None
    cfg = Config(raw, path, dims)
    validate_config(cfg)
    return cfg


def validate_config(cfg: Config, dims: contract.ModelDims | None = None) -> None:
    dims = dims or cfg.dims
    if dims is None:  # pragma: no cover - Config.__post_init__ resolves the geometry
        raise ConfigError("model geometry is unresolved")
    raw = cfg.raw
    problems: List[str] = []

    def need(cond: bool, msg: str) -> None:
        if not cond:
            problems.append(msg)

    need(raw.get("schema_version") == SCHEMA_VERSION,
         f"schema_version must be {SCHEMA_VERSION} (v1 databases/configs are not supported)")
    model = raw.get("model") or {}
    need(bool(model.get("id")), "model.id is required")
    need(model.get("dtype") in {"bfloat16", "float16", "float32"}, "model.dtype must be bfloat16/float16/float32")
    need(isinstance(model.get("allow_unknown_dims", False), bool),
         "model.allow_unknown_dims must be a boolean")
    try:
        dims.validate_for_model(str(model.get("id", "")),
                                bool(model.get("allow_unknown_dims", False)))
    except ValueError as exc:
        problems.append(str(exc))

    acct = raw.get("accounting") or {}
    need(acct.get("unit") == contract.MAC_UNIT,
         f"accounting.unit must be {contract.MAC_UNIT!r}")

    build = raw.get("build") or {}
    need(build.get("layers") in (None, "all"),
         "build.layers must be null or 'all': a partial build leaves the remaining layers dense "
         "but they are not credited in the counted-MAC budget, so it cannot be budget-correct")
    blocks = build.get("blocks") or {}
    attn = blocks.get("attention") or {}
    mlp = blocks.get("mlp") or {}
    need(tuple(attn.get("matrices") or ()) == ATTENTION_MATRICES,
         f"build.blocks.attention.matrices must be {list(ATTENTION_MATRICES)}")
    need(tuple(attn.get("fixed") or ()) == ATTENTION_FIXED,
         f"build.blocks.attention.fixed must be {list(ATTENTION_FIXED)}")
    need(tuple(mlp.get("matrices") or ()) == MLP_MATRICES,
         f"build.blocks.mlp.matrices must be {list(MLP_MATRICES)}")

    cal = build.get("calibration") or {}
    for key in ("n_cov", "n_fitness", "n_test"):
        need(int(cal.get(key, -1)) > 0, f"build.calibration.{key} must be positive")
    # There is no diagnostic split: local reconstruction errors are measured on
    # the first windows of cov (see contract.BLOCK_ERROR_WINDOWS).
    need("n_diag" not in cal,
         "build.calibration.n_diag was retired on 2026-12-13; local reconstruction "
         "errors are measured on the cov split instead")
    need(int(cal.get("seq_len", 0)) > 0, "build.calibration.seq_len must be positive")
    need(int(cal.get("cov_chunk_layers", 8)) >= 1,
         "build.calibration.cov_chunk_layers must be >= 1")
    damp = cal.get("damp")
    need(isinstance(damp, (int, float)) and 0 <= float(damp) < 1,
         "build.calibration.damp must be in [0, 1)")

    ladder = build.get("ladder") or {}
    mlp_prune = ladder.get("mlp_prune") or {}
    attn_prune = ladder.get("attention_prune") or {}
    svd = ladder.get("svd") or {}

    mlp_rungs = mlp_prune.get("rungs") or []
    need(len(mlp_rungs) >= 1 and mlp_rungs[0] == 0, "ladder.mlp_prune.rungs must start at 0")
    need(all(int(b) > int(a) for a, b in zip(mlp_rungs, mlp_rungs[1:])),
         "ladder.mlp_prune.rungs must be strictly increasing")
    need(all(int(r) % contract.MLP_GROUP == 0 for r in mlp_rungs),
         f"every ladder.mlp_prune rung must be a multiple of {contract.MLP_GROUP} channels")
    need(all(0 <= int(r) < dims.intermediate for r in mlp_rungs),
         f"ladder.mlp_prune rungs must be below the intermediate size ({dims.intermediate})")
    # C63: one step size per block type.  A remainder rung (288 after 480) makes the
    # level-swap mutation cost MACs instead of being budget-neutral, which is the whole
    # reason the equal-step construction exists.
    mlp_steps = [int(b) - int(a) for a, b in zip(mlp_rungs, mlp_rungs[1:])]
    if mlp_steps:
        need(len(set(mlp_steps)) == 1,
             "ladder.mlp_prune.rungs must use one step size (C63: no remainder rung); "
             f"steps found: {sorted(set(mlp_steps))}")
    # C62: the 30 % retention floor is a methodological constraint on the search space,
    # not a measured quality threshold.  The ladder may not descend below it.
    kept_channels = dims.intermediate - int(mlp_rungs[-1])
    need(kept_channels * 10 >= dims.intermediate * 3,
         f"ladder.mlp_prune deepest rung keeps {kept_channels} of {dims.intermediate} "
         f"channels ({kept_channels / dims.intermediate:.2%}), below the 30 % retention "
         "floor (C62)")
    # C64: the declared floor is derived from the ladder, so the two cannot disagree.
    min_kept = mlp_prune.get("min_kept_channels")
    need(isinstance(min_kept, int) and min_kept % contract.MLP_GROUP == 0
         and min_kept >= contract.MLP_GROUP,
         f"ladder.mlp_prune.min_kept_channels must be a multiple of {contract.MLP_GROUP} "
         f"and >= {contract.MLP_GROUP}")
    need(min_kept == kept_channels,
         "ladder.mlp_prune.min_kept_channels must equal intermediate minus the deepest "
         f"rung ({dims.intermediate} - {int(mlp_rungs[-1])} = {kept_channels}) (C64)")

    attn_rungs = attn_prune.get("rungs") or []
    need(len(attn_rungs) >= 1 and attn_rungs[0] == 0, "ladder.attention_prune.rungs must start at 0")
    need(all(int(b) > int(a) for a, b in zip(attn_rungs, attn_rungs[1:])),
         "ladder.attention_prune.rungs must be strictly increasing")
    need(attn_prune.get("head_step") == 1,
         "ladder.attention_prune.head_step must be 1 (D1: one query head per attention rung)")
    need(all(int(b) - int(a) == 1 for a, b in zip(attn_rungs, attn_rungs[1:])),
         "ladder.attention_prune.rungs must contain every integer head count (D1)")
    need(attn_prune.get("granularity") == "one_query_head",
         "ladder.attention_prune.granularity must be 'one_query_head' (D1)")
    need(attn_prune.get("mapping") == "explicit_original_query_to_kv",
         "ladder.attention_prune.mapping must be 'explicit_original_query_to_kv' (D1); "
         "stock repeat_kv cannot represent uneven query-to-KV groups")
    min_heads = attn_prune.get("min_kept_heads")
    need(isinstance(min_heads, int) and min_heads >= 1,
         "ladder.attention_prune.min_kept_heads must be >= 1")
    # C66: the floor is the architecture rule (one query head per KV group), not a
    # per-model judgement; declaring 4 at 1.5B and 2 at 0.5B is the asymmetry C66 removes.
    need(min_heads == dims.kv_heads,
         f"ladder.attention_prune.min_kept_heads must equal kv_heads ({dims.kv_heads}) (C66)")
    if attn_rungs and isinstance(min_heads, int):
        need(dims.q_heads - int(attn_rungs[-1]) >= min_heads,
             "ladder.attention_prune deepest rung keeps fewer heads than min_kept_heads")
        # D1 keeps at least one query head per KV group.
        need(dims.q_heads - int(attn_rungs[-1]) >= dims.kv_heads,
             "ladder.attention_prune deepest rung must keep at least one query head "
             "per KV group")

    need(svd.get("rank_rule") == "match_prune_rung_macs",
         "ladder.svd.rank_rule must be 'match_prune_rung_macs'")
    min_rank = int(svd.get("min_rank", 1))
    need(min_rank >= 1, "ladder.svd.min_rank must be >= 1")
    # C57: the field is a floor on every solved rank, and a floor above the rank at
    # which the factorized block stops saving MACs would build a bigger SVD entry
    # than the dense block it replaces.
    for block_type in ("attention", "mlp"):
        cap = contract.svd_max_rank(block_type, dims)
        need(min_rank <= cap,
             f"ladder.svd.min_rank must be <= the {block_type} SVD capacity ({cap})")
    scope = svd.get("scope") or {}
    need(tuple(scope.get("attention") or ()) == ATTENTION_MATRICES,
         f"ladder.svd.scope.attention must be {list(ATTENTION_MATRICES)}")
    need(tuple(scope.get("mlp") or ()) == MLP_MATRICES,
         f"ladder.svd.scope.mlp must be {list(MLP_MATRICES)}")

    storage = build.get("storage") or {}
    need(storage.get("dtype") in {"bfloat16", "float16", "float32"},
         "build.storage.dtype must be bfloat16/float16/float32")
    need(float(storage.get("max_disk_gb", 0)) > 0, "build.storage.max_disk_gb must be positive")

    search = raw.get("search") or {}
    delta = search.get("budget_band_delta")
    need(isinstance(delta, (int, float)) and 0 < float(delta) < 0.02,
         "search.budget_band_delta must lie in (0, 0.02)")
    targets = search.get("targets") or []
    need(len(targets) > 0, "search.targets must not be empty")
    need(len(set(targets)) == len(targets), "search.targets must be unique")
    # M07/C69: the budget string is frozen at 10/20/30.  The 40 % target was dropped
    # on 2026-12-13 (it consumes ~86 % of the MLP ladder depth), so a config that
    # still asks for it must fail here rather than at run time.
    allowed_targets = (0.10, 0.20, 0.30)
    for t in targets:
        need(any(abs(float(t) - a) <= 1e-9 for a in allowed_targets),
             f"search target {t} is not one of the approved budgets {allowed_targets} "
             "(M07/C69: the 40 % target was withdrawn)")
    try:
        max_r = cfg.max_whole_reduction(dims)
    except (IndexError, KeyError):  # incomplete ladder; already reported above
        max_r = None
    if max_r is not None:
        for t in targets:
            need(0 < float(t) <= max_r + 1e-12,
                 f"search target {t} exceeds the ladder envelope {max_r:.4f}")
        for t in search.get("conditional_targets") or []:
            need(0 < float(t) <= max_r + 1e-12,
                 f"conditional target {t} exceeds the ladder envelope {max_r:.4f}")
    need(search.get("strategy") in {"hybrid", "prune", "svd", "fixed_rule",
                                    "uniform_prune", "uniform_svd",
                                    "fixed_operator", "random"},
         "search.strategy must be hybrid/prune/svd/fixed_rule/uniform_prune/uniform_svd/"
         "fixed_operator/random ('uniform' is retired: an unnamed operator rule is not "
         "a reportable arm, E13)")
    need(int(search.get("lambda", 0)) >= 1, "search.lambda must be >= 1")
    need(int(search.get("generations", 0)) >= 0, "search.generations must be >= 0")
    need(len(search.get("seeds") or []) >= 1, "search.seeds must contain at least one seed")
    p = search.get("p_op_switch")
    need(isinstance(p, (int, float)) and 0 <= float(p) <= 1,
         "search.p_op_switch must be in [0, 1]")
    pc = search.get("p_cross_type", 0.3)
    need(isinstance(pc, (int, float)) and 0 <= float(pc) <= 1,
         "search.p_cross_type must be in [0, 1]")
    need(isinstance(search.get("allocation_repair", True), bool),
         "search.allocation_repair must be a boolean")
    need(search.get("uniform_operator_rule", "alternate")
         in {"prune", "svd", "fixed_rule", "alternate"},
         "search.uniform_operator_rule must be one of prune/svd/fixed_rule/alternate "
         "('proxy' is retired: operator placement may not read a local error)")
    need(search.get("init", "uniform") in {"uniform", "fixed", "random"},
         "search.init must be uniform/fixed/random")
    restarts = search.get("init_restarts", 1)
    need(isinstance(restarts, int) and restarts >= 1,
         "search.init_restarts must be an integer >= 1")
    fitness = search.get("fitness") or {}
    need(int(fitness.get("n_seqs", 0)) > 0, "search.fitness.n_seqs must be positive")
    need(int(fitness.get("n_seqs", 0)) <= int(cal.get("n_fitness", 0)),
         "search.fitness.n_seqs exceeds the stored fitness windows")
    need(0 < int(fitness.get("context_len", 0)) <= int(cal.get("seq_len", 0)),
         "search.fitness.context_len must be in (0, build.calibration.seq_len]")

    evaluation = raw.get("evaluation") or {}
    test = evaluation.get("test") or {}
    need(int(test.get("n_windows", 0)) > 0, "evaluation.test.n_windows must be positive")
    need(int(test.get("n_windows", 0)) <= int(cal.get("n_test", 0)),
         "evaluation.test.n_windows exceeds the stored test windows")
    # the test context is bounded by the *test* window length, not by the calibration
    # context: `test_seq_len` defaults to `seq_len` so existing configs are unchanged
    test_seq_len = int(cal.get("test_seq_len", cal.get("seq_len", 0)))
    need(test_seq_len > 0, "build.calibration.test_seq_len must be positive")
    need(0 < int(test.get("context_len", 0)) <= test_seq_len,
         "evaluation.test.context_len must be in (0, build.calibration.test_seq_len] "
         "(defaults to seq_len); a longer context requires building the test split at that length")

    _validate_runtime(raw.get("runtime") or {}, need)

    if problems:
        raise ConfigError("Invalid configuration:\n  - " + "\n  - ".join(problems))


RUNTIME_BACKENDS = ("local", "ray")
RAY_KEYS = {"address", "num_workers", "gpus_per_worker", "task_timeout_s", "startup_timeout_s",
            "max_retries", "max_worker_failures", "require_same_code", "poll_s",
            "scheduler", "scheduler_alpha"}


def _validate_runtime(runtime: Dict[str, Any], need) -> None:
    """``runtime`` holds execution settings only (backend, cluster, checkpoints).

    It is outside ``search_hash`` on purpose: where fitness is evaluated is not
    part of the search protocol, so a local and a distributed run of the same
    search carry the same hash.  Nothing in this section may change what the
    search computes.
    """
    backend = runtime.get("backend", "local")
    need(backend in RUNTIME_BACKENDS,
         f"runtime.backend must be one of {list(RUNTIME_BACKENDS)}")
    ray = runtime.get("ray")
    if ray is None:
        return
    if not isinstance(ray, dict):
        need(False, "runtime.ray must be an object")
        return
    unknown = sorted(set(ray) - RAY_KEYS)
    need(not unknown, f"runtime.ray has unknown keys {unknown}; allowed {sorted(RAY_KEYS)}")
    need(ray.get("scheduler", "legacy") in ("legacy", "adaptive"),
         "runtime.ray.scheduler must be legacy or adaptive")
    alpha = ray.get("scheduler_alpha", 0.25)
    need(type(alpha) in (int, float) and 0 < alpha <= 1,
         "runtime.ray.scheduler_alpha must be in (0, 1]")
    addr = ray.get("address")
    need(addr is None or isinstance(addr, str), "runtime.ray.address must be a string or null")
    nw = ray.get("num_workers")
    need(nw is None or (isinstance(nw, int) and nw >= 1),
         "runtime.ray.num_workers must be null or an integer >= 1")
    gpw = ray.get("gpus_per_worker", 1)
    need(isinstance(gpw, (int, float)) and 0 <= float(gpw) <= 8,
         "runtime.ray.gpus_per_worker must be in [0, 8]")
    tt = ray.get("task_timeout_s", 1800)
    tts = tt if isinstance(tt, list) else [tt]
    need(len(tts) > 0 and all(isinstance(t, (int, float)) and float(t) > 0 for t in tts),
         "runtime.ray.task_timeout_s must be a positive number or a list of them (one per stage)")
    for key in ("startup_timeout_s", "poll_s"):
        v = ray.get(key, 1)
        need(isinstance(v, (int, float)) and float(v) > 0, f"runtime.ray.{key} must be positive")
    for key in ("max_retries", "max_worker_failures"):
        v = ray.get(key, 1)
        need(isinstance(v, int) and v >= (0 if key == "max_retries" else 1),
             f"runtime.ray.{key} must be an integer >= {0 if key == 'max_retries' else 1}")
    need(isinstance(ray.get("require_same_code", True), bool),
         "runtime.ray.require_same_code must be a boolean")


def dumps(cfg: Config) -> str:
    """Canonical JSON of the full config (for provenance)."""
    return json.dumps(cfg.raw, indent=2, sort_keys=True)
