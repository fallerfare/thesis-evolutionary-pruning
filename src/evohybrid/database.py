#!/usr/bin/env python3
"""
Database creation for EvoHybrid-SLM (training-free, built once, stored on disk)
===============================================================================

For every searchable module (down_proj / o_proj / q_proj of every decoder layer)
this module computes and stores the compressed versions the search can choose from:

    prune : OBS structured pruning of INPUT channels with weight compensation.
            One greedy pass gives a snapshot at every ladder level.
            Stored: kept-channel indices + compensated kept weights, per level.
    svd   : whitened (SVD-LLM style) SVD.  W L = U S V^T with H = L L^T, so
            W ~ (U_r S_r)(V_r^T L^-1).  Stored ONCE as A = U S and B = V^T L^-1;
            any rank r is the slice A[:, :r] @ B[:r].
    dense : the original weights (not duplicated - the model already has them).

Hessians H = X X^T come from a pass of the DENSE model over the calibration
("cov") sequences.  Layer-wise relative output errors are measured on a disjoint
held-out ("eval") set and stored as `proxy_error` (diagnostic / cheap surrogate).

On-disk layout
--------------
    <db>/manifest.json             config, grid, modules, every entry's metadata
    <db>/build_config.json         what the build was run with (used by --resume)
    <db>/calibration.safetensors   int32 token windows: cov / eval / test
    <db>/modules/<name>.safetensors   tensors of one module:
                                        prune.idx.L{lvl}     int32 (keep,)
                                        prune.weight.L{lvl}  (d_out, keep)
                                        svd.A                (d_out, m)
                                        svd.B                (m, d_in)
    <db>/modules/<name>.json       per-module entry table (written last = "module is done")

Command line
------------
    python database.py build --model Qwen/Qwen2.5-0.5B --out qwen_db
    python database.py info  --db qwen_db
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from . import qwen_model as qm
from .algorithm import DBEntry, LevelGrid, ModuleSpec, build_module_ladder

FORMAT_VERSION = 1
STORE_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


# =============================================================================
# Operators (real numerics, torch / GPU)
# =============================================================================

def damped_hessian(H: torch.Tensor, damp: float = 0.01) -> torch.Tensor:
    """H + damp * mean(diag(H)) * I   (ZipLM-style damping), returned in float64."""
    H = ((H + H.t()) * 0.5).to(torch.float64)
    mean_diag = float(H.diagonal().mean())
    H.diagonal().add_(damp * max(mean_diag, 1e-12))
    return H


@torch.no_grad()
def obs_prune_snapshots(W: torch.Tensor, H: torch.Tensor,
                        n_removed_targets: Sequence[int]
                        ) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
    """Greedy OBS structured pruning of input channels (columns of W) with weight
    compensation.  One pass yields a snapshot at every requested sparsity:
    {n_removed: (kept_channel_indices, compensated W restricted to the kept columns)}.

    Saliency of column j:  sum_i W_ij^2 / [H^-1]_jj
    Update after removing j:  W <- W - W[:, j] (H^-1[j, :] / H^-1[j, j])
    """
    d_in = W.shape[1]
    W = W.clone()
    try:
        Hinv = torch.cholesky_inverse(torch.linalg.cholesky(H)).to(W.dtype)
    except torch.linalg.LinAlgError as err:  # pragma: no cover
        raise RuntimeError("Hessian is not positive definite; increase --damp.") from err
    Hinv = (Hinv + Hinv.t()) * 0.5
    # 0 for live channels, +inf once removed (float mask: index_fill_ on bool is not
    # supported by every CUDA build)
    dead = torch.zeros(d_in, dtype=W.dtype, device=W.device)
    inf = float("inf")
    snaps: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    step = 0
    for target in sorted(set(int(t) for t in n_removed_targets)):
        if target >= d_in:
            raise ValueError("cannot remove every channel")
        while step < target:
            sal = (W * W).sum(0) / Hinv.diagonal().clamp_min(1e-30) + dead
            j = sal.argmin().view(1)                      # stays on device: no host sync
            wj = W.index_select(1, j).squeeze(1)
            hj = Hinv.index_select(0, j).squeeze(0)
            row = hj / hj.index_select(0, j)
            W.addr_(wj, row, alpha=-1.0)                  # compensate the remaining columns
            Hinv.addr_(hj, row, alpha=-1.0)               # Schur complement of the inverse
            W.index_fill_(1, j, 0.0)
            Hinv.index_fill_(0, j, 0.0)
            Hinv.index_fill_(1, j, 0.0)
            dead.index_fill_(0, j, inf)
            step += 1
        keep = (dead == 0).nonzero().squeeze(1)
        snaps[target] = (keep, W.index_select(1, keep).clone())
    return snaps


@torch.no_grad()
def whitened_svd_factors(W: torch.Tensor, H: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Whitened SVD of W.  With H = L L^T:  W L = U S V^T, hence
        W_r = (W L)_r L^-1 = A[:, :r] @ B[:r]   with   A = U S,  B = V^T L^-1.
    Returns (A, B) in float64 (the caller rounds once to the storage dtype);
    any rank is a slice."""
    try:
        L = torch.linalg.cholesky(H)
    except torch.linalg.LinAlgError as err:  # pragma: no cover
        raise RuntimeError("Hessian is not positive definite; increase --damp.") from err
    U, S, Vt = torch.linalg.svd(W.to(torch.float64) @ L, full_matrices=False)
    B = torch.linalg.solve_triangular(L, Vt, upper=False, left=False)   # solves B L = Vt
    return U * S, B


def relative_output_error(W: torch.Tensor, W_hat: torch.Tensor, H_eval: torch.Tensor) -> float:
    """||(W - W_hat) X||_F^2 / ||W X||_F^2 computed from H_eval = X X^T / n."""
    D = W - W_hat
    num = ((D @ H_eval) * D).sum()
    den = ((W @ H_eval) * W).sum() + 1e-12
    return float((num / den).clamp_min(0.0))


# =============================================================================
# Per-module construction
# =============================================================================

def _round_trip(t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """What the stored value will be when read back (storage rounding included)."""
    return t.to(dtype)


@torch.no_grad()
def build_module(spec: ModuleSpec, W: torch.Tensor, H_cov: torch.Tensor, H_eval: torch.Tensor,
                 grid: LevelGrid, damp: float, store_dtype: torch.dtype, device: str
                 ) -> Tuple[Dict[Tuple[str, int], DBEntry], Dict[str, torch.Tensor]]:
    """Build the full ladder of one module.  Returns (ladder with proxy errors, tensors to store)."""
    ladder = build_module_ladder(spec, grid)
    W = W.to(device=device, dtype=torch.float32)
    He = H_eval.to(device=device, dtype=torch.float32)
    He = (He + He.t()) * 0.5
    Hc = damped_hessian(H_cov.to(device), damp)
    tensors: Dict[str, torch.Tensor] = {}

    if "prune" in spec.allowed_ops:
        removed = {e.level: spec.d_in - e.param for (op, _), e in ladder.items() if op == "prune"}
        snaps = obs_prune_snapshots(W, Hc, removed.values())
        for (op, lvl), e in ladder.items():
            if op != "prune":
                continue
            keep, Wk = snaps[removed[lvl]]
            Wk_s = _round_trip(Wk, store_dtype)
            tensors[f"prune.idx.L{lvl}"] = keep.to(torch.int32).cpu().contiguous()
            tensors[f"prune.weight.L{lvl}"] = Wk_s.cpu().contiguous()
            W_hat = torch.zeros_like(W)
            W_hat[:, keep] = Wk_s.float()
            e.proxy_error = relative_output_error(W, W_hat, He)
        del snaps

    if "svd" in spec.allowed_ops:
        A, B = whitened_svd_factors(W, Hc)
        A_s, B_s = _round_trip(A, store_dtype), _round_trip(B, store_dtype)
        tensors["svd.A"] = A_s.cpu().contiguous()
        tensors["svd.B"] = B_s.cpu().contiguous()
        Af, Bf = A_s.float(), B_s.float()
        for (op, _), e in ladder.items():
            if op == "svd":
                e.proxy_error = relative_output_error(W, Af[:, :e.param] @ Bf[:e.param], He)

    return ladder, tensors


def _entry_to_dict(e: DBEntry) -> dict:
    return {"operator": e.operator, "level": e.level, "nominal_reduction": e.nominal_reduction,
            "actual_macs": e.actual_macs, "base_macs": e.base_macs, "param": e.param,
            "proxy_error": e.proxy_error}


def _atomic_save(tensors: Dict[str, torch.Tensor], path: Path, metadata: Optional[dict] = None):
    tmp = path.with_name(path.name + ".tmp")
    save_file(tensors, str(tmp), metadata=metadata)
    os.replace(tmp, path)


def _atomic_json(obj, path: Path):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


# =============================================================================
# Build
# =============================================================================

def build_database(model: torch.nn.Module, calib: Dict[str, torch.Tensor], out_dir: str, *,
                   model_id: str, grid: Optional[LevelGrid] = None,
                   kinds: Optional[Dict[str, qm.KindConfig]] = None,
                   layers: Optional[Sequence[int]] = None, device: Optional[str] = None,
                   store_dtype: str = "bfloat16", damp: float = 0.01,
                   hessian_batch_size: int = 8, resume: bool = False, overwrite: bool = False,
                   calib_meta: Optional[dict] = None, log=print) -> "HybridDatabase":
    """Build the hybrid operator database for `model` and write it to `out_dir`.

    calib : {'cov','eval','test'} int token windows (see qwen_model.load_calibration)
    resume: keep modules that are already complete on disk (config must match)
    overwrite: delete a previous database in `out_dir` first
    """
    grid = grid or LevelGrid()
    kinds = kinds or qm.DEFAULT_KINDS
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if store_dtype not in STORE_DTYPES:
        raise ValueError(f"store_dtype must be one of {list(STORE_DTYPES)}")
    sdt = STORE_DTYPES[store_dtype]

    out = Path(out_dir)
    mod_dir = out / "modules"
    known = [out / "manifest.json", out / "build_config.json", out / "calibration.safetensors", mod_dir]
    if any(p.exists() for p in known):
        if overwrite:
            for p in known:
                if p.is_dir():
                    shutil.rmtree(p)
                elif p.exists():
                    p.unlink()
        elif not resume:
            raise FileExistsError(f"{out} already contains a database. Use resume=True to continue it "
                                  "or overwrite=True to replace it.")
    mod_dir.mkdir(parents=True, exist_ok=True)

    handles = qm.discover_modules(model, kinds, layers)
    cfg = model.config
    config = {
        "format_version": FORMAT_VERSION,
        "model_id": model_id,
        "model_config": {k: getattr(cfg, k, None) for k in
                         ("hidden_size", "intermediate_size", "num_hidden_layers",
                          "num_attention_heads", "num_key_value_heads", "vocab_size")},
        "grid": {"step": grid.step, "max_level": grid.max_level},
        "store_dtype": store_dtype,
        "damp": damp,
        "layers": None if layers is None else sorted(int(l) for l in layers),
        "kinds": {k: {"attr_path": list(v.attr_path), "block_type": v.block_type,
                      "allowed_ops": list(v.allowed_ops), "default_op": v.default_op}
                  for k, v in kinds.items()},
        "calibration": {**(calib_meta or {}),
                        "seq_len": int(calib["cov"].shape[1]),
                        "n_cov": int(calib["cov"].shape[0]), "n_eval": int(calib["eval"].shape[0]),
                        "n_test": int(calib["test"].shape[0]),
                        "cov_sha256": hashlib.sha256(calib["cov"].numpy().tobytes()).hexdigest()[:16]},
    }
    cfg_path = out / "build_config.json"
    if cfg_path.exists():
        with open(cfg_path) as f:
            old = json.load(f)
        if old != config:
            raise ValueError("--resume: the existing build used a different configuration "
                             "(model / grid / calibration / dtype / damp / layers). "
                             "Use --overwrite to start over.")
    else:
        _atomic_json(config, cfg_path)

    def done(h: qm.ModuleHandle) -> bool:
        return (mod_dir / f"{h.spec.name}.json").exists() and (mod_dir / f"{h.spec.name}.safetensors").exists()

    pending = [h for h in handles if not done(h)]
    log(f"Database: {len(handles)} modules, {len(handles) - len(pending)} already done, "
        f"{len(pending)} to build | grid {grid.step:g} x {grid.max_level} | store {store_dtype} | device {device}")

    if pending:
        lin = {h.spec.name: h.linear for h in pending}
        t0 = time.time()
        log(f"Collecting Hessians: {calib['cov'].shape[0]} cov sequences ...")
        H_cov = qm.collect_hessians(model, lin, calib["cov"], hessian_batch_size, device)
        log(f"Collecting held-out Hessians: {calib['eval'].shape[0]} eval sequences ...")
        H_eval = qm.collect_hessians(model, lin, calib["eval"], hessian_batch_size, device)
        log(f"  Hessians done in {time.time() - t0:.0f}s")

        mid = min(6, grid.max_level)
        for i, h in enumerate(pending, 1):
            t1 = time.time()
            spec = h.spec
            ladder, tensors = build_module(spec, h.linear.weight.detach(), H_cov.pop(spec.name),
                                           H_eval.pop(spec.name), grid, damp, sdt, device)
            _atomic_save(tensors, mod_dir / f"{spec.name}.safetensors",
                         {"module": spec.name, "format_version": str(FORMAT_VERSION)})
            _atomic_json({"name": spec.name, "entries": [_entry_to_dict(e) for e in ladder.values()]},
                         mod_dir / f"{spec.name}.json")   # written last: marks the module as complete
            errs = "  ".join(f"{op}@L{mid} err={ladder[(op, mid)].proxy_error:.4f}"
                             for op in ("prune", "svd") if (op, mid) in ladder)
            log(f"  [{i:3d}/{len(pending)}] {spec.name:14s} {spec.d_out}x{spec.d_in}  {errs}  ({time.time() - t1:.1f}s)")
            if device.startswith("cuda"):
                torch.cuda.empty_cache()

    _atomic_save({k: v.to(torch.int32).contiguous() for k, v in calib.items()},
                 out / "calibration.safetensors")

    modules = []
    for h in handles:
        with open(mod_dir / f"{h.spec.name}.json") as f:
            side = json.load(f)
        s = h.spec
        modules.append({"name": s.name, "hf_path": h.hf_path, "block_type": s.block_type,
                        "d_out": s.d_out, "d_in": s.d_in, "allowed_ops": list(s.allowed_ops),
                        "default_op": s.default_op, "file": f"modules/{s.name}.safetensors",
                        "entries": side["entries"]})
    manifest = {**config, "status": "complete",
                "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                "modules": modules}
    _atomic_json(manifest, out / "manifest.json")
    log(f"Wrote {out / 'manifest.json'}")
    return HybridDatabase(out_dir)


# =============================================================================
# Read
# =============================================================================

class HybridDatabase:
    """Read access to a database on disk.

    `specs` / `ladders` / `grid` plug straight into algorithm.SearchProblem.
    Payload tensors are read lazily from the safetensors files, or kept in memory
    on a device after `preload(device)` (much faster for the search)."""

    def __init__(self, path: str):
        self.path = Path(path)
        mf = self.path / "manifest.json"
        if not mf.exists():
            raise FileNotFoundError(f"{mf} not found - build the database first "
                                    "(`python database.py build ...`); an interrupted build can be continued with --resume.")
        with open(mf) as f:
            self.manifest: dict = json.load(f)
        if self.manifest.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"unsupported database format {self.manifest.get('format_version')}")
        g = self.manifest["grid"]
        self.grid = LevelGrid(step=g["step"], max_level=g["max_level"])
        self.specs: List[ModuleSpec] = []
        self.ladders: List[Dict[Tuple[str, int], DBEntry]] = []
        self.hf_paths: List[str] = []
        self.index: Dict[str, int] = {}
        for i, m in enumerate(self.manifest["modules"]):
            spec = ModuleSpec(m["name"], m["block_type"], m["d_out"], m["d_in"],
                              tuple(m["allowed_ops"]), m["default_op"])
            ladder = build_module_ladder(spec, self.grid)
            for d in m["entries"]:
                e = ladder[(d["operator"], d["level"])]
                if e.param != d["param"] or e.actual_macs != d["actual_macs"]:
                    raise ValueError(f"{spec.name}: stored ladder disagrees with the current ladder "
                                     f"definition at {d['operator']}@{d['level']}")
                e.proxy_error = d["proxy_error"]
            self.specs.append(spec)
            self.ladders.append(ladder)
            self.hf_paths.append(m["hf_path"])
            self.index[spec.name] = i
        self._store: Optional[Dict[str, Dict[str, torch.Tensor]]] = None

    # -- lookups ------------------------------------------------------------
    def entry(self, module: str, operator: str, level: int) -> DBEntry:
        return self.ladders[self.index[module]][(operator, level)]

    def _file(self, module: str) -> Path:
        return self.path / self.manifest["modules"][self.index[module]]["file"]

    def preload(self, device: str = "cpu") -> None:
        """Read every payload into memory on `device` (≈ database size)."""
        self._store = {s.name: load_file(str(self._file(s.name)), device=str(device)) for s in self.specs}

    def _tensor(self, module: str, key: str) -> torch.Tensor:
        if self._store is not None:
            return self._store[module][key]
        with safe_open(str(self._file(module)), framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    def payload(self, module: str, operator: str, level: int) -> Dict[str, torch.Tensor]:
        """Tensors needed to run `module` with (operator, level).
           prune -> {'idx': kept input channels, 'weight': (d_out, keep)}
           svd   -> {'A': (d_out, r), 'B': (r, d_in)}  (slices of the stored full factors)
           dense -> {}   (use the model's own weights)"""
        if operator == "dense":
            return {}
        e = self.entry(module, operator, level)
        if operator == "prune":
            return {"idx": self._tensor(module, f"prune.idx.L{level}"),
                    "weight": self._tensor(module, f"prune.weight.L{level}")}
        r = e.param
        return {"A": self._tensor(module, "svd.A")[:, :r], "B": self._tensor(module, "svd.B")[:r]}

    def load_calibration(self) -> Dict[str, torch.Tensor]:
        """The exact token windows used at build time (cov / eval / test)."""
        return load_file(str(self.path / "calibration.safetensors"))

    # -- checks / reports ---------------------------------------------------
    def check_model(self, model: torch.nn.Module) -> None:
        want = self.manifest["model_config"]
        have = {k: getattr(model.config, k, None) for k in want}
        bad = {k: (want[k], have[k]) for k in want if want[k] != have[k]}
        if bad:
            raise ValueError("The loaded model does not match the database "
                             f"(database vs model): {bad}")

    def size_bytes(self) -> int:
        return sum(p.stat().st_size for p in (self.path / "modules").glob("*.safetensors"))

    def summary(self) -> str:
        m = self.manifest
        c = m["calibration"]
        return (f"HybridDatabase {self.path}\n"
                f"  model {m['model_id']} | {len(self.specs)} modules | grid {self.grid.step:g} x "
                f"{self.grid.max_level} levels | stored as {m['store_dtype']} | {self.size_bytes() / 1e9:.2f} GB\n"
                f"  calibration: {c.get('source', '?')}, seq_len {c['seq_len']} "
                f"(cov {c['n_cov']} / eval {c['n_eval']} / test {c['n_test']}) | built {m.get('created', '?')}")

    def error_table(self, levels: Sequence[int] = (2, 4, 6, 8, 12, 16)) -> str:
        """Mean stored layer-wise relative error per module kind, operator and level."""
        levels = [l for l in levels if l <= self.grid.max_level]
        kinds: Dict[str, List[int]] = {}
        for i, s in enumerate(self.specs):
            kinds.setdefault(s.name.partition(".")[2], []).append(i)
        lines = ["  mean layer-wise relative error (held-out), by MAC-reduction level"]
        lines.append(f"  {'kind':10s} {'op':6s}" + "".join(f"{f'{l * self.grid.step:.0%}':>9s}" for l in levels))
        for kind, idxs in kinds.items():
            for op in ("prune", "svd"):
                if op not in self.specs[idxs[0]].allowed_ops:
                    continue
                vals = [sum(self.ladders[i][(op, l)].proxy_error for i in idxs) / len(idxs) for l in levels]
                lines.append(f"  {kind:10s} {op:6s}" + "".join(f"{v:9.4f}" for v in vals))
        return "\n".join(lines)


# =============================================================================
# Command line
# =============================================================================

def _parse_layers(s: Optional[str]) -> Optional[List[int]]:
    if s is None or s == "all":
        return None
    out: List[int] = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Create / inspect the EvoHybrid-SLM database.",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="build the database and write it to disk",
                       formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    b.add_argument("--model", default="Qwen/Qwen2.5-0.5B", help="HF model id or local path")
    b.add_argument("--out", required=True, help="output directory")
    b.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    b.add_argument("--dtype", default="bfloat16", choices=list(STORE_DTYPES), help="dtype the model runs in")
    b.add_argument("--store-dtype", default="bfloat16", choices=list(STORE_DTYPES),
                   help="dtype of the weights written to disk")
    b.add_argument("--step", type=float, default=0.05, help="MAC reduction per level")
    b.add_argument("--max-level", type=int, default=18, help="number of levels (18 x 0.05 = 90%%)")
    b.add_argument("--calib", default="wikitext2", help="'wikitext2' or the path of a UTF-8 text file")
    b.add_argument("--seq-len", type=int, default=512)
    b.add_argument("--n-cov", type=int, default=128, help="sequences used for the Hessians")
    b.add_argument("--n-eval", type=int, default=32, help="held-out sequences (fitness + errors)")
    b.add_argument("--n-test", type=int, default=40, help="sequences reserved for the final perplexity report")
    b.add_argument("--damp", type=float, default=0.01, help="Hessian damping (fraction of mean diagonal)")
    b.add_argument("--hessian-batch-size", type=int, default=8)
    b.add_argument("--layers", default="all", help="'all' or e.g. '0-5,11' (debugging)")
    b.add_argument("--seed", type=int, default=0)
    g = b.add_mutually_exclusive_group()
    g.add_argument("--resume", action="store_true", help="continue an interrupted build")
    g.add_argument("--overwrite", action="store_true", help="replace an existing database")

    i = sub.add_parser("info", help="print a summary of an existing database")
    i.add_argument("--db", required=True)

    args = ap.parse_args(argv)
    if args.cmd == "info":
        db = HybridDatabase(args.db)
        print(db.summary())
        print(db.error_table())
        return

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading tokenizer + calibration data ({args.calib}) ...")
    tok = qm.load_tokenizer(args.model)
    calib = qm.load_calibration(tok, args.calib, args.seq_len, args.n_cov, args.n_eval, args.n_test, args.seed)
    print(f"Loading {args.model} ({args.dtype}) on {device} ...")
    model = qm.load_model(args.model, device, args.dtype)
    db = build_database(model, calib, args.out, model_id=args.model,
                        grid=LevelGrid(args.step, args.max_level), layers=_parse_layers(args.layers),
                        device=device, store_dtype=args.store_dtype, damp=args.damp,
                        hessian_batch_size=args.hessian_batch_size, resume=args.resume,
                        overwrite=args.overwrite,
                        calib_meta={"source": args.calib, "seed": args.seed})
    print(db.summary())
    print(db.error_table())


if __name__ == "__main__":
    main()