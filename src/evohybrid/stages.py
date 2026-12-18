"""Shared staged-fitness construction (E14/D05).

Both the production grid (`experiments.py`) and the standalone experiment-6.1
runner (`staged_run.py`) must build the same three fitness blocks from the same
split, so the code lives here and nowhere else.

Block layout, as frozen in the methodology:

    screen    32 windows x 256 tokens  =  8,192 tokens   (block A, first 32)
    mid       64 windows x 512 tokens  = 32,768 tokens   (block A, all 64)
    finalist 128 windows x 512 tokens  = 65,536 tokens   (block B, disjoint)

The configuration stores 64 fitness windows (`n_fitness`); block B is created by
rebuilding the split with ``n_fitness = 192``, which appends 128 windows after
the stored 64.  The rebuild is verified against the database (block A must be
bit-identical to the stored fitness windows, and the test split must be
unchanged), so a different screening sample can never slip in silently.
"""

from __future__ import annotations

import json

import torch

from .adapters import qwen as qm
from .config import Config
from .database import HybridDatabase
from .fitness_backend import LocalBackend

DEFAULT_SCHEDULE = (8192, 32768, 65536)
DEFAULT_SURVIVORS = (4, 1)


def fitness_blocks(cfg: Config, tokenizer, db: HybridDatabase, n_fitness: int) -> dict:
    """Rebuild the split with more fitness windows and verify block A is intact."""
    raw = json.loads(json.dumps(cfg.raw))
    raw["build"]["calibration"]["n_fitness"] = int(n_fitness)
    derived = Config(raw=raw, path=cfg.path)
    splits, meta = qm.load_splits(tokenizer, derived)

    stored = db.load_calibration()
    n_a = int(stored["fitness"].shape[0])
    if not torch.equal(splits["fitness"][:n_a], stored["fitness"]):
        raise RuntimeError("rebuilt fitness block does not reproduce the database's stored "
                           "fitness windows; refusing to run with a different screening sample")
    if "test" in stored and not torch.equal(splits["test"][:stored["test"].shape[0]],
                                            stored["test"]):
        raise RuntimeError("rebuilt test split does not match the database's stored test windows")
    windows = meta["windows"]
    cov_set = set(windows["cov"])
    fit_a = windows["fitness"][:n_a]
    fit_b = windows["fitness"][n_a:]
    if set(fit_b) & (cov_set | set(fit_a)):
        raise RuntimeError("finalist fitness block overlaps calibration or screening windows")
    return {"splits": splits, "meta": meta, "block_a_windows": fit_a, "block_b_windows": fit_b,
            "checksums": meta["checksums"], "n_block_a": n_a,
            "test_windows": meta["windows"]["test"]}


def stage_tensors(splits: "dict[str, torch.Tensor]", schedule, screen_context: int = 256) -> list[dict]:
    """Slice the ascending schedule out of block A, then out of block B.

    Raises rather than shrinking the schedule: a stage that cannot be built means
    the finalist comparison would silently run on screening data, which is the
    defect the split exists to prevent.
    """
    schedule = [int(s) for s in schedule]
    if len(schedule) != 3:
        raise ValueError("this runner implements the 3-stage schedule only")
    fitness = splits["fitness"]
    if not isinstance(fitness, torch.Tensor):
        raise TypeError("splits['fitness'] must be a tensor")
    a = fitness[:64]
    b = fitness[64:]
    plan = [
        {"name": "screen", "ids": a[:32, :screen_context]},
        {"name": "mid", "ids": a[:, :512]},
        {"name": "finalist", "ids": b[:, :512]},
    ]
    out = []
    for want, spec in zip(schedule, plan):
        ids = spec["ids"]
        got = int(ids.numel())
        if got != want:
            raise ValueError(f"stage {spec['name']}: {got} tokens available, schedule wants {want}"
                             " (is the fitness block large enough? see stages.fitness_blocks)")
        out.append({"name": spec["name"], "ids": ids, "tokens": got,
                    "windows": int(ids.shape[0]), "context_len": int(ids.shape[1])})
    return out


def describe_stages(stages, survivors, blocks_meta: dict | None = None) -> dict:
    """Serialisable description of the schedule, for the run record."""
    out = {
        "stage_names": [s["name"] for s in stages],
        "stage_tokens": [int(s["tokens"]) for s in stages],
        "stage_windows": [int(s["windows"]) for s in stages],
        "stage_context_len": [int(s["context_len"]) for s in stages],
        "survivors": [int(x) for x in survivors],
        "finalist_disjoint": True,
    }
    if blocks_meta is not None:
        out["block_a_windows"] = [int(w) for w in blocks_meta["block_a_windows"]]
        out["block_b_windows"] = [int(w) for w in blocks_meta["block_b_windows"]]
        out["calibration_checksums"] = blocks_meta.get("checksums")
    return out


def make_stage_fns(cfg: Config, model, compressor, db: HybridDatabase, stages, *,
                   chunk_tokens: int | None = None, fitness_batch=None) -> LocalBackend:
    """One KLFitness per stage: cached at the screening fidelity, streamed above it.

    The high-fidelity stages hold a chunk reference plus two float32 softmax
    buffers at 152k vocabulary; half the screen batch keeps the peak near 4 GB.

    Returns a :class:`~evohybrid.fitness_backend.LocalBackend`, which is also a
    sequence of the per-stage ``KLFitness`` objects (``fns[0]``, ``len(fns)``).
    ``chunk_tokens`` only groups the streamed dense reference; it changes memory,
    not the estimator (the KL sum is accumulated per batch either way).
    """
    bs_screen = int(fitness_batch or cfg.search["fitness"]["batch_size"])
    extra = {} if chunk_tokens is None else {"chunk_tokens": int(chunk_tokens)}
    fns = []
    for i, s in enumerate(stages):
        cached = (i == 0)
        bs = bs_screen if cached else max(1, bs_screen // 2)
        fns.append(qm.KLFitness(model, compressor, db, s["ids"], batch_size=bs,
                                cache_device=cfg.search["fitness"]["cache_device"],
                                cache_dtype=cfg.search["fitness"]["cache_dtype"],
                                cache=cached,
                                dense_roundoff=(fns[0].dense_roundoff if fns else None),
                                **extra))
    return LocalBackend(fns)


def stage_signature(stages, blocks_meta: dict) -> dict:
    """What two machines must agree on before their fitness numbers can be mixed.

    Window indices, shapes and the calibration checksums of the rebuilt split.
    The coordinator computes it from its own copy; every distributed worker
    computes it from *its* copy and is refused if the two differ.
    """
    return {
        "stage_names": [s["name"] for s in stages],
        "stage_shapes": [[int(s["windows"]), int(s["context_len"])] for s in stages],
        "stage_tokens": [int(s["tokens"]) for s in stages],
        "block_a_windows": [int(w) for w in blocks_meta["block_a_windows"]],
        "block_b_windows": [int(w) for w in blocks_meta["block_b_windows"]],
        "calibration_checksums": dict(blocks_meta.get("checksums") or {}),
    }
