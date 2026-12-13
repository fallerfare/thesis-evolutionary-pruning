"""Block-level candidate database (format version 2).

One unit is a searchable **block** of a decoder layer:

    L{layer}.attention = {q_proj, o_proj}        (k_proj/v_proj stay dense)
    L{layer}.mlp       = {gate_proj, up_proj, down_proj}

Every candidate stores its actual counted MACs, computed from the executable
shapes, plus a diagnostic local reconstruction error measured on ``diag``.
The manifest is written last and carries the build hash, ladder, switch table,
storage prediction, and split metadata.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from . import contract
from .adapters.base import BlockEntry, BlockSpec
from .adapters.qwen import Qwen2Adapter, load_model, load_splits, load_tokenizer, query_to_kv_map
from .config import Config, load_config

FORMAT_VERSION = 2
STORE_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
MLP_GROUP = contract.MLP_GROUP                        # intermediate channels per OBS group
BLOCK_ERROR_FILE = "block_errors.json"
BLOCK_ERROR_METHOD = "executed_block_output_relative_l2"


# =============================================================================
# Operators
# =============================================================================

def damped_hessian(H: torch.Tensor, damp: float = 0.01) -> torch.Tensor:
    """H + damp * mean(diag(H)) I, float64.

    The damping scalar is reduced in float64 on the CPU whatever device ``H``
    lives on: a reduction on the GPU rounds differently in the last place, and a
    1-ulp change in the damping rotates SVD bases inside near-degenerate
    subspaces. That is invisible in the reconstruction but changes the stored
    bf16 coefficients, so the scalar is pinned to one device.
    """
    H = ((H + H.t()) * 0.5).to(torch.float64)
    diag = H.diagonal().detach().to("cpu", torch.float64)
    mean_diag = float(diag.sum().item()) / max(diag.numel(), 1)
    H.diagonal().add_(damp * max(mean_diag, 1e-12))
    return H


@torch.no_grad()
def obs_group_snapshots(W: torch.Tensor, H: torch.Tensor, group_size: int,
                        removed_counts: Sequence[int],
                        allowed: Optional[Callable[[int, List[bool]], bool]] = None
                        ) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
    """Greedy group-OBS with closed-form compensation.

    For a group G of columns, with Hinv = H^-1:

        s_G     = tr(W_G (Hinv_GG)^-1 W_G^T)
        Delta_M = -W_G (Hinv_GG)^-1 Hinv_GM

    The kept columns receive Delta_M; gate/up rows (MLP) or q rows (attention)
    are removed by the caller.  Snapshots are taken at every requested removed
    count; a snapshot's weights are not a slice of a deeper snapshot.

    ``allowed(group, alive)`` restricts the greedy order (used to keep at least
    one query head per KV group).
    """
    W = W.to(torch.float64)
    H = ((H + H.t()) * 0.5).to(device=W.device, dtype=torch.float64)
    if H.shape != (W.shape[1], W.shape[1]):
        raise ValueError("covariance shape does not match the weight columns")
    Hinv = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(Hinv)
    Hinv = (Hinv + Hinv.t()) * 0.5

    n_groups = W.shape[1] // group_size
    if n_groups * group_size != W.shape[1]:
        raise ValueError("input dimension is not divisible by the group size")
    alive = [True] * n_groups
    kept_index = torch.arange(W.shape[1], device=W.device)
    removed = 0
    targets = sorted(set(int(t) for t in removed_counts))
    if targets and targets[-1] > 0 and targets[-1] % group_size:
        raise ValueError("requested removed counts must be multiples of the group size")
    snaps: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    inf = float("inf")

    while removed < (targets[-1] if targets else 0):
        # Compact group offsets: kept columns stay in ascending original order.
        starts: List[int] = []
        off = 0
        for g in range(n_groups):
            starts.append(off)
            if alive[g]:
                off += group_size
        best_g, best_s = -1, inf
        for g in range(n_groups):
            if not alive[g]:
                continue
            s = starts[g]
            P = Hinv[s:s + group_size, s:s + group_size]
            try:
                P_inv = torch.linalg.inv(P)
            except torch.linalg.LinAlgError:  # pragma: no cover
                continue
            Wg = W[:, s:s + group_size]
            sal = float((Wg * (P_inv @ Wg.t()).t()).sum())
            if allowed is not None and not allowed(g, alive):
                sal = inf
            if sal < best_s:
                best_g, best_s = g, sal
        if best_g < 0 or not np.isfinite(best_s):
            raise ValueError(f"cannot reach {targets[-1]} removed columns under the group constraint")
        s = starts[best_g]
        M = torch.ones(Hinv.shape[0], dtype=torch.bool, device=W.device)
        M[s:s + group_size] = False
        P = Hinv[s:s + group_size, s:s + group_size]
        P_inv = torch.linalg.inv(P)
        Q = Hinv[s:s + group_size, :][:, M]
        Wg = W[:, s:s + group_size]
        delta = -(Wg @ P_inv @ Q)
        W = W[:, M] + delta
        Hinv = Hinv[M][:, M] - Q.t() @ P_inv @ Q
        Hinv = (Hinv + Hinv.t()) * 0.5
        alive[best_g] = False
        kept_index = kept_index[M]
        removed += group_size
        if removed in targets:
            snaps[removed] = (kept_index.clone(), W.clone())
    if not targets:
        return snaps
    for t in targets:
        if t not in snaps:
            snaps[t] = (torch.arange(W.shape[1], device=W.device), W.clone())
    return snaps


@torch.no_grad()
def whitened_svd_factors(W: torch.Tensor, H: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Whitened SVD: H = L L^T, W L = U S V^T, A = U S, B = V^T L^-1."""
    L = torch.linalg.cholesky(((H + H.t()) * 0.5).to(device=W.device, dtype=torch.float64))
    U, S, Vt = torch.linalg.svd(W.to(torch.float64) @ L, full_matrices=False)
    B = torch.linalg.solve_triangular(L, Vt, upper=False, left=False)
    return U * S, B


def relative_output_error(W: torch.Tensor, W_hat: torch.Tensor, H: torch.Tensor) -> float:
    D = (W - W_hat).float()
    H = H.to(D.device).float()
    num = ((D @ H) * D).sum()
    den = ((W.float() @ H) * W.float()).sum() + 1e-12
    return float((num / den).clamp_min(0.0))


def _entry(block: BlockSpec, op: str, rung: int, actual: int, params: dict,
           proxy: float = 0.0) -> BlockEntry:
    return BlockEntry(block.name, block.block_type, op, rung, actual, block.dense_macs,
                      params, proxy)


def _atomic_save(tensors: Dict[str, torch.Tensor], path: Path, metadata: dict | None = None):
    tmp = path.with_name(path.name + ".tmp")
    save_file(tensors, str(tmp), metadata=metadata)
    os.replace(tmp, path)


def _atomic_json(obj, path: Path):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


# =============================================================================
# Storage prediction
# =============================================================================

def predict_storage(blocks: Sequence[BlockSpec], cfg: Config, dims: contract.ModelDims) -> dict:
    byte = {"bfloat16": 2, "float16": 2, "float32": 4}[cfg.build["storage"]["dtype"]]
    mlp_rungs = cfg.mlp_rungs
    attn_rungs = cfg.attention_rungs
    attn_ranks = cfg.svd_ranks("attention")
    mlp_ranks = cfg.svd_ranks("mlp")
    per = {"mlp_prune": 0, "attention_prune": 0, "svd": 0}
    for b in blocks:
        if b.block_type == "mlp":
            for k in mlp_rungs[1:]:
                kept = dims.intermediate - k
                per["mlp_prune"] += 3 * kept * dims.hidden * byte + 4 * kept
            rmax = max(r for r in mlp_ranks if r)
            per["svd"] += 3 * (dims.intermediate * rmax + rmax * dims.hidden) * byte
        else:
            for h in attn_rungs[1:]:
                kept = dims.q_heads - h
                per["attention_prune"] += 2 * kept * dims.head_dim * dims.hidden * byte + kept * dims.head_dim * byte + 4 * kept
            rmax = max(r for r in attn_ranks if r)
            per["svd"] += 2 * (dims.hidden * rmax + rmax * dims.hidden) * byte
    total = sum(per.values())
    return {"per_category_bytes": per, "total_bytes": total, "total_gb": total / 1e9}


# =============================================================================
# Block builders
# =============================================================================

def _weighted_proxy(errors: Sequence[Tuple[float, int]], dense_macs: int) -> float:
    return float(sum(e * m for e, m in errors) / dense_macs)


@torch.no_grad()
def build_mlp_block(block: BlockSpec, layer_mod, cov: dict, diag: dict, cfg: Config,
                    store_dtype: torch.dtype, damp: float,
                    dims: contract.ModelDims) -> Tuple[List[BlockEntry], dict]:
    rungs, ranks = cfg.mlp_rungs, cfg.svd_ranks("mlp", dims)
    mlp = layer_mod.mlp
    gate = mlp.gate_proj.weight.detach().float()
    up = mlp.up_proj.weight.detach().float()
    down = mlp.down_proj.weight.detach().float()
    # gate/up consume the MLP input (post_attention_layernorm output), not the
    # attention input hooked on q_proj.  Both are `hidden` wide, so the shapes
    # agree and only the traces reveal the mismatch (audit C1).
    H_mlp = damped_hessian(cov[f"L{block.layer:02d}.mlp_input"], damp)
    H_int = damped_hessian(cov[f"L{block.layer:02d}.intermediate"], damp)
    H_mlp_d = diag[f"L{block.layer:02d}.mlp_input"].float()
    H_int_d = diag[f"L{block.layer:02d}.intermediate"].float()
    tensors: dict[str, torch.Tensor] = {}
    entries: List[BlockEntry] = [_entry(block, "dense", 0, block.dense_macs, {})]

    removed_counts = rungs[1:]
    snaps = obs_group_snapshots(down, H_int, MLP_GROUP, removed_counts)
    for rung, removed in enumerate(rungs[1:], start=1):
        keep, down_k = snaps[removed]
        keep = keep.sort().values
        gate_k = gate.index_select(0, keep).float()
        up_k = up.index_select(0, keep).float()
        down_k = down_k.float()
        ts = keep.to(torch.int32).cpu().contiguous()
        tensors[f"prune.idx.L{rung}"] = ts
        for name, t in (("gate", gate_k), ("up", up_k), ("down", down_k)):
            tensors[f"prune.{name}.weight.L{rung}"] = t.to(store_dtype).cpu().contiguous()
        Wg = torch.zeros_like(gate)
        Wg.index_copy_(0, keep, gate_k)
        Wu = torch.zeros_like(up)
        Wu.index_copy_(0, keep, up_k)
        Wd = torch.zeros_like(down)
        Wd.index_copy_(1, keep, down_k)
        err = _weighted_proxy([
            (relative_output_error(gate, Wg, H_mlp_d), dims.gate_macs),
            (relative_output_error(up, Wu, H_mlp_d), dims.up_macs),
            (relative_output_error(down, Wd, H_int_d), dims.down_macs),
        ], block.dense_macs)
        entries.append(_entry(block, "prune", rung,
                              contract.mlp_prune_macs(removed, dims),
                              {"channels_removed": removed, "channels_kept": int(keep.numel())}, err))
    del snaps

    rmax = max(r for r in ranks if r)
    factors = {}
    for name, W, H, Hd in (("gate_proj", gate, H_mlp, H_mlp_d),
                           ("up_proj", up, H_mlp, H_mlp_d),
                           ("down_proj", down, H_int, H_int_d)):
        A, B = whitened_svd_factors(W, H)
        A, B = A[:, :rmax].to(store_dtype), B[:rmax].to(store_dtype)
        tensors[f"svd.{name}.A"] = A.cpu().contiguous()
        tensors[f"svd.{name}.B"] = B.cpu().contiguous()
        factors[name] = (A.float(), B.float(), Hd)
    for rung, rank in enumerate(ranks[1:], start=1):
        assert rank is not None, "every SVD rung must have a rank"
        errs = []
        for name, (A, B, Hd) in factors.items():
            W = {"gate_proj": gate, "up_proj": up, "down_proj": down}[name]
            errs.append((relative_output_error(W, A[:, :rank] @ B[:rank], Hd),
                         dims.gate_macs))
        entries.append(_entry(block, "svd", rung, contract.mlp_svd_macs(rank, dims),
                              {"rank": rank}, _weighted_proxy(errs, block.dense_macs)))
    entries.sort(key=lambda e: (e.rung, e.operator))
    return entries, tensors


@torch.no_grad()
def build_attention_block(block: BlockSpec, layer_mod, cov: dict, diag: dict, cfg: Config,
                          store_dtype: torch.dtype, damp: float,
                          dims: contract.ModelDims) -> Tuple[List[BlockEntry], dict]:
    rungs, ranks = cfg.attention_rungs, cfg.svd_ranks("attention", dims)
    group = dims.head_dim                      # one query head = head_dim columns of o_proj
    attn = layer_mod.self_attn
    q = attn.q_proj.weight.detach().float()
    qb = attn.q_proj.bias.detach().float()
    o = attn.o_proj.weight.detach().float()
    H_lin = damped_hessian(cov[f"L{block.layer:02d}.layer_input"], damp)
    H_o = damped_hessian(cov[f"L{block.layer:02d}.o_input"], damp)
    H_lin_d = diag[f"L{block.layer:02d}.layer_input"].float()
    H_o_d = diag[f"L{block.layer:02d}.o_input"].float()
    tensors: dict[str, torch.Tensor] = {}
    entries: List[BlockEntry] = [_entry(block, "dense", 0, block.dense_macs, {})]

    kv_of_head = [h // (dims.q_heads // dims.kv_heads) for h in range(dims.q_heads)]

    def allowed(g: int, alive: List[bool]) -> bool:
        kv = kv_of_head[g]
        return sum(1 for h in range(dims.q_heads) if alive[h] and kv_of_head[h] == kv) > 1

    removed_counts = [h * group for h in rungs[1:]]
    snaps = obs_group_snapshots(o, H_o, group, removed_counts, allowed=allowed)
    for rung, removed in enumerate(rungs[1:], start=1):
        keep, o_k = snaps[removed * group]
        keep_heads = torch.unique(keep // group, sorted=True)
        q_rows = torch.cat([torch.arange(int(h) * group, (int(h) + 1) * group)
                            for h in keep_heads]).to(q.device)
        q_k = q.index_select(0, q_rows).float()
        qb_k = qb.index_select(0, q_rows).float()
        o_k = o_k.float()
        o_cols = q_rows
        # o_k is already the compensated kept columns in ascending order.
        heads = [int(h) for h in keep_heads]
        mapping = query_to_kv_map(dims, heads)
        tensors[f"prune.heads.L{rung}"] = keep_heads.to(torch.int32).cpu().contiguous()
        tensors[f"prune.q.weight.L{rung}"] = q_k.to(store_dtype).cpu().contiguous()
        tensors[f"prune.q.bias.L{rung}"] = qb_k.to(store_dtype).cpu().contiguous()
        tensors[f"prune.o.weight.L{rung}"] = o_k.to(store_dtype).cpu().contiguous()
        Wq = torch.zeros_like(q)
        Wq.index_copy_(0, q_rows, q_k)
        Wo = torch.zeros_like(o)
        Wo.index_copy_(1, o_cols, o_k)
        err = _weighted_proxy([
            (relative_output_error(q, Wq, H_lin_d), dims.q_macs),
            (relative_output_error(o, Wo, H_o_d), dims.o_macs),
        ], block.dense_macs)
        entries.append(_entry(block, "prune", rung,
                              contract.attention_prune_macs(removed, dims),
                              {"heads_removed": removed, "heads_kept": len(heads),
                               "query_to_kv": mapping}, err))
    del snaps

    rmax = max(r for r in ranks if r)
    factors = {}
    for name, W, H, Hd in (("q_proj", q, H_lin, H_lin_d), ("o_proj", o, H_o, H_o_d)):
        A, B = whitened_svd_factors(W, H)
        A, B = A[:, :rmax].to(store_dtype), B[:rmax].to(store_dtype)
        tensors[f"svd.{name}.A"] = A.cpu().contiguous()
        tensors[f"svd.{name}.B"] = B.cpu().contiguous()
        factors[name] = (A.float(), B.float(), Hd)
    for rung, rank in enumerate(ranks[1:], start=1):
        assert rank is not None, "every SVD rung must have a rank"
        errs = []
        for name, (A, B, Hd) in factors.items():
            W = q if name == "q_proj" else o
            errs.append((relative_output_error(W, A[:, :rank] @ B[:rank], Hd), dims.q_macs))
        entries.append(_entry(block, "svd", rung, contract.attention_svd_macs(rank, dims),
                              {"rank": rank}, _weighted_proxy(errs, block.dense_macs)))
    entries.sort(key=lambda e: (e.rung, e.operator))
    return entries, tensors


# =============================================================================
# Build
# =============================================================================

def _storage_guard(blocks, cfg: Config, log, dims: contract.ModelDims):
    pred = predict_storage(blocks, cfg, dims)
    limit = float(cfg.build["storage"]["max_disk_gb"])
    log(f"Predicted payload storage: {pred['total_gb']:.3f} GB "
        f"(limit {limit:g} GB)")
    if pred["total_gb"] > limit:
        raise ValueError(f"predicted storage {pred['total_gb']:.3f} GB exceeds "
                         f"build.storage.max_disk_gb={limit}; coarsen the ladder or raise the limit")
    return pred


def build_database(cfg: Config, out_dir: str, *, model=None, tokenizer=None,
                   splits: dict | None = None, split_meta: dict | None = None,
                   device: str | None = None, resume: bool = False, overwrite: bool = False,
                   measure_errors: bool = True, log=print) -> "HybridDatabase":
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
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
            raise FileExistsError(f"{out} already contains a database; use resume=True or overwrite=True")
    mod_dir.mkdir(parents=True, exist_ok=True)

    if model is None or tokenizer is None:
        tokenizer = tokenizer or load_tokenizer(cfg.model["id"], cfg.model.get("revision"))
        model = model or load_model(cfg.model["id"], device, cfg.model["dtype"],
                                    cfg.model.get("revision"))
    adapter = Qwen2Adapter(model, cfg)
    dims = adapter.dims
    # C68: the attention rank is solved from the prune rung, which is exact only
    # for a square q/o projection.  Refuse before any block is built.
    contract.require_exact_attention_pairing(dims)
    log(adapter.validate())
    blocks = adapter.blocks

    store_dtype = STORE_DTYPES[cfg.build["storage"]["dtype"]]
    pred = _storage_guard(blocks, cfg, log, dims)
    build_meta = {
        "format_version": FORMAT_VERSION,
        "build_hash": cfg.build_hash,
        "schema_version": cfg.raw["schema_version"],
        "model": cfg.model,
        "model_dims": dims.as_dict(),
        "accounting": {
            "unit": contract.MAC_UNIT,
            "whole_model_macs": dims.whole_model,
            "target_blocks_macs": dims.target_blocks_macs,
            "lm_head_macs": dims.lm_head,
            "target_block_share": dims.target_block_share,
        },
        "build": cfg.build,
        "predicted_storage": pred,
    }
    cfg_path = out / "build_config.json"
    if cfg_path.exists():
        with open(cfg_path, encoding="utf-8") as f:
            old = json.load(f)
        if old.get("build_hash") != cfg.build_hash:
            raise ValueError("--resume: existing build has a different build_hash; "
                             "use --overwrite or fix the build section")
    _atomic_json(build_meta, cfg_path)

    if splits is None:
        log("Loading calibration splits ...")
        splits, split_meta = load_splits(tokenizer, cfg)
    _atomic_save({k: v.to(torch.int32).contiguous() for k, v in splits.items()},
                 out / "calibration.safetensors")
    if split_meta is not None:
        _atomic_json(split_meta, out / "splits.json")

    def done(b: BlockSpec) -> bool:
        side = mod_dir / f"{b.name}.json"
        sf = mod_dir / f"{b.name}.safetensors"
        if not (side.exists() and sf.exists()):
            return False
        with open(side, encoding="utf-8") as f:
            return json.load(f).get("build_hash") == cfg.build_hash

    pending = [b for b in blocks if not done(b)]
    log(f"Database: {len(blocks)} blocks, {len(blocks) - len(pending)} already done, "
        f"{len(pending)} to build | {cfg.build['storage']['dtype']} | device {device}")

    if pending:
        chunk_size = int(cfg.calibration.get("cov_chunk_layers", 8))
        pending_layers = sorted({b.layer for b in pending})
        chunks = [pending_layers[i:i + chunk_size]
                  for i in range(0, len(pending_layers), chunk_size)]
        done_n = len(blocks) - len(pending)
        t0 = time.time()
        log(f"Building {len(pending)} blocks over {len(pending_layers)} layers in "
            f"{len(chunks)} covariance chunk(s) of <= {chunk_size} layers")
        damp = float(cfg.calibration["damp"])
        for ci, chunk in enumerate(chunks, 1):
            tc = time.time()
            cov = adapter.collect_covariances(splits["cov"], device=device, layers=chunk)
            log(f"  chunk {ci}/{len(chunks)} cov ({splits['cov'].shape[0]} windows, "
                f"layers {chunk[0]}-{chunk[-1]}) {time.time() - tc:.0f}s")
            diag = adapter.collect_covariances(splits["diag"], device=device, layers=chunk)
            for b in [b for b in pending if b.layer in chunk]:
                done_n += 1
                t1 = time.time()
                layer_mod = model.model.layers[b.layer]
                if b.block_type == "mlp":
                    entries, tensors = build_mlp_block(b, layer_mod, cov, diag, cfg, store_dtype,
                                                       damp, dims)
                else:
                    entries, tensors = build_attention_block(b, layer_mod, cov, diag, cfg,
                                                             store_dtype, damp, dims)
                _atomic_save(tensors, mod_dir / f"{b.name}.safetensors",
                             {"block": b.name, "format_version": str(FORMAT_VERSION)})
                _atomic_json({
                    "block": b.name, "block_type": b.block_type, "layer": b.layer,
                    "matrices": list(b.matrices), "dense_macs": b.dense_macs,
                    "build_hash": cfg.build_hash,
                    "entries": [e.__dict__ for e in entries],
                }, mod_dir / f"{b.name}.json")   # written last = complete marker
                best = {e.operator: e for e in entries if e.rung == 1}
                msg = "  ".join(f"{op}@{r} err={e.proxy_error:.4f}"
                                for op, e in best.items() for r in [1])
                log(f"  [{done_n:3d}/{len(blocks)}] {b.name:16s} {msg} "
                    f"({time.time() - t1:.1f}s)")
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()
            # Free this chunk's covariances before collecting the next one.
            del cov, diag
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
        log(f"  covariance + block build done in {time.time() - t0:.0f}s")

    # Assemble manifest from per-block sidecars (last writer wins on resume).
    manifest_blocks = []
    all_entries: Dict[str, List[BlockEntry]] = {}
    for b in blocks:
        with open(mod_dir / f"{b.name}.json", encoding="utf-8") as f:
            side = json.load(f)
        ents = [BlockEntry(**d) for d in side["entries"]]
        all_entries[b.name] = ents
        manifest_blocks.append({
            "name": b.name, "block_type": b.block_type, "layer": b.layer,
            "matrices": list(b.matrices), "dense_macs": b.dense_macs,
            "file": f"modules/{b.name}.safetensors",
            "entries": [e.__dict__ for e in ents],
        })

    switch_table = _switch_table(cfg, all_entries, dims)
    attn_saved = 1 - contract.attention_prune_macs(cfg.attention_rungs[-1], dims) / dims.attention_block
    mlp_saved = 1 - contract.mlp_prune_macs(cfg.mlp_rungs[-1], dims) / dims.mlp_block
    max_r = contract.max_whole_reduction(attn_saved, mlp_saved, dims)
    manifest = {
        **build_meta,
        "status": "complete",
        "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "accounting": {**build_meta["accounting"], "max_whole_reduction": max_r},
        "ladder": {
            "mlp_prune": cfg.ladder["mlp_prune"],
            "attention_prune": cfg.ladder["attention_prune"],
            "svd": {**cfg.ladder["svd"], "ranks": {
                "attention": cfg.svd_ranks("attention"), "mlp": cfg.svd_ranks("mlp")}},
        },
        "switch_table": switch_table,
        "blocks": manifest_blocks,
        "splits": split_meta,
        "written_bytes": sum(p.stat().st_size for p in mod_dir.glob("*.safetensors")),
    }
    _atomic_json(manifest, out / "manifest.json")
    log(f"Wrote {out / 'manifest.json'}")
    db = HybridDatabase(out_dir)
    if measure_errors:
        measure_block_errors(cfg, db, model=model, device=device, log=log)
    return db


def _switch_table(cfg: Config, entries: Dict[str, List[BlockEntry]],
                  dims: contract.ModelDims) -> List[dict]:
    by_type: Dict[Tuple[str, int], Dict[str, List[int]]] = {}
    for name, ents in entries.items():
        btype = "attention" if name.endswith(".attention") else "mlp"
        for e in ents:
            if e.rung == 0:
                continue
            by_type.setdefault((btype, e.rung), {}).setdefault(e.operator, []).append(e.actual_macs)
    out = []
    for (btype, rung), ops in sorted(by_type.items()):
        if "prune" in ops and "svd" in ops:
            deltas = [abs(p - s) for p, s in zip(sorted(ops["prune"]), sorted(ops["svd"]))]
            delta = max(deltas)
        else:
            delta = None
        block_macs = (dims.attention_block if btype == "attention" else dims.mlp_block)
        out.append({"block_type": btype, "rung": rung, "max_pair_delta": delta,
                    "pair_delta_fraction": None if delta is None else delta / block_macs,
                    "pairing_ok": delta is not None and delta / block_macs <= 0.001})
    return out


# =============================================================================
# Executed block-output error (audit H1)
# =============================================================================
#
# The stored ``proxy_error`` is an analytic H-weighted average over every matrix
# of a block.  For structured removal that proxy counts errors that never reach
# the block output: ``gate``/``up`` rows and ``q`` rows are removed together
# with the matching ``down`` columns / ``o`` columns, so their outputs are not
# computed at all (audit H1).  It is also not comparable across operators,
# because the SVD variant weights a factorization residual rather than an
# executed change.
#
# ``proxy_error_block`` is the executed quantity instead: with the candidate
# applied to exactly one block of the otherwise dense model, the relative L2
# difference of that block's output on the ``diag`` split,
#
#     e = || y_cand - y_dense ||_F / || y_dense ||_F ,
#
# measured through the real HF forward.  One block at a time keeps the dense
# prefix, which is the layer-wise assumption every candidate in this database is
# built under.  The numbers are derived data: they live in ``block_errors.json``
# and never enter ``build_hash``.

def block_output_rel_error(y_cand: torch.Tensor, y_dense: torch.Tensor) -> float:
    """Relative L2 block-output error, accumulated in float32."""
    num = float((y_cand.float() - y_dense.float()).pow(2).sum())
    den = float(y_dense.float().pow(2).sum())
    return math.sqrt(max(num, 0.0) / max(den, 1e-30))


def block_module(layer_mod, block_type: str):
    return layer_mod.mlp if block_type == "mlp" else layer_mod.self_attn


def _capture_block_outputs(model, db_blocks, ids, batch_size: int, device: str,
                           only: str | None = None) -> Dict[str, torch.Tensor]:
    """Block outputs (not residuals) of the current modules, bf16 on the CPU.

    The base model is run without ``lm_head``: the block outputs do not need
    logits, and this keeps the transient far below the logits cache.
    ``only`` restricts the hooks to one block name.
    """
    wanted = [b for b in db_blocks if only is None or b.name == only]
    buf: Dict[str, list] = {b.name: [] for b in wanted}
    handles = []

    def make(name: str):
        def fn(_mod, _args, out):
            t = out if torch.is_tensor(out) else out[0]
            buf[name].append(t.detach().reshape(-1, t.shape[-1]).to("cpu", torch.bfloat16))
        return fn

    for b in wanted:
        handles.append(block_module(model.model.layers[b.layer], b.block_type)
                       .register_forward_hook(make(b.name)))
    try:
        with torch.no_grad():
            for i in range(0, ids.shape[0], batch_size):
                model.model(input_ids=ids[i:i + batch_size].to(device), use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return {k: torch.cat(v, 0) for k, v in buf.items()}


@torch.no_grad()
def measure_block_errors(cfg, db, *, model=None, device: str | None = None,
                         batch_size: int = 4, max_seqs: int | None = None,
                         write: bool = True, log=print) -> dict:
    """Measure and store ``proxy_error_block`` for every non-dense candidate.

    Cost is one dense pass plus one pass per candidate over the ``diag``
    windows (48 blocks x 14 candidates on Qwen2.5-0.5B, minutes on the 8 GB GPU).
    """
    from .adapters.qwen import Qwen2BlockCompressor

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    db = db if isinstance(db, HybridDatabase) else HybridDatabase(db)
    if model is None:
        model = load_model(cfg.model["id"], device, cfg.model["dtype"],
                           cfg.model.get("revision"))
    adapter = Qwen2Adapter(model, cfg)
    db.check_model(model)
    if [b.name for b in adapter.blocks] != [b.name for b in db.blocks]:
        raise ValueError("model blocks do not match the database blocks")
    db.preload("cpu")
    ids = db.load_calibration()["diag"].long()
    if max_seqs is not None:
        ids = ids[:max_seqs]

    compressor = Qwen2BlockCompressor(model, adapter)
    dense_entries = [db.entry(b.name, "dense", 0) for b in db.blocks]
    t0 = time.time()
    log(f"Measuring block-output error on {ids.shape[0]} diag windows of "
        f"{ids.shape[1]} tokens (device {device})")
    dense = _capture_block_outputs(model, db.blocks, ids, batch_size, device)
    errors: Dict[str, float] = {}
    n = 0
    for i, b in enumerate(db.blocks):
        for e in db.candidates(b.name):
            if e.operator == "dense":
                continue
            entries = list(dense_entries)
            entries[i] = e
            compressor.apply(entries, db)
            y = _capture_block_outputs(model, db.blocks, ids, batch_size, device,
                                       only=b.name)[b.name]
            errors[f"{b.name}|{e.operator}|{e.rung}"] = block_output_rel_error(y, dense[b.name])
            e.proxy_error_block = errors[f"{b.name}|{e.operator}|{e.rung}"]
            n += 1
            if n % 64 == 0:
                log(f"  {n} candidates measured, {time.time() - t0:.0f}s")
    compressor.set_dense()
    meta = {
        "method": BLOCK_ERROR_METHOD,
        "definition": "with one candidate applied to one block (dense prefix), "
                      "||y_cand - y_dense||_F / ||y_dense||_F of that block's output",
        "split": "diag",
        "n_windows": int(ids.shape[0]),
        "context_len": int(ids.shape[1]),
        "tokens": int(ids.numel()),
        "batch_size": int(batch_size),
        "device": device,
        "build_hash": db.build_hash,
        "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "elapsed_s": round(time.time() - t0, 1),
    }
    if write:
        _atomic_json({**meta, "entries": errors}, db.path / BLOCK_ERROR_FILE)
        db.block_error_meta = meta
        db.block_errors = errors
    log(f"Measured {n} block-output errors in {time.time() - t0:.0f}s -> "
        f"{db.path / BLOCK_ERROR_FILE}")
    return {**meta, "entries": errors}


# =============================================================================
# Read access
# =============================================================================

class HybridDatabase:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        mf = self.path / "manifest.json"
        if not mf.exists():
            raise FileNotFoundError(f"{mf} not found; build the database first")
        with open(mf, encoding="utf-8") as f:
            self.manifest = json.load(f)
        if self.manifest.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"unsupported database format {self.manifest.get('format_version')}; "
                             f"version {FORMAT_VERSION} is required (v1 databases are rejected)")
        self.blocks: List[BlockSpec] = []
        self.entries_by_block: Dict[str, List[BlockEntry]] = {}
        self.entries: Dict[Tuple[str, str, int], BlockEntry] = {}
        for mb in self.manifest["blocks"]:
            b = BlockSpec(mb["name"], mb["block_type"], tuple(mb["matrices"]),
                          mb["dense_macs"], int(mb["layer"]))
            self.blocks.append(b)
            ents = [BlockEntry(**d) for d in mb["entries"]]
            self.entries_by_block[b.name] = ents
            for e in ents:
                self.entries[(b.name, e.operator, e.rung)] = e
        self.index = {b.name: i for i, b in enumerate(self.blocks)}
        self.switch_table = {(r["block_type"], r["rung"]): r for r in self.manifest["switch_table"]}
        if "model_dims" not in self.manifest:
            raise ValueError(f"{mf}: manifest has no model_dims; rebuild the database")
        self.dims = contract.ModelDims.from_dict(self.manifest["model_dims"])
        self._store: Dict[str, dict] = {}
        # Derived diagnostics (never part of build_hash): executed block-output
        # errors written by ``measure_block_errors``.
        self.block_errors: Dict[str, float] = {}
        self.block_error_meta: dict = {}
        be = self.path / BLOCK_ERROR_FILE
        if be.exists():
            with open(be, encoding="utf-8") as f:
                payload = json.load(f)
            self.block_errors = dict(payload.get("entries") or {})
            self.block_error_meta = {k: v for k, v in payload.items() if k != "entries"}
            if self.block_error_meta.get("build_hash") != self.build_hash:
                raise ValueError(f"{be}: build_hash does not match the database; re-measure")
            for e in self.entries.values():
                v = self.block_errors.get(f"{e.block}|{e.operator}|{e.rung}")
                if v is not None:
                    e.proxy_error_block = float(v)

    # -- lookups -----------------------------------------------------------
    @property
    def build_hash(self) -> str:
        return self.manifest["build_hash"]

    @property
    def max_whole_reduction(self) -> float:
        return float(self.manifest["accounting"]["max_whole_reduction"])

    def entry(self, block: str, operator: str, rung: int) -> BlockEntry:
        return self.entries[(block, operator, rung)]

    def candidates(self, block: str) -> List[BlockEntry]:
        return self.entries_by_block[block]

    def allowed(self, block: str) -> List[str]:
        ops = sorted({e.operator for e in self.entries_by_block[block] if e.rung > 0})
        return ops

    # -- payloads ----------------------------------------------------------
    def _file(self, block: str) -> Path:
        return self.path / self.manifest["blocks"][self.index[block]]["file"]

    def preload(self, device: str = "cpu"):
        self._store = {b.name: load_file(str(self._file(b.name)), device=str(device))
                       for b in self.blocks}

    def _tensor(self, block: str, key: str) -> torch.Tensor:
        if block in self._store:
            return self._store[block][key]
        with safe_open(str(self._file(block)), framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    def payload(self, block: str, operator: str, rung: int) -> dict:
        if operator == "dense":
            return {}
        side = self.manifest["blocks"][self.index[block]]
        btype = side["block_type"]
        if operator == "prune" and btype == "mlp":
            return {"idx": self._tensor(block, f"prune.idx.L{rung}"),
                    "gate_weight": self._tensor(block, f"prune.gate.weight.L{rung}"),
                    "up_weight": self._tensor(block, f"prune.up.weight.L{rung}"),
                    "down_weight": self._tensor(block, f"prune.down.weight.L{rung}")}
        if operator == "prune":
            e = self.entry(block, operator, rung)
            heads = [int(h) for h in self._tensor(block, f"prune.heads.L{rung}").tolist()]
            return {"heads": heads,
                    "q_weight": self._tensor(block, f"prune.q.weight.L{rung}"),
                    "q_bias": self._tensor(block, f"prune.q.bias.L{rung}"),
                    "o_weight": self._tensor(block, f"prune.o.weight.L{rung}"),
                    "query_to_kv": list(e.params["query_to_kv"])}
        e = self.entry(block, operator, rung)
        rank = int(e.params["rank"])
        matrices = ("gate_proj", "up_proj", "down_proj") if btype == "mlp" else ("q_proj", "o_proj")
        out = {}
        for m in matrices:
            out[f"{m}.A"] = self._tensor(block, f"svd.{m}.A")[:, :rank]
            out[f"{m}.B"] = self._tensor(block, f"svd.{m}.B")[:rank]
        return out

    # -- checks / reports --------------------------------------------------
    def load_calibration(self) -> dict:
        return load_file(str(self.path / "calibration.safetensors"))

    def check_model(self, model: torch.nn.Module) -> None:
        """Refuse a checkpoint whose structural dimensions differ from the build."""
        dims = contract.ModelDims.from_config(model.config)
        want = self.manifest.get("model_dims")
        if want is None:
            return
        have = {"hidden": dims.hidden, "intermediate": dims.intermediate, "vocab": dims.vocab,
                "layers": dims.layers, "q_heads": dims.q_heads, "kv_heads": dims.kv_heads,
                "head_dim": dims.head_dim}
        bad = {k: (want[k], have[k]) for k in want if want[k] != have[k]}
        if bad:
            raise ValueError(f"model dimensions do not match the database: {bad}")

    def size_bytes(self) -> int:
        return sum(p.stat().st_size for p in (self.path / "modules").glob("*.safetensors"))

    def summary(self) -> str:
        m = self.manifest
        acct = m["accounting"]
        return (f"HybridDatabase {self.path}\n"
                f"  model {m['model']['id']} | {len(self.blocks)} blocks | format v{m['format_version']} | "
                f"build_hash {m['build_hash'][:12]} | {self.size_bytes() / 1e9:.2f} GB\n"
                f"  dims {self.dims.as_dict()}\n"
                f"  whole model {acct['whole_model_macs']:,} | target blocks {acct['target_blocks_macs']:,} | "
                f"lm_head {acct['lm_head_macs']:,} | max whole reduction {acct['max_whole_reduction']:.4f}")

    def info(self) -> str:
        lines = [self.summary(), "", "  ladder and actual MACs"]
        for btype in ("attention", "mlp"):
            b0 = next(b for b in self.blocks if b.block_type == btype)
            lines.append(f"  [{btype}] base {b0.dense_macs:,}")
            lines.append(f"    {'rung':>4} {'prune':>10} {'prune MACs':>12} {'svd':>6} "
                         f"{'svd MACs':>12} {'delta':>8}")
            rungs = sorted({e.rung for e in self.entries_by_block[b0.name]})
            for r in rungs:
                p = self.entries.get((b0.name, "prune", r))
                s = self.entries.get((b0.name, "svd", r))
                sw = self.switch_table.get((btype, r), {})
                pp = "-" if p is None or r == 0 else str(p.params.get("heads_removed",
                                                                     p.params.get("channels_removed")))
                sp = "-" if s is None or r == 0 else str(s.params.get("rank"))
                pm = "-" if p is None else f"{p.actual_macs:,}"
                sm = "-" if s is None else f"{s.actual_macs:,}"
                d = "-" if sw.get("max_pair_delta") is None else f"{sw['max_pair_delta']:,}"
                lines.append(f"    {r:>4} {pp:>10} {pm:>12} {sp:>6} {sm:>12} {d:>8}")
        pred = self.manifest["predicted_storage"]
        lines.append(f"  predicted storage {pred['total_gb']:.3f} GB, written "
                     f"{self.manifest['written_bytes'] / 1e9:.3f} GB")
        lines.append("  target conversion: whole-model R -> budget_whole / budget_blocks / required R_block")
        max_r = self.max_whole_reduction
        for R in (0.10, 0.20, 0.30):        # C69: 40 % is not an adopted target
            if R <= max_r + 1e-12:
                lines.append(f"    {R:5.0%}  {contract.budget_whole(R, self.dims):>12,}  "
                             f"{contract.budget_blocks(R, self.dims):>12,}  "
                             f"{contract.target_block_reduction(R, self.dims):8.4%}")
        return "\n".join(lines)

    def error_table(self) -> str:
        def table(attr: str, title: str) -> List[str]:
            lines = [title]
            for btype in ("attention", "mlp"):
                names = [b.name for b in self.blocks if b.block_type == btype]
                first = self.entries_by_block[names[0]]
                rungs = sorted({e.rung for e in first})
                for op in ("prune", "svd"):
                    vals = []
                    for r in rungs:
                        es = [self.entries.get((n, op, r)) for n in names]
                        es = [e for e in es if e is not None and getattr(e, attr) is not None]
                        vals.append("-" if not es
                                    else f"{np.mean([getattr(e, attr) for e in es]):.4f}")
                    lines.append(f"  {btype:9s} {op:5s} " + " ".join(f"{v:>8}" for v in vals))
                lines.append(f"  {'rungs':>9s} " + " ".join(f"{r:>8}" for r in rungs))
            return lines

        out = table("proxy_error",
                    "  mean analytic proxy error by block type / operator / rung")
        out.append("")
        if self.block_errors:
            out += table("proxy_error_block",
                         f"  mean executed block-output error ({self.block_error_meta.get('tokens')} "
                         f"diag tokens, one block at a time)")
        else:
            out.append("  block-output errors not measured (run: database annotate)")
        return "\n".join(out)


# =============================================================================
# CLI
# =============================================================================

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Build or inspect an EvoHybrid block database.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--config", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--device", default=None)
    b.add_argument("--dtype", default=None, help="override model.dtype")
    g = b.add_mutually_exclusive_group()
    g.add_argument("--resume", action="store_true")
    g.add_argument("--overwrite", action="store_true")
    i = sub.add_parser("info")
    i.add_argument("--db", required=True)
    a = sub.add_parser("annotate", help="measure executed block-output errors for a built DB")
    a.add_argument("--config", required=True)
    a.add_argument("--db", required=True)
    a.add_argument("--device", default=None)
    a.add_argument("--batch-size", type=int, default=4)
    a.add_argument("--max-seqs", type=int, default=None)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.cmd == "info":
        db = HybridDatabase(args.db)
        print(db.info())
        print(db.error_table())
        return
    cfg = load_config(args.config)
    if args.cmd == "annotate":
        db = HybridDatabase(args.db)
        if db.build_hash != cfg.build_hash:
            raise SystemExit("config build_hash does not match the database")
        measure_block_errors(cfg, db, device=args.device, batch_size=args.batch_size,
                             max_seqs=args.max_seqs)
        print(db.error_table())
        return
    if args.dtype:
        cfg.raw["model"]["dtype"] = args.dtype
        cfg.__post_init__()
    db = build_database(cfg, args.out, device=args.device,
                        resume=args.resume, overwrite=args.overwrite)
    print(db.info())


if __name__ == "__main__":
    main()
