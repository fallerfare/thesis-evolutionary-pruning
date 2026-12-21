"""Chapter 1 formulation audit: re-derive the contract arithmetic the RQs rest on.

Archived beside docs/audit/chapter1/Chapter1_formulation_audit_2026-12-21.md.
Run from the repo root with the project interpreter:
    ./.venv/Scripts/python.exe docs/audit/probes/probe_chapter1_formulation.py
Writes JSON + text beside this file under out/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(next(p for p in Path(__file__).resolve().parents
                 if (p / "pyproject.toml").exists()))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from evohybrid import contract  # noqa: E402


def ladder_levels(cfg_path: Path) -> dict:
    cfg = json.loads(cfg_path.read_text())
    ladder = cfg["build"]["ladder"]
    attn = ladder["attention_prune"]["rungs"]
    mlp = ladder["mlp_prune"]["rungs"]
    return {"attention_rungs": attn, "attention_levels": len(attn),
            "mlp_rungs": mlp, "mlp_levels": len(mlp),
            "attention_min_kept_heads": ladder["attention_prune"]["min_kept_heads"],
            "mlp_min_kept_channels": ladder["mlp_prune"]["min_kept_channels"],
            "mlp_rung_unit": mlp[1] if len(mlp) > 1 else None}


def pairing(dims: contract.ModelDims, cfg: dict) -> dict:
    ladder = cfg["build"]["ladder"]
    out = {"attention": [], "mlp": []}
    for k in ladder["attention_prune"]["rungs"]:
        prune = contract.block_macs("attention", "prune", k, dims)
        rank = contract.rank_for_macs("attention", prune, dims)
        svd = contract.block_macs("attention", "svd", rank, dims)
        out["attention"].append({"rung": k, "prune_macs": prune, "rank": rank,
                                 "svd_macs": svd, "delta_macs": svd - prune,
                                 "delta_abs": abs(svd - prune)})
    for k in ladder["mlp_prune"]["rungs"]:
        prune = contract.block_macs("mlp", "prune", k, dims)
        rank = contract.rank_for_macs("mlp", prune, dims)
        svd = contract.block_macs("mlp", "svd", rank, dims)
        out["mlp"].append({"rung": k, "prune_macs": prune, "rank": rank,
                           "svd_macs": svd, "delta_macs": svd - prune,
                           "delta_abs": abs(svd - prune)})
    return out


def main() -> None:
    here = Path(__file__).resolve().parent
    outdir = here / "out"
    outdir.mkdir(exist_ok=True)

    cfg05 = json.loads((ROOT / "configs" / "qwen05_probe.json").read_text())
    res = {}
    for name in ("Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B"):
        dims = contract.KNOWN_DIMS[name]
        res[name] = {
            "attention_block": dims.attention_block,
            "mlp_block": dims.mlp_block,
            "layer_macs": dims.layer_macs,
            "target_blocks": dims.target_blocks_macs,
            "lm_head": dims.lm_head,
            "whole_model": dims.whole_model,
            "target_block_share": dims.target_block_share,
            "lm_head_share": dims.lm_head / dims.whole_model,
            "attention_share_of_blocks": (dims.layers * dims.attention_block)
            / dims.target_blocks_macs,
            "target_block_reduction": {
                f"{t:.0%}": contract.target_block_reduction(t, dims)
                for t in (0.10, 0.20, 0.30)},
        }
    res["ladder_qwen05_probe"] = ladder_levels(ROOT / "configs" / "qwen05_probe.json")
    res["pairing_qwen05"] = pairing(contract.KNOWN_DIMS["Qwen/Qwen2.5-0.5B"], cfg05)
    res["pairing_qwen05"]["attention_max_abs_delta"] = max(
        r["delta_abs"] for r in res["pairing_qwen05"]["attention"])
    res["pairing_qwen05"]["mlp_max_abs_delta"] = max(
        r["delta_abs"] for r in res["pairing_qwen05"]["mlp"])

    probe20 = ROOT / "docs/audit/probes/out/probe_20_cross_type_split.json"
    if probe20.exists():
        p = json.loads(probe20.read_text())
        share = p.get("reachable_attention_share", p)
        if isinstance(share, dict):
            res["probe_20_reachable_attention_share"] = {
                k: share[k] for k in ("min", "max", "dense_share") if k in share}

    (outdir / "probe_chapter1_formulation.json").write_text(json.dumps(res, indent=1))
    lines = []
    for name in ("Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B"):
        r = res[name]
        lines.append(f"{name}: whole={r['whole_model']:,} lm_head={r['lm_head']:,} "
                     f"({r['lm_head_share']:.4%}) blocks={r['target_blocks']:,}")
        lines.append("  target_block_reduction: " + ", ".join(
            f"{k}->{v:.4%}" for k, v in r["target_block_reduction"].items()))
        lines.append(f"  attention share of blocks={r['attention_share_of_blocks']:.4%}")
    L = res["ladder_qwen05_probe"]
    lines.append(f"ladder 0.5B: MLP levels={L['mlp_levels']} rungs={L['mlp_rungs']} "
                 f"min_kept={L['mlp_min_kept_channels']}; attention levels="
                 f"{L['attention_levels']} min_kept_heads={L['attention_min_kept_heads']}")
    P = res["pairing_qwen05"]
    lines.append(f"pairing: attention max |delta|={P['attention_max_abs_delta']} MACs "
                 f"(all rungs: {[r['delta_macs'] for r in P['attention']]})")
    lines.append(f"pairing: mlp max |delta|={P['mlp_max_abs_delta']} MACs "
                 f"(deltas: {[r['delta_macs'] for r in P['mlp']]})")
    if "probe_20_reachable_attention_share" in res:
        s = res["probe_20_reachable_attention_share"]
        lines.append(f"probe_20 reachable attention share: {s['min']:.4%}..{s['max']:.4%} "
                     f"(dense {s['dense_share']:.4%})")
    text = "\n".join(lines) + "\n"
    (outdir / "probe_chapter1_formulation.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
