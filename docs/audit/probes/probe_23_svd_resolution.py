"""Candidate-resolution arithmetic: what the paired rung actually restricts (F2, part 4a).

The claim under test is C67's "pairing restricts SVD's within-block resolution by
75x (0.5B) / 94x (1.5B)".  This probe recomputes the numbers from the database and
separates two things the phrase conflates:

  (a) the *grid*: at which block MAC values does each operator have a candidate?
  (b) the *within-block allocation*: one rank shared by every matrix of the block,
      versus an independent rank per matrix.

(a) is exact and model-free.  (b) needs the per-matrix singular spectra, which the
database does not store (payload keeps only the rungs' truncated factors), so this
probe states the opportunity and stops; it does not pretend to measure it.

No model, no GPU.

    ./.venv/Scripts/python.exe docs/audit/probes/probe_23_svd_resolution.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from evohybrid.config import load_config          # noqa: E402
from evohybrid.database import HybridDatabase     # noqa: E402

CONFIG = ROOT / "configs/qwen05_probe.json"
DB = ROOT / "outputs/databases/qwen05_probe_v2"
OUT = ROOT / "docs/audit/probes/out/probe_23_svd_resolution.json"

cfg = load_config(CONFIG)
db = HybridDatabase(DB)
if db.build_hash != cfg.build_hash:
    raise SystemExit("config build_hash does not match the database")

d = db.dims
out = {
    "purpose": "F2 part 4a: paired-rung resolution arithmetic, model-free",
    "build_hash": db.build_hash,
    "dims": {"hidden": d.hidden, "intermediate": d.intermediate,
             "q_heads": d.q_heads, "kv_heads": d.kv_heads,
             "head_dim": d.head_dim, "layers": d.layers},
    "svd_ranks": {"attention": cfg.svd_ranks("attention"), "mlp": cfg.svd_ranks("mlp")},
    "blocks": {},
}

for b in db.blocks:
    if b.name not in (f"L00.{t}" for t in ("attention", "mlp")):
        continue
    pr_row, sv_row = {}, {}
    for e in db.candidates(b.name):
        if e.rung == 0:
            continue
        (pr_row if e.operator == "prune" else sv_row)[e.rung] = {
            "macs": int(e.actual_macs),
            "reduction": float(e.block_reduction),
            "params": dict(e.params) | {"query_to_kv": "..."} if e.operator == "prune" else dict(e.params),
        }
    rungs_p = sorted(pr_row)
    rungs_s = sorted(sv_row)
    # MAC step between consecutive rungs, in block-MAC units and as a fraction of dense
    steps_p = [pr_row[rungs_p[i]]["macs"] - pr_row[rungs_p[i + 1]]["macs"]
               for i in range(len(rungs_p) - 1)]
    steps_s = [sv_row[rungs_s[i]]["macs"] - sv_row[rungs_s[i + 1]]["macs"]
               for i in range(len(rungs_s) - 1)]
    out["blocks"][b.name] = {
        "type": b.block_type,
        "dense_macs": int(b.dense_macs),
        "prune": {"n_rungs": len(rungs_p), "macs": [pr_row[r]["macs"] for r in rungs_p],
                  "steps": steps_p, "params": {r: pr_row[r]["params"] for r in rungs_p}},
        "svd": {"n_rungs": len(rungs_s), "macs": [sv_row[r]["macs"] for r in rungs_s],
                "steps": steps_s, "params": {r: sv_row[r]["params"] for r in rungs_s}},
    }

# ---- the internal one-rank-per-block constraint -----------------------------
# For attention q/o are both h x h; for MLP each matrix is i x h / h x i.  With a
# shared rank r the block MACs are r * (sum of m+n over the SVD-scoped matrices),
# so r is uniquely determined by the block budget: the pairing fixes the grid,
# not the rank.
att = out["blocks"]["L00.attention"]
mlp = out["blocks"]["L00.mlp"]
h, i_, hd = d.hidden, d.intermediate, d.head_dim
kv_macs = b_ = att["dense_macs"] - 2 * h * h          # k and v, never compressed
out["identities"] = {
    "attention": {
        "qo_macs_per_unit_rank": 2 * 2 * h,           # q and o, each r*(h+h)
        "kv_dense_macs": kv_macs,
        "rank_from_block_macs": {r: (att["svd"]["macs"][k] - kv_macs) // (4 * h)
                                 for k, r in enumerate(range(0, len(att["svd"]["macs"])))},
        "check_rung1_rank": (att["svd"]["macs"][0] - kv_macs) / (4 * h),
        "stored_rung1_rank": att["svd"]["params"][1]["rank"],
    },
    "mlp": {
        "macs_per_unit_rank": 3 * (i_ + h),           # gate, up, down each r*(m+n)
        "rank_from_block_macs": {r: mlp["svd"]["macs"][k] // (3 * (i_ + h))
                                 for k, r in enumerate(range(0, len(mlp["svd"]["macs"])))},
        "check_rung1_rank": mlp["svd"]["macs"][0] / (3 * (i_ + h)),
        "stored_rung1_rank": mlp["svd"]["params"][1]["rank"],
    },
}

# ---- prune's own grid -------------------------------------------------------
# MLP prune removes intermediate channels in multiples of the ladder step; the
# number of *distinct block budgets* prune can express is that count, and it is
# the only meaningful denominator for a "resolution" comparison.
att_pr_params = att["prune"]["params"]
mlp_pr_params = mlp["prune"]["params"]
mlp_head_step = int(mlp_pr_params[1]["channels_removed"]) if "channels_removed" in mlp_pr_params[1] else None
out["grid"] = {
    "attention_prune_unit": "1 whole query head = head_dim columns of o + matching q rows",
    "attention_prune_rungs": att["prune"]["n_rungs"],
    "attention_svd_rungs": att["svd"]["n_rungs"],
    "attention_step_macs": att["prune"]["steps"],
    "mlp_prune_rungs": mlp["prune"]["n_rungs"],
    "mlp_svd_rungs": mlp["svd"]["n_rungs"],
    "mlp_step_macs": mlp["prune"]["steps"],
    "mlp_channels_removed_per_rung": [mlp_pr_params[r].get("channels_removed") for r in sorted(mlp_pr_params)],
    "mlp_first_prune_params": mlp_pr_params[1],
    "mlp_first_svd_params": mlp["svd"]["params"][1],
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")

print(f"build_hash {db.build_hash[:16]}  hidden {h} intermediate {i_} head_dim {hd}")
print(f"\nattention  dense {att['dense_macs']:,} macs")
print(f"  prune rungs {att['prune']['n_rungs']}  svd rungs {att['svd']['n_rungs']}")
print(f"  step macs (prune) {att['prune']['steps']}")
print(f"  step macs (svd)   {att['svd']['steps']}")
print(f"  kv dense macs {kv_macs:,}   q+o per unit rank {4*h}")
print(f"  rung-1: block macs {att['svd']['macs'][0]:,} -> implied rank "
      f"{(att['svd']['macs'][0]-kv_macs)/(4*h):.0f}  stored rank "
      f"{att['svd']['params'][1]['rank']}")
print(f"\nmlp        dense {mlp['dense_macs']:,} macs")
print(f"  prune params rung1 {mlp['prune']['params'][1]}")
print(f"  svd params   rung1 {mlp['svd']['params'][1]}")
print(f"  step macs (prune) {mlp['prune']['steps']}")
print(f"  step macs (svd)   {mlp['svd']['steps']}")
print(f"  macs per unit rank {3*(i_+h):,}")
print(f"  rung-1: block macs {mlp['svd']['macs'][0]:,} -> implied rank "
      f"{mlp['svd']['macs'][0]/(3*(i_+h)):.1f}  stored rank {mlp['svd']['params'][1]['rank']}")
print(f"  channels removed per rung {out['grid']['mlp_channels_removed_per_rung']}")
print(f"\nWrote {OUT}")
