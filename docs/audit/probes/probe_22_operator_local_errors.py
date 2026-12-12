"""Operator comparison on rung-1 local errors, analytic vs executed (F2, part 2).

Why this exists
---------------
The audit's H1 note and `docs/vault/decisions/decision_matrix/05_OPERATOR_SVD.md` quote
two contradictory orderings at attention rung 1:

  * the *analytic* `proxy_error` ranks SVD ~5.5x better (it is an H-weighted matrix
    residual, and for structured removal it counts errors that never reach the block
    output -- gate/up rows and q rows are removed with their consumers);
  * the *executed* `proxy_error_block` (one candidate applied to one block, dense
    prefix, real HF forward, relative L2 of that block's output) ranks prune better.

This probe settles the local question for every block and every rung from the stored
database.  It does NOT touch the model and does NOT need the GPU: both quantities are
already in the database (`entries.json` and `block_errors.json`).

It deliberately does not answer the model-level question.  `proxy_error_block` is a
within-block surrogate; the search's fitness and F2's stated done-condition are model
KL.  The KL half is a separate measurement (probe_23) because it needs the model.

    ./.venv/Scripts/python.exe docs/audit/probes/probe_22_operator_local_errors.py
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
OUT = ROOT / "docs/audit/probes/out/probe_22_operator_local_errors.json"

cfg = load_config(CONFIG)
db = HybridDatabase(DB)
if db.build_hash != cfg.build_hash:
    raise SystemExit("config build_hash does not match the database")

OPS = ("prune", "svd")


def num(x):
    return None if x is None else float(x)


def rows_for(block):
    out = {}
    for e in db.candidates(block.name):
        if e.rung == 0:
            continue
        out.setdefault(e.rung, {})[e.operator] = {
            "block_reduction": float(e.block_reduction),
            "actual_macs": int(e.actual_macs),
            "analytic": num(e.proxy_error),
            "executed": num(e.proxy_error_block),
        }
    return out


blocks = []
for b in db.blocks:
    per_rung = rows_for(b)
    blocks.append({
        "block": b.name,
        "type": b.block_type,
        "layer": b.layer,
        "dense_macs": int(b.dense_macs),
        "rungs": {str(r): v for r, v in sorted(per_rung.items())},
    })

# ---- rung 1, every block: which operator wins, by which metric ----------------
rung1 = []
for rec in blocks:
    r = rec["rungs"].get("1")
    if not r or not all(op in r for op in OPS):
        continue
    a_p, a_s = r["prune"]["analytic"], r["svd"]["analytic"]
    x_p, x_s = r["prune"]["executed"], r["svd"]["executed"]
    rung1.append({
        "block": rec["block"],
        "type": rec["type"],
        "reduction": r["prune"]["block_reduction"],
        "analytic": {"prune": a_p, "svd": a_s,
                     "winner": None if None in (a_p, a_s) else ("svd" if a_s < a_p else "prune"),
                     "ratio_prune_over_svd": None if not a_s else a_p / a_s},
        "executed": {"prune": x_p, "svd": x_s,
                     "winner": None if None in (x_p, x_s) else ("svd" if x_s < x_p else "prune"),
                     "ratio_prune_over_svd": None if not x_s else x_p / x_s},
    })

# ---- aggregates: wins and geometric-mean ratio, per type and per rung --------
def aggregate(records, key):
    wins = {"prune": 0, "svd": 0, "tie": 0}
    logratios = []
    for rec in records:
        d = rec[key]
        w = d["winner"]
        if w is None:
            continue
        wins[w] += 1
        if w == "tie":
            continue
        rr = d["ratio_prune_over_svd"]
        if rr and rr > 0:
            import math
            logratios.append(math.log(rr))
    import math
    gm = math.exp(sum(logratios) / len(logratios)) if logratios else None
    return {"n": len(records), "wins": wins, "geom_mean_prune_over_svd": gm}


aggregates = {}
for rung in ("1", "2", "3", "4"):
    recs_attn, recs_mlp = [], []
    for rec in blocks:
        r = rec["rungs"].get(rung)
        if not r or not all(op in r for op in OPS):
            continue
        a_p, a_s = r["prune"]["analytic"], r["svd"]["analytic"]
        x_p, x_s = r["prune"]["executed"], r["svd"]["executed"]
        entry = {
            "block": rec["block"], "type": rec["type"],
            "analytic": {"prune": a_p, "svd": a_s,
                         "winner": None if None in (a_p, a_s) else ("svd" if a_s < a_p else "prune"),
                         "ratio_prune_over_svd": None if not a_s else a_p / a_s},
            "executed": {"prune": x_p, "svd": x_s,
                         "winner": None if None in (x_p, x_s) else ("svd" if x_s < x_p else "prune"),
                         "ratio_prune_over_svd": None if not x_s else x_p / x_s},
        }
        (recs_attn if rec["type"] == "attention" else recs_mlp).append(entry)
    aggregates[rung] = {
        "attention": {k: aggregate(recs_attn, k) for k in ("analytic", "executed")},
        "mlp": {k: aggregate(recs_mlp, k) for k in ("analytic", "executed")},
    }

# ---- the six blocks named in the SVD-Surgeon assessment section 10 -----------
six = [f"L{l:02d}.{t}" for l in (0, 11, 23) for t in ("attention", "mlp")]
six_rows = [r for r in rung1 if r["block"] in six]

payload = {
    "purpose": "F2 part 2: analytic vs executed local error, all blocks, from the stored database",
    "build_hash": db.build_hash,
    "config": str(CONFIG.relative_to(ROOT)),
    "database": str(DB.relative_to(ROOT)),
    "no_model_used": True,
    "block_error_meta": db.block_error_meta,
    "attention_rung1": [r for r in rung1 if r["type"] == "attention"],
    "mlp_rung1": [r for r in rung1 if r["type"] == "mlp"],
    "six_blocks": six_rows,
    "aggregates_by_rung": aggregates,
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

# ---- console summary -------------------------------------------------------
def show(title, recs):
    print(f"\n{title}")
    print(f"  {'block':14s} {'red':>7s} {'prune_an':>9s} {'svd_an':>9s} {'win':>6s} "
          f"{'prune_ex':>9s} {'svd_ex':>9s} {'win':>6s} {'ex_ratio':>9s}")
    for r in recs:
        a, x = r["analytic"], r["executed"]
        px = "   n/a  " if x["prune"] is None else f"{x['prune']:9.6f}"
        sx = "   n/a  " if x["svd"] is None else f"{x['svd']:9.6f}"
        rr = "   n/a  " if not x["ratio_prune_over_svd"] else f"{x['ratio_prune_over_svd']:9.3f}"
        print(f"  {r['block']:14s} {r['reduction']*100:6.2f}% "
              f"{a['prune']:9.6f} {a['svd']:9.6f} {str(a['winner']):>6s} "
              f"{px} {sx} {str(x['winner']):>6s} {rr}")


show("Rung 1 -- attention blocks", payload["attention_rung1"])
show("Rung 1 -- MLP blocks (first 8 of 24)", payload["mlp_rung1"][:8])

print("\nAggregates (winner counts; geom-mean of prune/svd error ratio)")
for rung, ag in aggregates.items():
    for bt, m in ag.items():
        for metric in ("analytic", "executed"):
            d = m[metric]
            gm = d["geom_mean_prune_over_svd"]
            print(f"  rung {rung} {bt:9s} {metric:8s} n={d['n']:2d} "
                  f"wins={d['wins']}  gm={'-' if gm is None else f'{gm:.3f}'}")

print(f"\nWrote {OUT}")
