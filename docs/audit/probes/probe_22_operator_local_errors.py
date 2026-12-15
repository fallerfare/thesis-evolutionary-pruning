"""Operator comparison on executed local errors (F2, part 2).

ARCHIVAL (2026-12-13).  The analytic reconstruction error was retired with the
diagnostic split, so this probe no longer prints the analytic/executed
comparison that motivated it; the archived output
(``out/probe_22_operator_local_errors.json``) keeps that evidence.  What it does
now is re-state the executed ordering from a format-version-3 database:

    ./.venv/Scripts/python.exe docs/audit/probes/probe_22_operator_local_errors.py

The executed error is one candidate applied to one block (dense prefix, real HF
forward, relative L2 of that block's output), measured in-sample on the first
``contract.BLOCK_ERROR_WINDOWS`` windows of the cov split.  It is a within-block
diagnostic: the search's objective is model-level KL, not this number.
"""
import json
import math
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
            "block_error": num(e.block_error),
        }
    return out


def compare(r):
    x_p, x_s = r["prune"]["block_error"], r["svd"]["block_error"]
    return {"prune": x_p, "svd": x_s,
            "winner": None if None in (x_p, x_s) else ("svd" if x_s < x_p else "prune"),
            "ratio_prune_over_svd": None if not x_s else x_p / x_s}


blocks = []
for b in db.blocks:
    per_rung = rows_for(b)
    blocks.append({"block": b.name, "type": b.block_type, "layer": b.layer,
                   "dense_macs": int(b.dense_macs),
                   "rungs": {str(r): v for r, v in sorted(per_rung.items())}})

rung1 = []
for rec in blocks:
    r = rec["rungs"].get("1")
    if not r or not all(op in r for op in OPS):
        continue
    rung1.append({"block": rec["block"], "type": rec["type"],
                  "reduction": r["prune"]["block_reduction"],
                  "executed": compare(r)})


def aggregate(records):
    wins = {"prune": 0, "svd": 0}
    logratios = []
    for rec in records:
        d = rec["executed"]
        if d["winner"] is None:
            continue
        wins[d["winner"]] += 1
        rr = d["ratio_prune_over_svd"]
        if rr and rr > 0:
            logratios.append(math.log(rr))
    gm = math.exp(sum(logratios) / len(logratios)) if logratios else None
    return {"n": len(records), "wins": wins, "geom_mean_prune_over_svd": gm}


aggregates = {}
for rung in ("1", "2", "3", "4"):
    recs_attn, recs_mlp = [], []
    for rec in blocks:
        r = rec["rungs"].get(rung)
        if not r or not all(op in r for op in OPS):
            continue
        entry = {"block": rec["block"], "type": rec["type"], "executed": compare(r)}
        (recs_attn if rec["type"] == "attention" else recs_mlp).append(entry)
    aggregates[rung] = {"attention": aggregate(recs_attn), "mlp": aggregate(recs_mlp)}

six = [f"L{l:02d}.{t}" for l in (0, 11, 23) for t in ("attention", "mlp")]
six_rows = [r for r in rung1 if r["block"] in six]

payload = {
    "purpose": "restated from a v3 database: executed local error only "
               "(the analytic comparator was retired 2026-12-13)",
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


def show(title, recs):
    print(f"\n{title}")
    print(f"  {'block':14s} {'red':>7s} {'prune_ex':>9s} {'svd_ex':>9s} "
          f"{'win':>6s} {'ex_ratio':>9s}")
    for r in recs:
        x = r["executed"]
        px = "   n/a  " if x["prune"] is None else f"{x['prune']:9.6f}"
        sx = "   n/a  " if x["svd"] is None else f"{x['svd']:9.6f}"
        rr = "   n/a  " if not x["ratio_prune_over_svd"] \
            else f"{x['ratio_prune_over_svd']:9.3f}"
        print(f"  {r['block']:14s} {r['reduction']*100:6.2f}% {px} {sx} "
              f"{str(x['winner']):>6s} {rr}")


show("Rung 1 -- attention blocks", payload["attention_rung1"])
show("Rung 1 -- MLP blocks (first 8 of 24)", payload["mlp_rung1"][:8])

print("\nAggregates (winner counts; geom-mean of prune/svd error ratio)")
for rung, ag in aggregates.items():
    for bt, d in ag.items():
        gm = d["geom_mean_prune_over_svd"]
        print(f"  rung {rung} {bt:9s} n={d['n']:2d} wins={d['wins']}  "
              f"gm={'-' if gm is None else f'{gm:.3f}'}")

print(f"\nWrote {OUT}")
