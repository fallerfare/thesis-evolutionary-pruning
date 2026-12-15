"""Operator ladder sweep (audit Stage I task 1.4).

All 24 layers of one block type at one rung, one operator, scored by model-level
KL against the dense model on held-out test windows.  This is the effect-size
table of audit section F.3: it says how big the operator choice can be before
any search is run.

Writes a CSV next to this script's output directory so the numbers can be quoted
in the thesis without transcribing a log.  Re-run after any change to the
covariance spaces, the ladder, or the SVD scope -- the audit's S2 table and every
prune-vs-SVD sentence depend on it.

    .venv/Scripts/python.exe docs/audit/probes/probe_2_operator_ladder.py
"""
import csv
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from evohybrid.adapters import qwen as qm            # noqa: E402
from evohybrid.config import load_config            # noqa: E402
from evohybrid.database import HybridDatabase       # noqa: E402

torch.set_grad_enabled(False)
CONFIG = ROOT / "configs/qwen05_probe.json"
DB = ROOT / "outputs/databases/qwen05_probe_v2"
OUT = ROOT / "outputs/results/operator_ladder_sweep.csv"
N_SEQS, CONTEXT = 8, 256          # the audit's S2 protocol (2048 test tokens)
RUNGS = (1, 2, 4)

cfg = load_config(CONFIG)
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = qm.load_model(cfg.model["id"], dev, cfg.model["dtype"], cfg.model.get("revision"))
db = HybridDatabase(DB)
if db.build_hash != cfg.build_hash:
    raise SystemExit("config build_hash does not match the database; rebuild first")
db.preload("cpu")
splits = db.load_calibration()
adapter = qm.Qwen2Adapter(model, cfg)
comp = qm.Qwen2BlockCompressor(model, adapter)

ids = splits["test"][:N_SEQS, :CONTEXT].long().to(dev)
blocks = db.blocks
dense_entries = [db.entry(b.name, "dense", 0) for b in blocks]


def kl(ref, logits):
    return F.kl_div(F.log_softmax(logits.float(), -1), ref, reduction="sum",
                    log_target=True).item() / ids.numel()


comp.set_dense()
ref = F.log_softmax(model(input_ids=ids).logits.float(), -1)


def sel(block_type, op, rung):
    return [db.entry(b.name, op, rung) if (block_type is None or b.block_type == block_type)
            else db.entry(b.name, "dense", 0) for b in blocks]


def run(entries, scope, block_type, op, rung):
    comp.apply(entries, db)
    out = model(input_ids=ids).logits
    value = kl(ref, out)
    comp.set_dense()
    whole, target_block = (1 - comp_cost(entries) / db.dims.whole_model,
                           1 - (comp_cost(entries) - db.dims.lm_head) / db.dims.target_blocks_macs)
    print(f"{scope:10s} {block_type:9s} {op:6s} rung {rung}  KL {value:9.5f}  "
          f"whole {whole:7.3%}  block {target_block:7.3%}")
    return {"scope": scope, "block_type": block_type, "operator": op, "rung": rung,
            "kl": value, "whole_model_realized": whole, "target_block_realized": target_block,
            "n_tokens": int(ids.numel()), "build_hash": db.build_hash}


def comp_cost(entries):
    return db.dims.lm_head + sum(e.actual_macs for e in entries)


rows = [run(dense_entries, "dense", "-", "-", 0)]
for block_type in ("attention", "mlp"):
    for op in ("prune", "svd"):
        for rung in RUNGS:
            entries = sel(block_type, op, rung)
            if any(e.operator != op and e.rung != 0 for e in entries):
                continue                       # rung does not exist for this operator
            rows.append(run(entries, block_type, block_type, op, rung))

for op in ("prune", "svd"):
    rows.append(run(sel(None, op, 2), "all", "all", op, 2))

# The attention-operator prize at each rung *within* attention: same budget,
# different operator.  This is the quantity audit F.3 quotes.
prizes = []
for rung in RUNGS:
    a = next((r for r in rows if r["scope"] == "attention" and r["operator"] == "prune"
              and r["rung"] == rung), None)
    s = next((r for r in rows if r["scope"] == "attention" and r["operator"] == "svd"
              and r["rung"] == rung), None)
    if a and s:
        prizes.append({"scope": "attention", "rung": rung,
                       "kl_prune": a["kl"], "kl_svd": s["kl"],
                       "prize_svd_minus_prune": s["kl"] - a["kl"],
                       "build_hash": db.build_hash})

OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"\nWrote {OUT}")
print(json.dumps({"attention_prize": prizes}, indent=2))
