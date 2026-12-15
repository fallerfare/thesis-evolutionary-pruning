"""Probe: does the literature's operator prior transfer to this thesis's operator set?

Two questions, both answered from stored artefacts plus one arithmetic transfer
calculation:

1. Is the operator ranking this repository keeps quoting measured on the current
   build, or on a superseded one?  Every stored ranking artefact carries a
   build_hash; compare each against the manifest of the database it describes.

2. On the current builds, where does the prune/SVD crossover fall, per block type
   and rung, on both geometries?  Source: block_errors.json (executed block-output
   relative L2, in-sample on cov[:16] -- a DIAGNOSTIC, not a quality estimate and
   not read by any rule).

3. Transfer gap: the published "attention is more low-rank than MLP" evidence is
   carried by q/k, but this thesis's SVD scope is q+o (k/v are fixed).  Recompute
   the contrast over the thesis's scope from LoRAP's Table 1 retention percentages.

Run from the repository root with the project interpreter:
    ./.venv/Scripts/python.exe docs/audit/probes/probe_operator_prior_transfer.py
"""

from __future__ import annotations

import csv
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file() and (parent / "src").is_dir():
            return parent
    raise SystemExit("could not anchor the repository root (pyproject.toml + src/)")


ROOT = repo_root()
DBS = ["qwen05_probe_v4", "qwen15_probe_v4"]
SWEEP = ROOT / "outputs/results/operator_ladder_sweep.csv"
EXTRA_ARTEFACTS = [
    ROOT / "docs/audit/probes/out/probe_22_operator_local_errors.json",
    ROOT / "docs/audit/probes/out/probe_24_attention_rung4.json",
]

# LoRAP (arXiv:2404.09695) Table 1, "ratio of singular values when 80% energy is
# retained", percentages.  Transcribed by reading the PDF text layer.
LORAP_TABLE1 = {
    "q_proj": 16.60,
    "k_proj": 15.36,
    "v_proj": 43.90,
    "o_proj": 45.53,
    "gate_proj": 53.42,
    "up_proj": 54.49,
    "down_proj": 63.72,
}
# this repository's operator scopes (manifest build.blocks)
THESIS_SVD_ATTENTION = ["q_proj", "o_proj"]          # contract: SVD covers q/o only
LORAP_SVD_ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj"]
MLP = ["gate_proj", "up_proj", "down_proj"]


def load_manifest(db: str) -> dict:
    return json.loads((ROOT / "outputs/databases" / db / "manifest.json").read_text("utf-8"))


def currency() -> None:
    print("== 1. build-hash currency of every stored operator ranking")
    current = {db: load_manifest(db)["build_hash"] for db in DBS}
    for db, h in current.items():
        print(f"   current  {db:18s} {h[:16]}")
    rows = []
    for db in DBS:
        p = ROOT / "outputs/databases" / db / "block_errors.json"
        if p.is_file():
            d = json.loads(p.read_text("utf-8"))
            rows.append((f"{db}/block_errors.json", d.get("build_hash", ""), current[db]))
    if SWEEP.is_file():
        with SWEEP.open(newline="", encoding="utf-8") as fh:
            hashes = {r["build_hash"] for r in csv.DictReader(fh)}
        for h in sorted(hashes):
            rows.append(("outputs/results/operator_ladder_sweep.csv", h, current["qwen05_probe_v4"]))
    for p in EXTRA_ARTEFACTS:
        if p.is_file():
            d = json.loads(p.read_text("utf-8"))
            rows.append((str(p.relative_to(ROOT)).replace("\\", "/"), d.get("build_hash", ""), current["qwen05_probe_v4"]))
    print(f"   {'artefact':58s} {'status':8s}")
    for name, h, cur in rows:
        status = "current" if h == cur else "STALE"
        print(f"   {name:58s} {status:8s} {h[:12]}")
    stale = [r for r in rows if r[1] != r[2]]
    print(f"   -> {len(stale)} of {len(rows)} artefacts are superseded by the current build\n")


def block_error_tables() -> dict:
    print("== 2. executed block-output error, prune vs SVD, current builds")
    out = {}
    for db in DBS:
        p = ROOT / "outputs/databases" / db / "block_errors.json"
        d = json.loads(p.read_text("utf-8"))
        cells = defaultdict(lambda: defaultdict(dict))
        for key, v in d["entries"].items():
            block, op, rung = key.split("|")
            cells[(block.split(".")[1], int(rung))][op][block] = v
        print(f"\n   {db}   hash {d['build_hash'][:16]}   {d['method']}   "
              f"{d['n_windows']}x{d['context_len']} = {d['tokens']} tokens   in_sample={d['in_sample']}")
        print(f"   {'type':9s} {'rung':>4s} {'n':>3s} {'prune':>8s} {'svd':>8s} {'svd/prune':>10s} {'blocks svd<prune':>17s}")
        table = []
        for (typ, rung), ops in sorted(cells.items(), key=lambda x: (x[0][0], x[0][1])):
            if "prune" not in ops or "svd" not in ops:
                continue
            blocks = sorted(set(ops["prune"]) & set(ops["svd"]))
            mp = st.mean(ops["prune"][b] for b in blocks)
            ms = st.mean(ops["svd"][b] for b in blocks)
            n_svd = sum(1 for b in blocks if ops["svd"][b] < ops["prune"][b])
            table.append(dict(type=typ, rung=rung, n=len(blocks), prune=mp, svd=ms,
                              ratio=ms / mp, svd_wins=n_svd))
            print(f"   {typ:9s} {rung:>4d} {len(blocks):>3d} {mp:>8.4f} {ms:>8.4f} "
                  f"{ms / mp:>10.3f} {n_svd:>10d}/{len(blocks):<6d}")
        att = [r for r in table if r["type"] == "attention"]
        mlp = [r for r in table if r["type"] == "mlp"]
        first_svd = next((r["rung"] for r in att if r["ratio"] < 1.0), None)
        mlp_wins = sum(r["svd_wins"] for r in mlp)
        print(f"   -> attention: SVD first wins the mean at rung {first_svd}; "
              f"rungs below it favour prune (ratio > 1)")
        print(f"   -> MLP: SVD wins {mlp_wins} block-candidates of "
              f"{sum(r['n'] for r in mlp)}; prune wins every rung "
              f"(ratio {min(r['ratio'] for r in mlp):.2f}-{max(r['ratio'] for r in mlp):.2f})")
        out[db] = table
    print()
    return out


def transfer() -> None:
    print("== 3. transfer gap: is the thesis's SVD scope the part of attention the prior rests on?")
    print("   LoRAP Table 1: percent of singular values retained for 80% weight energy (lower = more low-rank)")
    for name, v in LORAP_TABLE1.items():
        print(f"     {name:10s} {v:6.2f}")
    att_thesis = st.mean(LORAP_TABLE1[m] for m in THESIS_SVD_ATTENTION)
    att_lorap = st.mean(LORAP_TABLE1[m] for m in LORAP_SVD_ATTENTION)
    mlp = st.mean(LORAP_TABLE1[m] for m in MLP)
    print(f"\n   mean retention, thesis SVD scope {{q,o}}          : {att_thesis:6.2f}")
    print(f"   mean retention, LoRAP SVD scope {{q,k,v,o}}       : {att_lorap:6.2f}")
    print(f"   mean retention, MLP scope {{gate,up,down}}        : {mlp:6.2f}")
    print(f"   contrast thesis scope vs MLP                      : {mlp / att_thesis:6.2f}x")
    print(f"   contrast LoRAP  scope vs MLP                      : {mlp / att_lorap:6.2f}x")
    print(f"   within-scope spread: o_proj / q_proj              : {LORAP_TABLE1['o_proj'] / LORAP_TABLE1['q_proj']:6.2f}x")
    print(f"   o_proj alone vs MLP mean                          : {mlp / LORAP_TABLE1['o_proj']:6.2f}x")
    print("   -> the mean contrast survives the narrower scope, but it is carried by q:")
    print("      o is ~1.2x from the MLP mean and ~2.7x from q, and the thesis's one shared")
    print("      rank fraction gives both matrices the same rank ratio.")


def main() -> int:
    currency()
    block_error_tables()
    transfer()
    return 0


if __name__ == "__main__":
    sys.exit(main())
