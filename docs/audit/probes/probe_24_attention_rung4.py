"""Attention rung-4 prune cliff: inspection of stored artifacts only (F2 follow-up).

Observed, model KL, all 24 attention blocks at one rung (outputs/results/operator_ladder_sweep.csv,
build_hash 5f62dc21): rung 1 0.010795, rung 2 0.021045, rung 4 0.409253 -- a 19.4x jump for two
extra heads removed, while the SVD arm at the same rungs reads 0.010647 / 0.014330 / 0.025107.

This probe reads the database and nothing else: no model, no forward pass, no GPU.

Naming, verified in `database.build_attention_block` (src/evohybrid/database.py:319-334):
`prune.heads.L{rung}` holds the **kept** head indices, not the removed ones.  An earlier draft of
this probe assumed the opposite and inverted the nesting test; that is fixed here.

Checks:
 1. candidate identity: heads removed per rung (complement of the stored kept set), MACs
 2. the query->KV mapping and per-group kept counts (the GQA floor)
 3. weight/bias Frobenius and max-abs per rung for every layer -- a compensation blow-up shows here
 4. finiteness of every stored tensor
 5. ladder nesting (removed sets must grow) and the movement of the entries that survive both
    rung 2 and rung 4 (compensation is re-solved per rung, so movement is expected; divergence
    is not)
 6. executed block-output error per block and per operator at rungs 2 and 4, against the KL ratio

    ./.venv/Scripts/python.exe docs/audit/probes/probe_24_attention_rung4.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from evohybrid.config import load_config              # noqa: E402
from evohybrid.database import HybridDatabase         # noqa: E402

CONFIG = ROOT / "configs/qwen05_probe.json"
DB = ROOT / "outputs/databases/qwen05_probe_v2"
OUT = ROOT / "docs/audit/probes/out/probe_24_attention_rung4.json"

cfg = load_config(CONFIG)
db = HybridDatabase(DB)
if db.build_hash != cfg.build_hash:
    raise SystemExit("config build_hash does not match the database")

att = [b for b in db.blocks if b.block_type == "attention"]
H = db.dims.q_heads
report = {"build_hash": db.build_hash, "n_attention_blocks": len(att),
          "n_query_heads": H, "layers": {}, "flags": [],
          "note": "prune.heads.L* stores KEPT indices (database.py:331)"}


def load(block_name):
    """CPU-only read; bf16 has no numpy dtype, so go through torch on the CPU."""
    from safetensors.torch import load_file
    p = DB / "modules" / f"{block_name}.safetensors"
    raw = load_file(str(p), device="cpu")
    return {k: v.float().numpy() for k, v in raw.items()}


def fnorm(a):
    return float(np.sqrt(np.sum(a.astype(np.float64) ** 2)))


be = db.block_errors
for b in att:
    meta = json.loads((DB / "modules" / f"{b.name}.json").read_text(encoding="utf-8"))
    entries = {(e["operator"], e["rung"]): e for e in meta["entries"]}
    t = load(b.name)
    rec = {"block": b.name, "rungs": {}}

    for rung in range(1, 13):
        e = entries.get(("prune", rung))
        if e is None:
            continue
        p = e["params"]
        kept = [int(h) for h in t[f"prune.heads.L{rung}"]]
        removed = sorted(set(range(H)) - set(kept))
        wq, wo, bq = (t[f"prune.q.weight.L{rung}"], t[f"prune.o.weight.L{rung}"],
                      t[f"prune.q.bias.L{rung}"])
        q2kv = list(p.get("query_to_kv", []))
        group_counts = {}
        for g in q2kv:
            group_counts[int(g)] = group_counts.get(int(g), 0) + 1
        finite = all(np.isfinite(x).all() for x in (wq, wo, bq))
        rec["rungs"][rung] = {
            "removed_heads": removed, "n_removed": len(removed),
            "kept_heads": kept, "n_kept": len(kept),
            "heads_kept_param": p.get("heads_kept"),
            "heads_removed_param": p.get("heads_removed"),
            "actual_macs": e["actual_macs"],
            "block_reduction": 1.0 - e["actual_macs"] / e["base_macs"],
            "q_shape": list(wq.shape), "o_shape": list(wo.shape),
            "q_fro": fnorm(wq), "o_fro": fnorm(wo), "q_bias_fro": fnorm(bq),
            "q_absmax": float(np.max(np.abs(wq))), "o_absmax": float(np.max(np.abs(wo))),
            "group_counts": group_counts, "query_to_kv_len": len(q2kv), "finite": finite,
        }
        if not finite:
            report["flags"].append(f"{b.name} rung {rung}: non-finite tensor")
        if len(q2kv) != len(kept):
            report["flags"].append(f"{b.name} rung {rung}: query_to_kv length {len(q2kv)} "
                                   f"!= kept heads {len(kept)}")
        if len(group_counts) != db.dims.kv_heads or min(group_counts.values()) < 1:
            report["flags"].append(f"{b.name} rung {rung}: illegal query->KV grouping "
                                   f"{group_counts}")
        if len(removed) != p.get("heads_removed"):
            report["flags"].append(f"{b.name} rung {rung}: stored kept set implies "
                                   f"{len(removed)} removed, params say {p.get('heads_removed')}")

    # -- nesting of the LADDER, rung 2 -> rung 4 -------------------------------
    rem = {r: set(rec["rungs"][r]["removed_heads"]) for r in (2, 3, 4) if r in rec["rungs"]}
    keep = {r: set(rec["rungs"][r]["kept_heads"]) for r in (2, 4) if r in rec["rungs"]}
    cmp = {
        "removed_r2": sorted(rem.get(2, [])), "removed_r3": sorted(rem.get(3, [])),
        "removed_r4": sorted(rem.get(4, [])),
        "nested_2_in_3": rem.get(2, set()).issubset(rem.get(3, set())),
        "nested_3_in_4": rem.get(3, set()).issubset(rem.get(4, set())),
        "nested_2_in_4": rem.get(2, set()).issubset(rem.get(4, set())),
    }
    shared = sorted(keep.get(2, set()) & keep.get(4, set()))
    cmp["n_shared_kept"] = len(shared)

    if shared:
        hd = db.dims.head_dim
        wq2, wq4 = t["prune.q.weight.L2"], t["prune.q.weight.L4"]
        wo2, wo4 = t["prune.o.weight.L2"], t["prune.o.weight.L4"]
        pos2 = {h: i for i, h in enumerate(rec["rungs"][2]["kept_heads"])}
        pos4 = {h: i for i, h in enumerate(rec["rungs"][4]["kept_heads"])}
        # q: rows are heads, laid out in ascending kept order
        rq2 = np.concatenate([wq2[pos2[h] * hd:(pos2[h] + 1) * hd] for h in shared], 0)
        rq4 = np.concatenate([wq4[pos4[h] * hd:(pos4[h] + 1) * hd] for h in shared], 0)
        # o: columns are heads, same layout
        co2 = np.concatenate([wo2[:, pos2[h] * hd:(pos2[h] + 1) * hd] for h in shared], 1)
        co4 = np.concatenate([wo4[:, pos4[h] * hd:(pos4[h] + 1) * hd] for h in shared], 1)

        def rel(a, b):
            return float(np.linalg.norm(b - a) / max(np.linalg.norm(a), 1e-30))

        cmp.update({
            "q_shared_rel_change": rel(rq2, rq4), "o_shared_rel_change": rel(co2, co4),
            "q_shared_norm_ratio": fnorm(rq4) / max(fnorm(rq2), 1e-30),
            "o_shared_norm_ratio": fnorm(co4) / max(fnorm(co2), 1e-30),
            "q_shared_absmax_ratio": (float(np.max(np.abs(rq4))) /
                                      max(float(np.max(np.abs(rq2))), 1e-30)),
            "o_shared_absmax_ratio": (float(np.max(np.abs(co4))) /
                                      max(float(np.max(np.abs(co2))), 1e-30)),
        })
    rec["rung2_vs_rung4"] = cmp

    rec["local_error"] = {}
    for r in range(1, 13):
        if ("prune", r) not in entries:
            continue
        rec["local_error"][str(r)] = {
            "prune_analytic": entries[("prune", r)]["proxy_error"],
            "prune_executed": be.get(f"{b.name}|prune|{r}"),
            "svd_analytic": entries[("svd", r)]["proxy_error"] if ("svd", r) in entries else None,
            "svd_executed": be.get(f"{b.name}|svd|{r}"),
        }
    report["layers"][b.name] = rec

# ---- aggregate -------------------------------------------------------------
def col(rung, key):
    vals = [report["layers"][b.name]["rungs"].get(rung, {}).get(key) for b in att]
    return np.array([v for v in vals if v is not None], dtype=float)


agg = {}
for rung in (1, 2, 3, 4, 5, 6):
    def le(key):
        return np.array([report["layers"][b.name]["local_error"].get(str(rung), {}).get(key)
                         for b in att], dtype=float)
    agg[rung] = {
        "q_fro_mean": float(np.nanmean(col(rung, "q_fro"))),
        "o_fro_mean": float(np.nanmean(col(rung, "o_fro"))),
        "q_absmax_mean": float(np.nanmean(col(rung, "q_absmax"))),
        "o_absmax_mean": float(np.nanmean(col(rung, "o_absmax"))),
        "prune_executed_mean": float(np.nanmean(le("prune_executed"))),
        "prune_executed_max": float(np.nanmax(le("prune_executed"))),
        "svd_executed_mean": float(np.nanmean(le("svd_executed"))),
    }
report["aggregate"] = agg

ratios = {}
svd_ratios = {}
for b in att:
    le = report["layers"][b.name]["local_error"]
    try:
        ratios[b.name] = le["4"]["prune_executed"] / le["2"]["prune_executed"]
        svd_ratios[b.name] = le["4"]["svd_executed"] / le["2"]["svd_executed"]
    except (KeyError, TypeError):
        pass
report["executed_ratio_r4_over_r2"] = {"prune": ratios, "svd": svd_ratios}
report["executed_ratio_stats"] = {
    op: {"mean": float(np.mean(list(v.values()))), "median": float(np.median(list(v.values()))),
         "max": float(np.max(list(v.values()))), "argmax": max(v, key=v.get)}
    for op, v in (("prune", ratios), ("svd", svd_ratios)) if v
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")

# ---- console ---------------------------------------------------------------
print(f"attention blocks {len(att)} of {H} query heads   build_hash {db.build_hash[:16]}")
print(f"\n{'rung':>4s} {'q_fro':>9s} {'o_fro':>9s} {'q_absmax':>9s} {'o_absmax':>9s} "
      f"{'prune_exec':>11s} {'svd_exec':>9s}")
for rung, a in agg.items():
    print(f"{rung:>4d} {a['q_fro_mean']:9.3f} {a['o_fro_mean']:9.3f} "
          f"{a['q_absmax_mean']:9.4f} {a['o_absmax_mean']:9.4f} "
          f"{a['prune_executed_mean']:11.5f} {a['svd_executed_mean']:9.5f}")

print("\nladder nesting (removed sets must grow with the rung)")
bad = [b.name for b in att if not report["layers"][b.name]["rung2_vs_rung4"]["nested_2_in_4"]]
print(f"  rung2 subset rung4: {len(att)-len(bad)}/{len(att)} blocks"
      + (f"  violations: {bad}" if bad else ""))
print("  rung2 subset rung3: "
      f"{sum(1 for b in att if report['layers'][b.name]['rung2_vs_rung4']['nested_2_in_3'])}"
      f"/{len(att)}")

print("\nentries surviving both rung 2 and rung 4 (compensation re-solved per rung)")
print(f"  {'block':14s} {'n_shared':>8s} {'q_rel':>8s} {'o_rel':>8s} {'q_norm':>8s} "
      f"{'o_norm':>8s} {'q_absmax':>9s}")
for b in att:
    c = report["layers"][b.name]["rung2_vs_rung4"]
    if "q_shared_rel_change" not in c:
        continue
    print(f"  {b.name:14s} {c['n_shared_kept']:8d} {c['q_shared_rel_change']:8.4f} "
          f"{c['o_shared_rel_change']:8.4f} {c['q_shared_norm_ratio']:8.4f} "
          f"{c['o_shared_norm_ratio']:8.4f} {c['q_shared_absmax_ratio']:9.4f}")

st = report["executed_ratio_stats"]
for op, s in st.items():
    print(f"\n{op} executed error rung4/rung2: mean {s['mean']:.3f} median {s['median']:.3f} "
          f"max {s['max']:.3f} at {s['argmax']}")
print("model KL rung4/rung2: prune 19.450, svd 1.752 (operator_ladder_sweep.csv)")
print(f"flags: {report['flags'] if report['flags'] else 'none'}")
print(f"\nWrote {OUT}")
