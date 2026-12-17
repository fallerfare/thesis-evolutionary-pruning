"""Summarise the pre-registered p_cross pilot.  Read-only; no model/GPU."""

from __future__ import annotations

import json
import sys
from pathlib import Path

P = Path(sys.argv[1] if len(sys.argv) > 1 else
         "outputs/results/p_cross_pilot_2026-12-17.json")
if not P.exists():
    raise SystemExit(f"missing {P}")

payload = json.loads(P.read_text(encoding="utf-8"))
rows = payload["rows"]
control = next(r for r in rows if r["cross_type"] == "one_rung")
matched = [r for r in rows if r["cross_type"] == "matched"]
best = min(matched, key=lambda r: r["finalist_fitness_64k"])
best_any = min(rows, key=lambda r: r["finalist_fitness_64k"])

print(f"pilot {P}")
print(f"selection metric {payload.get('selection_metric')} | test_read {payload.get('test_read')}")
print(f"target {payload.get('target')} seed {payload.get('seed')} gens {payload.get('generations')}\n")

head = ("variant", "KL64K", "screen8K", "whole MACs", "reduction", "attn share",
        "steps/genes", "cross ret/att/acc", "A att/ret/acc", "M att/ret/acc")
print("  ".join(f"{h:>16s}" for h in head))
for r in rows:
    st = r["cross_type_stats"]
    d = r.get("directional", {})
    a = d.get("attention", {})
    m = d.get("mlp", {})
    rm = r.get("realized_whole_macs", 0)
    red = r.get("realized_whole_reduction", 0.0) * 100
    print(f"{r['variant']:>16s}  {r['finalist_fitness_64k']:16.6f}  "
          f"{r.get('screening_fitness_8k', float('nan')):16.6f}  {rm:16,d}  "
          f"{red:15.3f}%  {r['attention_share']*100:15.3f}%  "
          f"{st.get('rung_steps_mean', 0):7.2f}/{st.get('genes_mean', 0):5.2f}  "
          f"{st.get('returned',0)}/{st.get('attempts',0)}/{st.get('accepted',0):<4d}  "
          f"{a.get('attempts',0)}/{a.get('returned',0)}/{a.get('accepted',0):<4d}  "
          f"{m.get('attempts',0)}/{m.get('returned',0)}/{m.get('accepted',0):<4d}")

print(f"\ncontrol: {control['variant']} KL64K {control['finalist_fitness_64k']:.6f}")
print(f"best matched: {best['variant']} KL64K {best['finalist_fitness_64k']:.6f} "
      f"(delta vs control {best['finalist_fitness_64k'] - control['finalist_fitness_64k']:+.6f})")
print(f"best row overall: {best_any['variant']} "
      f"{best_any['finalist_fitness_64k']:.6f}")

print("\nconvergence (KL64K at generations 0, 10, 20, 30, 40, 50):")
for r in rows:
    h = r.get("history") or []
    idx = [0, 10, 20, 30, 40, 50]
    vals = [h[i] if i < len(h) else None for i in idx]
    last10 = (h[-1] - h[-11]) if len(h) > 10 else None
    print(f"  {r['variant']:16s} " + "  ".join(
        "n/a" if v is None else f"{v:.5f}" for v in vals) +
        f"   last10 {last10:+.6f}")
