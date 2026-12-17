# p_cross 50-generation pilot — results for review

**Date:** 2026-12-17
**Run:** `outputs/results/p_cross_pilot_2026-12-17.json` (log alongside)
**Code:** `crosstype` at `bebcfb8` (clean; `search_code_version 3`)
**Data:** Qwen2.5-0.5B, `qwen05_probe_v4`, 20 % budget, seed 0, shared start, 50 generations
**Fitness:** 8K screen → 32K mid → 64K finalist; selection and reporting at **64K**
**Test data:** not read
**Status:** pilot only; no 200-generation comparison, no adoption, no merge.

## Final results

| Variant | 64K KL | 8K screen | Whole MACs | Realized reduction | Attention share | Rungs / genes |
|---|---:|---:|---:|---:|---:|---:|
| `original_0.30` (reference) | 0.400558 | 0.394303 | 394,527,488 | 20.130 % | 10.519 % | 3.92 / 2.50 |
| `matched_0.05` | 0.421296 | 0.422529 | 392,801,408 | 20.479 % | 11.931 % | 12.00 / 12.00 |
| `matched_0.15` | 0.419447 | 0.425532 | 392,784,256 | 20.483 % | 12.423 % | 12.00 / 12.00 |
| `matched_0.30` | **0.400413** | 0.401596 | 392,812,928 | 20.477 % | 11.930 % | 12.00 / 12.00 |

All four are in the 20 % band. The matched arms realize 0.34–0.35 pp more whole-model
reduction than the control (roughly 1.7M MACs), because the shared start plus the
`k` exchange lands closer to the band floor.

## Best matched candidate

**`matched_0.30`** is the best of the three matched variants, and the best row
overall: 0.400413 vs the control's 0.400558, a difference of **−0.000145 nats**
(matched slightly better). It is the only matched variant within the
0.0012-nat adoption margin; 0.05 and 0.15 are worse by 0.0207 and 0.0189 nats.
The control is the reference, not a candidate for choosing \(p_{\text{cross}}\).

This is a 50-generation result. `matched_0.30` has the smallest last-10 gain
(−0.0172), while 0.05 and 0.15 are still catching up (−0.0369, −0.0301); the
200-generation comparison is needed before treating the ranking as stable.

## Directional feasibility and acceptance

Every attempted direction returned a feasible candidate in the matched arms
(attempts = returned), so the structural directional bias is fixed. The control
has 250 returned out of 259 attempts; its 9 rejects are not attributed per
direction in this run. Acceptance still favours attention:

| Variant | Cross attempts | Returned | Accepted | Attention attempts/accepted | MLP attempts/accepted |
|---|---:|---:|---:|---:|---:|
| `original_0.30` | 259 | 250 | 9 | 133 / 6 | 126 / 3 |
| `matched_0.05` | 39 | 39 | 3 | 15 / 3 | 24 / 0 |
| `matched_0.15` | 122 | 122 | 4 | 49 / 4 | 73 / 0 |
| `matched_0.30` | 211 | 211 | 7 | 108 / 5 | 103 / 2 |

The matched arms attempt both directions, but 0.05 and 0.15 accept **zero** MLP
moves over 50 generations; 0.30 accepts two. This is a KL outcome, not a
feasibility failure, and it constrains any “the split is searched” wording: the
search can *reach* both directions and does accept the attention direction.

## Convergence trajectories (64K KL)

| Variant | gen 0 | 10 | 20 | 30 | 40 | 50 | last-10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `original_0.30` | 1.45356 | 0.65679 | 0.53135 | 0.45636 | 0.42548 | 0.40056 | −0.02492 |
| `matched_0.05` | 1.45356 | 0.72312 | 0.58681 | 0.51780 | 0.45818 | 0.42130 | −0.03689 |
| `matched_0.15` | 1.45356 | 0.68026 | 0.56287 | 0.49846 | 0.44958 | 0.41945 | −0.03013 |
| `matched_0.30` | 1.45356 | 0.65509 | 0.53944 | 0.46748 | 0.41761 | 0.40041 | −0.01720 |

All four are still improving at generation 50; the 200-generation cap is not a
convergence point. The 50-generation ranking is provisional.

## Configuration and cost

- `cross_type='matched'`, `cross_adjust='k'` for the matched arms; control
  `one_rung` / `rung`.
- \(p_{\text{cross}}\) = 0.05, 0.15, 0.30 matched; 0.30 control.
- \(\lambda=16\), 50 generations, seed 0, shared start from the hybrid reference,
  band 0.005, 8K/32K/64K schedule, survivors 4→1.
- 200-generation comparison (not launched): 2 arms × ≈3.1 h ≈ **6.2 h**.
- No test KL or perplexity was computed.
