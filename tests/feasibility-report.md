# Compression ladder and MAC budget feasibility

Qwen2.5-0.5B uses **493,961,216 dense linear MACs per token** under the study convention. The 48 search blocks account for 357,826,560 MACs and the dense LM head accounts for 136,134,656. Embedding lookup and attention-score operations are excluded. The model dimensions come from the [Qwen2.5-0.5B configuration](https://huggingface.co/Qwen/Qwen2.5-0.5B/raw/main/config.json).

## Baseline ladder

The baseline uses one query head per attention rung and 512 intermediate channels per MLP rung. Within each rung, SVD targets the OBS savings using a shared reduction fraction across eligible projections and floors each rank. K and V remain dense. The study uses a 90% cap on nominal removal from eligible dimensions, derived from the existing experimental grid. This cap is a study assumption.

All values below are realized whole-model reductions. “Common search” includes OBS-only, SVD-only, the fixed rule, evolutionary hybrid, and random search. Each point in that column is available at exactly the same MAC count to all five. A dash denotes no shared operating point that satisfies the target cap.

| Target | OBS-only | SVD-only | Fixed rule | Hybrid / random | Strict uniform | Common search | Common with uniform |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10% | 10.006965% | 10.000021% | 10.006965% | 10.000021% | 14.488043% | 10.006965% | 14.488043% |
| 20% | 20.013931% | 20.000016% | 20.013931% | 20.000016% | 21.732064% | 20.013931% | 21.732064% |
| 30% | 30.020896% | 30.000010% | 30.020896% | 30.000010% | 36.220107% | 30.020896% | — |
| 40% | 40.004644% | 40.000005% | 40.004644% | 40.000005% | 43.464128% | — | — |

Strict uniform uses the same rung index in every block, with one operator per block type. On the baseline ladder, moving all blocks up one OBS rung saves another 7.244 percentage points of whole-model MACs. The numeric rung index also ties together different nominal fractions for attention and MLP. When the MLP step shrinks, the finite attention ladder limits the shared rung indices, so smaller MLP steps can reduce the maximum strict-uniform reduction.

## Recommendation

Use 10%, 20%, and 30% as the primary targets for the five search methods. Use their exact shared budgets above, with a proposed tolerance of 0.1 percentage points from the nominal target for selecting operating points. The 512-channel ladder supports all three comparisons within 0.021 percentage points, so it needs no refinement for these methods.

Strict uniform misses that tolerance at all three primary targets on the baseline ladder. The 128-channel ladder yields a shared point at 20.060367% for all six methods. Keep comparisons involving strict uniform at verified shared points, or agree on a revised uniform definition before including it at all three primary targets.

Treat 40% as exploratory. A 256-channel MLP step gives the five search methods a shared point at 40.004644%. With strict uniform included, the first shared point is 42.906896%. This study measures MAC reachability. The 40% experiment also needs evidence that compressed models retain acceptable quality without recovery.

## Verification and reproduction

The checker finds reachable integer MAC totals by adding one candidate for each of the 48 blocks. The JSON records projection shapes and SVD ranks, per-rung costs and reductions, each method's maximum reduction, and allocations for the reported operating points. An independent check recalculated projection costs and verified all 220 recorded allocations against the integer MAC caps.

Attention OBS shape feasibility assumes that compact query heads keep their original KV-group assignments via explicit indexing. The real Hugging Face forward, reconstruction error, model quality, and search behavior require separate validation.

Run from the repository root.

```powershell
python src/evohybrid/feasibility.py
```
