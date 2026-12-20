# Fixed-rule-initialised hybrid ablation: seeds 0 and 1 at 20 %

**Date:** 2026-12-21 · **Code:** commit `e4b8625` (`search_code_version 4`) · **Model:** `Qwen/Qwen2.5-0.5B` · **Database:** `qwen05_probe_v4` (`build_hash 1c7c0d02…`) · **Config:** `configs/qwen05_probe.json` · **Seeds:** 0, 1 · **Budget:** 20 % whole-model · **Search:** hybrid, 200 generations × λ = 16, staged 8,192 → 32,768 → 65,536 tokens · **Init ablation:** `hybrid_fixed_init` (`init_mode = fixed`, deterministic fixed-rule start, no shared start, both operators allowed, all three mutations active).

**Scope:** seeds 0 and 1 complete; seed 0 was stopped by a watcher immediately after writing its JSON (seeds 1–2 of the original launch were abandoned), and seed 1 was then run on its own. Seed 2 was not run. The seed-0 launch wrote no `summary.json`; the seed-1 run wrote one for itself. Paired comparisons against hybrid/fixed-operator use the seed-0 current-code runs from `outputs/results/audit_fixedop_v4_t020_s0/`; there is no matching hybrid seed 1.

## Results

| Arm | Seed | Init | Fitness (64 K) | Test KL | Test PPL | Evals | Search time | Operator mix | Final attention share |
|---|---:|---|---:|---:|---:|---:|---:|---|---:|
| `hybrid_fixed_init` | 0 | fixed rule | 0.358275 | 0.353025 | 18.169 | 4,193 | 10,775 s (2.99 h) | dense 9 / prune 18 / svd 21 | 12.633 % |
| `hybrid_fixed_init` | 1 | fixed rule | 0.356144 | 0.353674 | 18.187 | 4,187 | 10,932 s (3.04 h) | dense 9 / prune 19 / svd 20 | 12.710 % |
| `hybrid` | 0 | shared random ×3 | 0.347997 | 0.346441 | 18.015 | 4,202 | 10,869 s (3.02 h) | dense 9 / prune 17 / svd 22 | 10.229 % |
| `fixed_operator` | 0 | shared random ×3 | 0.346527 | 0.344217 | 17.961 | 4,168 | 10,611 s (2.95 h) | dense 8 / prune 16 / svd 24 | 10.229 % |

Whole-model realised reduction is 20.0604 % (seed 0), 20.0139 % (seed 1), and 20.0081 % for the two comparator runs; target-block reductions are 27.6923 %, 27.6282 %, and 27.6202 % respectively. No allocation repairs were recorded.

Paired test-window differences (`window_kl`, 146 windows × 2,048 tokens = 298,862 tokens):

| Pair | Mean ΔKL | Moving-block 95 % CI (b = 10, 10k draws) | Score direction |
|---|---:|---|---|
| `hybrid_fixed_init` seed 0 − hybrid seed 0 | **+0.006584** | [+0.004802, +0.008299] | fixed-init worse; 107/146 windows |
| `hybrid_fixed_init` seed 0 − fixed_operator seed 0 | **+0.008809** | [+0.007287, +0.010408] | fixed-init worse; 129/146 windows |
| `hybrid_fixed_init` seed 1 − hybrid seed 0 | **+0.007234** | — (no hybrid seed 1; descriptive) | fixed-init worse on seed-0 comparator |
| `hybrid_fixed_init` seed 1 − `hybrid_fixed_init` seed 0 | **+0.000649** | approx [−0.000054, +0.001352] | 73/146 each way; seed sampling noise |

ΔPPL vs hybrid seed 0 = **+0.1538** (seed 0) and **+0.1717** (seed 1); Δfitness vs hybrid seed 0 = **+0.01028** (seed 0) and **+0.00815** (seed 1). Seed 1 has no matching hybrid run, so only seed 0 is a paired arm comparison.

## Deviation from the fixed operator rule

- Initial allocation (`fixed_rule`, identical for both seeds): attention share **12.8128 %** of target-block MACs (attention MACs 33,030,144), vs **10.4529 %** for the hybrid/shared random ×3 start (26,836,992 attention MACs). The fixed-rule start itself places more budget in attention.
- Seed 0 final compressed operators: **21 attention SVD, 1 attention prune, 17 MLP prune** (plus 9 dense: 2 attention, 7 MLP); **deviation 1 of 39** — `L20.attention`, `prune`, rung 1. All compressed MLP blocks stayed `prune`.
- Seed 1 final compressed operators: **20 attention SVD, 2 attention prune, 17 MLP prune** (plus 9 dense: 2 attention, 7 MLP); **deviation 2 of 39** — `L09.attention` (`prune`, rung 4) and `L16.attention` (`prune`, rung 5). All compressed MLP blocks stayed `prune`.
- All three mutation types were active in both seeds. Seed 0: level 6,230 applied, operator 966, cross-type 948 attempted / **3 accepted**. Seed 1: level 6,151, operator 950, cross-type 988 attempted / **3 accepted** (1 attention, 2 MLP). Seed 0 attention share moved **−0.1798 pp** (12.8128 → 12.6330 %); seed 1 moved **−0.1024 pp** (12.8128 → 12.7104 %).
- Seed-0 vs seed-1 final allocations differ in 16/48 blocks.

## Reading

Across the two completed seeds, starting the full hybrid search from the fixed-rule allocation leaves the final operator map **almost at the rule**: 1 of 39 compressed blocks deviates on seed 0 (`L20.attention` prune) and 2 of 39 on seed 1 (`L09.attention`, `L16.attention` prune); all MLP compressed blocks stay prune. The operator-switch mutation runs heavily (950–966 applied) but only these attention blocks end off-rule.

The search does **not** recover the quality of the random ×3/shared-start arm on the one paired seed: seed 0 fitness is 0.0103 worse and test KL 0.0066 higher, test PPL 0.1538 higher, with the paired bootstrap interval entirely above zero. Seed 1 is similar (fitness 0.35614, test KL 0.35367; +0.00815 fitness / +0.1717 PPL vs hybrid seed 0) but has no matching hybrid seed 1. The main reason visible in the record is the starting allocation itself: the fixed-rule start put 12.81 % of target-block MACs in attention (vs 10.45 %), and the search moved that share by only 0.10–0.18 pp; the final attention share is 12.63–12.71 % vs 10.23 %.

Caution: seed 0 is one paired seed at one budget, with a fixed-start ablation that intentionally breaks the shared-start fairness rule; seed 1 replicates the fixed-start behavior only. It is not a comparator-arm result and does not establish an initialization effect across seeds or budgets. Seed 2 was not run.

## Artefacts

- `outputs/results/ablation_hybrid_fixed_init_t020/hybrid_fixed_init_t0.20_s0.json`
- `outputs/results/ablation_hybrid_fixed_init_t020/hybrid_fixed_init_t0.20_s1.json`
- `outputs/results/ablation_hybrid_fixed_init_t020/watcher.log`, `seed1.log`
- Comparators: `outputs/results/audit_fixedop_v4_t020_s0/hybrid_t0.20_s0.json`, `fixed_operator_t0.20_s0.json`

Reproduce seeds 0 and 1 (separate invocations; seed 0 was stopped after its JSON):

```text
./.venv/Scripts/python.exe -u -m evohybrid.experiments --config configs/qwen05_probe.json --db outputs/databases/qwen05_probe_v4 --arms hybrid_fixed_init --targets 0.20 --seeds 0 1 --generations 200 --lam 16 --test-finalists --out-dir outputs/results/ablation_hybrid_fixed_init_t020
```
