# Fixed-rule-initialised hybrid ablation: seed 0 at 20 %

**Date:** 2026-12-20 · **Code:** commit `e4b8625` (`search_code_version 4`) · **Model:** `Qwen/Qwen2.5-0.5B` · **Database:** `qwen05_probe_v4` (`build_hash 1c7c0d02…`) · **Config:** `configs/qwen05_probe.json` · **Seed:** 0 · **Budget:** 20 % whole-model · **Search:** hybrid, 200 generations × λ = 16, staged 8,192 → 32,768 → 65,536 tokens · **Init ablation:** `hybrid_fixed_init` (`init_mode = fixed`, deterministic fixed-rule start, no shared start, both operators allowed, all three mutations active).

**Scope:** seed 0 only. The launch included seeds 0–2, but seeds 1–2 were stopped by a watcher immediately after seed 0 wrote its JSON; this report covers the seed-0 run only. No `summary.json` was produced because the grid did not finish its seed loop. Paired comparisons use the seed-0 current-code runs from `outputs/results/audit_fixedop_v4_t020_s0/`.

## Results

| Arm | Init | Fitness (64 K) | Test KL | Test PPL | Evals | Search time | Operator mix | Final attention share |
|---|---|---:|---:|---:|---:|---:|---|---:|
| `hybrid_fixed_init` | fixed rule | 0.358275 | 0.353025 | 18.169 | 4,193 | 10,775 s (2.99 h) | dense 9 / prune 18 / svd 21 | 12.633 % |
| `hybrid` | shared random ×3 | 0.347997 | 0.346441 | 18.015 | 4,202 | 10,869 s (3.02 h) | dense 9 / prune 17 / svd 22 | 10.229 % |
| `fixed_operator` | shared random ×3 | 0.346527 | 0.344217 | 17.961 | 4,168 | 10,611 s (2.95 h) | dense 8 / prune 16 / svd 24 | 10.229 % |

Whole-model realised reduction is 20.0604 % for `hybrid_fixed_init` and 20.0081 % for the two comparator runs (its target-block reduction is 27.6923 % vs 27.6202 %); no allocation repairs were recorded.

Paired test-window differences (`window_kl`, 146 windows × 2,048 tokens = 298,862 tokens):

| Pair | Mean ΔKL | Moving-block 95 % CI (b = 10, 10k draws) | Score direction |
|---|---:|---|---|
| `hybrid_fixed_init − hybrid` | **+0.006584** | [+0.004802, +0.008299] | fixed-init worse; 107/146 windows |
| `hybrid_fixed_init − fixed_operator` | **+0.008809** | [+0.007287, +0.010408] | fixed-init worse; 129/146 windows |

ΔPPL vs hybrid = **+0.1538**; Δfitness vs hybrid = **+0.01028**.

## Deviation from the fixed operator rule

- Initial allocation (`fixed_rule`): attention share **12.8128 %** of target-block MACs (attention MACs 33,030,144), vs **10.4529 %** for the hybrid/shared random ×3 start (26,836,992 attention MACs). The fixed-rule start itself places more budget in attention.
- Final compressed operators: **21 attention SVD, 1 attention prune, 17 MLP prune** (plus 9 dense blocks: 2 attention, 7 MLP).
- **Deviation from the rule among compressed blocks: 1 of 39** — `L20.attention`, `prune`, rung 1 (the rule says attention = SVD). All compressed MLP blocks remained `prune`; the other 21 compressed attention blocks remained `svd`; 9 blocks are dense (rung 0), where no operator is chosen.
- All three mutation types were active: level 6,230 applied; operator 966; cross-type 948 attempted / **3 accepted** (all MLP direction). The final attention share moved only **−0.1798 pp** from 12.8128 % to 12.6330 %.
- Allocation differs from both comparator seed-0 runs in 25/48 blocks.

## Reading

Seed 0 answers the ablation descriptively: starting the full hybrid search from the fixed-rule allocation leaves the final operator map **almost at the rule** — one attention block switches to OBS prune — so the operator rule is largely stable from that start. The search does **not** recover the quality of the random ×3/shared-start arm: fitness is 0.0103 worse and test KL 0.0066 higher (paired bootstrap interval entirely above zero). The main reason visible in the record is the starting allocation itself: the fixed-rule start put 12.81 % of target-block MACs in attention (vs 10.45 %), and the search moved that share by only 0.18 pp; the final attention share is 12.63 % vs 10.23 %.

This is one seed at one budget, with a fixed-start ablation that intentionally breaks the shared-start fairness rule; it is not a comparator-arm result and does not establish an initialization effect across seeds. Seeds 1–2 and the other budgets were not run.

## Artefacts

- `outputs/results/ablation_hybrid_fixed_init_t020/hybrid_fixed_init_t0.20_s0.json`
- `outputs/results/ablation_hybrid_fixed_init_t020/watcher.log`
- Comparators: `outputs/results/audit_fixedop_v4_t020_s0/hybrid_t0.20_s0.json`, `fixed_operator_t0.20_s0.json`

Reproduce seed 0:

```text
./.venv/Scripts/python.exe -u -m evohybrid.experiments --config configs/qwen05_probe.json --db outputs/databases/qwen05_probe_v4 --arms hybrid_fixed_init --targets 0.20 --seeds 0 --generations 200 --lam 16 --test-finalists --out-dir outputs/results/ablation_hybrid_fixed_init_t020
```
