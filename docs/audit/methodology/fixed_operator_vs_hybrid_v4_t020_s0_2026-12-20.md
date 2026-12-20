# Fixed-operator vs hybrid: 200 × 16 at 20 % on Qwen2.5-0.5B

**Date:** 2026-12-20 · **Model:** `Qwen/Qwen2.5-0.5B` · **Database:** `outputs/databases/qwen05_probe_v4` (`build_hash 1c7c0d02…`) · **Config:** `configs/qwen05_probe.json` · **Code:** commit `3399922` (`search_code_version 4`, `mutation_version one_rung`) · **Seed:** 0 · **Budget:** 20 % whole-model · **Search:** 200 generations, λ = 16, staged 8,192 → 32,768 → 65,536 tokens, shared starting allocation · **Test protocol:** 146 windows × 2,048 tokens = 298,862 tokens scored.

This is an exploratory paired run, not the three-seed confirmatory claim. It is the first run on the current v4 database and current code for both arms; `f61_staged_t020_s0` is the old `5f62dc21…` build and the `p_cross_ab200` control predates `search_code_version 4`.

## Results

| Arm | Fitness (64 K) | Test KL | Test PPL | Unique evals | Search time | Realised whole-model reduction |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid | 0.347997 | 0.346441 | 18.015 | 4,202 | 10,869 s (3.02 h) | 20.0081 % |
| Fixed-operator (`fixed_operator`, fixed rule) | 0.346527 | 0.344217 | 17.961 | 4,168 | 10,611 s (2.95 h) | 20.0081 % |

Both rows are in band (`band_lo 392,699,165`, `band_hi 395,168,972`, realised cost 395,128,832), have `allocation_repairs = 0`, the same target-block reduction 27.6202 %, the same per-type split (attention 10.2292 % share / 39.8438 % reduction; MLP 25.9046 % reduction), and the same `whole_model_realized = 0.20008126306013463`. The pair is matched without adjustment.

Paired test-window difference (`fixed_operator − hybrid`):
- mean ΔKL = **−0.002225**, sd 0.005802, se 0.000480 (146 windows)
- fixed-operator lower on 102 windows, hybrid lower on 44; no ties
- circular paired moving-block bootstrap (b = 10, 10,000 draws, seed 0): 95 % interval **[−0.003537, −0.000691]**
- ΔPPL = **−0.05455**, Δfitness = **−0.001470**

The measured difference is at or just above the old matching-margin materiality floor (0.0012–0.0022 KL before the rebuild), and it comes from **one seed at one budget**; it is not a confirmed win. The confirmatory rule still requires the paired interval and the materiality floor in each of three seeds.

## What differed

- `operator_mix`: hybrid `dense 9 / prune 17 / svd 22`; fixed-operator `dense 8 / prune 16 / svd 24`.
- Operator-level differences (3 of 48 blocks):
  - `L16.attention`: hybrid `prune`, fixed-operator `svd`
  - `L23.attention`: hybrid `prune`, fixed-operator `svd`
  - `L19.mlp`: hybrid `dense`, fixed-operator `prune`
- 17 of 48 blocks differ in rung and/or operator.
- Mutations: hybrid `level 6191 / operator 991 / cross_type 941` (accepted cross-type 10 of 950 attempts); fixed-operator `level 6179 / operator 0 / cross_type 933` (accepted 2 of 946). Fixed-operator had no operator moves by construction; cross-type moves were active for both arms.
- Both searches started from the same shared allocation (`shared_start: true`).

## Reading

At 20 % on this single seed, the operator-pinned fixed-rule search finished slightly **better** than the hybrid on fitness and test KL/PPL, not worse. The hybrid used its operator freedom on two attention blocks (choosing OBS prune where the fixed rule keeps SVD), and that choice did not pay off on this run. This is a single-seed result; it says the fixed-rule arm is not obviously weaker at 20 % and that the three-seed grid (and 10/30 %) is needed before any claim about operator freedom.

## Artefacts

- `outputs/results/audit_fixedop_v4_t020_s0/hybrid_t0.20_s0.json`
- `outputs/results/audit_fixedop_v4_t020_s0/fixed_operator_t0.20_s0.json`
- `outputs/results/audit_fixedop_v4_t020_s0/summary.json`
- Log: `outputs/results/audit_fixedop_v4_t020_s0.log`

Reproduce:

```text
./.venv/Scripts/python.exe -u -m evohybrid.experiments --config configs/qwen05_probe.json --db outputs/databases/qwen05_probe_v4 --arms hybrid fixed_operator --targets 0.20 --seeds 0 --generations 200 --lam 16 --test-finalists --out-dir outputs/results/audit_fixedop_v4_t020_s0
```
