# Pre-registration: \(p_{\text{cross}}\) selection for the matched mutation

**Date:** 2026-12-18
**Status:** 50-generation pilot **run** (results in `p_cross_pilot_results_2026-12-17.md`); 200-generation A/B **run** and the matched variant **rejected** (results in `p_cross_ab200_results_2026-12-18.md`). No test KL or perplexity has been read.
**Scope:** choose the application probability of the cost-matched cross-type
mutation on the common 64K finalist fitness, then decide whether to adopt it. The full grid
is out of scope.

## Fixed conditions

| Item | Value |
|---|---|
| Model | Qwen2.5-0.5B (`qwen05_probe_v4`, build hash recorded in every row) |
| Budget | 20 % whole-model counted MACs |
| Start | one shared allocation for all four variants, drawn from the same seed as the grid |
| Schedule | screen 8,192 tokens → mid 32,768 → finalist 65,536 (disjoint block B) |
| Survivors | 4 → 1 |
| \(\lambda\) | 16 |
| Selection seed | 0 (pilot); the confirmatory A/B uses the same seed and start |
| Pilot generations | 50 |
| Confirmatory generations | 200 |
| Test data | **never read** |

## Variants

| Label | Mutation | Adjustment | \(p_{\text{cross}}\) |
|---|---|---|---:|
| `original_0.30` | one-rung exchange (control) | general band repair (control) | 0.30 |
| `matched_0.05` | cost-matched \(k\)-for-1 | `k` | 0.05 |
| `matched_0.15` | cost-matched \(k\)-for-1 | `k` | 0.15 |
| `matched_0.30` | cost-matched \(k\)-for-1 | `k` | 0.30 |

## Selection rule (common 64K finalist only)

1. Run the four variants for 50 generations with the same start and schedule.
2. For each variant, evaluate its final allocation at the **64K finalist
   fidelity** (the last stage). This is the selection metric. The 8K screening
   number is recorded for diagnostics but is **not** used to select.
3. Choose the lowest 64K finalist fitness. If two variants are within \(10^{-4}\)
   of each other (a single-seed round-off margin, not a statistical test),
   choose the lower \(p_{\text{cross}}\) (the less disruptive move); if still tied,
   keep `original_0.30`.
4. Freeze the chosen \(p_{\text{cross}}\) and the mutation version before the
   confirmatory A/B and before the grid. Record the selected value in
   `search.cross_type` / `search.p_cross_type` / `search.cross_adjust` and in
   every result's `effective_search`.

**Why 64K, not 8K.** The grid reports every arm at the 64K finalist fidelity;
8K is a screening proxy that resolves one rung only ~80 % of the time
(`sampling_and_evaluation_audit_2026-12-12`). Selecting the mutation variant on
8K would pick the configuration that looks best under the noisier metric, not the
one the confirmatory comparison reports. The 64K finalist is common to all four
variants and is still **not** test data.

**Why the 0.0012-nat adoption margin.** It is the lower end of the measured KL
that the 0.05 pp matching margin can manufacture at 20 % (0.0012–0.0022 nats;
`mac_tolerance_defense_2026-12-13`). With a 64K finalist the evaluation noise is
smaller, but the margin is about *budget mismatch*, not sampling noise, so the
same conservative bound applies. Every row also reports its actual realized
whole-model MACs and reduction; a variant that wins by less than the cost
difference can manufacture is not adopted.

The finalist column is the selection metric; test KL/perplexity are never read.

## Adoption rule

The matched mutation is adopted only if all of the following hold:

1. The structural gates pass on both geometries and all budgets/operator
   configurations with the selected adjustment policy (`cross_adjust='k'`):
   every returned child in band, signs preserved, both directions reachable; no
   general `_repair` on the matched path.
2. The selected matched variant's 200-generation **64K finalist** fitness is not
   worse than the control (`original_0.30`, same start/seed) by more than
   **0.0012 nats** — the lower end of the measured 0.05 pp matching price
   (0.0012–0.0022 nats at 20 %). A larger loss rejects the change. The realized
   whole-model MACs of each arm are reported with the KL, so a difference smaller
   than the cost mismatch can manufacture is not treated as a win.
3. Both directions are *returned* and attempted; acceptance in both directions
   is an outcome, not a requirement.
4. The result records the mutation version, code commit, database hash and
   effective search configuration.

If the selected matched variant is within the ±0.0012 nats margin but not
better, adopt it only if the directional fix is required for the chapter's
"split is a searched quantity" claim; otherwise keep the original for
continuity. This choice is made after seeing the 64K finalist numbers, before
any test evaluation, and is recorded with the result.

## Exact experimental configuration

```json
{
  "model": "Qwen/Qwen2.5-0.5B",
  "database": "outputs/databases/qwen05_probe_v4",
  "build_hash": "1c7c0d02…",
  "target": 0.20,
  "search": {
    "budget_band_delta": 0.005,
    "cross_type": "matched",
    "cross_adjust": "k",
    "p_cross_type": "0.05 | 0.15 | 0.30",
    "lambda": 16,
    "generations": "50 pilot | 200 confirmatory",
    "seeds": [0],
    "init": "random",
    "init_restarts": 3
  },
  "control": {
    "cross_type": "one_rung",
    "cross_adjust": "rung",
    "p_cross_type": 0.30
  },
  "fitness": {
    "schedule_tokens": [8192, 32768, 65536],
    "survivors": [4, 1],
    "selection": "64K finalist"
  }
}
```

The runner sets `cross_adjust='k'` for the matched variants and `'rung'` for the
control; the shared start is drawn once from the hybrid reference with the same
seed. Every result records the commit/dirty flag, `db_hash`, `mutation_version`,
`cross_adjust`, and `effective_search`.

## Cost

| Step | Estimate |
|---|---:|
| 4 variants × 50 generations, staged, 0.5 B | 3.1 h |
| selected matched vs control × 200 generations | 6.2 h |
| **Total** | **9.3 h** |
| Full grid (not authorised here) | ≈112 h searching + statics |

The 1.5 B structural audit is CPU-only and is already run; no 1.5 B GPU run is
part of this pre-registration.

## Stop rules

- Stop after the pilot if any variant cannot start from the shared allocation
  or if a run leaves the band; record the failure, do not impute.
- Do not launch the grid from this file.
- Do not evaluate test KL/PPL to choose or adopt \(p_{\text{cross}}\).

## Runner

`src/evohybrid/p_cross_selection.py`; `--dry-run` prints this plan and the cost
without loading a model. The result JSON contains `rows` (per variant: 8K screening, 64K finalist,
realized MACs, split, cross-type stats, provenance) and `selected`.
