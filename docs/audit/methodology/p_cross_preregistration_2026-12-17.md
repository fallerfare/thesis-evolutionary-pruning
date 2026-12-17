# Pre-registration: \(p_{\text{cross}}\) selection for the matched mutation

**Date:** 2026-12-17
**Status:** prepared; **not run**. No test KL or perplexity has been read.
**Scope:** choose the application probability of the cost-matched cross-type
mutation on preliminary fitness, then decide whether to adopt it. The full grid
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

| Label | Mutation | \(p_{\text{cross}}\) |
|---|---|---:|
| `original_0.30` | one-rung exchange (control) | 0.30 |
| `matched_0.05` | cost-matched \(k\)-for-1 | 0.05 |
| `matched_0.15` | cost-matched \(k\)-for-1 | 0.15 |
| `matched_0.30` | cost-matched \(k\)-for-1 | 0.30 |

## Selection rule (preliminary only)

1. Run the four variants for 50 generations with the same start and schedule.
2. For each variant, evaluate its final allocation with the **stage-0
   (8,192-token) fitness**. This is the selection metric.
3. Choose the lowest preliminary fitness. If two variants are within \(10^{-4}\)
   of each other (a single-seed round-off margin, not a statistical test),
   choose the lower \(p_{\text{cross}}\) (the less disruptive move); if still tied,
   keep `original_0.30`.
4. Freeze the chosen \(p_{\text{cross}}\) and the mutation version before the
   confirmatory A/B and before the grid. Record the selected value in
   `search.cross_type` / `search.p_cross_type` and in every result's
   `effective_search`.

The finalist (64K) column is reported for context only. It is **not** used to
select \(p_{\text{cross}}\).

## Adoption rule

The matched mutation is adopted only if all of the following hold:

1. The structural gates pass on both geometries and all budgets/operator
   configurations: every returned child in band, signs preserved, both
   directions reachable; no general `_repair` on the matched path.
2. The selected matched variant's 200-generation **preliminary** fitness is not
   worse than the control (`original_0.30`, same start/seed) by more than
   **0.0012 nats** — the lower end of the measured 0.05 pp matching price
   (0.0012–0.0022 nats at 20 %). A larger loss rejects the change.
3. Both directions are *returned* and attempted; acceptance in both directions
   is an outcome, not a requirement.
4. The result records the mutation version, code commit, database hash and
   effective search configuration.

If the selected matched variant is within the ±0.0012 nats margin but not
better, adopt it only if the directional fix is required for the chapter's
"split is a searched quantity" claim; otherwise keep the original for
continuity. This choice is made after seeing the preliminary numbers, before
any test evaluation, and is recorded with the result.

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
without loading a model. The result JSON contains `rows` (per variant:
preliminary, final-for-context, split, cross-type stats, provenance) and
`selected`.
