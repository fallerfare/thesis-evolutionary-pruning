# Search-run timetable for the final grid

Plan written 2026-12-23, against the thesis calendar in Chapter 4 (16 weeks, 18 Jan – 7 May 2027).
Base counts follow the 2026-12-23 resolution plan: D2.1 = A (shared start), D3.1 = A
(SVD-only a third confirmatory rival), D4.2 = A (3 seeds), D8.1 = A (4 scale-check arms).

## What is actually a search run

| Item                                                                                                                            |  Count | GPU?                             |
| ------------------------------------------------------------------------------------------------------------------------------- | -----: | -------------------------------- |
| 0.5B searches: 6 arms (standard EvoHybrid-SLM, hybrid_fixed_init, fixed_rule, OBS-only, SVD-only, random) × 3 seeds × 3 budgets | **54** | yes                              |
| 1.5B scale check: hybrid, OBS-only, SVD-only, fixed_rule at 20 %, seed 0                                                        |  **4** | yes                              |
| Shared-level constructed baselines (all-OBS, all-SVD at 10/20/30 %)                                                             |      6 | no — deterministic, minutes, CPU |
| Compressed configurations at 0.5B (54 runs + 6 constructed)                                                                     | **60** | —                                |
| Compressed configurations across both models (60 + 4)                                                                           | **64** | —                                |

So the "60 searches" in the question is really 60 compressed configurations: **58 search runs**
to schedule (54 at 0.5B, 4 at 1.5B).

## Timing basis and capacity

| Quantity | Value | Source |
|---|---:|---|
| 0.5B search, 20 % seed 0, staged, 200 generations | 3.02 h (hybrid), 2.95 h (fixed_rule) | `outputs/results/audit_fixedop_v4_t020_s0/*.json` (`timings.search_s`) |
| Planning figure per 0.5B search | **3.0 h** (use 3.25 h for running totals) | pilot |
| 54 searches at 3.0 h | **162 GPU-h** (≈ 176 h at 3.25 h) | arithmetic |
| 1.5B search (assumed ≈ 3× per-token cost) | **≈ 9.5 h** (measure it first, D8.2) | to be measured |
| 4 scale-check searches | **≈ 38 GPU-h** | to be measured |
| Total search GPU time | **≈ 200–215 GPU-h** | |

Notes: earlier `hybrid_t010_s0` / `hybrid_t030_s0` files show ~0.8 h, but they used the obsolete
`qwen05_probe_v2` database and flat fitness; they are not a guide to the current staged grid. One
search runs at a time on the RTX 4060 (peak 5.73 GB, one card — do not run two concurrently). The
6 constructed baselines and cost matching (CPU) are minutes and are not on the GPU clock.

Capacity check against the calendar (Weeks 5–9 = 5 weeks, 35 days = 840 GPU-h at 24 h/day):

| GPU availability | Days for 54 searches | Ends |
|---|---:|---|
| 10 h/day | 16.2 | end of Week 6 (Feb 28) |
| 8 h/day | 20.3 | end of Week 7 (Mar 7) |
| 6 h/day | 27.0 | end of Week 8 (Mar 14) |
| 5 h/day | 32.4 | end of Week 9 (Mar 21) |

The Chapter 4 plan (Weeks 5–9 for the 54) has capacity at about 5–6 h/day with the last week as
float. The schedule below is the 8 h/day baseline: it finishes the 54 in three weeks (Weeks 5–7),
leaving Week 8 as the contingency/evaluation week and Weeks 9–10 for the 1.5B scale check.

## Parallelism: what changes with more than one device

Yes — the baseline above assumes **one RTX 4060 (8 GB), one search at a time**. That is forced by
the hardware, not the design: peak search VRAM is 5.73 GB (the 10-generation profile) on an 8 GB
card, so two 0.5B searches cannot share it; the paper's rule is "each search runs on one GPU;
independent searches may run concurrently on separate devices" (§3.5.2). The 54 searches are
independent (each keyed by its own arm/budget/seed, with the shared parent fixed by its own RNG
stream), so they can be spread over k devices without changing any number.

Starting Monday of Week 5 (Feb 15), at 3.0 h per search:

| Devices | 5 h/day each | 6 h/day each | 8 h/day each |
|---:|---|---|---|
| 1 (current plan) | 32.4 d — ~Mar 19 | 27.0 d — ~Mar 14 | 20.2 d — ~Mar 7 |
| 2 | 16.2 d — ~Mar 3 | 13.5 d — ~Mar 1 | 10.1 d — ~Feb 25 |
| 3 | 10.8 d — ~Feb 26 | 9.0 d — ~Feb 24 | 6.8 d — ~Feb 22 |
| 4 | 8.4 d — ~Feb 23 | 7.0 d — ~Feb 22 | 5.2 d — ~Feb 20 |

With 2 GPUs the whole 54 finishes inside Week 6 (end of Feb), which frees Weeks 7–8 for reruns,
matching and test passes, and lets the four 1.5B scale-check runs start in Week 9 unchanged.
With 4 GPUs the grid finishes in ~5 days, a week earlier than the 1-GPU plan.

Caveats if more devices are used: (1) run one search per device — do not pack two onto the 8 GB
card; (2) a different GPU model has a different per-eval speed, so re-time one search on each
device type and do not mix the 3.0 h figure across them (record `timings.search_s` per run);
(3) a second device does not help the 1.5B check if that needs more than 8 GB — the 1.5B timed
smoke (D8.2, Week 9) is the gate; run that device in parallel with the tail of the 0.5B grid if it
turns out larger; (4) CPU-side work (cost matching, result tables, analysis) already overlaps with
GPU runs across weeks in this schedule and is not serialised behind them.

## Recommended schedule (8 h/day baseline)

Dates are the Chapter 4 weeks (Week 1 = 18 Jan 2027).

| Week | Dates | GPU work | Runs | GPU-h | Why this order |
|---|---|---|---:|---:|---|
| 4 | Feb 8–14 | Setup only: apply D2.1/D2.2 code + tests (`shared_parent` test), `matching.py` fix (D26.1); freeze configs + run manifest; timed short smoke; compute validation-stream window count, dense PPL, Appendix 3.G simulation refresh (D1.2 = B) | 0 | — | Everything that changes code/config must precede the grid |
| 5 | Feb 15–21 | **20 % block** — Day 1–2: hybrid, fixed_rule, OBS-only, SVD-only at seed 0 (4 runs, 12 h) → first confirmatory look. Day 3–5: same four arms seeds 1 and 2 (8 runs, 24 h). Day 6–7: hybrid_fixed_init seeds 0–2 + random seeds 0–2 (6 runs, 18 h) | 18 | 54 | 20 % is the pilot budget and the scale-check budget; seed 0 all four arms first so the comparison is read early |
| 6 | Feb 22–28 | **10 % block**, same internal order | 18 | 54 | |
| 7 | Mar 1–7 | **30 % block**, same internal order | 18 | 54 | 54 searches complete by Mar 7 |
| 8 | Mar 8–14 | **Float + evaluation**: catch up lagging/reread runs; cost matching on finished runs; run the test pass on the validation stream for completed configurations (60 configs) as they are matched | — | — | Up to ~17 reruns would still fit in this week at 8 h/day |
| 9 | Mar 15–21 | **1.5B timed smoke** first (D8.2) to confirm ≈9–10 h/run and VRAM; then scale check: hybrid, OBS-only, SVD-only, fixed_rule at 20 %, seed 0 (4 × ≈9.5 h) | 4 | ≈38 | Calendar says Weeks 9–10 |
| 10 | Mar 22–28 | Finish scale check if it spills; finish test passes | — | — | |
| 11 | Mar 29–Apr 4 | ARC-Easy + PIQA (61 models × 2 tasks = 122 model-task evals); close matching records | — | — | Chapter 4 Week 11 |
| 12 | Apr 5–11 | Check paired records, operator maps, fitness histories; analysis day 1 (72 pairs, intervals, sensitivity) | — | — | Chapter 4 Weeks 10–12 |
| 13 | Apr 12–18 | Analysis day 2: seed summaries, materiality checks, Holm, table verification | — | — | |
| 14 | Apr 19–25 | Contingency + adviser review | — | — | |
| 15 | Apr 26–May 2 | Defense | — | — | |
| 15–16 | Apr 26–May 9 | Revisions | — | — | |

### Run order inside a budget block (18 runs)

1. `hybrid s0`, `fixed_rule s0`, `prune s0`, `svd s0` (4 runs) — first look at the three confirmatory
   rivals + hybrid after ~12 h.
2. Same four arms `s1`, then `s2` (8 runs).
3. `hybrid_fixed_init s0, s1, s2` (3 runs) — the ablation arm.
4. `random s0, s1, s2` (3 runs).

Write each run's record immediately under `outputs/results/<grid>/<arm>_t<budget>_s<seed>.json`
with config, seed, budget, realised MACs, best allocation and timings; a run is complete only if
`status` is done and counted MACs sit inside the band.

## Alternative if GPU time is only ~5 h/day (fits Weeks 5–9, no early float)

| Week | Runs | What |
|---|---:|---|
| 5 | 12 | 20 %: four RQ1 arms × 3 seeds (36 h, ~5.1 h/day) |
| 6 | 12 | 10 %: four RQ1 arms × 3 seeds |
| 7 | 12 | 30 %: four RQ1 arms × 3 seeds |
| 8 | 12 | all 9 `hybrid_fixed_init` runs + `random` at seed 0 for the three budgets (36 h) |
| 9 | 6 | `random` seeds 1 and 2 for the three budgets (18 h, ~2.6 h/day); start the 1.5B smoke in the free hours |
| 9–10 | 4 | 1.5B scale check (≈38 h) spills across Weeks 9–10, as the calendar already allows |

## Things that would move the timetable

| Change | Effect |
|---|---|
| D4.2 → 5 seeds for the four confirmatory arms (+24 searches) | +24 × 3.0 = +72 GPU-h → 78 searches ≈ 234 h: needs 8 h/day for ~4.2 weeks (Weeks 5–9, no float) or a second GPU |
| 1.5B search time or VRAM not as assumed | D8.2 timed smoke is the gate before scheduling Week 9; if >8 GB, move the 4 runs to a larger GPU and re-plan |
| `hybrid_fixed_init` dropped (not chosen — D2.1 = A keeps it) | −9 searches (−27 h) |
| Adviser wants D1.2 = A (keep test stream) | saves the validation-stream recompute in Week 4 but not the search time |

## Per-run discipline (to avoid the usual time sinks)

- Before each run: confirm database hash (`qwen05_probe_v4`), config file, seed, budget; check
  `nvidia-smi` memory is free and no stray python process is holding the GPU (orphaned processes
  make everything 4–5× slower on this box).
- After each run: check `status = done`, `timings.search_s`, realised MACs in the band, and write
  the result path into the run manifest.
- Do not start a second search concurrently on the same 8 GB card.
- Keep the public/validation test evaluations out of the search loop; those run after matching in
  Weeks 8–11.
