---

kanban-plugin: board
updated: 2026-12-14 00:35

---

## Optional

- [ ] G2 convergence curves: **no experiment** — E06/E07 closed 2026-12-14 (200 gens and λ = 16 are inherited caps: 200 binds, λ untuned); publish the per-run curve the grid already records (E08 `patience` as a cost guard and E12 mutation intensity stay open)
- [ ] G7 KL-backed confirmation of the cross-type split: 20 gens, λ=16, alone on the GPU (E11, R10)
- [ ] A02 operator-bit ablation: **now the fixed-rule baseline** — `fixed_operator` (attention-SVD / MLP-prune operators pinned, rungs searched) is the confirmatory fixed-rule arm, 3 targets × 3 seeds included in the 51-run grid; no separate 9-run ablation (B04, 2026-12-20)
- [ ] _nothing in flight_


## Backlog

- [ ] Rebuild both databases to the new `build_hash` (F6 ladder + D02's 256 covariance windows + format 3 are in the configs; every database built before 2026-12-13 is refused, not merely stale)
- [x] ~~G1 DP-over-local-errors baseline~~ **withdrawn 2026-12-13** (B09): outside the research question, needs its own 8 K ranking validation
- [ ] G5 granularity ablation: 5 % vs 10 % MLP step (A06)
- [ ] Re-run 6.1 at seeds 0–2 on current (post-E11) code, both arms (E14, D05)
- [ ] 6.4 paired bootstrap — **no longer optional**: Ch. 3 §3.6.5 (2026-12-14) makes the moving-block interval the decision rule (V14), so this card now gates every arm claim; it needs per-window KL/NLL persisted in `evaluate_test`, then the post-grid analysis (V10, V11)
- [ ] Grid run once the rebuild is done (51 runs: 36 evolutionary × 3 seeds + 9 random control × 3 seeds + 6 static uniform × 1; ~111 h evolutionary at the measured 3.08 h/run + random control, not separately profiled; 63 runs if static arms equalised)


## Ready

- [ ] Scrub the withdrawn claims from HANDOFF and Ch. 2–3 prose


## In progress

- [ ] F7a uniform arm: shared-level initialization + budget repair, two static instances at one nominal allocation (all-OBS, all-SVD), recorded fields fixed, rule named (B03, E13)
- [ ] F7b arm matching: realised MACs vs the target midpoint at ±0.05 pp, deterministic fitness-blind single-block adjustment, unmatched reported, per-pair residual diagnostic (B08, M09) — `audit/f7_uniform_and_matching_2026-12-13`


## Blocked

- _nothing blocked; the adviser pack closed 2026-12-13_


## Done

- [x] Adviser pack resolved — all items accepted 2026-12-13 (3 decisions, 5 signatures, 1 commit; D10 withdrawn as retired by C80), record in `ADVISER_PACK` §7
- [x] One budget string everywhere: 10/20/30, 40 % dropped — applied 2026-12-13 (M07, C69)
- [x] E06/E07 closed 2026-12-14 — no experiments: 200 generations and λ = 16 are inherited caps (200 binds, λ untuned), declared as such; the per-run convergence curve is a grid reporting artifact (G2)
- [x] Housekeeping bundle: KL token count, rename `noise_floor` → `dense_roundoff`, strict elitism at 1e-12, wire `min_rank`, "45 runs" (V12, V19, E16, C57, B10) — applied 2026-12-14; tests in `tests/test_housekeeping.py`, chapter run count 12 → 9 allocations / 48 → 45
- [x] B04 fixed-rule baseline is now searched: `fixed_operator` (pinned attention-SVD / MLP-prune, rungs searched) replaces the static shared-fraction+repair row; random clarified as a searching arm (same evaluation budget, no selection); counts 51/63/55 — 2026-12-20 (B04, B05, B06, B10, E09, E13; code + tests)
- [x] Assert `q_heads·head_dim == hidden` so attention pairing stays exact (C68) — applied 2026-12-13 at build start
- [x] F1 cross-type budget mutation; attention/MLP split reported as searched (E11, R10) — 2026-12-12, `probe_20_cross_type_split`
- [ ] F2 SVD completeness: SVD-Surgeon repair, or bound the (W) gap (C53, C54)
- [x] F3 staged vs flat fitness, experiment 6.1: 24/48 blocks differ, held-out +0.0137 [0.0108, 0.0165], 3.77× cost — adopted provisionally, rule in audit §VIII (E14, D05)
- [x] F4 calibration criterion wording: **accepted 2026-12-13**; Ch. 3 §3.3 sentence owed (D11, D12)
- [x] F5 whole-stream 2,048 test; contexts decoupled (`test_seq_len`), DB v3 stores 146 × 2,048, production path verified — **accepted 2026-12-13**; Ch. 3 §3.5 sentence owed (V13, D07, D15)
- [x] F6 ladder applied and validated: seven steps (480/896, deepest 3360/6272), derived `min_kept_channels` (1504/2688), `min_kept_heads = kv_heads = 2`, no remainder rung, 40 % dropped — 2026-12-13 (C61–C66, C69)
- [x] G3 40 % go/no-go: not adopted; the target row leaves every table — 2026-12-13 (C69, M13)
- [x] G6 2,048 × 32 calibration arm at matched tokens: residuals 2.8–15.5 % apart, not more stable — keep 512 (D13)
- [x] Decision register revision 3: 178 rows across 16 files (2026-12-12)
- [x] Audit synthesis: C1 covariance fix, H1 executed-error proxy, ladder rule defined


## Archive

- [ ] G4 independent-rank SVD ablation, SVD-only arm (A06b, C67) — archived 2026-12-13 as optional, not run; C67 unchanged




%% kanban:settings
```
{"kanban-plugin":"board","list-collapse":[null,false]}
```
%%