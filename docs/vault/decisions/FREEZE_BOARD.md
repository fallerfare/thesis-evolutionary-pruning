---
kanban-plugin: board
updated: 2026-12-12 21:05
# view of docs/vault/decisions/14_FREEZE_GATE.md — the register is authoritative, this board only names cards
---

## Backlog

- [ ] F6 ladder values land: 10 % step, 30 % cap, delete the 3648 rung (C61–C66)
- [ ] Rebuild both databases and re-certify `build_hash` (after F6)
- [ ] G1 DP-over-local-errors baseline, no model in the loop (B09)
- [ ] G2 convergence curve per arm: λ, 200 generations, patience (E06–E08)
- [ ] G3 40 % go/no-go on the recomputed envelope (C69, M13)
- [ ] G4 independent-rank SVD ablation, SVD-only arm (A06b, C67)
- [ ] G5 granularity ablation: 5 % vs 10 % MLP step (A06)
- [ ] G6 2,048 × 32 calibration arm at matched tokens (D13)
- [ ] G7 KL-backed confirmation of the cross-type split: 20 gens, λ=16, alone on the GPU (E11, R10)
- [ ] Grid run once F3 and the rebuild are done (42 runs, 24.7–66.1 h)

## Ready

- [ ] F2 SVD completeness: SVD-Surgeon repair, or bound the (W) gap (C53, C54)
- [ ] F5 whole-stream 2,048 test; decouple the three context knobs (V13, D07, D15)
- [ ] F7 uniform level × {fixed-rule, all-OBS} + ±0.05 pp equalisation (B03, B08)
- [ ] Housekeeping bundle: KL token count, rename `noise_floor`, strict `<`, `min_rank`, "42 runs" (V12, V19, E16, C57, B10)
- [ ] Scrub the withdrawn claims from HANDOFF and Ch. 2–3 prose
- [ ] Assert `q_heads·head_dim == hidden` so attention pairing stays exact (C68)

## In progress

- [ ] F3 staged vs flat fitness, experiment 6.1: flat arm done (0.384 KL, 200 gens), staged at gen 80 (E14, D05)

## Blocked

- [ ] F4 calibration criterion wording: 1 % Frobenius → error drift (D11, D12)
- [ ] Adviser pack: the ten approval items in one document (M07, E10, C44, D02, D10, V05, S02)
- [ ] One budget string everywhere: 10/20/30 (+40 conditional) (M07)

## Done

- [x] F1 cross-type budget mutation; attention/MLP split reported as searched (E11, R10) — 2026-12-12, `probe_20_cross_type_split`
- [x] Decision register revision 3: 178 rows across 16 files (2026-12-12)
- [x] Audit synthesis: C1 covariance fix, H1 executed-error proxy, ladder rule defined


***

## Archive
