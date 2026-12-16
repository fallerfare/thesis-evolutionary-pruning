# Chapter 3 remediation report — 2026-12-14

**Object of the audit:** `docs/audit/chapter3/chapter3_defensibility_audit_2026-12-14.md` (W1–W6, C1–C16,
remediation plan G1–G5, proposed revisions H1–H14).
**Deliverable:** `docs/misc/CSC198_Chapter3_Working_Final_v2.docx` (new file; the audited
`CSC198_Chapter3_Working_Final.docx` is untouched and diffable). Transformation script:
`docs/misc/chapter3_build/apply_chapter3_revisions.py`; text diff:
`docs/audit/chapter3/chapter3_remediation_2026-12-14/chapter_diff.txt`.

## 1. Status by audit item

| Item | Severity | What was done | Evidence |
|---|---|---|---|
| **W1 / G1.1** matching equaliser | Critical | `matching.plan` now applies a bounded deterministic sequence of at most **K = 24** legal, fitness-blind single-block rung moves (`equalise`, `apply_move`), stops at the first state inside the margin, never revisits a state, never leaves the operator restriction or the band, and records every move (`adjustments`, `n_moves`, `max_adjustment_moves`). | Re-planned the stored 0.20 pair: `hybrid` residual −0.4608 pp reached in **8** moves, `uniform_prune` −0.2519 pp in **9**, both `matched: true` (`docs/audit/chapter3/chapter3_remediation_2026-12-14/matching_replanned_smoke_v4.json`). New tests: multi-move reach, no-revisit/band invariant, record round-trip. |
| **W2 / G1.2** per-window data | Critical | `evaluate_test` returns `window_kl`, `window_nll`, `window_dense_nll`, `window_tokens`; every record writes them. Aggregates unchanged; no `eval_hash` change (hash covers configuration only). | Unit test asserts the per-window means aggregate to `kl`/`ppl`/`dense_ppl`; real-model smoke on `qwen05_probe_v4` (4 × 512 windows) printed both vectors and dense KL exactly 0. |
| **W3 / G1.3** SEI definition | Critical | The margin-derived number is now a **materiality floor** ("detected but not attributable"), not an SEI; the circular definition is removed and the comparison is written into the rule (seed-mean Δ more negative than −floor). Chapter H8, register R05/V15 restated. | §3.6.5 text; `01_RESEARCH_FORMULATION` R05; `10_EVALUATION` V15. Adviser sign-off still owed (R05, B08/F7). |
| **C1 / G1.4** calibration count | High | Probe 19 extended to the gate/up whitening (the 3 uncovered `mlp_input` spaces). Re-run: **11 of 12** pairs pass, 0.19–2.76 %; `L23.o_input` 7.03 % is the named exception. Chapter §3.3.3 and Table 3.1 row 2 restated; the probe-rung wording replaces the wrong "deepest rung". | `probe_19_cov_stability_256_gate.json`; old file retained. |
| **C2 / G1.5** prefix clause | Critical | "changes sign" replaced by the measured statement: PPL −3.5…−4.0, KL 0…+0.014 depending on allocation. Rejection narration deleted. | §3.3.2. |
| **C5 / G1.6** references | Critical | Künsch (1989) added; Friedman (1937) deleted. | Reference list, paragraph 156. |
| **C10 / G1.7** AGENTS vs code | Critical | `AGENTS.md` now says the initial parent is the best of three random allocations and states both SVD factor splits (source balanced form vs the build's storage split, C52). | `AGENTS.md` §Operators, §Search. |
| **W4 / G2.3** random control | High | §3.6.1 now says selection uses the screening fidelity only and the single best draw is escalated once; Table 3.7 changed from "Same evaluations" to "Same screening evaluations". No code change: `random_search_staged` already escalates for reporting. | §3.6.1, Table 3.7. |
| **W5 / G2.1** power | High | §3.6.5 states the three-part ladder, the ≈14 % all-seeds detection rate at 2 SE, and that a null is "not detected", never equivalence; a new "Power profile by budget" paragraph gives the paired SE (0.0048), the ≈0.009 detection gap, and the measured floors. | §3.6.5, new paragraph after §3.6.2. |
| **W6 / G2.5** excluded QKᵀ/AV | High | §3.2.2 states the asymmetry (262,144 MACs/token removed vs 114,688 credited = 30.4 % of the saving at 2,048) and scopes its effect; Table 3.9 row added. | §3.2.2, Table 3.9. |
| **E.3 / H4** peak memory | High | `provenance.peak_memory()` is shared by the grid runner and experiment 6.1; the grid now writes `peak_memory` in every record. | `src/evohybrid/{provenance,experiments,staged_run}.py`. |
| **E.4 / G2.6 / H12** runtime | High | Re-timed a 200-generation staged search on the rebuilt database and current code; chapter quotes the measured value, adds the 1.5B three runs and the ≈140 h total. | §3.6.2; `outputs/results/f61_staged_retimed_t020_s0.json`. |
| **E.6** 1.5B margin | Medium | §3.6.3: "2.15 head steps at 0.5B and 1.96 at 1.5B". | §3.6.3. |
| **E.9/E.10/E.11/E.12/E.13/E.14/E.15/E.16/E.17/E.20** | Medium | Random-control text; per-window persistence; equaliser; materiality floor; "held-out stream"; "most of the dependence"; 16/64/128 × 512 decomposition; 0.0014 nats; EvoPress lightweight λ basis; SVD-optimal/OBS-greedy split. | §3.4.4, §3.5.3, §3.5.4, §3.6.1, §3.6.3, §3.6.5, Table 3.6. |
| **G2.2** search cap | High | §3.5.4 and Table 3.6 state the 200-generation cap binds and no convergence claim is made; Table 3.9 row added. | §3.5.4, Tables 3.6/3.9. |
| **G2.4** dataset labels | High | Dependence measured "on the held-out stream"; materiality floor "on the fitness split". | §3.6.5. |
| **G2.7** λ / mutation basis | High | Table 3.6: EvoPress lightweight setting (64 main, ablated); mutation settings declared untuned, counts reported. | Table 3.6. |
| **G2.8 / H9** falsification | High | Declared in §3.6.5 in advance; §3.6.5 no longer refers to a falsification clause that does not exist. | §3.6.5. |
| **G2.9** reachable share | High | §3.4.5 gives 87.7 % MLP MAC share, 0.2612 vs 0.0232 pp per step, and the measured 4.25–17.17 % attention share; §3.6.2 requires `per_type` beside every map. | §3.4.5, §3.6.2. |
| **G2.10** fixed-rule isolation | High | §3.6.1 states what the fixed-rule pair can and cannot isolate and why SVD-only is supporting. | §3.6.1. |
| **G2.11** re-time | High | One 200-generation staged search re-run on `qwen05_probe_v4` (see §3). | `f61_staged_retimed_t020_s0.json`. |
| **G2.12** slope re-measure | High | `probe_mac_tolerance_slope` re-run at 10/20/30 % on `qwen05_probe_v4`; floors 0.0011/0.0020/0.0016 nats. | `probe_slope_t0{10,20,30}_v4.json`. |
| **G3.1–G3.5** | Moderate | Decomposition and 0.0014 nats; OBS gate/up compensation clause; strongest-form split; objective-order clause; band-vs-margin wording in Table 3.9. | §3.5.3, §3.4.3, §3.4.4, §3.1, Table 3.9. |
| **G3.6** register B09 | Moderate | B09's "if this changes" cell amended: no in-text defence is required because the chapter never names the withdrawn arm. | `11_BASELINES_AND_STATISTICS.md`. |
| **G4** presentation | — | Eq. 3.4 rendered as `min_Ŵ ‖WX − ŴX‖_F²`; three rejected-option sentences recast (none left: a scan for "considered/rejected/adopted" returns zero hits); register E08 and V14 wording aligned. | docx; register. |
| **G5** acknowledged limits | — | No work; five Table 3.9 rows added for W1/W2/W4/W5/W6-adjacent items that are wording, not work. | Table 3.9 now 21 rows (4 new, 2 amended). |

## 2. Code changes

| File | Change | Hash impact |
|---|---|---|
| `src/evohybrid/matching.py` | `MAX_ADJUSTMENT_MOVES = 24`; `apply_move`, `equalise`; `plan` records `adjustments`/`n_moves`; `pair_record` carries them; docstring states the sequence rule | none of `build_hash`/`search_hash`/`eval_hash` |
| `src/evohybrid/evaluate.py` | per-window KL, compressed NLL, dense NLL, token counts; dense logits freed before the compressed forward; KL summed in 256-position chunks (peak 9.30 → 5.82 GB, metrics unchanged) | `eval_hash` covers config only; no change |
| `src/evohybrid/provenance.py` | `peak_memory()` (host working set + CUDA alloc/reserved) | not hashed |
| `src/evohybrid/experiments.py` | writes `payload["peak_memory"]` in every grid record | not hashed |
| `src/evohybrid/staged_run.py` | uses the shared `provenance.peak_memory()` (local copy deleted) | not hashed |
| `tests/test_alignment_remediation.py` | +3 tests: multi-move reach and record round-trip; no-revisit/band invariant; arm-scope subset (B02) | — |
| `tests/test_housekeeping.py` | +2 tests: per-window vectors aggregate to the reported KL/PPL; chunked KL equals a single reduction | — |

No stored database, tensor or ladder changed, so no rebuild follows from this work. Stored result
JSONs predate the new fields; only the re-timed run carries them.

## 3. Experiments run this session

**Probe 19 extended (calibration stability, gate/up whitening).** Twelve spaces at 128→256
windows, SVD residual change (percent of the 256-window value):

| space | L00 | L11 | L23 |
|---|---|---|---|
| intermediate (down) | 1.34 | 0.54 | 2.33 |
| mlp_input (gate/up) | 1.68 | 0.83 | 2.76 |
| layer_input (q) | 0.31 | 0.19 | 1.09 |
| o_input (o) | 0.83 | 1.10 | **7.03** |

Eleven pass the <3 % rule; `L23.o_input` is the exception. This is the first measurement of the
three largest matrices in the model.

**KL-vs-MAC slope re-measured on the rebuilt database** (fitness split, fixed-rule allocation,
local moves ±1–2 rungs, 4 draws per cell):

| budget | slope (KL/pp) | 0.05 pp floor | 0.50 pp band exposure |
|---|---|---|---|
| 10 % | 0.02192 | 0.00110 | 0.01096 |
| 20 % | 0.04084 | 0.00204 | 0.02042 |
| 30 % | 0.03152 | 0.00158 | 0.01576 |

**200-generation staged search re-timed** on `qwen05_probe_v4`, seed 0, target 20 %.
Search wall-clock 11,406 s (3.17 h), of which `search_s` = **11,248.6 s (3.12 h)**;
4,200 unique evaluations (3,199 screen / 800 mid / 201 finalist), median evaluation 0.934 s.
The best fitness was still falling at the cap (0.3763 at generation 80 → 0.3486 at 200; last-50
gain 0.0047, 1.34 % of the final value), so the cap-binds statement is measured, not inherited.
Test stage: KL 0.35077, PPL 18.075, dense PPL 13.076 on 146 × 2,048 windows; the record carries
all 146 per-window KL/NLL values (mean of `window_kl` equals the aggregate to 1e-15). Realised
whole-model reduction 20.0023 %; attention share 9.74 % against a dense 12.31 % (−0.71 pp), so
the cross-type mutation moved the split on this run. Peak VRAM recorded: 9.30 GB allocated —
**above the 8 GB contract** — traced to the test stage (both models' float32 logits and both full
log-softmax tensors plus the elementwise KL temporary alive at once). Fixed the same session:
dense logits are freed before the compressed forward and KL is summed over 256-position chunks.
Re-measured on the same protocol: **5.82 GB allocated, 6.31 GB reserved**, 50 s instead of 123 s,
KL identical to 2.8e-9 (`test_peak_vram_before_after.json`). The 200-generation record predates
the fix and keeps its historical peak; current code satisfies the limit.

**F7 replan of the stored 0.20 pair** (`smoke_v4` records, unchanged chromosomes): 8 and 9 moves,
both matched, all intermediate states inside the band, adjusted residuals −0.0359 and −0.0430 pp.
Archived at `matching_replanned_smoke_v4.json`.

## 4. Chapter revisions applied (H1–H14)

| H | Section | Change |
|---|---|---|
| H1 | §3.3.3, Table 3.1 row 2 | 11/12 measured pairs (0.19–2.76 %), `L23.o_input` 7.03 % named; gate/up now measured; probe-rung wording; tokens as well as sequences |
| H2 | §3.3.2 | prefix bias stated as measured (PPL −3.5…−4.0; KL 0…+0.014) |
| H3 | §3.5.3 | 0.0014 nats; 16/64/128 × 512 decomposition vs production 32 × 256 |
| H4 | §3.5.4, Tables 3.8/3.9 | peak memory now true in code; table wording "recorded with each search run" |
| H5 | §3.6.1, Table 3.7 | random control: screening-only selection, one escalation, not like-for-like |
| H6 | §3.6.3 | equaliser K = 24, every move recorded, chance rate 1 in 10 |
| H7 | §3.6.5 | held-out stream; "most of the dependence"; block-10 inflation ≈1.6; sensitivity 5 and 10 only |
| H8 | §3.6.5 | materiality floor, three-part ladder, power cost, "not detected ≠ equivalence" |
| H9 | §3.6.5 | negative outcome declared in advance |
| H10 | §3.2.2, Table 3.9 | 30.4 % attention underpricing and its scope |
| H11 | Table 3.6 | λ lightweight/untuned; mutation settings declared untuned |
| H12 | §3.6.2 | provenance-qualified runtime, 1.5B addition, ≈140 h total |
| H13 | Table 3.9 | +4 rows (search cap, random fidelity, seed power, attention pricing); rows 7 and 10 amended (band-vs-margin, unmatched rate) |
| H14 | §3.4.4 | balanced vs stored factor split; SVD-optimal / OBS-greedy |

Additional audit-driven text not in H: objective-order clause (§3.1), one-sided band wording
(§3.2.3), SVD-LLM's own 3 % sensitivity bound cited as the bracket rather than claiming the
threshold as novel (§3.3.3), same-objective-vs-OBS-greedy split (§3.4.1), gate/up
non-compensation clause (§3.4.3), determinism-within-commit (§3.5.4), paired-SE/correlation
reporting (§3.6.5), reachable-share paragraph (§3.4.5), fixed-rule isolation and SVD-only
justification (§3.6.1), power-profile paragraph (§3.6.2).

## 5. Documentation and register

- `AGENTS.md`: SVD factor split (build vs source) and random ×3 initial parent.
- `01_RESEARCH_FORMULATION.md` R05: materiality floor and the three-part ladder; sign-off owed.
- `10_EVALUATION.md` V15 restated; V14 sensitivity 5–10.
- `11_BASELINES_AND_STATISTICS.md` B08: bounded K = 24 sequence; B09: no in-text defence; two log rows.
- `08_SEARCH.md` E08: cap-binds note.
- `14_FREEZE_GATE.md`: F7 equaliser amendment recorded.
- `docs/audit/probes/probe_19_cov_stability_256.py`: gate/up residual + 256-window config support.
- `docs/audit/probes/probe_mac_tolerance_slope.py`: database path `v4`.

## 6. Verification

- `pytest tests -q`: **122 passed, 16 skipped** in 27.5 s (the skips are the GPU tests gated by `EVOHYBRID_SLOW=1`).
- Per-window smoke on the real checkpoint: arrays present, dense KL exactly 0, aggregates equal the
  mean of the windows.
- F7 replan on stored records: `matched: true` where the audit recorded `unmatched: true`.
- Chapter re-opened with `python-docx` after writing: 175 paragraphs, 11 tables, 21 limitation
  rows, Künsch present, Friedman absent.
- Import check of `experiments`, `staged_run`, `provenance` after the helper move.
- Peak-memory check on the test protocol: 5.82 GB allocated / 6.31 GB reserved after the fix.

## 7. Still owed to the adviser (not code)

1. **B08/F7 amendment**: the multi-move equaliser (K = 24) is a methodology change; audit item G1.1 asked for
   sign-off. The failure it fixes is documented (both stored plans returned unmatched).
2. **R05** remains *Proposed*: the falsification rule and its materiality floor need a signature.
3. **E09** seeds: three seeds is a spread estimate; the power cost is now stated, but the seed count
   is still unsigned.
4. Not applicable: `docs/vault/FREEZE_BOARD.md` does not exist in this checkout, so the audit's
   "F7a/F7b lanes" item has no object to fix.

## 8. Defence questions that were **X** in the audit

| Q | Audit verdict | Answer now |
|---|---|---|
| F1 matching | not answerable | `matching.plan` reaches the margin from both stored arms (8/9 moves); chapter §3.6.3 states K = 24 and the one-in-ten chance rate |
| F2 per-window KL | not answerable | `evaluate_test` writes the vectors; every new record carries them; unit test proves the aggregate identity |
| F3 circular SEI | not answerable | the number is a materiality floor, the seed-mean comparison is stated, and R05/V15 match |
| F4 calibration coverage | not answerable | 11/12 measured (0.19–2.76 %), gate/up now measured, `L23.o_input` named |
| F5 power | not answerable | §3.6.5 gives the ≈14 % all-seeds rate at 2 SE and the ≈0.009 detection gap |
| F9 random budget | not answerable | §3.6.1 says screening-only selection, one escalation, and calls it not like-for-like |
| F10 attention pricing | needs wording | §3.2.2 quantifies 30.4 % and scopes its effect |

## 9. Reproduce

```bash
# chapter (writes the v2 docx, original untouched)
./.venv/Scripts/python.exe docs/misc/chapter3_build/apply_chapter3_revisions.py

# extended calibration probe (GPU)
PYTHONPATH=src ./.venv/Scripts/python.exe docs/audit/probes/probe_19_cov_stability_256.py \
    --out docs/audit/probes/out/probe_19_cov_stability_256_gate.json
# materiality floors (GPU, one run per budget)
for T in 0.10 0.20 0.30; do PYTHONPATH=src ./.venv/Scripts/python.exe \
    docs/audit/probes/probe_mac_tolerance_slope.py --target $T; done
# F7 replan
PYTHONPATH=src ./.venv/Scripts/python.exe -m evohybrid.matching --config configs/qwen05_probe.json \
    --db outputs/databases/qwen05_probe_v4 \
    --results outputs/results/smoke_v4/hybrid_t0.20_s0.json outputs/results/smoke_v4/uniform_prune_t0.20_s0.json \
    --out docs/audit/chapter3/chapter3_remediation_2026-12-14/matching_replanned_smoke_v4.json
# 200-generation re-timing (~3.1 h)
PYTHONPATH=src ./.venv/Scripts/python.exe -m evohybrid.staged_run --mode staged \
    --config configs/qwen05_probe.json --db outputs/databases/qwen05_probe_v4 \
    --target 0.2 --seed 0 --out outputs/results/f61_staged_retimed_t020_s0.json
```
