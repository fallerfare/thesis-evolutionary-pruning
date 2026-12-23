# Changes applied — Thesis_Review_2026-12-23 resolution plan

Date applied: 2026-12-23
Paper file: `docs/thesis/HaganasSerateVillanueva_Thesis.docx` (now the reviewed
`FinalPaperForReview-2.docx` copy, which contains the three comments; Word renders
96 pages, 34 tables, 3 comments preserved)
Plan: `docs/audit/final_paper/Thesis_Review_2026-12-23_resolution_plan.md`

## Commits

| Commit | Contents |
|---|---|
| `67aac0a` | Code: F7 matching uses each arm's own allowed operators (D26.1) + tests for the shared parent and per-arm scope (D2.2) |
| `8481141` | Decision register, CONTRACT.md, revision-packet appendix note (D1.2, D2.1, D3.1/D3.3, D18.1/E09, D19.1, D21.1, D24.1) |
| `b2f2f53` | Paper Chapters 1–2 (D3.2, D4.1, D5.1, D6.1/D6.2, D14.1, D15.1, D20.1, D22.1, D23.1, D27.1, D28.1, D29.1, D31.1, D32.1) |
| `636bda8` | Paper Chapters 3–4 and Appendix 3.G (D1.1/D1.2, D2.1, D3.2, D4.1, D7.1/D7.2, D8.1/D8.2, D9.1, D10.1, D11.1, D14.2, D15.1, D17.1, D30.1) |
| `9ac1a9c` | Paper: reconcile the 1.5B timing sentence with the 10-generation profile (5.5–6.4 h; 22–25 GPU-h) |
| (next) | Paper: 1.4 says the 1.5B scale check is evaluated on the same held-out stream |

Scripts (tracked, reproducible): `apply_review_2026_12_23_registers.py`,
`docx_edit_lib.py`, `apply_review_2026_12_23_paper_p1.py` … `_p4.py`, and
`docs/audit/probes/probe_validation_split_2026-12-23.py`.

## Paper: what changed, decision by decision

**D1.1 / D1.2 (F1, critical) — disclosure and the confirmatory stream.**
- §3.2.1 now discloses the one-seed pilot runs on the earlier test stream and states
  that the confirmatory evaluation uses the **WikiText-2 validation split**.
- §1.4 carries the same short disclosure (one-seed pilot comparison; final claims on
  the validation split).
- Appendix 3.G opening adds the pilot numbers (fixed-rule test KL 0.3442 vs
  EvoHybrid-SLM 0.3464, shared start) and the two record paths
  (`docs/audit/methodology/fixed_operator_vs_hybrid_v4_t020_s0_2026-12-20.md`,
  `fixed_init_hybrid_ablation_results_2026-12-20.md`); the archived checks are
  labelled exploratory.
- Validation-stream facts were **measured** on Qwen2.5-0.5B (bfloat16) with the
  production scoring convention (`probe_validation_split_2026-12-23.py`,
  `docs/audit/probes/out/probe_validation_split_2026-12-23.json`):
  262,337 tokens → 128 windows × 2,048 (193 unused), 128 × 2,047 = **262,016**
  scored positions; dense PPL **13.6370** (13.64); by context 256/512/1,024/2,048:
  22.2621 / 17.9460 / 15.2876 / 13.6370 with 1,024 / 512 / 256 / 128 windows.
- Updated in the paper: Table 3.2 "Test (confirmatory)" row, §3.5.4 (window count,
  positions, dense PPL 13.64), §3.6.1 (`N = 128`, 128 windows, 12 complete 10-window
  blocks + first eight of a 13th), Table 3.G.4 (validation-stream rows), §3.G.6
  (new stream text; earlier Check 16–27 values labelled exploratory), Table 3.F.1
  test-protocol row.

**D1.3 — fresh seed 0.** Carried as the paper's design statement (final grid reruns
seed 0; pilot values only in the disclosure) — no run results were generated.

**D2.1 / D2.2 (F2) — shared start for the RQ1 arms.**
- §3.4.4: three draws may use either operator; the lowest-screening-KL draw is the
  **shared initial parent for every searching arm**, expressed in the arm's own
  operators and band-repaired.
- §3.5.1/§3.5.5: `hybrid_fixed_init` is recast as the deterministic fixed-rule
  initialization ablation; §3.5.5 no longer claims it shares a parent with
  fixed-rule search. §3.6.1 replaces the "different parents" paragraph with the
  shared-parent statement. §3.5.1 fixed-rule and §1.4 wording updated to match.
- Code already used the shared start (`experiments.py` `shared_starts`,
  `algorithm.py` `adopt_allocation`); `tests/test_review_2026_12_23.py` now asserts
  the shared rung vector is identical unless a band repair is recorded, that arm
  operators stay in scope, and that `hybrid_fixed_init` keeps its own fixed start.

**D3.1 / D3.2 / D3.3 (F3) — SVD-only in the confirmatory family.**
- §1.2 RQ1 and framing, §1.3.1 general objective, §1.4, §3.5.1, §3.6.1, Appendix 3.G
  now name **three** confirmatory rivals. Pair counts: 9 confirmatory pairs per
  budget, **27** RQ1 pairs, **45** supporting pairs (27 + 18 initialization), 72
  total unchanged. Budget p-value = largest of **nine** component p-values.
- Register `01_RESEARCH_FORMULATION` R05 and `CONTRACT`/`10_EVALUATION` updated;
  `docs/thesis/evohybrid-revision/Appendices-EG.md` note and comparison row updated.
  R05 remains `Proposed` (adviser sign-off still owed).

**D4.1 / D4.2 (F4)** — superiority limited to allocations found (sentence after
§3.6.1); 3 seeds kept; counts unchanged (54 searches, 60 configurations, 72 pairs,
122 task evaluations).

**D5.1 (F5)** — §2.1.3 softened ("Representative studies are discussed in Sections
2.2 to 2.6 …"); §2.3 gains two paragraphs covering the undiscussed search studies
(LLaMA-NAS, Shen et al., Self-Pruner, Týr-the-Pruner, EvoP, SliMOO, GeLaCo,
OptiShear; Bayesian optimization Ji et al., automated sub-network search, GPTailor,
Ali et al., SNIPER, Su et al. depth repair, La et al., TraceNAS, Thoma et al.),
grouped by search space, scoring signal and budget.

**D6.1 / D6.2 (F6)** — Table 2.1: E3 rewritten as Track-B-only wording; E2 gains
"except under Track D (… including unstructured second-order pruning such as
SparseGPT)". D6.3 remains open (no second screener run or claimed).

**D7.1 / D7.2 (F7)** — Table 3.B.1 column renamed "Probability that at least one
truly worse child scores better than the parent"; the sentence now reads "about 58%
of the mean one-rung move (0.00145) and larger than the median move (0.00057)…".

**D8.1 / D8.2 (F8)** — §3.5.2 names the scale-check arms (hybrid, OBS-only, SVD-only,
fixed-rule; 20%, seed 0; 4 configurations → 64 across both models) and reports a
timed 1.5B smoke: 2-generation staged hybrid run (configs/qwen15_probe.json,
qwen15_probe_v4), 44 evaluations, 243 s search, median 1.85 s/eval, 5.56 GB VRAM
allocated / 6.17 GB reserved, 12.84 GB host peak; an earlier 10-generation staged
profile (995 s, 212 evals, median 1.52 s, 6.17 GB reserved, 14.19 GB host) gives
≈5.5 h linear and the 0.5B-time scaling gives 6.4 h per full search; 22–25 GPU-h
for four configurations. Run record copied to
`docs/audit/probes/out/scale_check_15b_timed_2026-12-23_hybrid_t0.20_s0.json`.

**D9.1 (F9)** — Figure 3.1 (embedded image `word/media/image3.png`) edited:
"…leaves the budget nearly unchanged (within 0.1% of the block)"; legend now reads
"…the test split by preliminary checks and the reported metrics." (other figure text
unchanged; edited with Times 26/24 italic to match the original rendering).

**D10.1 (F10)** — §3.5.1 and Table 3.11 now describe the code's four-candidate
finalist pool for random search (no code change).

**D11.1 (F11)** — floor clarification added in §3.6.1 and Appendix 3.G.5
(not a threshold for practical importance; perplexity change via Eq. 3.7 reported
alongside KL).

**D14.1 (F14)** — Eq. 2.7 left side is now ‖(W − Ŵ) S‖²_F; the 2.7.8 variance
paragraph was rebuilt with real subscript/superscript runs (γ_k, γ_0, Σ_{k=1}^{N−1}).

**D14.2 (F14)** — table grid widths set (sums 8,640 twips = text width):
Table 2.3 `1500 1600 1000 950 1050 950 1590`, Table 3.1
`2400 850 1800 1750 1840`, Table 4.1 `3577 1225 900 2938`. Rendered pages checked:
no mid-word splits.

**D15.1 / D31.1 (F15, criterion 1)** — §1.3.2 objectives carry RQ tags (1→RQ1,
2→RQ1, 3→RQ3, 4→RQ1+RQ2, 5→RQ1+RQ2+RQ3); Table 3.1 first column uses the verbatim
§1.3.2 wording including the tags.

**D17.1 (F17)** — §3.4.5: one RTX 4060 (8 GB) reference environment; pilot ≈3 h, at
most ≈163 GPU-hours for 54 searches if random search takes as long. Chapter 4
Weeks 5–9 sentence carries the same figure.

**D18.1 (N1), D19.1 (N9), D20.1 (N11), D21.1 (A9), D22.1 (A10), D23.1 (T15), D24.1
(V14), D25.1, D27.1, D28.1, D29.1, D30.1, D32.1**
- 54 searches / 60 configurations / 64 across both models recorded in
  `11_BASELINES_AND_STATISTICS` (B10, B06, arm table) and `08_SEARCH` (E09).
- C48 bias wording; V05 two-task grid subset (ARC-Easy + PIQA, 122 model–task
  evaluations); V14 studentized interval (Bartlett span 20, sensitivity at block
  length 5); `CONTRACT.md` updated for D1.2/D21.1.
- §1.1 Crismundo sentence now claims only the Center for AI Research launch.
- §2.3 retitled "Search-Based Allocation"; new §2.4 "Methods That Combine Pruning
  and Low-Rank Compression" (LoSparse, LPAF, LoRAPrune — now labelled outside the
  40-paper set —, LS-PRISM, Wang et al. 2019, Olica, SoLA, FlexiGPT, OATS, ARMOR);
  old §2.4–2.6 → §2.5–2.7 (TOC, headings, all in-text and table references,
  including Section 2.6.1 → 2.7.1 in Table 3.F.1). New bibliography entries:
  ARMOR, OptiShear, LowRankArena, OATS. Table 2.3 gains a combined-methods row and
  OptiShear.
- §1.4 shortened: the two statistics/decision-rule paragraphs removed (their
  content already lives in §3.5.4/§3.6.1). §3.6.1 opens with the decision-rule
  paragraph (three rivals, nine component p-values, Holm across budgets).
- LowRankArena sentence in §2.5; G = I closing sentence at the end of §2.5.

## Code

- `src/evohybrid/matching.py`: `enumerate_moves`, `equalise`, `plan`,
  `plan_from_result` take the matched arm's per-block `allowed` list; the CLI
  rebuilds each record's own `SearchProblem` from its strategy instead of using
  one hybrid problem for all arms (D26.1).
- `tests/test_review_2026_12_23.py`: shared-parent rung vector, per-arm operator
  scope, fixed-init ablation start, matching move scope, default-hybrid fallback.
- Test run after changes: 137 passed, 16 skipped (`pytest tests -q`).

## Not done / open

- **D1.2 simulation re-run:** Appendix 3.G simulation tables (3.G.1–3.G.3,
  3.G.8, 3.G.10) were generated on synthetic series of the 146-window length;
  the scripts are not in the repository (as the review noted, D16.1). The paper
  now says the simulations are being re-run at the 128-window length before the
  grid; the deterministic tables (window counts, dense PPL) were re-measured.
- **D16.1 (F16)** — skipped per the decision log.
- **D25.1 (W5)** — skipped per the decision log.
- **D6.3 (F6)** — open: no second screener was named or run.
- **D12.1, D13.1, D33.1** — left as decided (search settings stay in Appendix 3.F;
  the three comments and the adviser placeholder remain; appendix numbering left).
- **TOC page numbers** are static text (the TOC is not a Word field); entry titles
  and section numbers were updated, page numbers were not refreshed after
  pagination. Word's page count is 96.
- The earlier untracked repo copy of the paper was replaced by the reviewed
  `FinalPaperForReview-2.docx`; a backup of the old copy is in the Hermes scratch
  directory (not tracked).

## Verification

- `pytest tests -q` → 137 passed, 16 skipped.
- Word (COM) opened the edited docx and exported a 96-page PDF; 34 tables and
  3 comments present; Table 2.3/3.1/4.1 rendered without mid-word splits; Table
  3.1 shows the full objective sentences; the decision-rule paragraph is on p. 59.
- Greps after editing: no `Section 2.6.*`, "two rivals", "six confirmatory",
  "both rivals", "18 pairs", "54 supporting pairs", "picking the worse child",
  "60% of the median", "the whole stream at 2,048" remain; `146` remains only in the
  archived/exploratory context (3.G) and old-stream descriptions.
- Reproducibility: the exact edit scripts are tracked under
  `docs/audit/final_paper/apply_review_2026_12_23_*.py`; the docx was rebuilt from
  the pre-edit copy each time before the final runs.
