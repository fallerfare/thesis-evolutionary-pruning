# EvoHybrid-SLM study guide coverage audit

The [standalone guide](EvoHybrid-SLM-Comprehensive-Study-Guide.html) contains 12 modules, 24 lessons, nine computational labs and 113 practice items. Open the HTML directly. The audit is optional reading. Neither file changes the research implementation.

## Source inventory and interpretation

- **Research description.** The Chapter 1 and Chapter 1 Planning PDFs in `docs/submissions/` supply §§1.1–1.5 and B1–B4. The corresponding DOCX files are companion formats. I used the PDFs for content and did not compare every DOCX revision. The Chapter 1 portion of `thesis_paper_proper.tex` contains template prompts. The guide uses the filled submission. The CSC198 activity sheet informs the argument-building exercise. Its formatting, submission logistics and instructor grading rubric are outside the technical course.
- **Literature.** Chapter 2 of `thesis_paper_proper.tex` supplies the three literature strands, gaps, Table 2.1 and bibliography (§§2.1–2.5). The guide explains how the manuscript positions these methods. It does not reproduce every citation or independently review the underlying publications.
- **Proposed methodology.** `docs/submissions/Chapter3.pdf` supplies §§3.1–3.7, Algorithms 1–2, Eqs. 3.1–3.13 and Tables 3.1–3.9. Its sample sizes, pilot figures, planning estimates and decision rules are attributed to that document. Chapter 4 was referenced but no calendar was supplied. No schedule or exam date was inferred.
- **Repository design and status.** `AGENTS.md`, `README.md`, `HANDOFF.md`, `docs/vault/CONTRACT.md`, the two decision records and `deviation_map.md` distinguish the binding design, alternatives, reported gates and deferrals. `PIPELINE.md` contains older per-linear material. The feasibility report and its companion JSON describe a separate reachability analysis. The guide prioritizes the locked block-level design and labels differences.
- **Implementation.** The worked model uses `configs/qwen05_probe.json` and the corresponding `src/evohybrid/` code. The smoke configuration is a smaller test fixture. The unit-test files supply validation targets for accounting, splits, configuration, numerical operators, attention, database reconstruction and search budgets. Existing run claims were read as repository reports.
- **Teaching material.** The chapter headings, notation and defense topics in `notebooks/EvoHybrid_SLM_Study_Guide.ipynb` (chapters 0–14 and verification ledger) and the existing course informed the sequence. The HTML exports and prompt are companion materials. The new guide does not depend on them. The embedded workbook includes the instructional and code cells from `study-guide/01…07*.ipynb` and their matching `study-guide/solutions/` notebooks, excluding navigation/title cells and stored outputs. Links in the source prose are rendered as text. This retains 19 numbered exercises, the six capstone stages and final assessment. Code comments, file references and directions inside these excerpts concern the original Python environment.
- **Exams.** No historical exam paper, instructor answer key or official distribution was identified. The capstone is a repository assessment. The practice sets, hints, worked numerical examples, study paths and proficiency rule are instructional additions. No question is represented as a previous examination item.

## Coverage and question distribution

Each row covers two lessons. The first triple gives choice / calculation / flashcard counts. The second gives thesis concepts / original application / notebook adaptation counts. All practice wording is new or adapted. Inline checks draw from the same bank. Twenty-four flashcards deliberately revisit the independent lesson problems for recall.

| Module | Main sources and skills | Type counts | Source counts |
|---|---|---:|---:|
| 1. Research problem | Ch. 1, Planning B1–B4, CSC198 Parts A–B, Ch. 2, §3.1, contract RQ1–3. Gap, objectives and falsifiability | 4 / 2 / 3 | 5 / 4 / 0 |
| 2. Inside Qwen | §3.2.1, notebook ch. 1–2, workbook 01, Qwen adapter. Axes, GQA, RoPE, residuals and gated MLP | 4 / 2 / 3 | 4 / 4 / 1 |
| 3. MAC budget | §§3.2.2–3, 3.6.3, contract.py, accounting decision and tests. Counts, floors and bands | 4 / 4 / 3 | 7 / 4 / 0 |
| 4. Calibration | §§3.3–3.4.2, notebook ch. 2–3, workbook 01, collect_covariances. Split design, trace, conditioning | 4 / 2 / 3 | 5 / 4 / 0 |
| 5. OBS | §3.4.3, notebook ch. 4, workbook 02, obs_group_snapshots. Constrained solve, group saliency and inverse update | 4 / 3 / 3 | 4 / 4 / 2 |
| 6. SVD | §3.4.4, notebook ch. 5, workbook 02, whitened_svd_factors. Projection proof, tail energy and rank bound | 4 / 2 / 3 | 5 / 4 / 0 |
| 7. Database | §§3.4.5–6, Algorithm 1, notebook ch. 6–7, database.py, workbook 02–03. Pairing, storage and proxies | 4 / 3 / 3 | 6 / 4 / 0 |
| 8. Search | §3.5, Algorithm 2, notebook ch. 8, workbook 03, algorithm.py. Parent, mutations, elitism and caching | 4 / 2 / 3 | 4 / 4 / 1 |
| 9. KL and perplexity | §§3.3.2, 3.5.2, 3.6.4–5, notebook ch. 9, workbook 04, KLFitness and evaluate_test. Direction, shifting and aggregation | 4 / 3 / 3 | 6 / 4 / 0 |
| 10. Evidence | §§3.6–3.7, notebook ch. 11–12, workbook 06, baselines.py and experiments.py. Arms, matching, paired inference and limits | 4 / 2 / 3 | 5 / 4 / 0 |
| 11. Validation | §§3.4.6, 3.6–3.7, notebook ch. 10, 12–13, workbook 04–06, config, benchmark and tests. Oracles, resource limits, records | 4 / 2 / 3 | 4 / 4 / 1 |
| 12. Defense | Objectives, §§3.5–3.7, notebook ch. 13–14 and workbook 07. Tiny pipeline, exhaustive reference, ablations and oral synthesis | 4 / 2 / 3 | 4 / 4 / 1 |
| **Total** | **113 distinct bank IDs** | **48 / 29 / 36** | **59 / 48 / 6** |

## Interactive coverage

The opening figure compares a dense block with two cost-paired alternatives. The matrix tiles are schematic. All nine engines below appear in both the relevant lesson and the playground. They support presets, input validation, backward and forward steps, run, pause, reset and a full trace.

| Lab | Computation and limits |
|---|---|
| Query-head mapping | Original IDs, retained rows, grouped KV indices and counted cost. Structural demonstration only |
| Whole-model budget | Integer ceiling, fixed head, implied block cut, band and tighter margin. The scalar check cannot establish allocation reachability |
| Gram matrix | Two features and three observations, ridge, determinant and inverse |
| Group OBS | One three-feature output row, one- or two-column constrained deletion, separate and joint costs, plain vs repaired error |
| Whitened rank one | Two-by-two Cholesky and dominant singular direction, factor recovery and weighted residual vs ordinary SVD |
| Cost-matched rungs | All positive probe rungs, shared ranks and signed switch gaps |
| Evolution | Four attention genes at a fixed sum of four head steps, one transfer per proposal, optional operator switch and a binary synthetic KL objective. Ties retain the incumbent. Random proposals use the original hybrid base. This illustrates selection and does not emulate the complete Qwen search |
| KL and perplexity | One three-token probability distribution, positive probabilities, both KL directions and one observed label |
| Paired bootstrap | Circular paired resampling of 2–200 supplied differences, up to 10,000 replicates, linear percentile interpolation and a histogram. Synthetic defaults carry no thesis result |

## Differences that matter for a defense

| Topic | What the guide distinguishes |
|---|---|
| Scope | The code locks Qwen2.5-0.5B. Chapter 3 proposes a descriptive 1.5B check. The contract targets 10/20/30%, with 40% conditional. Earlier vault proposals differ. |
| Calibration | Probe 128 windows, separate 16-window diagnostic, three input spaces sharing q statistics with gate/up. Chapter 3 uses 256, its first 16 for diagnostics, and four spaces. The reported layer-23 o exception remains visible. |
| Numerical convention | The contract describes float32 with a float64 fallback and symmetric square-root factors. The inspected operator routines explicitly use float64 solves and put singular values in A. Factor products agree before rounding. The weighted tail identity uses the same damping convention on both sides. |
| Representation | The probe includes a 3,648-channel cap beyond Chapter 3’s 3,360. The older feasibility report uses 512-channel steps. Probe pruning stores some partner tensors as well as output and indices. Query bias entries follow retained rows, despite the chapter’s general dense-bias wording. |
| Pairing | The implementation uses the nearest rank for block pairing and a ≤0.1% block tolerance. The standalone single-matrix floor solves a different constraint. The whole-model integer ceiling always applies. |
| Search | Probe uniform initialization, diagnostic proxy option, within-type transfers, one scoring fidelity and tie replacement differ from Chapter 3’s random starts, additional cross-type move, staged screening and strict improvement rule. Static uniform controls also differ. |
| Evaluation | The probe uses 40 × 512 test windows. Chapter 3 calls for 146 × 2,048 with 298,862 aligned positions. In the inspected `evaluate.py`, KL sums all T logits but is divided by the T−1 label count used for perplexity. Lesson 18 demonstrates the mismatch. Check the intended alignment before interpreting final metrics. |
| Matching and decision | The grid summary’s spread check does not establish the chapter’s 0.05-point per-arm anchor match. The proposed comparison requires paired per-window data, per-seed intervals, both confirmatory controls and sensitivity checks. The guide explains the rule without declaring a winner. |
| Status | HANDOFF’s profile projection and the chapter’s staged timing concern different schedules. The D1 adapter’s approval caveat remains. The full grid, zero-shot results, deployed latency, recovery and optional extensions are not claimed as completed. |

## Verification performed

1. Parsed the assembled JavaScript with Node. Checked 113 unique identifiers and question strings, three distinct choices including the key for every choice item, answer and hint presence, and the distributions above. Independently recomputed all 29 numerical keys. Tested scientific notation, fractions, percentages, grouped thousands, zero denominators and unsupported expressions.
2. Compared JavaScript costs with repository `contract.py` for all attention and MLP probe rungs, including dense references, and all four target conversions. Confirmed integer bands and rank selection.
3. Compared 60 seeded examples with Python/NumPy. Checked damped Gram matrices, OBS retained-column solutions and objective values, Cholesky/SVD singular values, rank-one reconstruction error and tail energy. Independently checked forward and reverse KL, observed-token perplexity and 1,000 circular paired bootstrap replicates against NumPy percentiles.
4. Tested 20 seeds across hybrid, OBS, SVD and random toy modes at 40 generations and 16 proposals per generation. Checked the cost invariant on every child and nonincreasing best fitness.
5. Opened the local file in headless Microsoft Edge with a fresh profile. Exercised roadmap switching, lesson search, theme, size, focus, drawer, keyboard input, reading completion, page reload, all 24 lesson views, seven workbook views, nine labs and their presets, invalid input handling, trace, automatic stepping and pause. Reviewed screenshots. Checked narrow layouts at 375 pixels and the opening page at widths from 320 to 1,366 pixels plus a 1,440-pixel desktop view.
6. Exercised all five practice modes, combined filters, duplicate-free selection, correction of a saved mistake, revising a mock answer, canceling incomplete submission, full-score submission, persisted deadline, accelerated expiry across reload, history and confirmed reset.

Browser testing used Edge on Windows with emulated viewport widths. Other browsers, physical phones and screen readers were not tested. Browser storage is local to the file and profile where permitted. The HTML provides no Python interpreter, checkpoint, external service or network dependency. I did not run the original Python workbook exercises, the full project test suite or new checkpoint experiments. The numerical checks above validate the teaching engines within their declared limits.
