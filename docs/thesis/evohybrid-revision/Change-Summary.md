# Change summary and source decisions

## What moved and why

| Earlier location | Revised location | Editorial treatment |
|---|---|---|
| Chapter 2 review and synthesis | Chapter 2 §§2.1–2.5 | Retained the PRISMA corpus, screening and synthesis. Theoretical references do not count as additional included studies. |
| Former Chapter 3 §§3.2, 3.4–3.6: architecture, projection arithmetic, second-order reconstruction, OBS, whitened SVD, evolution, metrics and statistical concepts | Chapter 2 §2.6 | Consolidated the general definitions and mathematical rationale; Chapter 3 explains their use rather than deriving them again. |
| Former §§3.1 and 3.7 | Unnumbered opening and closing material | Research design, setup and framework overview serve all four objectives, as do ethics and limitations. |
| Former §§3.3, 3.2/3.4, 3.5, 3.6 | Chapter 3 §§3.1, 3.2, 3.3, 3.4 | One main numbered section per objective, in dependency order. The chapter retains the controls needed to evaluate the design. |
| Calibration residual and window-length evidence | Appendix 3.A | Preserved the individual comparisons, the failed pair and its consequence. |
| Staged-fitness pilot | Appendix 3.B | Kept pilot agreements and their reference fidelity separate from the production ranking protocol. |
| Geometry-dependent arithmetic, ladder, storage and matching | Appendix 3.C | Detailed calculations support the operational cost convention and constraints stated in Chapter 3. |
| Candidate and model-reconstruction checks | Appendix 3.D | Consolidated verification specifications and evidence. |
| Distributed/runtime engineering and numerical differences | Appendix 3.E | Separated verification evidence from production protocol and from claims about deployed latency. |
| Numerical implementation settings | Appendix 3.F | Consolidated specification, purpose, selection basis and supporting evidence; fixed and untuned choices are not presented as optimal. |
| Resampling, matching sensitivity and methodological diagnostics | Appendix 3.G | Preserved the decision rules in §3.4.5 and placed supporting calculations and sensitivity evidence outside the chapter narrative. |

## Source precedence

- The attached Chapter 2 PDF is the review baseline. The attached Chapter 3 PDF is the supplied comparison baseline; the local `CSC198_Chapter3_External.docx` and pass-11 entry in `chapter3_revision_log.md` supply the later manuscript state. The tracked Chapter 3 DOCX supplies the CSC198 template.
- Accepted rules in `AGENTS.md`, `docs/vault/CONTRACT.md`, and the decision register were cross-checked against `main` (`edcb024`), particularly `algorithm.py`, `staged_run.py`, `experiments.py`, `matching.py`, `database.py`, and the probe configuration. Where historical text conflicts, the later documented decision and corresponding code take precedence. A configured or implemented setting does not establish adviser approval by itself.
- The sibling `distribute-optimized` worktree (`701b105`) supplies additional engineering/validation evidence. Opt-in worker scheduling, chunk experiments and statistical diagnostic work are not assumed to supersede the signed-off protocol.
- The supplied instructions were the governing restructuring plan. Searches of the repository, attachments and local thesis document tree did not locate a separate copy of the earlier plan described in the instructions.

## Items to carry forward

| Item | Treatment |
|---|---|
| Elitism | The inspected production and distributed implementations retain strict improvement beyond `1e-12`; the earlier removal suggestion was not treated as a landed decision. The tolerance is not a statistical or practical materiality threshold. |
| Cross-type move | Retained one rung in each of two block types with band repair and a check that the selected type’s cost changed. The cost-matched mutation remains rejected; this does **not** remove cost matching for experimental comparisons. |
| Margin wording | The feasibility band and the confirmatory matching rule remain distinct. The target is the lower reduction edge of the feasible band, not its numerical midpoint; a nominally symmetric anchor margin is constrained by in-band eligibility. |
| Statistical status | Preserve the chapter’s planned confirmatory pair, within-budget conjunction, cross-budget Holm rule and materiality requirement. Do not equate a bootstrap diagnostic or a study-guide update with ratification of a new test. The decision register records pending adviser ratification for portions of the inferential design and matching amendment. |
| Scope | No deployment-speed, general convergence, or architecture-wide transfer claim. A one-budget, one-seed scale check is descriptive and outside the primary grid. Zero-shot and measured deployment latency are not main-grid outcomes. |
| Original documents | Existing PDFs, masters, review threads and decision/version history remain unchanged. Chapter 1 corrections are in a separate proposal. |
