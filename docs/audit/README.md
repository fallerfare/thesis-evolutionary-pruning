# Audits

Working audits, re-audits, decision defenses and remediation reports. Nothing here is normative:
`AGENTS.md` and `docs/vault/CONTRACT.md` are the design contract and `docs/vault/decisions/` is the
decision register. These files record what was checked, when, against which commit or draft, and what
was found — including the findings that were later fixed.

Files keep their original names, so record IDs cited elsewhere (`chapter3_reaudit_2026-12-13.md`,
`sampling_and_evaluation_audit_2026-12-12.md`, …) stay stable. Paths in other documents were repointed
to the folders below.

## Layout

| Folder | Holds |
|---|---|
| `chapter3/` | Audits of the Chapter 3 manuscript drafts, plus the remediation report and its artifacts |
| `methodology/` | Audits and defenses of the design contract: ladders, MAC accounting, operator scope, sampling, seeds, model registry |
| `codebase/` | Code/config/test-vs-methodology audits and their remediation |
| `experiments/` | Validation-experiment audits, experiment readiness, and the probe→claim evidence map |
| `statistics/` | §3.6.5 statistical-methodology audits |
| `probes/` | Probe scripts (`probe_*.py`, `analyze_*.py`) and their outputs in `probes/out/` |

Suggested reading order for someone new: `methodology/methodology_audit_2026-12-10.md` →
`methodology/decision_items_audit_2026-12-13.md` → `chapter3/chapter3_defensibility_audit_2026-12-14.md`
→ `codebase/codebase_alignment_audit_2026-12-14.md` → `experiments/experiment_readiness_report.md`.

## chapter3/ — manuscript audits

| File | Date | Kind | Object | Outcome |
|---|---|---|---|---|
| `chapter3_methodology_audit_2026-12-13.md` | 12-13 | audit | `CSC198_Methodology_v2.docx` vs register | Design sound; the text described a stale state of the pipeline |
| `chapter3_reaudit_2026-12-13.md` | 12-13 | re-audit | same, after F6/C68/C69/C80/B09 | 11 findings resolved, 9 new (1 critical); supersedes the status columns of the audit above |
| `chapter3_audit_after_f7_2026-12-13.md` | 12-13 | re-audit | same, after F7 | Two objects, two states; supersedes the re-audit's status columns |
| `chapter3_v4_audit_2026-12-14.md` | 12-14 | audit | `CSC198_Methodology_v4.docx` / `.pdf` | A1–A12 against the register |
| `chapter3_final_audit_2026-12-14.md` | 12-14 | audit | `CSC198_Chapter3_Working_Final.docx` | Fix 4 findings before submission, decide 3 with the adviser |
| `chapter3_defensibility_audit_2026-12-14.md` | 12-14 | justification audit | `CSC198_Chapter3_Working_Final.docx` | Requires substantial methodological correction (bounded: three fixes, none touches the RQ); W1–W6, C1–C16, H1–H14 |
| `chapter3_remediation_report_2026-12-14.md` | 12-14 | remediation | Responds to the defensibility audit | G1–G5 executed, H1–H14 applied; its own Table 3.9 row count is slightly off (see `docs/thesis/chapter3_revision_log.md`) |
| `chapter3_defensibility_reaudit_2026-12-14.md` | 12-14 | re-audit | `CSC198_Chapter3_Working_Final_v2.docx` | Fixes verified (122 passed / 16 skipped); remaining prose issues R1–R10 |
| `chapter3_final_verification_2026-12-14.md` | 12-14 | verification | `CSC198_Chapter3_Working_Final_v2.docx` | Mandatory-before-freeze list; all items manuscript-only |
| `chapter3_remediation_2026-12-14/` | 12-14 | artifacts | — | Slope probes, replanned matching, staged re-time, VRAM before/after, `chapter_diff.txt` cited by the remediation report |

Supersession chain is about status columns only — each file's findings stand in their own right.

## methodology/ — design-contract audits and defenses

| File | Date | Kind | Subject | Outcome |
|---|---|---|---|---|
| `methodology_audit_2026-12-10.md` | 12-10 | adversarial panel audit | Whole methodology | Found the `gate`/`up` covariance-space bug (C1), missing cross-type budget mutation (C2), underpowered fitness sample (C3), biased local proxy (H1), asymmetric operator completeness (H2); re-derived the MAC constants |
| `multimodel_hardlock_audit.md` | 12-10 | audit | 0.5B-only hardlock | What blocks 1.5B and what would silently produce wrong numbers if the lock were deleted |
| `ladder_granularity_audit_2026-12-11.md` | 12-11 | audit + recommendation | Compression ladder | Absolute ladder numbers had no shared rule; proposed the percentage rule with an architecture-independent level count |
| `sampling_and_evaluation_audit_2026-12-12.md` | 12-12 | audit + recommendation | Calibration / fitness / test sampling | Probes 14–18: the 1 % Frobenius rule cannot fire, 8K fitness resolves one rung only ~80 % of the time, the "whole test split" is a biased 6.8 % prefix |
| `mac_tolerance_defense_2026-12-13.md` | 12-13 | defense | M11 band, C68 pairing, M09/B08 matching | 0.5 pp band defensible as a construction rule only; 0.05 pp margin ≈ 12–31 % of the claimable effect |
| `f7_uniform_and_matching_2026-12-13.md` | 12-13 | decision record | F7 | Decided and frozen: B03, B08, M09, E13, F7; implementation was pending at time of writing |
| `feasibility_band_0p5_defense_2026-12-16.md` | 12-16 | defense + audit | M11 band width (Eq. 3.3) | Supersedes the "declared convention" reading: the width is bracketed to 0.499 < δ < 0.557 pp (repair inset + cross-type residual / staircase spacing), 0.5 pp measured to be the cliff, price 0.011–0.020 KL; two code-docstring and one probe-path defect fixed; §3.2.3 now carries the derivation |
| `decision_items_audit_2026-12-13.md` | 12-13 | audit | Decision register revision 3 | Which items must be decided, specified, or deferred — not "too many open decisions" |
| `seeds_and_reproducibility_audit_2026-12-13.md` | 12-13 | audit | Seed count | What is decided about seeds and what the reproducibility claim implies |
| `mlp_group_granularity_defense_2026-12-14.md` | 12-14 | defense | `contract.MLP_GROUP = 32` | Source and arithmetic behind the channel-group granularity |
| `operator_prior_provenance_audit_2026-12-15.md` | 12-15 | audit | "SVD on attention / prune on MLP" prior | No threat to the design as searched; two sentences require care |
| `evolutionary_search_audit_2026-12-17.md` | 12-17 | audit | Search algorithm, baselines and comparison fairness | S1–S9; the first cross-type move was one-way at 10/20 %, the random arm was a one-step shell, static/search fidelity differed |
| `cross_type_redesign_audit_2026-12-17.md` | 12-17 | audit + integration | Cost-matched cross-type mutation on both geometries | Structural gates pass; production = reference; band rationale changes; fairness fixes; 50-gen pilot run |
| `p_cross_preregistration_2026-12-17.md` | 12-17 | pre-registration | \(p_{\text{cross}}\) selection on the 64K finalist | Four variants, selection and adoption rules frozen before the 9.3 h GPU pilot |
| `p_cross_pilot_results_2026-12-17.md` | 12-17 | result report | 50-generation pilot, 4 variants | `matched_0.30` best matched (0.400413 vs 0.400558); 200-gen A/B not run |
| `p_cross_ab200_results_2026-12-18.md` | 12-18 | result report + decision | 200-generation A/B, `matched_0.30` vs `original_0.30` | **Matched rejected**: +0.017475 nats raw, **+0.008048 at F7-matched cost** (6.7× the 0.0012 margin); retain `one_rung` |
| `mutation_provenance_audit_2026-12-20.md` | 12-20 | source audit | Our three mutations vs EvoPress and DarwinLM (code at pinned commits + local PDFs) | Level switch is the published construction; cross-type move and operator switch are ours. Neither published repo has a cross-type switch: EvoPress depth fixes the attention/MLP split and leaves relaxing it as future work; DarwinLM "never swap[s]" attention/MLP levels and groups by projection name. `08_SEARCH` E12's "EvoPress applies one swap per child" is wrong (1–3, mean 1.56); E03's "same construction" needs the within-group clause |
| `fixed_init_arm_audit_2026-12-20.md` | 12-20 | implications audit | Proposed fixed-operator-initialised hybrid arm (all three mutations, no shared start) | Not a clean contrast against `fixed_operator` (start + switch both differ); **ablation, not a seventh arm**; 3-run 20% ablation ≈9.1–9.4 h vs 9-run arm 27.2–28.1 h (36.9–37.9 h with 1.5B); probe confirms `init: fixed` path and switch activity |
| `initialization_fairness_audit_2026-12-20.md` | 12-20 | audit (static + init-only, no search) | Grid initialization fairness of the five searching arms | Shared rung vector per (target, seed) confirmed on real v4 DB (one repair exception at 20%/seed 2); **code defect**: `adopt_allocation` rewrites operators even when only dense blocks are present, so hybrid/random start ops become the alternate rule; ablation start deterministic and distinct; performance of init protocols is a separate RQ |

## codebase/ — code, config and test audits

| File | Date | Kind | Subject | Outcome |
|---|---|---|---|---|
| `codebase_alignment_audit_2026-12-14.md` | 12-14 | audit | `src/evohybrid/`, `configs/`, `tests/` at `20fb735` | Item-by-item A/P/N/C/U status against the frozen methodology |
| `remediation_report.md` | 12-14 | remediation | Responds to the alignment audit | Code remediated; §3.6.5 statistics excluded by instruction |
| `d1_tolerance_investigation_2026-12-12.md` | 12-12 | investigation | `test_uneven_pruned_equivalence` intermittency | Numerical, not structural: the difference enters in the attention core |

## experiments/ — validation experiments and readiness

| File | Date | Kind | Subject | Outcome |
|---|---|---|---|---|
| `validation_experiments_audit.md` | 12-12 | working audit | Part VI validation experiments | Executes the five proposed experiments (probes 19, 25, 26, …) and records which recommendations the evidence supports |
| `experiment_readiness_report.md` | 12-14 | readiness report | Grid and 49-configuration matrix | READY WITH NON-BLOCKING LIMITATIONS; matrix not launched |
| `probe_experiments_methodology_map_2026-12-15.md` | 12-15 | evidence map | `probes/` | What each probe was for and which Chapter 3 method/claim it supports |

## statistics/

| File | Date | Kind | Subject | Outcome |
|---|---|---|---|---|
| `statistics_365_audit_2026-12-14.md` | 12-14 | audit | §3.6.5 paired evaluation and decision rule | Requires substantial revision of §3.6.5 — not of the design |
| `statistics_365_direction_audit_2026-12-14.md` | 12-14 | direction audit | Follow-up to the above | Which statistical methodology to adopt and how to defend it |

## probes/

Probe scripts and their JSON/text outputs live here unchanged. Scripts were written to be run from the
repository root (`PYTHONPATH=src .venv/Scripts/python.exe docs/audit/probes/<script>.py`); the paths
inside them were repointed to the new document locations, their `out/` paths were not touched.

### Preserved run artefacts for the rejected cross-type mutation

The GPU runs behind `methodology/p_cross_ab200_results_2026-12-18.md` are stored here because
`outputs/` is gitignored and the 200-generation A/B is the evidence for a negative result. They are
byte-identical copies of the files the runner wrote.

| File | What it is |
|---|---|
| `out/p_cross_ab200_2026-12-18.json` | The two-arm 200-generation A/B: full per-generation records, histories, cross-type stats, provenance. `matched_0.30` 0.365472 vs `original_0.30` 0.347997. |
| `out/p_cross_ab200_matching_2026-12-18.json` | F7/B08 matching plan for both arms: anchor, residuals, the 8-move equaliser applied to the matched arm. |
| `out/p_cross_ab200_matching_kl_2026-12-18.json` | The matched-cost re-measurement of the adjusted matched allocation on the 64K finalist (0.356045). |
| `out/p_cross_smoke5_2026-12-18.json` | The five-generation smoke that reproduced the pilot bit-identically before the A/B was launched. |

To reproduce the run: `git checkout crosstype` (the branch carrying the matched implementation),
then `python -m evohybrid.p_cross_selection --arms matched_0.30,original_0.30 --generations 200`.
