# Chapter 3 external copy (pass 11) — chapter-vs-register audit and appendix assessment

**Date:** 2026-12-19
**Object audited:** `docs/thesis/CSC198_Chapter3_External.docx` (1,233,373 bytes, md5 `5725386970f3…`,
mtime 2026-12-19 11:14; the pass-11 external copy). Backup `CSC198_Chapter3_External.pre-pass11.docx`,
md5 `78a4e4d2e122…`, 1,235,189 bytes, same 13 tables.
**Register audited against:** `AGENTS.md` (alignment-v2), `docs/vault/CONTRACT.md`, the decision
matrix (`docs/vault/decisions/`), `docs/audit/methodology/p_cross_ab200_results_2026-12-18.md` and
`docs/audit/methodology/cross_type_redesign_audit_2026-12-16.md`, all at `edcb024` (main).
**Supersedes:** nothing; it is the first audit of the external copy as pass 11 (the pass-10 copy was
audited on 2026-12-18, `docs/audit/chapter3/arbitrary_decision_values_audit_2026-12-16.md`).
**Related (not this audit):** the separate editorial packet `docs/thesis/evohybrid-revision/`
(`Chapter3.md` + `Appendices-AD/EG.md`) is assessed here only as an **appendix source** — see §7.
**Reproduction:** three probes archived beside this report, run with the project interpreter:
`docs/audit/probes/probe_chapter3_external_2026-12-19.py`,
`docs/audit/probes/probe_chapter3_external_synthetic_2026-12-19.py`,
`docs/audit/probes/probe_chapter3_external_xref_2026-12-19.py`; outputs in `docs/audit/probes/out/`.

**Proved this session:** docx body extracted with `pandoc` and read whole (721 lines, 192
paragraphs, 13 tables, 4 figures); `probe_chapter3_external` re-derived the Tables 3.2/3.3/3.5 and §3.5/3.6
arithmetic from `evohybrid.contract`; `probe_chapter3_external_synthetic` drove the production
`SearchProblem` on the built v4 database (no GPU); `probe_chapter3_external_xref` checked every
`Section x.y` / `Table` / `Figure` / `Algorithm` pointer against the document's own headings.

**Not checked:** the editorial packet's own Word files (`evohybrid-revision/*.docx` do not exist on
disk — only the markdown sources and `build_documents.py`); Chapters 1, 2 and 4; model-dependent
numbers (fit statistics, runtime per run, VRAM); citation support beyond the register; rendering.

---

## 1. Readiness verdict

| Question | Answer |
|---|---|
| Aligned with the register? | **Yes for the method text** (§3.1–3.4), with **four arithmetic/consistency defects** (F1–F4) a careful panelist will find. |
| Ready for the adviser/pass? | The chapter body is one paragraph away; the **appendix does not exist yet** and is the binding problem (F5–F7). |
| Ready to freeze? | No. The chapter's own §3.5.4 now states a cross-type mutation the code **no longer implements** (F1). |
| First thing to fix | F1 (a false description of the implemented mutation), because it is the one finding where the chapter asserts a method the repository contradicts, and the fix is two sentences. |

**The appendix question you asked, in one line.** An appendix is *fine and normal* for a
methodology chapter, and nothing in CSC198 or the audit trail bars it; but the **seven-appendices
editorial packet** (`evohybrid-revision/`) is overshooting **as a substitute for this chapter** —
it rewrites the chapter around Objectives 1–4 and keeps the method in Chapter 2, which is a whole
re-scoping the chapter does not need and the register has not ratified — and it is **not yet an
appendix of this chapter**: none of Appendices 3.A–3.G exists in any tracked file, the chapter
cites Appendix 3.A and 3.B only, and the packet's section numbers (`3.1.3`, `3.2.6`, `3.2.7`,
`3.3.4`, `3.3.5`, `3.4.3`, `3.4.5`) do not exist in this chapter (F5–F7). The defensible shape is:
**keep this chapter, and add the two appendices it already points to — 3.A (calibration protocol,
the one already drafted as `docs/thesis/appendix3a_calibration_protocol.md`) and 3.B (staged-fitness
pilot)** — and fold any of 3.C–3.G into those or into the chapter text where a sentence needs its
derivation. Details and the per-appendix verdict are in §7.

---

## 2. Findings

| #       | Sev             | Finding                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | Locator                                                                                                                |
| ------- | --------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| **F1**  | **HIGH**        | **§3.5.4, Table 3.7, Figure 3.3, Algorithm 2 step 10 describe a cost-matched k-for-1 cross-type mutation ("k − 2 to k + 2", "never calls band repair", "k is therefore the number of rungs the other type must give up") that `main` does not implement.** `algorithm.py:501-579` `_cross_type_one_rung` is the retained one-rung exchange (one rung up in one type, one rung down in the other, band repair when out of band, rejected if the type's MAC total did not change). The cost-matched variant was evaluated on branch `crosstype` and **rejected** (`p_cross_ab200_results_2026-12-18.md`: +0.017475 raw / +0.008048 matched nats; `algorithm.py:37` "Version 4: the cost-matched cross-type exchange was removed"). `config.py:399` refuses `cross_type != one_rung`. The prose dates from an in-flight draft and was neither edited nor reverted when the A/B landed. It is also internally inconsistent: p. bullet "One block type is raised by one rung and the other is lowered by the number of its rungs whose stored costs match that rung" vs. the retained one-rung exchange the code actually runs. | §3.5.4 ¶2 bullet "Cross-type move"; Table 3.7 row "Cross-type move"; Figure 3.3(c); Algorithm 2 step 10; Table 3.8 row |
| **F2**  | **MEDIUM–HIGH** | **§3.6.2 quotes the wrong configuration count.** "The three constructed conditions are deterministic and therefore run once per budget (9 runs), for 36 compressed configurations plus the dense reference. The scale check adds … four configurations, **40 in total**." 36 + 4 = **40** but 36 already + dense; the right total is 41 configurations (37 on 0.5B + 4 on 1.5B) if the dense reference is counted, or 40 compressed configurations (36 + 4) if it is not — the sentence says "40 in total" after saying "plus the dense reference", so it counts 36 + 4 and silently omits dense from the total. The same sentence says the 1.5B scale check is "three searching runs at roughly nine hours each" (27 h) and the total searching compute is "about 111 hours": 27 × 3.12 = 84.24 h, + 27 = 111.24 h — arithmetic is right; the configuration count is self-inconsistent.                                                                                                                                                                                                                                   | §3.6.2 ¶1                                                                                                              |
| **F3**  | **MEDIUM**      | **§3.6.3 states "an unadjusted arm lands inside [the 0.05-point margin] by chance about one time in ten."** Measured on the built v4 database (0.5B, 20% target): a random feasible allocation lies inside the margin **14 / 600 = 2.3%** of the time (`probe_chapter3_external_synthetic`: `margin_rate_random_feasible`), not 10%. The 10% figure is the ratio of margin width (0.05) to band width (0.50), which is the chance only if the arm's cost is uniform over the band; the repair and the ±1-MAC scope of moves put most starts at the ceiling, so the chance is ~4× smaller. "About one time in ten" overstates by ~4× and the appendix qualifies it with "about". Either quote 2.3% (measured, 0.5B/20%) or write "0.05 of the 0.50-point band, so at most about one in ten" — the current wording reads as a measured fact.                                                                                                                                                                                                                                                                                 | §3.6.3 ¶2; §3.7 Table 3.11 row "Some arm comparisons may be unmatched"                                                 |
| **F4**  | **LOW–MEDIUM**  | **§3.6.5 repeats its own cross-reference inside the sentence:** "…the two confirmatory comparisons this study declares in advance (Section 3.6.5)." — the sentence is *in* §3.6.5. Self-reference to delete or re-point (e.g. "declared in this section"). Also the intro paragraph's §-list repeats "and Section 3.6 the controlled comparison and the statistical analysis, and Section 3.6 the controlled comparison and the statistical analysis" (duplicated clause, `p. intro`), and the header sentence "Section 3.5 specifies the evolutionary search and its optional distributed fitness evaluation" names **§3.5.5**, which is referenced in the chapter (§3.5.5, Table 3.11) but **does not exist as a section** (`probe_chapter3_external_xref`: `section_refs` missing = `["3.5.5"]`; headings stop at §3.5.4). Distributed evaluation is not described anywhere in this chapter, though §3.2.1's "optional distributed fitness evaluation" and Table 3.11's cross-GPU row depend on it.                                                                                                                     | header ¶1; §3.6.5 ¶1; §3.5.5 refs (`§3.5.5` × 3, Table 3.11)                                                           |
| **F5**  | **MEDIUM**      | **The appendix the chapter points to does not exist in tracked files.** §3.1.1 and §3.3.3 cite "Appendix 3.A" and §3.5.3 cites "Appendix 3.B"; neither is in `docs/thesis/` (`appendix3a_calibration_protocol.md` exists but is untracked *working* text, not a docx appendix and not the same content as the packet's 3.A; 3.B nowhere). `probe_chapter3_external_xref`: `appendix_refs = ["A","B"]`, only 2 appendix pointers in the whole chapter. **Either ship 3.A and 3.B as Word appendices in the submitted package, or delete the two pointers and say "measured before the grid" in-text.** A pointer to a non-existent appendix is a panelist's first catch.                                                                                                                                                                                                                                                                                                                                                                                                                                                    | §3.1.1 "How the setup is verified"; §3.3.3 ¶2; §3.5.3 ¶1                                                               |
| **F6**  | **LOW**         | **The chapter's own section numbering and the editorial packet's numbering are two different documents.** The packet's appendices say "supports §§3.1.3, 3.2.3", "3.2.1–3.2.6 and 3.4.3", "3.2.7", "3.3.4", "3.3.5", "3.4.4", "3.4.2" — none of these numbers exists in this chapter (which has 3.1.1, 3.2.1–3.2.3, 3.3.1–3.3.3, 3.4.1–3.4.6, 3.5.1–3.5.4, 3.6.1–3.6.5). If the packets are merged into this chapter, every appendix cross-reference must be re-pointed, and `verify_packet.py` on the packet only checks its own document, not this one.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | `Appendices-AD.md` §3.2.7/3.3.4; `Appendices-EG.md` §3.3.5/3.4.4; `probe_chapter3_external_xref` `packet.*`            |
| **F7**  | **LOW**         | **The prose order of mutations disagrees with the code order when all three fire.** §3.5.4 "Three mutation types are then applied in sequence. First … level switches. A cross-type move and an operator switch are then each attempted with probability 0.3." Code (`mutate`): level switches → cross-type → operator switch — order matches, but `probe_chapter3_external_synthetic` shows when both are forced (`p=1`) both mutations land only 13/300 times, because the operator switch runs on the *child* (after the cross-type move has changed 1–3 genes and an operator). That is consistent with the code but the prose's "before (OBS, 2), after (SVD, 2)" example and Table 3.7's "Operator switch: Input = child chromosome" understate that the switch may act on a gene the cross-type move just raised. Not a defect; a note for the defence Q.                                                                                                                                                                                                                                                           | §3.5.4 ¶1–2; Table 3.7 row 2; synthetic probe `both_mutations_forced`                                                  |
| **F8**  | **LOW**         | **§3.6.4's dense-PPL check number is quoted as "13.08" with no build hash and no protocol qualifier in this copy** (it appears as a gate: "must reproduce its known test perplexity … before any compressed result is read"). The archived dense value is 13.0764 on the rebuilt split (`probe_25`), 146 × 2,048; 13.08 is the rounded 13.0764, so the number is defensible, but "known" is stronger than "measured on this split" — on the rebuilt split the reference was re-measured, not taken from a paper. One clause fixes it.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | §3.6.4 ¶2                                                                                                              |
| **F9**  | **LOW**         | **§3.6.5 quotes the single-comparator power (14%) and not the intersection power (~1.9%).** The past audit's F3 fix added "and about 1.9% for the two-comparator intersection"; this pass's rewrite of §3.6.5 keeps 14% only. The confirmatory claim is the intersection; the sentence "a real effect of two standard errors is detected in all three seeds about 14% of the time" understates the cost ~7×.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | §3.6.5 "Decision rule"                                                                                                 |
| **F10** | **NOTE**        | **§3.5.4 cross-type paragraph and Table 3.8 now describe the *rejected* cost-matched move; §3.5.4's closing sentence "The probability of the cross-type move is 0.30. It is a declared setting, not a claim of optimality …" is the retained-mutation wording, so the same subsection has one paragraph describing the rejected move and another defending the retained one.** It reads as one mutation with two descriptions. F1's fix removes the contradiction.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | §3.5.4 bullets; Table 3.8 row "Cross-type move"                                                                        |

**What is exact (do not fix these):** Table 3.2 geometry and MACs (0.5B 1,835,008 / 13,074,432 /
357,826,560 / 136,134,656 / 493,961,216; 1.5B 5,505,024 / 41,287,680 / 1,310,195,712 / 233,373,696 /
1,543,569,408; 27.56% / 15.12% head share); Table 3.3 block-level implied reductions (13.80 / 27.61 /
41.41 and 11.78 / 23.56 / 35.34); Table 3.5 rungs (Δ = 480 / 896, 7 rungs, deepest keeps 1,504 / 2,688,
30.9% / 30.0%, attention 12 / 10 rungs, 2 kept); the 20% ceiling 395,168,972 and floor 392,699,165;
head-step 0.0232 pp and MLP-step 0.2612 pp; the ladder pairing residual ≤ 6,528 MACs (0.0499% of
MLP block) and the 0.1% admission rule; attention share range 4.25–17.13% vs dense 12.31%; the 2.15 /
1.96 single-block steps for the 0.05-point margin; 2,047 scored positions × 146 = 298,862; 45 + 4 =
49 configurations in the chapter's pre-match count (the "40 in total" is F2's sentence only);
27 × 3.12 h = 84.24 h and 84 + 27 = 111 h; 3.12 h = 11,249 s recorded. All recomputed this session
from `contract.KNOWN_DIMS` (`probe_chapter3_external_2026-12-19.json`).

**Sweep outcome:** the withdrawn-figure classes checked here (0.009-nat resolution, "rank collapse",
"no stability gain from longer windows", "the two splits where the prefix understates KL") are no
longer quoted in this pass-11 external copy; they were removed by pass 11 or earlier passes. Good.

---

## 3. Arithmetic re-derived (the "do not fix these" table)

| Quantity | Chapter value | Recomputed (`probe_chapter3_external`) | Hold? |
|---|---|---|---|
| 0.5B attention / MLP block | 1,835,008 / 13,074,432 | 1,835,008 / 13,074,432 | ✓ |
| 0.5B all layers / head / whole | 357,826,560 / 136,134,656 / 493,961,216 | same; head 27.56% | ✓ |
| 1.5B attention / MLP block | 5,505,024 / 41,287,680 | same | ✓ |
| 1.5B all layers / head / whole | 1,310,195,712 / 233,373,696 / 1,543,569,408 | same; head 15.12% | ✓ |
| Block-level reduction at 10/20/30% (0.5B) | 13.80 / 27.61 / 41.41% | 13.804 / 27.609 / 41.413 | ✓ |
| Block-level reduction at 10/20/30% (1.5B) | 11.78 / 23.56 / 35.34% | 11.781 / 23.562 / 35.344 | ✓ |
| 0.5B MLP Δ, rungs, deepest kept | 480, 7, 1,504 (30.9%) | 480 (9.87%), 7, 1,504 (30.92%) | ✓ |
| 1.5B MLP Δ, rungs, deepest kept | 896, 7, 2,688 (30.0%) | 896 (10.00%), 7, 2,688 (30.0%) | ✓ |
| Attention rungs / kept heads | 12 / 2; 10 / 2 | same | ✓ |
| Head step / MLP step (whole pp, 0.5B) | 0.0232 / 0.2612 | 0.02322 / 0.26120 | ✓ |
| 20% ceiling / floor (0.5B) | 395,168,972 / 392,699,165 | same | ✓ |
| Margin in head steps (0.5B / 1.5B) | 2.15 / 1.96 | 2.1535 / 1.9628 | ✓ |
| Attention share at 20% (0.5B) | 4.25–17.13% (dense 12.31%) | 4.25–17.13% (dense 12.31%) | ✓ |
| MLP pairing residual (0.5B, 1.5B) | ≤ 6,528 / ≤ 0.05% of block | 6,528 MACs = 0.04993% | ✓ |
| 2,047 scored positions × 146 | 298,862 | 298,862 | ✓ |
| 27 runs × 3.12 h; + 27 h | 84 h; 111 h | 84.24 h; 111.24 h | ✓ |
| Envelope (Table 3.5) | 50.57% / 59.56% | manifest `max_whole_reduction`: 0.505688 / 0.595593 → 50.57% / 59.56% | ✓ |

Note on the envelope: my probe's `envelope_max_whole_reduction_pct` used the **pruning** kept
fraction for both types and so returned 51.52% / 60.75% (the "keep 2 heads" cut treated as
2/q_heads on a *dense* attention block that still contains k/v), while the manifest's own
`max_whole_reduction` is 0.505688 for 0.5B and 0.595593 for 1.5B. The chapter's 50.57% / 59.56%
matches the manifest; my figure is the naive arithmetic and is not a finding — the manifest value
is the one the database reports, and the hybrid envelope (cheaper entry where rank rounding makes
SVD cheaper) is 50.5688% as Appendix 3.C says. (Same-quantity, two-denominators trap; no chapter
change.)

---

## 4. Compliance table by contract row

| ID (contract / register) | Contract position | Chapter position | Status | Finding |
|---|---|---|---|---|
| D1 (per-block unit, attention q+o, MLP gate/up/down, k/v never pruned) | `AGENTS.md` Operators; CONTRACT §II | §3.2.1, §3.4.3 | COMPLIANT | — |
| D1 (uneven retained heads, original query→KV map, HF primitives) | `AGENTS.md` Working rules 2 | §3.4.6, §3.4.3 | COMPLIANT | — |
| MAC accounting (linear projections per token, lm_head included, exclusions) | `AGENTS.md` Model/budget | §3.2.2, Table 3.2 | COMPLIANT | — |
| Budgets 10/20/30, no 40%, band 0.5 pp, actual MACs only | `AGENTS.md` Budgets; C69 | §3.2.3, Eq. 3.3 | COMPLIANT | — |
| Ladder rules (Δ = round32(0.10I), 7 rungs, 30% floor, one head/rung, min_kept_heads = kv) | `AGENTS.md` ladder; F6 | §3.4.5, Table 3.5 | COMPLIANT | — |
| OBS (damped 1%, greedy, Eq. 3.5–3.6, group saliency not a sum) | `AGENTS.md` Operators A | §3.4.3 | COMPLIANT | — |
| SVD (whitened, one decomposition, shared rank, A/B split, bf16 factors, float64 decomposition) | `AGENTS.md` Operators B; C52 | §3.4.4, Eq. 3.7 | COMPLIANT | — |
| Pairing rule 0.1% of block, all 19 rungs admitted | C67 / §3.4.5 | §3.4.5 bullet 3 | COMPLIANT | — |
| Three disjoint splits, roles, sizes | `AGENTS.md` Working rule 1; Table 3.4 | §3.3.1, Table 3.4, §3.1.1 | COMPLIANT | — |
| Local errors in-sample, diagnostic only | H1 (audit probe 22/24) | not mentioned (removed pass 9) | COMPLIANT (scope) | — |
| Search: (1+λ), init best-of-3 random, elitism 1e-12 | `AGENTS.md` Search; E10 | §3.5.4, Algorithm 2 | COMPLIANT | — |
| Level switch (raise one, lower another, same type, budget-neutral) | `AGENTS.md` Mutations | §3.5.4 bullet 1 | COMPLIANT | — |
| **Cross-type move** (one rung up/down, band repair absorbs remainder, child kept only if type's MAC total changed — E11 as retained) | `AGENTS.md` Mutations; E11; `algorithm.py:_cross_type_one_rung`; `p_cross_ab200` | §3.5.4 bullet "Cross-type move"; Table 3.7; Fig 3.3(c); Alg 2 step 10 | **CONTRADICTORY** | F1 |
| Operator switch at same rung, p=0.3 | `AGENTS.md` Mutations | §3.5.4 bullet "Operator switch" | COMPLIANT | — |
| Staged fitness (8,192 → 32,768 → 65,536; 4 survivors, 1 finalist; disjoint finalist block) | `AGENTS.md` Search; D05/E14 | §3.5.3, Table 3.4, Table 3.8 | COMPLIANT | — |
| Baselines are restrictions of the same database; random search; no DP allocator | `AGENTS.md` Baselines; C70, B09 | §3.6.1, Table 3.9 | COMPLIANT | — |
| Matching: 0.05 pp from the anchor, ≤24 moves, fitness-blind | F7/B08; `matching.py` | §3.6.3, Eq. 3.10 | COMPLIANT (number), **F3** (the "one in ten" clause) | F3 |
| Statistics: paired window diff, circular block bootstrap b=10, 10,000 resamples, percentile, per-seed, all-seeds conjunction, materiality floor, Holm across budgets | `AGENTS.md`; statistics audit §10–11 | §3.6.5 | PARTIALLY COMPLIANT | F4 (self-ref), F9 (14% vs 1.9%) |
| Metrics: test KL primary, PPL secondary, same positions/context, streamed | `AGENTS.md` Metrics | §3.6.4, §3.3.2 | COMPLIANT | F8 (13.08 wording) |
| Power profile by budget deferred to Chapter 4 | pass 11 | §3.6.2 ¶2 | COMPLIANT (correctly unresolved) | — |
| 1.5B scale check: 20%, one seed, four configs, descriptive | `AGENTS.md` Scale check; S02 | §3.2.1, §3.6.2 | COMPLIANT (number); **F2** (total) | F2 |
| Zero-shot deferred, not used as search objective | `AGENTS.md`; V04 | §3.6.4 | COMPLIANT | — |
| No speed-up claimed; counted MACs ≠ latency | `AGENTS.md` MACs | §3.2.2, §3.7 | COMPLIANT | — |
| Ethics (RA 10173, no participants) | — | §3.7 | COMPLIANT | — |
| Run record fields (config, seed, MACs, allocation, history, tests, code revision) | `AGENTS.md` Reproducibility | §3.5.4 "Run record" | COMPLIANT | — |
| Appendix 3.A, 3.B exist | pass 11 pointers | §3.1.1, §3.3.3, §3.5.3 | **MISSING** (file) | F5 |
| §3.5.5 (distributed evaluation) exists | header + Table 3.11 | referenced, no section | **MISSING** (section) | F4 |

---

## 5. Findings in full (fix shape, both directions)

**F1 — the cross-type mutation described is the rejected one.**
- *Where:* §3.5.4 (bullet "Cross-type move (probability 0.3)" through "Check, then keep or reject" and "Why the two block types are exchanged this way"); Table 3.7 row "Cross-type move"; Figure 3.3(c) caption; Algorithm 2 step 10; Table 3.8 row "Cross-type move".
- *Evidence (code):* `src/evohybrid/algorithm.py:501-562` `_cross_type_one_rung` — raise type A one rung, lower type B one rung; if outside band call `_repair`; accept only if `self.type_macs(child)[raise_type] != self.type_macs(parent)[raise_type]` (lines 547-551). `algorithm.py:576` `_cross_type_swap` calls it; `algorithm.py:37` records "the cost-matched cross-type exchange was removed"; `config.py:399` refuses `cross_type != one_rung`.
- *Evidence (history):* `docs/audit/methodology/p_cross_ab200_results_2026-12-18.md` §2 and §9 — matched arm +0.017475 nats raw / +0.008048 matched, "RETAIN the original `one_rung` mutation".
- *The fix that does not change method:* rewrite the bullet(s) to the retained move: one rung up in one block type, one rung down in the other; residual absorbed by band repair; child kept only if the raised type's net cost changed; the k-for-1 exchange is **not** in the design (one sentence in the "Why" paragraph can name it as tested and rejected, with the 200-generation A/B). Remove "k − 2 to k + 2" and "the general band repair … plays no part". Change Figure 3.3(c) caption (the *figure itself* is the retained three-panel figure? the caption is the text — re-render if the panel (c) art shows k rungs). Algorithm 2 step 10: "move one rung between block types, repair into band, keep only if the split moved".
- *The fix that changes method:* none — the code is right, the prose is stale. **Methodology change: no.**

**F2 — the count in §3.6.2.** "for 36 compressed configurations plus the dense reference. The scale check adds … four configurations, 40 in total." Rewrite as "36 compressed configurations on 0.5B plus 4 on 1.5B, 40 compressed configurations in total (41 including the dense reference)". The 111 h sentence is correct.

**F3 — the "one in ten" clause.** Replace "so an unadjusted arm lands inside it by chance about one time in ten" with either "0.05 of the 0.50-point band, so at most about one in ten" or the measured 2.3% at 0.5B/20% (`probe_chapter3_external_synthetic_2026-12-19.json`, 14/600 random feasible starts). Same clause appears in Table 3.11 row "Some arm comparisons may be unmatched" — fix both. (The direction of the error: the margin is *harder* to hit by chance than the prose says, which strengthens the case for the equaliser; no number needs to change.)

**F4 — self-reference and missing §3.5.5.** §3.6.5: delete "(Section 3.6.5)" or re-point to §3.6.5 by name. Header ¶1: delete the duplicated "and Section 3.6 the controlled comparison and the statistical analysis" clause. If distributed evaluation is to be in this chapter, add a §3.5.5 heading with the material now in `Appendices-EG.md` §3.E (1–2 paragraphs suffice; the rest of 3.E is engineering record); if not, delete "and its optional distributed fitness evaluation" from the header and the cross-GPU row of Table 3.11, and say in §3.5.4's run-record paragraph that the backend is local. The chapter currently promises a section it does not have.

**F5 — appendices 3.A/3.B.** Either add them to `docs/thesis/` as Word appendices in the submission package (3.A is already written as a protocol in `docs/thesis/appendix3a_calibration_protocol.md` — but that file describes the *measurement*; the pass-11 pointer uses it as the *complete measurement protocol*, so the protocol text is the right base; 3.B's pilot content is in `Appendices-AD.md` §3.B), or remove the two pointers and state the pilot in one sentence ("stage sizes were set from a one-rung agreement pilot; at 8,192 tokens 79.8% of one-switch sign decisions agree with the 65,536-token reference"). **Chapter change: text only, no methodology.**

**F6 — appendix numbering** (only if the packet is merged): re-point every "supports Section 3.x.y" in 3.A–3.G to this chapter's own numbers, or drop the supports-lines when the appendix is not shipped.

**F7–F10** are wording notes; apply with the F1 rewrite.

---

## 6. Register rows that lag the chapter

| Register row                            | What the register says                                                                                                                                                                           | What the chapter says                                                                            | Survives                                                                                                                                                                                                                                                                                                 |
| --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `AGENTS.md` mutations (2026-12-12 text) | "cross-type move (one rung up in one block type and one rung down in the other; the band repair absorbs the remainder, and a child is kept only if the type's MAC total actually changed — E11)" | pass-10/11 text carried the rejected cost-matched move                                           | Register is right; chapter stale (F1)                                                                                                                                                                                                                                                                    |
| `CONTRACT.md` §"cross-type move"        | E11 wording as above; `cross_type='one_rung'`                                                                                                                                                    | stale prose                                                                                      | Register right                                                                                                                                                                                                                                                                                           |
| E11 row / search audit S1               | "first cross-type move is one-way at 10/20%" (91–93% of starts)                                                                                                                                  | chapter says "the split is then searched in both directions from any allocation the band admits" | **Chapter overstates**: the 200-gen p_cross control accepted 6 attention / 4 MLP moves but the first move is one-way at 10/20% (S1, probe 20). Fix the "Why" paragraph to the E11 wording the register already carries: "the split moves, but the first move is one-way at 10/20%". Add to F1's rewrite. |
| `p_cross_ab200_results_2026-12-18.md`   | 9/499 attention draws `no_split_move`, 0/451 MLP                                                                                                                                                 | not quoted in chapter                                                                            | OK; a defence Q, not a defect                                                                                                                                                                                                                                                                            |

---

## 7. Appendix assessment (the question you asked)

**Is having an appendix fine?** Yes. CSC198/CHED-style methodology chapters routinely carry
protocol appendices; the audit trail already expects `Appendix 3.A` (pass 11's log names it and
`chapter3_revision_log.md` line 26: "moved to pointers (Chapter 4 / Appendix 3.A)"). A panel reads
an appendix as *supporting protocol*, not as claim- bearing text — which is exactly where
calibration details, the fitness pilot and the ladder derivations belong.

**Is the seven-appendix packet (`docs/thesis/evohybrid-revision/`) defensible?** As *this
chapter's* appendix: **no, not as written**. Three reasons, in order of weight:
1. **It is not an appendix of this chapter — it is a different chapter.** `Chapter3.md` in the
   packet re-numbers the whole chapter around Objectives 1–4 (§3.1 data, §3.2 database, §3.3
   search, §3.4 evaluation) and moves the operator/maths definitions to §2.6. That is a
   methodology re-scoping (section order changes = a declared deviation the contract has, at most,
   a sentence for), not an appendix. Its appendices cite `§3.1.3`, `§3.2.6`, `§3.2.7`, `§3.3.4`,
   `§3.3.5`, `§3.4.2`, `§3.4.3`, `§3.4.4`, `§3.4.5` — none exists in `CSC198_Chapter3_External.docx`.
   (Their own `verify_packet.py` checks the packet's documents against each other, not against
   this chapter; the packet's `.docx` files do not exist on disk, only markdown.)
2. **Volume.** 3.A–3.G total ~10,400 words (5,089 + 5,338) against a ~15,200-word chapter — two
   thirds of another chapter, including engineering benchmarks (3.E), per-parameter justification
   tables (3.F), and a 4-table statistics support appendix (3.G). A panel reads the first appendix;
   it will not read seven, and the ones it skims become questions ("why is the distributed backend
   in an appendix of a 0.5B compression thesis?"). That is the *overshooting* you are asking
   about: **yes, seven appendices overshoot this chapter.**
3. **They contradict the chapter's adopted state in two spots** — `Appendices-AD.md` §3.C says
   "The adopted mutation uses one rung per type and budget-band repair, not a cost-matched
   multi-head exchange" (correct, and the opposite of the chapter's §3.5.4 F1 text), and
   `Appendices-EG.md` §3.G keeps the 1.9%/51-of-2000 synthetic-null findings that the chapter
   dropped. So the packet is *more current than the chapter on the mutation question* and *too
   much* on the rest — merging it wholesale would fix F1 and open F6 everywhere.

**Defensible shape, in order of cost:**
- **Ship 3.A and 3.B.** They are the two appendices the chapter already names; 3.A (calibration
  protocol) exists in two drafts (`docs/thesis/appendix3a_calibration_protocol.md` — protocol
  only, no results, which is what pass 11's "no observed values" rule wants; and `Appendices-AD.md`
  §3.A — protocol **plus** the observed doubling table and the L23 exception; the chapter now says
  the observations are Chapter 4, so the protocol-only version is the right one for 3.A, and the
  observations table belongs in Chapter 4); 3.B (staged-fitness pilot, ~1,000 words) is a fair
  methodology appendix and supports §3.5.3's "pilot measurement" claim. **~6–8 pages.**
- **Fold 3.C's derivations into the chapter text where a number needs its derivation** (band-width
  bracket, the MLP rank-residual bound, the reachable-share enumeration — those are already in
  §3.2.3/§3.4.5 in shorter form; the appendix's tables are the defence backup a panelist can be
  pointed to in a Q&A, not text to ship). 3.D/3.F are tests and settings already summarized in
  §3.4.6/§3.6.3 — keep them as a working document, not an appendix. 3.E is engineering record
  for a backend the chapter does not describe (F4) — dropped or one paragraph in §3.5.4. 3.G is
  the statistics support the chapter's §3.6.5 needs only if a panelist asks how 10,000 resamples
  were chosen; the three numbers are already in §3.6.5.
- **If the department wants the full packet:** accept it as a separate "Supporting Appendices"
  document (as `evohybrid-revision/build_documents.py` already structures it: a separate
  `Supporting-Appendices.docx`), tie it to the chapter by *names* not numbers ("the calibration
  protocol, Appendix 3.A of the supporting appendices"), and do not let its chapter (`Chapter3.md`)
  replace this chapter without the register's sign-off. Then fix F6 there.

**Does the appendix rescue or hurt the chapter?** Neither, if it is 3.A + 3.B and the chapter text
is fixed for F1–F4. It *hurts* if you ship F1's stale mutation description and a pointer to a
non-existent appendix (F5) — those are the two a panelist can check in one minute.

---

## 8. Corrections, ordered

**Chapter text (no new runs):**
1. §3.5.4, Table 3.7, Figure 3.3(c), Algorithm 2 step 10, Table 3.8 — F1 rewrite to the retained one-rung cross-type move (and add the "first move one-way at 10/20%" clause from register E11/S1).
2. §3.6.2 — F2: "40 compressed configurations in total (41 including the dense reference)".
3. §3.6.3 and Table 3.11 — F3: replace "one time in ten" with the measured 2.3% or "at most".
4. §3.6.5 — F4 self-reference; F9 add "and about 1.9% for the two-comparator intersection".
5. Header ¶1 — F4 duplicate clause; F4 decide §3.5.5 (add from 3.E or drop the promise + Table 3.11 cross-GPU row).
6. §3.6.4 — F8: "the dense model's measured test perplexity on this split (13.08 at a 2,048-token context)".
7. Appendices — F5: ship 3.A + 3.B or drop the two pointers.

**Document/package only:**
8. Reconcile `evohybrid-revision/` (F6): if kept, re-point its § refs; if dropped, archive it as working material and keep 3.A/3.B.
9. `docs/thesis/chapter3_revision_log.md` — pass 12 entry for the above (the deliverable is still pass 11).

**Nothing here requires a rebuild or a re-run.** No hash-bearing artefact changes.

---

## 9. Defence questions (the four the appendix invites)

1. *"The cross-type move — is it the one-rung exchange or the cost-matched k-for-1?"* Retained: one-rung, band repair, E11; the k-for-1 was tested on 200 generations and rejected (0.008 nats worse at matched cost). Chapter §3.5.4 must say this (F1).
2. *"Why is Appendix 3.A not in the document?"* It is — after F5. If not: delete the pointer.
3. *"What does Appendix 3.B show — a one-screen agreement study?"* One-switch sign agreement 79.8% at 8,192 tokens, 93.1% at 32,768, against the 65,536-token reference (100% by construction); it sets the screening budget, not a ranking claim, and it is at the 512-context convention, not the production 32×256 screen — state that (3.B says it).
4. *"Why seven appendices for a 32-page chapter?"* The answer the panel will accept: **you don't have seven** — you ship 3.A and 3.B (protocol + pilot), and the rest are working derivations the chapter already states in one line each. If a full packet is kept, it goes as a separate supporting document, not as §"Appendices 3.A–3.G" of the chapter.

---

## 10. Reproducing

```bash
cd C:/Users/joshua/vsjycode/thesis-evolutionary-pruning
./.venv/Scripts/python.exe docs/audit/probes/probe_chapter3_external_2026-12-19.py
./.venv/Scripts/python.exe docs/audit/probes/probe_chapter3_external_synthetic_2026-12-19.py
./.venv/Scripts/python.exe docs/audit/probes/probe_chapter3_external_xref_2026-12-19.py
```

Outputs: `docs/audit/probes/out/probe_chapter3_external_2026-12-19.json`,
`…_synthetic_2026-12-19.json`, `…_xref_2026-12-19.json`. The synthetic probe drives
`SearchProblem` on `outputs/databases/qwen05_probe_v4` (build `1c7c0d02…`) with no model load;
the arithmetic probe reads `evohybrid.contract.KNOWN_DIMS` only.
