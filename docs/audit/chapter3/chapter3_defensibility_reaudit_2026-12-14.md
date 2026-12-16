# Chapter 3 — defensibility RE-audit (v2)

**Date:** 2026-12-14 · **Mode:** audit only — no chapter, code, register or config file was edited.
**Object:** `docs/misc/CSC198_Chapter3_Working_Final_v2.docx` (175 paragraphs, 11 tables including
Algorithms 1–2, 1 inline figure, equations as plain Unicode text: 0 `m:oMath` elements).
**Reference audit:** `docs/audit/chapter3/chapter3_defensibility_audit_2026-12-14.md` (W1–W6, C1–C16,
E.1–E.20, G1–G5, H1–H14, F1–F25) and the author's own
`docs/audit/chapter3/chapter3_remediation_report_2026-12-14.md` (H1–H14 applied, G1–G5 executed).
**Authority order:** `AGENTS.md` / decision register → code (`src/evohybrid/`) and stored artefacts
(`outputs/`, build hash `1c7c0d0286c3…`, built 2026-12-14T03:42Z) → this chapter.

**Method — a delta, not a second full audit.** Every claimed fix was re-verified against the code and
the stored artefacts, not against the remediation report's own status cells; where the report and the
artefact disagree the artefact wins and the row says so. Recomputation probe (new, offline, no GPU,
no model load, archived beside this file):
`docs/audit/probes/probe_ch3_reaudit.py` → `docs/audit/probes/out/probe_ch3_reaudit.{json,txt}`.
Its full output is pasted in §9. `./.venv/Scripts/python.exe -m pytest tests -q` was also run this
session: **122 passed, 16 skipped in 25.9 s**, matching the report's claim.

---

## Verdict

**The chapter remains defensible, and the three critical findings of the reference audit are closed
at the code and text level** — two of them (`W1`, `W3`) still need the adviser signatures the register
says are owed. Nothing that was wrong before is still wrong in the same way: `W1` is fixed by code
plus a re-planned pair that now matches, `W2` by instrumentation whose aggregate identity holds to
5.6 × 10⁻¹⁷, `W3` by renaming the threshold and writing the comparison into the rule.

**One new defect was introduced by the revision**, and it is the kind a panel finds fastest: §3.6.1
justifies demoting the SVD-only search to a supporting arm with a mechanism the project's own database
contradicts — "the MLP ladder cannot be traversed by SVD at these ratios without a rank collapse" —
while every one of the 24 MLP blocks carries an SVD entry at all seven rungs (ranks 682 → 234 of 896,
cost-matched to 0.04993 %). The demotion itself may still be right; the sentence is not, and it is the
sentence that answers "then why is the SVD arm in the matrix at all?".

**Five further items carry a claim the artefacts do not fully support**, all cheap to fix and none of
which touches the research question: the power of the *pair* of confirmatory comparisons is not the
14 % the chapter quotes (it is 1.9 %); the quoted runtime comes from a record that carries no code
revision while the chapter says every record does; the 1.5B run is "roughly nine hours" when the
chapter's own 3.12 h × 3.1249 is 9.76 h; Table 3.9 has 20 rows, not the 21 the report claims; and one
pre-existing pilot sentence about local errors holds only at the shallow rungs.

| Dimension | Reference audit | Now |
|---|---|---|
| Matched-budget comparison executable | **fails** (1 move, 8–9 needed, `unmatched` on both stored arms) | **passes** (K = 24, 8 and 9 moves, both matched) |
| §3.6.5 computable from artefacts | **fails** (no per-window data) | **passes** (146-element vectors in the record; identity verified) |
| Practical-significance threshold | circular, two definitions 5× apart | **single definition**, floor + written comparison; signature owed |
| Calibration gate coverage | 8 of 9 measured, gate/up absent | **11 of 12 measured**, gate/up included, exception named |
| Power of the declared rule | 2 % at 2 SE, unstated | conjunction stated (14 %); **pair still unstated (1.9 %)** |
| Attention pricing asymmetry | unmentioned | stated (30.4 % at 2,048) + limitations row |
| Comparator-justification integrity | absent argument | **argument present but false** (R1) |
| Traceability claim vs artefacts | over-broad | **still over-broad** (33 of 36 records carry no revision; R3) |

---

## §1 Status of the six headline findings

| # | Reference verdict | Status now | Evidence |
|---|---|---|---|
| **W1** matching equaliser | Critical: one single-block move cannot close a residual of 0.25–0.46 pp | **Closed in code and text**; B08/F7 signature owed | `matching.py:52` `MAX_ADJUSTMENT_MOVES = 24`, `:143` `equalise`, `:175/:190` records `max_adjustment_moves`/`adjustments`; replanned stored 0.20 pair: hybrid −0.4608 → **8 moves** → −0.0359 pp, `uniform_prune` −0.2519 → **9 moves** → −0.0430 pp, `matched: true`, all intermediate states inside the band. §3.6.3 (para 117) states K = 24, cost-only ordering, no revisit, unmatched reported, 1-in-10 chance rate — all four verified in code |
| **W2** per-window data | Critical: the estimator has no data | **Closed** | `evaluate.py:46-49` accumulate `window_kl/nll/dense_nll/tokens`, `:106-109` returned; the re-timed record carries 146-element arrays; `mean(window_kl)` = aggregate to 5.6 × 10⁻¹⁷; unit tests pass |
| **W3** circular SEI | Critical: threshold defined as its own margin's price | **Closed as text**, R05 sign-off owed | §3.6.5 (137) names it a **materiality floor** ("detected but not attributable"), states the comparison (seed-mean Δ more negative than −floor) and the three-part ladder; `01_RESEARCH_FORMULATION.md` R05 and `10_EVALUATION.md` V15 restated to the same wording, both still **Proposed** |
| **W4** random control | High: schedule claim false | **Closed** | §3.6.1 (para 110) and Table 3.7 ("Same screening evaluations") now say screening-only selection, one escalation, "not a like-for-like search"; code unchanged because `random_search_staged` already escalated once |
| **W5** power | High: ~2 % at 2 SE, unstated | **Partially closed** — see **R2** | §3.6.5 states the 3-seed conjunction (14 %), "not detected ≠ equivalence"; §3.6.2 adds a power-profile paragraph (paired SE 0.0048, 0.009-nat gap, floors). The **pair** of comparators is still not multiplied in |
| **W6** excluded QKᵀ/AV | High: 30 % of a head's saving uncounted | **Closed** | §3.2.2 (17) states 262,144 vs 114,688 → 30.4 % credited at 2,048 and scopes the effect; Table 3.9 row added. Recomputed: 114,688/(114,688+262,144) = 30.43 %; QKᵀ+AV per head at T = 2,048 is 2·2,048·64 = 262,144 |

## §2 Status of C1–C16

| C | Item | Status | Evidence |
|---|---|---|---|
| C1 | calibration acceptance count | **Closed — by measurement, not by restatement** (stronger than the audit's fix) | probe 19 extended to the gate/up whitening: 12 pairs, **11 pass**, 0.19–2.76 %, exception `L23.o_input` 7.03 %; §3.3.3 and Table 3.1 row 2 both say 11 of 12 with the exception named; the "probe rung" is the probe's actual rung (960 channels = MLP rung 2, 3 heads = attention rung 3, per the probe's own scope note) |
| C2 | prefix clause | **Closed** | "moves perplexity by −3.5 to −4.0 … and KL by 0 to +0.014 nats depending on the allocation"; narration deleted |
| C3 | peak memory in the record | **Closed in code** | `experiments.py:184` writes `peak_memory`; `provenance.py:34` shared helper; `staged_run.py:226` uses it; chapter wording matches |
| C4 | runtime provenance | **Closed** | re-timed on build `1c7c0d02`, `search_hash 6e24924f`: 3.1246 h → 36 × 3.12 = 112.5 h; 1.5B addition and ≈140 h total stated. Residual wording in **R4** |
| C5 | reference list | **Closed** | Künsch (1989) present with journal/volume/pages; Friedman absent from body and list |
| C6 | margin for one geometry | **Closed** | "2.15 … on the 0.5B ladder and 1.96 on the 1.5B ladder" |
| C7 | equations as text | Unchanged — house style | 0 `m:oMath` elements, as in v1; Eq. 3.4 now renders `min-Ŵ ‖WX − ŴX‖_F²` |
| C8 | objective→section order | **Closed** | §3.1 states the build order and names the mapping (objective 2 → §3.3, objective 1 → §3.4) |
| C9 | dangling falsification reference | **Closed** | §3.6.5 declares the negative outcome in advance; no reference to an outside clause |
| C10 | AGENTS vs chapter | **Closed** | `AGENTS.md` now says "best of three random feasible allocations" and states both SVD factor splits |
| C11 | Chapter 1 carry-forward | Out of scope of this object | Chapter 1 not re-read; unchanged by v2 |
| C12 | register B09 | **Closed** | B09 amended: "no chapter text names the arm … the comparator set stays at six" |
| C13 | 0.0015 → 0.0014 | **Closed** | "about 0.0014 nats per token" |
| C14 | rejected-option narration | **Partial** — see **R8** | §3.2.3 and §3.3.2 recast; §3.4.4 still opens "This is not a weakened variant:" (the remediation's keyword scan for "considered/rejected/adopted" cannot see it), and two meta sentences flagged as optional trims survive |
| C15 | 1.5B checkpoint pinning | **Open, unchanged** — see **R9** | `configs/qwen15_probe.json` still has no `revision` key (only `qwen05_probe.json` does), and `qwen15_probe_v4` now exists without one |
| C16 | gate/up compensation | **Closed** | §3.4.3 now says the gate/up rows (MLP) and q rows (attention) are removed without compensation and only the surviving output columns are refit |

## §3 E.1–E.20 that are not already covered above

| E | Item | Status |
|---|---|---|
| E.8 | balanced vs stored SVD split | **Closed** — §3.4.4 states the source's balanced form and the build's storage form; `database.py:159` unchanged and now correctly described; `AGENTS.md` aligned |
| E.13 | "calibration data" → test stream | **Closed** — "on the held-out stream the lag-1 autocorrelation …" |
| E.14 | "exhausted within three windows" | **Closed** — "most of the dependence is captured within three windows"; b = 20 annotated as uninformative |
| E.15 | 80/93/100 % measured on 16/64/128 × 512 | **Closed** — decomposition named in the same sentence, with "the production screening stage reaches the same 8,192 tokens as 32 windows of 256" |
| E.16 | 0.0014 nats | **Closed** |
| E.17 | λ = 16 basis | **Closed** — "EvoPress's lightweight setting (its main configuration uses 64 offspring and it ablates the count, Table 6); fixed here, not tuned" |
| E.18 | falsification | **Closed** (see C9) |
| E.20 | "strongest training-free form" | **Closed** — split into "the truncation is optimal for it, the mask is greedy" |
| E.9/E.10/E.11/E.12 | random, per-window, equaliser, SEI | **Closed** (= W4, W2, W1, W3) |

## §4 Remediation plan G1–G5

`G1.1`–`G1.7` executed (G1.3 signature owed; C1 closed by measurement rather than by the proposed
restatement). `G2.1` partially (R2), `G2.2`–`G2.12` closed. `G3.1`–`G3.6` closed. `G4` partial
(R8). `G5` done — five limitation rows were planned for Table 3.9 and four were added (R5).

---

## §5 New and remaining findings, ranked

IDs are `R*` to keep them clear of the reference audit's W/C/E/G/H/F series.

### R1 — HIGH — the SVD-only demotion is justified by a mechanism the database contradicts

> **§3.6.1, para 106:** "The SVD-only search is supporting rather than confirmatory because the MLP
> ladder cannot be traversed by SVD at these ratios without a rank collapse, so the binding
> single-operator comparator is OBS-only."

The ladder *is* traversable by SVD, at every rung, in every block:

- 24 MLP blocks × 7 rungs = **168 SVD entries**, all present (probe §B);
- SVD rank per MLP rung: 682, 607, 533, 458, 383, 309, **234** of 896 — the deepest rung keeps
  26.1 % of the kept dimension, not a collapse;
- cost match to the prune rung is exact for attention (0 mismatches) and ≤ 0.04993 % of a block for
  the MLP, i.e. inside the 0.1 % gate.

It is also inconsistent with §3.6.2 two paragraphs later, which says the OBS-only and SVD-only
searches "differ from [the hybrid] only by the operator gene".

**Why it matters.** It is the one sentence a panel needs to accept that RQ1's "single-operator"
comparator is OBS-only. As written it is checkable in one query against the manifest and it fails.
The chapter's own §3.4.6 forecloses the obvious replacement evidence: local errors are declared
**not comparable across operators**, so the 1.24–1.66× MLP ratio in `block_errors.json` (probe §C)
cannot be used to rescue the sentence either.

**Fix (either is defensible).**
1. *State what the pair isolates and report the rest in full*: "the confirmatory single-operator
   comparator is the pruning search, because that is the operator family the fixed rule assigns to
   the MLP and because pruning alone can reach every rung of the MLP ladder; the SVD-only search is
   reported in full as a supporting arm." — no mechanism claim, nothing to falsify.
2. *If a quality argument is wanted*, it must be end-to-end: the SVD-only arm is already one of the
   36 grid runs, so the sentence can quote its realized KL at 20 % after the grid, not before.
   Do not cite block errors (in-sample, declared non-comparable) or the word "collapse".

**Blocks:** the defence (one sentence), not the grid.

### R2 — MEDIUM-HIGH — the power quoted is the conjunction's, not the confirmatory sentence's

§3.6.5 (137): "a real effect of two standard errors is detected in all three seeds about 14% of the
time". That is correct for one comparator (0.516³ = 0.137). The claim the thesis will actually write
is "beats **both** confirmatory comparators at a budget", which §3.6.5 itself defines as an
intersection. Independent comparators give 0.137² = **0.019** (probe §J: 0.0189 at 2 SE, 0.12 at
2.5 SE, 0.38 at 3 SE). The chapter therefore overstates the power of its own headline sentence by
~7× at the effect size it says to expect.

**Fix.** One clause in the same sentence: "…about 14 % of the time for one comparator, and about 2 %
for the pair" — plus, if the adviser wants power, the lever is seeds (3 → 5), which is a
`search_hash` event (+12 runs, ≈37 h). This is the residue of `W5`/`G2.1`, not a new problem.

### R3 — MEDIUM — "every record carries the code revision" is true for the grid runner, false for the driver the runtime comes from

§3.5.4 (103): "every record carries the code revision that produced it"; Table 3.9 (row "Reproduction
is 'these commands on this machine'") repeats it as "each run record carries the software versions and
the code revision that produced it, so a result can be traced to the revision that made it". Measured
across all 36 stored result files: **3 carry `provenance.commit`, 33 do not** (probe §I). The grid
runner does write it (`experiments.py:88`, `provenance.py:77`); the experiment-6.1 driver does not,
and the record the chapter's runtime is quoted from (`f61_staged_retimed_t020_s0.json`) is one of the
33 — it also predates the evaluate.py chunking commit, though that fix touched only the test stage, so
the quoted `search_s` is unaffected.

**Fix.** Three lines in `staged_run.py` to attach `provenance.git_state()`, or scope the sentence to
the grid records. The claim exists to licence "comparability across arms is within one commit", which
is exactly the sentence a reviewer checks against a record.

### R4 — LOW-MEDIUM — the 1.5B per-run figure does not follow from the chapter's own 0.5B figure

§3.6.2 (113): "The 1.5B scale check adds three searching runs at roughly nine hours each". With the
chapter's re-timed 3.12 h and the counted-MAC ratio 3.1249, the estimate is **9.76 h** (probe §G).
The total is unaffected — 112.5 + 3 × 9.76 = 141.8 h, still "about 140 hours" — but "nine" comes from
the superseded 3.079 h. Write "about ten hours each", or keep nine and say it is scaled from the
pre-fix timing.

### R5 — LOW — Table 3.9 has 20 rows, not the 21 the remediation report claims

Counted from the docx: 20 limitation rows (21 with the header). The report says "Table 3.9 now
21 rows (4 new, 2 amended)"; the diff of v1 → v2 shows **4 inserted and 2 replaced**, i.e. 16 → 20.
The row the plan wanted and the report counts is the per-window/instrumentation one (W2); since W2
is now fixed in code, its absence is arguably correct — the report's arithmetic is what is wrong.
Decide one way and make them agree: either add the row or correct the report.

### R6 — LOW — the local-error pilot sentence holds only at the shallow rungs

§3.4.6 (70): "the executed number ranks pruning ahead of SVD on attention blocks while model-level KL
ranks SVD ahead". The pilot it refers to (probe 22) has prune winning 23 of 24 attention blocks at
**rung 1** and a 12/12 split at rung 2; on the rebuilt database SVD's executed error is *lower* from
rung 3 onward (19 → 24 of 24 blocks; probe §C). The sentence is a premise for "local errors are not
comparable", so it should be exact: "at the shallow rungs (one to two heads removed) the executed
number ranks pruning ahead of SVD on attention blocks, while at deeper rungs SVD is ahead and
model-level KL ranks SVD ahead" — or simply drop the parenthetical example.

### R7 — LOW — one duplicated sentence and one self-citation

§3.6.3 states "2.15 single-block query-head steps at 0.5B and 1.96 at 1.5B" in two consecutive
paragraphs (117 and 119: once as "so the margin is representable", once as "occupies 0.05 of the
0.50-point band").
§3.6.5 (128) points at itself: "the two confirmatory comparisons this study declares in advance
(Section 3.6.5)".

### R8 — LOW — C14 residue and three internal jargons in prose

- §3.4.4 (60) still opens the defence: "**This is not a weakened variant:** …" — delete the colon and
  the clause, keep the mechanism.
- §3.2.2 (17) "The convention is defined by this study, which is why it is stated in full." and §3.5.4
  (88) "Sampling the initial allocation at random follows Sieberling et al. (2024), and the restart
  count is this study's." — both listed as optional trims by the earlier audit; each is a sentence
  about the author, not the design.
- Field names in prose: §3.6.2 (112) prints "(per_type, init_per_type, attention_share_shift)" and
  §3.3.3 prints "L23.o_input". The register wants those *reported*, not necessarily spelled in the
  chapter; "the attention share at the start and at the end of the search, and its shift" says the
  same thing without a config key.

### R9 — LOW (pre-existing, unchanged) — the 1.5B checkpoint is still unpinned

`configs/qwen05_probe.json:5` pins `060db649…`; `configs/qwen15_probe.json` has no `revision` key.
The scale check now has a built database (`qwen15_probe_v4`) produced from whatever `main` resolved
to. §3.2.1 pins only the primary model, so the chapter is not false; the traceability row is what is
incomplete. Pin the revision before the 1.5B runs, or add "the scale-check checkpoint is pinned to
the same family release" to Table 3.9.

### R10 — LOW — a measured range quoted from a superseded build, and it is a mechanism check

§3.4.5 (para 68) quotes "4.25–17.17 % (dense 12.31 %)" from `probe_20_cross_type_split.json`, which ran on
`qwen05_probe_v2` (build `5f62dc21`) and whose own note calls the steering quantity "summed executed block-output
error from the database (searchability check, not a KL result)". The range transfers — both extremes are
band-limited (attention all dense = 17.17 %, attention fully compressed = 4.25 %), and the v4 ladder
is the same 7/12 rungs — but the chapter should say it is a mechanism check and that the range is a
property of the ladder and the band, not a KL measurement. Otherwise the sentence invites "you
measured the split's reachable range with a diagnostic you elsewhere call non-comparable".

---

## §6 Numbers recomputed this session

| Claim (v2) | Recomputed | Verdict |
|---|---|---|
| Table 3.2 counted MACs, both geometries | 1,835,008 / 13,074,432 / 357,826,560 / 136,134,656 (27.5598 %) / 493,961,216; 1.5B 5,505,024 / 41,287,680 / 1,310,195,712 / 233,373,696 (15.1191 %) / 1,543,569,408 | ✔ |
| Table 3.3 conversions | 13.8045 / 27.6090 / 41.4135 and 11.7812 / 23.5624 / 35.3436 | ✔ |
| Table 3.5 largest reachable reduction 50.57 % | block-level 69.8077 % → **whole-model 50.5688 %** | ✔ (denominator labelled) |
| Table 3.5 rungs, kept floors | 7 MLP rungs (deepest keeps 1,504/4,864), 12 attention rungs (keeps 2 of 14) | ✔ |
| SVD cost match "within 0.05 % of a block" | worst 0.04993 % (L00.mlp rung 3); attention exact | ✔ |
| §3.3.3 calibration: 11 of 12, 0.19–2.76 %, exception 7.03 %, gate/up 0.83–2.76 % | 12 pairs, 11 pass, passing range 0.19–2.76 %, `L23.o_input` 7.03 %, mlp_input 1.68/0.83/2.76 | ✔ |
| §3.3.3 "no affordable sample meets a 1 % threshold" on Frobenius | 128→256 Frobenius drift 1.39–7.66 % (all ≥ 1 %) | ✔ |
| §3.6.2 floors 0.0011 / 0.0020 / 0.0016 nats | 0.001096 / 0.002042 / 0.001576 (slopes 0.02192 / 0.04084 / 0.03152, fitness split, r² 0.80/0.94/0.67) | ✔ |
| §3.6.3 margin 2.15 / 1.96 head steps, 1-in-10 chance | 246,981 / 114,688 = 2.154; 771,785 / 393,216 = 1.963; 0.05/0.50 = 10 % | ✔ |
| §3.6.3 equaliser reaches the margin | 8 moves (−0.0359 pp) and 9 moves (−0.0430 pp), both matched | ✔ |
| §3.6.2 runtime 3.12 h, ≈112 h, ≈140 h | 11,248.6 s = 3.1246 h; 36 × 3.1246 = 112.5 h; 1.5B 9.76 h each; total 141.8 h | ✔ (but R4) |
| §3.6.5 298,862 positions, 2,047 per window | 146 × 2,047 = 298,862 | ✔ |
| §3.2.2 30.4 % of a head's saving credited at 2,048 | 114,688 / 376,832 = 30.43 % | ✔ |
| §3.6.2 45 + 4 = 49 configurations | 4 searching × 3 targets × 3 seeds + 3 × 3 = 45; + 4 at 1.5B = 49 | ✔ |
| §3.6.5 power 14 % at 2 SE | 0.516³ = 0.137 for the conjunction; **0.019 for the pair** | ⚠ R2 |
| §3.5.4 / Table 3.9 "every record carries the code revision" | 3 of 36 stored records | ✘ R3 |
| §3.6.1 "SVD cannot traverse the MLP ladder" | 168/168 SVD entries, ranks 682→234 | ✘ R1 |
| Table 3.9 row count (report: 21) | 20 rows | ⚠ R5 |

## §7 Defence question bank — what moved

`A` = answerable today with evidence · `N` = answerable after the fix named · `X` = not answerable.

| Q | Reference verdict | Now | Note |
|---|---|---|---|
| F1 matching equaliser | X | **A** | 8/9 moves, both matched; §3.6.3 states K = 24 and the 1-in-10 rate |
| F2 per-window KLs | X | **A** | arrays in the record; identity to 5.6e-17 |
| F3 circular SEI | X | **N** | floor named and applied; R05 signature owed; comparison written in |
| F4 calibration coverage | X | **A** | 11/12 measured *including* gate/up — better than the audit's fix |
| F5 power | X | **N** | 14 % + "not detected ≠ equivalence" stated; pair power (R2) missing |
| F6 fixed-rule isolation | A | **A** | §3.6.1 states what the pair can and cannot isolate |
| F7 why SVD-only is supporting | N | **N** | sentence added, but false (**R1**) — worse than absent if quoted |
| F8 search cap / convergence | N | **A** | "the 200-generation cap binds … no claim of convergence" |
| F9 random control budget | X | **A** | screening-only selection, one escalation, "not like-for-like" |
| F10 attention pricing | N | **A** | 30.4 % + scope + limitations row |
| F11 "no detected ≠ no difference" | N | **A** | stated in §3.6.5 |
| F12 two tolerances | A | A | band admits, margin compares |
| F13 λ and 200 generations | A | **A** | lightweight/untuned named in Table 3.6 |
| F14 Poisson(2) | A | A | "declared settings, not tuned … counts reported" |
| F15 greedy mask | A | A | "greedy" everywhere; `optimal` only of the truncation |
| F16 strongest training-free form | A | A | SVD-optimal / OBS-greedy split |
| F17 Eq. 3.7 vs SVD-LLM | A | A | balanced vs storage split stated; AGENTS aligned |
| F18 131k vs 262k calibration tokens | N | **A** | tokens quoted beside sequences |
| F19 is 3 % defensible | A | A | SVD-LLM's own 3 % cited as the bracket |
| F20 why 10/20/30 | A | A | — |
| F21 is the split searched | A | **A** | reachable range quoted (see R10 on its provenance) |
| F22 45 runs / 49 configurations | A | A | recomputed |
| F23 grid duration | A | **A** | 112.5 h + 29 h ≈ 140 h (R4 wording) |
| F24 same windows for both models | A | A | identical checksums |
| F25 "the same 20 %" across models | A | A | Table 3.3 + the qualification sentence |

## §8 What still has to happen

**Signatures (adviser, no work):** B08/F7 multi-move equaliser (a methodology change that is already
in code and re-planned the stored pair); R05 falsification rule + materiality floor (still
*Proposed*); E09 seed count (still *Proposed*).

**Code (minutes):** attach `provenance.git_state()` to the experiment-6.1 driver's payload (R3);
pin the 1.5B checkpoint revision (R9, before any 1.5B run).

**Text (30 minutes total):** R1 (rewrite one sentence — the only one that changes a claim), R2 (add
"and about 2 % for the pair"), R4 (nine → ten, or say what it was scaled from), R5 (row count /
report), R6 (qualify the rung), R7 (delete the duplicate sentence and the self-citation), R8 (drop
"not a weakened variant:" and the two meta sentences; replace field names with their plain
description), R10 (call the reachable range a mechanism check on the pre-rebuild database).

**Not blocking, worth knowing:** the one 200-generation record on disk peaks at 9.30 GB VRAM /
12.70 GB host working set — above the 8 GB figure in Table 3.9 — because it predates the
logits/chunking fix that re-measures at 5.82 GB. The chapter does not claim the limit was met, but the
record it quotes for runtime is the over-limit one; if a panel asks for the record, say so first.

---

## §9 Reproducing the numbers

```bash
./.venv/Scripts/python.exe docs/audit/probes/probe_ch3_reaudit.py \
    --out docs/audit/probes/out/probe_ch3_reaudit.json
```

```
==============================================================================
A  counted-MAC arithmetic and budget conversion (Tables 3.2 / 3.3)
==============================================================================
0.5B: attn 1,835,008 | mlp 13,074,432 | all layers 357,826,560 | head 136,134,656 (27.5598%) | whole 493,961,216
   target 10%  ceiling 444,565,094  block reduction 13.8045%
   target 20%  ceiling 395,168,972  block reduction 27.6090%
   target 30%  ceiling 345,772,851  block reduction 41.4135%
1.5B: attn 5,505,024 | mlp 41,287,680 | all layers 1,310,195,712 | head 233,373,696 (15.1191%) | whole 1,543,569,408
   target 10%  ceiling 1,389,212,467  block reduction 11.7812%
   target 20%  ceiling 1,234,855,526  block reduction 23.5624%
   target 30%  ceiling 1,080,498,585  block reduction 35.3436%

  chapter Table 3.3: 13.80/27.61/41.41 (0.5B), 11.78/23.56/35.34 (1.5B)

==============================================================================
B  ladder as built: rungs, SVD rank, cost match, envelope
==============================================================================
database qwen05_probe_v4  build_hash 1c7c0d0286c3…  status complete
  rungs per block type: {'attention': 12, 'mlp': 7}
  worst prune-vs-SVD mismatch: 0.04993% at ('L00.mlp', 3, 9203712, 9210240)  (chapter: <0.05% MLP, exact attention)
  attention rungs with a nonzero mismatch: 0

  SVD entries on the MLP ladder (block L00.mlp) and across all 24 MLP blocks:
    rung 1: rank  682 of 896 ( 76.1%)  macs 11,784,960
    rung 2: rank  607 of 896 ( 67.7%)  macs 10,488,960
    rung 3: rank  533 of 896 ( 59.5%)  macs 9,210,240
    rung 4: rank  458 of 896 ( 51.1%)  macs 7,914,240
    rung 5: rank  383 of 896 ( 42.7%)  macs 6,618,240
    rung 6: rank  309 of 896 ( 34.5%)  macs 5,339,520
    rung 7: rank  234 of 896 ( 26.1%)  macs 4,043,520
  every MLP block has an SVD entry at every rung: True   smallest SVD rank on the MLP ladder: 26.1% of the kept dimension
  dense blocks 357,826,560 | deepest-rung blocks 108,036,096
  envelope: block-level 69.8077% | whole-model 50.5688% (chapter Table 3.5: 50.57%, a whole-model fraction)

==============================================================================
C  executed block-output error, SVD vs prune, per rung (tests §3.6.1 'rank collapse')
==============================================================================
  sidecar: method executed_block_output_relative_l2  split cov  windows cov[:16]  in_sample True  build 1c7c0d0286c3…

  kind       rung   prune     svd svd/prune  blocks svd better
  mlp           1  0.1349  0.2246      1.66          0/24
  mlp           2  0.2003  0.2863      1.43          0/24
  mlp           3  0.2560  0.3466      1.35          0/24
  mlp           4  0.3081  0.4068      1.32          0/24
  mlp           5  0.3600  0.4672      1.30          0/24
  mlp           6  0.4146  0.5272      1.27          0/24
  mlp           7  0.4737  0.5893      1.24          0/24
  attention     1  0.0628  0.0963      1.53          1/24
  attention     2  0.1014  0.1106      1.09         11/24
  attention     3  0.1348  0.1267      0.94         19/24
  attention     4  0.1706  0.1450      0.85         23/24
  attention     5  0.2043  0.1657      0.81         24/24
  attention     6  0.2375  0.1897      0.80         24/24
  attention     7  0.2730  0.2174      0.80         24/24
  attention     8  0.3096  0.2503      0.81         24/24
  attention     9  0.3506  0.2899      0.83         24/24
  attention    10  0.3993  0.3395      0.85         23/24
  attention    11  0.4572  0.4026      0.88         22/24
  attention    12  0.5444  0.4856      0.89         22/24

  probe 22 (pilot, build 5f62dc2100d2…), rung 1 executed wins: attention prune 23/24, mlp prune 24/24
  probe 22 rung 3 executed wins: attention prune 4/24, svd 20/24

==============================================================================
D  calibration acceptance recount (probe 19, gate/up extended)
==============================================================================
  scope: layers 0/11/23 and the four input spaces: intermediate (down_proj), mlp_input (gate/up, whitened once), layer_input (q) and o_input (o). The gate/up residual wa…

  space                 rank   res@128   res@256  change   frob  pass
  L00.intermediate       607   0.16512   0.16736   1.34%  6.05%  True
  L00.mlp_input          607   0.13815   0.14051   1.68%  1.81%  True
  L00.layer_input        352   0.00513   0.00514   0.31%  1.39%  True
  L00.o_input            352   0.02135   0.02153   0.83%  2.13%  True
  L11.intermediate       607   0.20269   0.20378   0.54%  7.66%  True
  L11.mlp_input          607   0.11788   0.11886   0.83%  3.72%  True
  L11.layer_input        352   0.05164   0.05174   0.19%  3.71%  True
  L11.o_input            352   0.08403   0.08496   1.10%  6.58%  True
  L23.intermediate       607   0.08224   0.08420   2.33%  2.97%  True
  L23.mlp_input          607   0.10334   0.10627   2.76%  5.97%  True
  L23.layer_input        352   0.07493   0.07575   1.09%  3.98%  True
  L23.o_input            352   0.06439   0.06927   7.03%  6.92% False

  measured pairs 12 | pass 11 | passing range 0.19-2.76% | exceptions ['L23.o_input']
  MLP-input spaces [1.68, 0.83, 2.76] | Frobenius 128->256 1.39-7.66% (all >= 1%)
  chapter: 11 of 12, 0.19-2.76%, L23.o_input 7.03%, mlp_input 0.83-2.76%

==============================================================================
E  materiality floors (KL-vs-MAC slope, fitness split, per budget)
==============================================================================
   target  slope KL/pp     r2  floor 0.05pp  band 0.50pp
      10%      0.02192  0.801      0.001096      0.01096
      20%      0.04084  0.942      0.002042      0.02042
      30%      0.03152  0.668      0.001576      0.01576
  chapter §3.6.2: floors 0.0011 / 0.0020 / 0.0016 nats

==============================================================================
F  matching: replanned stored 0.20 pair, bounded equaliser
==============================================================================
  build 1c7c0d0286c3…  margin 0.0005 (0.05 pp)
  hybrid         residual -0.4608 pp -> 8 moves -> adjusted -0.0359 pp  holds=True
  uniform_prune  residual -0.2519 pp -> 9 moves -> adjusted -0.0430 pp  holds=True
  pair t=0.2: a=9 moves, b=8 moves, matched=True, claim_allowed=True
  recorded per plan: adjustments=8 n_moves=8 max_adjustment_moves=24

==============================================================================
G  runtime arithmetic (re-timed 200-generation staged run)
==============================================================================
  record build 1c7c0d0286c3… search_hash 6e24924f… generations 200 evals 4200
  search_s 11248.6 s = 3.1246 h   median eval 0.934 s
  36 searching runs x 3.12 h = 112.5 h  (chapter: ~112 h)
  1.5B per-run estimate = 3.12 x 3.1249 = 9.76 h  (chapter: 'roughly nine hours each')
  total = 141.8 h  (chapter: about 140 h)
  test KL 0.35077  PPL 18.075  dense PPL 13.076  windows 146  tokens 298862
  peak VRAM 9.30 GB alloc / 10.04 reserved; host working set 12.70 GB

==============================================================================
H  per-window vectors: present, and their mean equals the aggregate
==============================================================================
  arrays: window_kl=146, window_nll=146, window_dense_nll=146, window_tokens=146
  mean(window_kl) 0.350771478150  aggregate kl 0.350771478150  abs diff 5.55e-17
  mean(window_nll) 2.89452674  log(ppl) 2.89452674

==============================================================================
I  record provenance: does every record carry a code revision?
==============================================================================
  result files 36 | with provenance.commit 3 | without 33
  with: ['outputs/results/smoke_v4/hybrid_t0.20_s0.json', 'outputs/results/smoke_v4/summary.json', 'outputs/results/smoke_v4/uniform_prune_t0.20_s0.json']
  the re-timed record the runtime is quoted from: has NO commit field

==============================================================================
J  power of the declared decision rule (2-SE effect, conjunction x intersection)
==============================================================================
  Delta/SE  1.0 | per seed 0.169 | all three seeds 0.005 | x both comparators 0.0000
  Delta/SE  1.5 | per seed 0.323 | all three seeds 0.034 | x both comparators 0.0011
  Delta/SE  2.0 | per seed 0.516 | all three seeds 0.137 | x both comparators 0.0189
  Delta/SE  2.5 | per seed 0.705 | all three seeds 0.351 | x both comparators 0.1232
  Delta/SE  3.0 | per seed 0.851 | all three seeds 0.616 | x both comparators 0.3794
  Delta/SE  3.5 | per seed 0.938 | all three seeds 0.826 | x both comparators 0.6821
  Delta/SE  4.0 | per seed 0.979 | all three seeds 0.939 | x both comparators 0.8822

  chapter §3.6.5 states the 2-SE conjunction (0.14) only; the confirmatory sentence is
  'beats both comparators', whose power at 2 SE is the last column (~0.02).

wrote C:\Users\joshua\vsjycode\thesis-evolutionary-pruning\docs\audit\probes\out\probe_ch3_reaudit.json
```

---

## §10 What this audit did not do

- No chapter, code, register, config or database file was modified. New files: this document and
  `docs/audit/probes/probe_ch3_reaudit.py` (+ `.json`, `.txt` output).
- No model was loaded and no GPU was used: every number is arithmetic over stored artefacts at build
  hash `1c7c0d0286c3…`. The `pytest` run is the only execution beyond the probe.
- The reference audit's literature-provenance table was not re-checked; no new citation was added or
  removed, and the two citation defects it found are closed.
- Chapter 1 and the register's status cells were not audited beyond the rows that carry §3.6.5's
  claims (R05, V15, B08, B09, E08).
- The pre-rebuild database (`qwen05_probe_v2`) no longer exists on disk, so "the ladder is unchanged
  between builds" is asserted from the config rules and the v4 manifest, not by diffing two manifests.
