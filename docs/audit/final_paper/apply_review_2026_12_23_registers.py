"""Apply the register-side decisions of Thesis_Review_2026-12-23 (2026-12-23).

Edits the vault decision register, CONTRACT.md and the revision-packet appendix
note for D1.2, D3.1/D3.3, D18.1 (with E09), D19.1, D21.1, D24.1, A07/D2.1.
Plain-text replacements; every replacement asserts that it matched exactly once.
"""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def _newline(p: Path) -> str:
    raw = p.read_bytes()
    return "\r\n" if b"\r\n" in raw else ""


def rep(rel: str, old: str, new: str, n: int = 1) -> None:
    p = REPO / rel
    nl = _newline(p)
    text = p.read_text(encoding="utf-8")
    got = text.count(old)
    if got == 0 and text.count(new) >= 1:
        print(f"  (already applied) {rel}: {old[:60]!r}")
        return
    assert got == n, f"{rel}: expected {n} hit(s), found {got} for {old[:90]!r}"
    p.write_text(text.replace(old, new), encoding="utf-8", newline=nl)


def append_log(rel: str, row: str) -> None:
    p = REPO / rel
    nl = _newline(p)
    text = p.read_text(encoding="utf-8")
    if not text.endswith("\n"):
        text += "\n"
    p.write_text(text + row.rstrip() + "\n", encoding="utf-8", newline=nl)


# --------------------------------------------------------------------------
# D18.1 (+ E09): 54 searches / 60 compressed configurations / 64 both models
# --------------------------------------------------------------------------
B11 = "docs/vault/decisions/decision_matrix/11_BASELINES_AND_STATISTICS.md"
rep(B11, "(9 of the 51 runs at 0.5B)", "(9 of the 54 searches at 0.5B)")
rep(B11, "is not one of the 36 evolutionary runs", "is not one of the 45 evolutionary searches")
rep(B11,
    "3 seeds for the four evolutionary arms (hybrid, prune-only, SVD-only, fixed-operator/fixed-rule) "
    "and for the random-search control, 1 for the two static uniform arms → **51 runs** = 4×3×3 "
    "(36 evolutionary) + 1×3×3 (9 random control) + 2×3×1 (6 static) at three targets.",
    "3 seeds for the five evolutionary arms (hybrid, prune-only, SVD-only, fixed-operator/fixed-rule, and "
    "the hybrid-with-fixed-rule-initialization arm `hybrid_fixed_init`) and for the random-search control, "
    "1 for the two static uniform arms → **54 searches** = 5×3×3 (45 evolutionary) + 1×3×3 (9 random "
    "control) at three targets, plus 2×3×1 (6 static constructions) ⇒ **60 compressed configurations** at "
    "0.5B (updated 2026-12-23, D18.1).")
rep(B11,
    "State **51** (or equalise the static arms: +2×3×2 = 12 runs → **63**, unchanged from the old convention);",
    "State **54** (or equalise the static arms: +2×3×2 = 12 runs → **66**, unchanged from the old convention);")
rep(B11,
    "The fixed-rule arm is now one of the four evolutionary arms (36 runs); random is a separate "
    "non-evolutionary control (9 runs); the static side is the uniform pair (6 runs) | **Decided** "
    "(the count; the 63-run equalisation stays Proposed);",
    "The fixed-rule arm is now one of the five evolutionary arms (45 searches, including the 9 "
    "`hybrid_fixed_init` runs); random is a separate non-evolutionary control (9 searches); the static side "
    "is the uniform pair (6 constructions) | **Decided** (the count; the 66-run equalisation stays Proposed; "
    "recounted 2026-12-23, D18.1);")
rep(B11,
    "Runtime estimate: the **measured** 200-generation staged run is 3.08 h, i.e. ~111 h for the 36 "
    "evolutionary runs (2026-12-14, `f61_staged_t020_s0.json`); the 9 random-control runs use the same "
    "screening budget and are not separately profiled; the old 45-run count predates B04. The 1.5B scale "
    "check adds 4 evolutionary configurations at 20 %, one seed (hybrid, OBS-only, SVD-only, fixed-rule "
    "searched): 51 + 4 = **55** compressed configurations across both models |",
    "Runtime estimate: the **measured** 200-generation staged run is 3.08 h, i.e. ~139 h for the 45 "
    "evolutionary searches (2026-12-14, `f61_staged_t020_s0.json`), or about 163 GPU-hours for all 54 "
    "searches if random search takes about 3 h (Section 3.4.5); the 9 random-control runs use the same "
    "screening budget and are not separately profiled; the old 45-run/51-run counts predate B04 and the "
    "2026-12-23 recount. The 1.5B scale check adds 4 configurations at 20 %, one seed (hybrid, OBS-only, "
    "SVD-only, fixed-rule searched): 60 + 4 = **64** compressed configurations across both models |")
rep(B11,
    "| Hybrid search | searched | searched | (1+λ) | 3 | the thesis arm |",
    "| Hybrid search | searched | searched | (1+λ) | 3 | the thesis arm |\n"
    "| Hybrid search, fixed-rule initialisation | fixed at start, then searched | searched | (1+λ) | 3 | "
    "sensitivity to initialization (Section 3.5.5; A07) |")
rep(B11,
    "**Runs per target:** 4 evolutionary arms × 3 seeds (12) + 1 random control × 3 seeds (3) + 2 static "
    "arms × 1 seed (2) = **17**;\nthree targets ⇒ **51** = 36 evolutionary + 9 random control + 6 static "
    "for 0.5B. Equalising the static arms\nto 3 seeds gives 63. The 1.5B scale check is the four "
    "configurations of\nS02 at one seed — hybrid, both single-operator searches and the fixed rule (now "
    "searched) — so the grid is\n**51 + 4 = 55** configurations (the 21-run / 66-configuration line was "
    "the pre-S02 matrix and is withdrawn;\nthe previous 45 + 4 = 49 predates B04's 2026-12-20 change)\n"
    "(`chapter3_methodology_audit_2026-12-13` E09 row; `seeds_and_reproducibility_audit_2026-12-13` §6).",
    "**Searches per target:** 5 evolutionary arms × 3 seeds (15) + 1 random control × 3 seeds (3) = **18**;\n"
    "three targets ⇒ **54 searches** = 45 evolutionary + 9 random control, plus 2 static constructions × "
    "3 targets = 6\n⇒ **60 compressed configurations** for 0.5B. Equalising the static arms to 3 seeds "
    "gives 66. The\n1.5B scale check is the four configurations of S02 at 20 %, one seed — hybrid, "
    "OBS-only, SVD-only and the\nfixed rule (searched) — so the grid is **60 + 4 = 64** configurations "
    "across both models (updated\n2026-12-23, D18.1; the 21-run / 66-configuration line was the pre-S02 "
    "matrix, 45 + 4 = 49 predates B04's\n2026-12-20 change, and 51 + 4 = 55 predates the "
    "`hybrid_fixed_init` arm)\n(`chapter3_methodology_audit_2026-12-13` E09 row; "
    "`seeds_and_reproducibility_audit_2026-12-13` §6).")
append_log(B11,
    "| 2026-12-23 | **D18.1 adopted (N1): counts recounted to 54 searches / 60 compressed configurations "
    "at 0.5B** (5 evolutionary arms × 3 seeds × 3 targets = 45, including the 9 `hybrid_fixed_init` runs, "
    "+ 9 random searches + 6 static constructions); 64 configurations across both models with the four "
    "1.5B scale-check configurations. B06's share restated as 9 of 54; arm table gains the fixed-rule "
    "initialisation row | `Thesis_Review_2026-12-23` N1/F10; Section 3.5.2; `experiments.py` "
    "(`EVOLUTIONARY`, `ABLATION`, `SEARCHING`, `STATIC`) |")

E08 = "docs/vault/decisions/decision_matrix/08_SEARCH.md"
rep(E08,
    "after B04 (2026-12-20) the grid is **51 runs** = 4 evolutionary arms × 3 targets × 3 seeds (36) + 1 "
    "random control × 3 targets × 3 seeds (9) + 2 static uniform arms × 3 targets × 1 seed (6); equalising "
    "the static arms gives 63",
    "after B04 (2026-12-20) and the 2026-12-23 recount (D18.1) the grid is **54 searches** = 5 "
    "evolutionary arms (including `hybrid_fixed_init`) × 3 targets × 3 seeds (45) + 1 random control × 3 "
    "targets × 3 seeds (9), plus 2 static uniform arms × 3 targets × 1 seed (6) = **60 compressed "
    "configurations**; equalising the static arms gives 66; with the four 1.5B scale-check configurations "
    "the total is 64 across both models")
append_log(E08,
    "| 2026-12-23 | **E09 count recounted (D18.1)**: 51 → **54 searches** (45 evolutionary incl. "
    "`hybrid_fixed_init`, 9 random), 6 static constructions, 60 compressed configurations at 0.5B, 64 "
    "across both models. The three-seed count itself is unchanged | `Thesis_Review_2026-12-23` N1; "
    "`11_BASELINES_AND_STATISTICS` B10 |")

# --------------------------------------------------------------------------
# D3.1: SVD-only enters the confirmatory family; nine component p-values
# --------------------------------------------------------------------------
R01 = "docs/vault/decisions/decision_matrix/01_RESEARCH_FORMULATION.md"
rep(R01,
    "the confirmatory comparisons are the fixed attention-SVD/MLP-OBS rule — searched levels with the "
    "operators pinned (B04, 2026-12-20) — and the OBS-only (prune-only) search, at matched realised MACs.",
    "the confirmatory comparisons are the fixed attention-SVD/MLP-OBS rule — searched levels with the "
    "operators pinned (B04, 2026-12-20) — the OBS-only (prune-only) search and the SVD-only search, at "
    "matched realised MACs (D3.1, 2026-12-23: SVD-only enters the same confirmatory rule).")
rep(R01, "The RQ is answered negatively if no budget yields a win against **both**.",
         "The RQ is answered negatively if no budget yields a win against **all three**.")
rep(R01,
    "No correction within a budget (the claim is an intersection); a sentence spanning budgets carries "
    "Holm across 10/20/30 %",
    "The budget p-value is the largest of the **nine** component p-values (three rivals × three seeds); no "
    "correction within a budget (the claim is an intersection); a sentence spanning budgets carries Holm "
    "across 10/20/30 %")
rep(R01,
    "| Proposed | Nothing technical; it is a commitment that must appear in Ch. 3 |",
    "| **Proposed** (adviser sign-off owed; D3.1 adopted by the user 2026-12-23) | Nothing technical; it is "
    "a commitment that must appear in Ch. 3 |")
append_log(R01,
    "| 2026-12-23 | **R05 confirmatory family extended (D3.1)**: SVD-only search enters the same "
    "confirmatory rule, so a budget supports the RQ1 claim only if the hybrid beats fixed-rule, OBS-only "
    "and SVD-only search; the budget p-value is the largest of the nine component p-values (3 rivals × 3 "
    "seeds); 27 confirmatory pairs and 45 supporting pairs, 72 total. Status stays **Proposed** — adviser "
    "sign-off owed | `Thesis_Review_2026-12-23` F3; `Thesis_Review_2026-12-23_resolution_plan` D3.1–D3.2 |")

# --------------------------------------------------------------------------
# D19.1: C48 biases
# --------------------------------------------------------------------------
O04 = "docs/vault/decisions/decision_matrix/04_OPERATOR_OBS.md"
rep(O04,
    "| C48 | Biases | Not pruned and not compensated; biases stay dense | Keep, and list it as a "
    "limitation | OWN | The counted MACs exclude bias adds (M04); leaving them dense keeps the accounting "
    "and the executed graph consistent. Consequence: a small, un-modelled error term, identical for both "
    "operators | Proposed | — |",
    "| C48 | Biases | Not pruned and not compensated; biases stay dense | Biases on the kept projections "
    "stay dense; the bias entries of removed query rows are deleted with the rows (no separate "
    "compensation; not counted in MACs) | OWN | The counted MACs exclude bias adds (M04); leaving kept "
    "biases dense keeps the accounting and the executed graph consistent, while a removed query head's "
    "rows disappear together with their bias entries (Ch. 2, head removal). Consequence: a small, "
    "un-modelled error term, identical for both operators | Decided (2026-12-23, D19.1) | — |")
append_log(O04,
    "| 2026-12-23 | **C48 aligned to the paper (D19.1)**: biases on kept projections stay dense; the bias "
    "entries of removed query rows are deleted with the rows; no separate compensation and no MAC cost "
    "for biases | `Thesis_Review_2026-12-23` N9 |")

# --------------------------------------------------------------------------
# D21.1: two-task subset (ARC-Easy + PIQA); D24.1: V14 studentized interval
# --------------------------------------------------------------------------
E10 = "docs/vault/decisions/decision_matrix/10_EVALUATION.md"
rep(E10,
    "| V05 | Benchmark subset | ARC-Easy, ARC-Challenge, PIQA, HellaSwag, WinoGrande (MMLU optional) | Keep: "
    "the approved subset (2026-12-13); execution deferred to post-freeze | **LIT-B** | The five-task subset "
    "is the de-facto standard in this literature (ASVD, SVD-LLM, EvoPress all report a superset or subset "
    "of it); MMLU is optional because 0.5B models are near chance on it | **Decided (adviser-approved "
    "2026-12-13; execution post-freeze)** | Scope; effort (harness + runtime) |",
    "| V05 | Benchmark subset | ARC-Easy, ARC-Challenge, PIQA, HellaSwag, WinoGrande (MMLU optional); the "
    "paper grid (§3.5.4) runs the two-task subset ARC-Easy and PIQA | Keep the approved subset; the grid's "
    "two-task subset (61 models × 2 = 122 model–task evaluations) is recorded as adopted 2026-12-23 "
    "(D21.1), with ARC-Challenge, HellaSwag and WinoGrande deferred; execution deferred to post-freeze | "
    "**LIT-B** | The five-task subset is the de-facto standard in this literature (ASVD, SVD-LLM, EvoPress "
    "all report a superset or subset of it); MMLU is optional because 0.5B models are near chance on it | "
    "**Decided (adviser-approved 2026-12-13; two-task grid subset recorded 2026-12-23, D21.1; execution "
    "post-freeze)** | Scope; effort (harness + runtime) |")
rep(E10,
    "Make it the **only** interval reported for arm comparisons, and specify it as a **circular paired "
    "moving-block bootstrap** — block length 10 consecutive windows, 10,000 resamples, percentile 95 %, "
    "bootstrap seed recorded, sensitivity at block lengths 5 and 10 (Ch. 3 §3.6.5, 2026-12-14); a length of "
    "20 leaves only seven circular blocks on 146 windows, so it is not informative;",
    "Make it the **only** interval reported for arm comparisons, and specify it as a **circular paired "
    "moving-block bootstrap with a studentized nominal 95 % interval** — block length 10 consecutive "
    "windows, 10,000 resamples, Bartlett span 20 (lags 1–19), bootstrap seed recorded, sensitivity at block "
    "length 5 (Ch. 3 §3.6.1, 2026-12-23; D24.1); a block length of 20 leaves only seven circular blocks on "
    "146 windows (six on the 128-window validation stream), so it is not informative; the 5-window "
    "sensitivity is the only companion reported;")
append_log(E10,
    "| 2026-12-23 | **V05 two-task grid subset recorded (D21.1)**: ARC-Easy + PIQA = 122 model–task "
    "evaluations; ARC-Challenge, HellaSwag, WinoGrande deferred. **V14 corrected to the studentized "
    "interval (D24.1)**: circular paired moving-block bootstrap, 10-window blocks, 10,000 resamples, "
    "Bartlett span 20, nominal 95 % studentized interval, sensitivity at block length 5 | "
    "`Thesis_Review_2026-12-23` Section 9 A9/V14; `docs/vault/CONTRACT.md` V05/V06 |")

# --------------------------------------------------------------------------
# D1.2: confirmatory stream = WikiText-2 validation split
# --------------------------------------------------------------------------
D09 = "docs/vault/decisions/decision_matrix/09_DATA_SPLITS_AND_SAMPLING.md"
rep(D09,
    "| D06 | Final test data                       | WikiText-2 *test* stream, untouched by build and "
    "search",
    "| D06 | Final test data                       | WikiText-2 *test* stream, untouched by build and "
    "search (the split builder still draws the test split from it)")
rep(D09,
    "| Keep the stream; replace the subset (V13)                                                                                                    |",
    "| **Confirmatory stream = WikiText-2 validation split (2026-12-23, D1.2 = B)**: 262,337 tokens → 128 "
    "windows × 2,048 tokens (193 unused), 128 × 2,047 = 262,016 scored positions; dense PPL 13.637 at "
    "2,048. The old test stream becomes exploratory (one-seed pilot scores only; disclosed in §3.2.1 and "
    "Appendix 3.G). The 128-window length must re-run the Appendix 3.G simulations |")
append_log(D09,
    "| 2026-12-23 | **D06 changed (D1.2 = B): the confirmatory test stream moves to the WikiText-2 "
    "validation split**; the old test stream becomes exploratory and carries only the one-seed pilot "
    "scores disclosed in §3.2.1. Measured on the validation stream: 262,337 tokens, 128 windows × 2,048 "
    "(193 unused), 262,016 scored positions, dense PPL 13.637 (256/512/1,024/2,048 contexts: 22.262 / "
    "17.946 / 15.288 / 13.637) | `docs/audit/probes/probe_validation_split_2026-12-23.py` and its JSON; "
    "`Thesis_Review_2026-12-23` F1 |")

C = "docs/vault/CONTRACT.md"
rep(C,
    "**Approved 2026-12-13 (V05, V06).** ARC-Easy, ARC-Challenge, PIQA, HellaSwag and WinoGrande (MMLU\n"
    "optional), run through `lm-evaluation-harness` under one prompt template for dense and compressed models.\n"
    "Execution is deferred to after the methodology freeze so it cannot delay the grid; the harness is not yet\n"
    "a project dependency, so the approval authorises work, not a result.",
    "**Approved 2026-12-13 (V05, V06).** ARC-Easy, ARC-Challenge, PIQA, HellaSwag and WinoGrande (MMLU\n"
    "optional), run through `lm-evaluation-harness` under one prompt template for dense and compressed models.\n"
    "Execution is deferred to after the methodology freeze so it cannot delay the grid; the harness is not yet\n"
    "a project dependency, so the approval authorises work, not a result.\n\n"
    "**Updated 2026-12-23 (D21.1).** The grid in Chapter 3 runs the two-task subset **ARC-Easy and PIQA**\n"
    "(61 models × 2 = 122 model–task evaluations, §3.5.4). ARC-Challenge, HellaSwag and WinoGrande remain\n"
    "deferred; the five-task approval is unchanged as a scope decision.")
rep(C,
    "| Final test context length | Decided: 2,048 tokens, whole test stream, 146 windows (V13, D07) | The "
    "40 × 512 prefix was 6.8 % of the stream and understated PPL by 4–8 %; KL and PPL are computed on the "
    "same 298,862 tokens | Decided (2026-12-13) |",
    "| Final test context length | Decided: 2,048 tokens (V13, D07). **Confirmatory stream moved to the "
    "WikiText-2 validation split on 2026-12-23 (D1.2 = B): 128 windows × 2,048 tokens, 193 unused, 262,016 "
    "scored positions, dense PPL 13.637; the old test stream (146 windows, 298,862 positions) is "
    "exploratory** | The 40 × 512 prefix was 6.8 % of the stream and understated PPL by 4–8 %; KL and PPL "
    "are computed on the same scored positions | Decided (2026-12-13); stream changed 2026-12-23 |")
rep(C,
    "| Zero-shot benchmark subset | Approved: ARC-Easy, ARC-Challenge, PIQA, HellaSwag, WinoGrande (MMLU "
    "optional) | Five tasks through `lm-evaluation-harness`, one prompt template for dense and compressed; "
    "execution deferred to after the freeze | Approved (2026-12-13) |",
    "| Zero-shot benchmark subset | Approved: ARC-Easy, ARC-Challenge, PIQA, HellaSwag, WinoGrande (MMLU "
    "optional); the paper grid runs ARC-Easy + PIQA (D21.1) | Five tasks approved; two-task grid subset "
    "recorded 2026-12-23, three tasks deferred; one prompt template for dense and compressed; execution "
    "deferred to after the freeze | Approved (2026-12-13); two-task subset recorded 2026-12-23 |")

# --------------------------------------------------------------------------
# D3.3 / D2.1: the revision-packet appendix note
# --------------------------------------------------------------------------
AEG = "docs/thesis/evohybrid-revision/Appendices-EG.md"
rep(AEG,
    "but one worked example uses OBS-only, SVD-only and random rather than the two comparisons declared in "
    "the accepted chapter protocol. Neither that illustrative family nor the proposed p-value construction "
    "is adopted here.",
    "its worked example uses OBS-only, SVD-only and random, whereas the adopted confirmatory family is "
    "fixed-rule, OBS-only and SVD-only search with random search as a control (D3.1, 2026-12-23: the "
    "budget p-value is the largest of the nine component p-values over three rivals and three seeds). The "
    "illustrative family itself is not adopted; the family above is the one Chapter 3 §3.6.1 "
    "specifies.")
rep(AEG,
    "| Primary comparison conditions | Hybrid versus fixed attention-SVD/MLP-OBS and OBS-only search; "
    "SVD-only search, all-OBS and all-SVD uniform constructions, and random search are supporting | "
    "Separate the two confirmatory contrasts from contextual controls | Fixed design, with R05 approval "
    "status tracked separately | Section 3.4.1; B10/R05; Appendix 3.G |",
    "| Primary comparison conditions | Hybrid versus fixed attention-SVD/MLP-OBS, OBS-only and SVD-only "
    "search (three confirmatory contrasts, D3.1); all-OBS and all-SVD uniform constructions and random "
    "search are controls | Separate the confirmatory contrasts from contextual controls | Fixed design, "
    "with R05 approval status tracked separately | Section 3.6.1; B10/R05; Appendix 3.G |")
rep(AEG,
    "The within-budget claim requires success on both declared comparators and all seeds.",
    "The within-budget claim requires success on all three declared comparators and all seeds.")

# --------------------------------------------------------------------------
# D2.1 / A07: shared start for the RQ1 arms; hybrid_fixed_init stays its own start
# --------------------------------------------------------------------------
A12 = "docs/vault/decisions/decision_matrix/12_ABLATIONS_AND_EXTENSIONS.md"
rep(A12, "(51-run grid at 0.5B; B04,", "(54-search grid at 0.5B; B04,")
rep(A12,
    "| **Ablation strategy `hybrid_fixed_init` implemented (code `e4b8625`); seeds 0–1 complete, seed 2 not "
    "run** — `fixed_init_hybrid_ablation_results_2026-12-20` |",
    "| **Ablation strategy `hybrid_fixed_init` implemented (code `e4b8625`); seeds 0–1 complete, seed 2 not "
    "run** — `fixed_init_hybrid_ablation_results_2026-12-20`. **D2.1 (2026-12-23): the shared-start design "
    "is adopted** — every searching RQ1 arm (hybrid, fixed-rule, OBS-only, SVD-only, random) adopts the same "
    "screened hybrid parent per budget and seed (`experiments.py` `shared_starts`; `algorithm.py` "
    "`adopt_allocation`), expressed in its own operators and band-repaired. `hybrid_fixed_init` remains "
    "this ablation's own deterministic fixed-rule start, so Section 3.5.5 reports sensitivity to "
    "initialization rather than an isolated operator-freedom contrast |")
append_log(A12,
    "| 2026-12-23 | **D2.1 adopted**: one shared screened parent per (budget, seed) for the searching RQ1 "
    "arms; the fixed-init ablation keeps its own deterministic fixed-rule start and Section 3.5.5 is recast "
    "as a sensitivity-to-initialization comparison (D2.2: shared-parent unit test added in "
    "`tests/test_review_2026_12_23.py`). Counts follow D18.1 (54 searches / 60 configurations) | "
    "`Thesis_Review_2026-12-23` F2; `src/evohybrid/experiments.py` `shared_starts`; "
    "`src/evohybrid/algorithm.py` `adopt_allocation` |")

print("register edits applied")
