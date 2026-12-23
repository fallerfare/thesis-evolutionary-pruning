"""Apply the Chapter 3-4 / appendix decisions of the 2026-12-23 review to the paper .docx.

Covers D1.1/D1.2 (validation split, pilot disclosure), D2.1 (shared parent in
3.4.4/3.5.1/3.5.5/3.6.1), D3.2 (three confirmatory rivals, 27/45 pairs),
D4.1, D7.1/D7.2, D8.1/D8.2, D10.1, D11.1, D14.2 (table widths), D15.1 (Table
3.1 objective wording), D17.1, D30.1 (decision-rule box).
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph

sys.path.insert(0, str(Path(__file__).resolve().parent))
from docx_edit_lib import Editor, xtext_replace, xtext_replace_all  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
DOCX = REPO / "docs/thesis/HaganasSerateVillanueva_Thesis.docx"


def replace_many(ed: Editor, old: str, new: str, minimum: int = 1) -> int:
    hits = [p for p in ed.doc.paragraphs if old in p.text]
    assert len(hits) >= minimum, f"no paragraph contains {old!r}"
    for p in hits:
        xtext_replace_all(p._p, old, new)
    return len(hits)


def set_grid(ed: Editor, table_i: int, widths: list[int]) -> None:
    """Set the grid column widths (and every existing tcW) of a table; autofit off."""
    tbl = ed.doc.tables[table_i]._tbl
    grid = tbl.find(qn("w:tblGrid"))
    cols = grid.findall(qn("w:gridCol"))
    assert len(cols) == len(widths), (table_i, len(cols), len(widths))
    for g, w in zip(cols, widths):
        g.set(qn("w:w"), str(w))
    for tr in tbl.findall(qn("w:tr")):
        for tc, w in zip(tr.findall(qn("w:tc")), widths):
            tcpr = tc.find(qn("w:tcPr"))
            tcw = tcpr.find(qn("w:tcW")) if tcpr is not None else None
            if tcw is not None:
                tcw.set(qn("w:w"), str(w))
                tcw.set(qn("w:type"), "dxa")
    tblpr = tbl.find(qn("w:tblPr"))
    if tblpr is not None:
        tblw = tblpr.find(qn("w:tblW"))
        if tblw is not None:
            tblw.set(qn("w:w"), str(sum(widths)))
            tblw.set(qn("w:type"), "dxa")


def main() -> int:
    ed = Editor(str(DOCX))

    # ---------------------------------------------------- D15.1 Table 3.1 --
    objectives = [
        "1. Design and construct an offline candidate database that pairs OBS and whitened SVD at comparable compression levels, and verify the counted MACs of each entry against its executable matrix dimensions. Serves RQ1.",
        "2. Prepare disjoint WikiText-2 splits for covariance estimation, search fitness, and testing, verify their separation, and assess the stability of the calibration estimates. Serves RQ1.",
        "3. Design and implement the EvoHybrid-SLM search engine, record each run’s seed and configuration, and verify that each accepted allocation satisfies its whole-model MAC budget. Serves RQ3.",
        "4. Measure test KL divergence, perplexity, and realized compression at the three target budgets, and record the operator and compression level of each block. Serves RQ1 and RQ2.",
        "5. Evaluate EvoHybrid-SLM against the comparison methods at matched costs, estimate paired differences in test KL for each seed, and analyze how the search distributes compression across attention and MLP blocks. Serves RQ1, RQ2 and RQ3.",
    ]
    for i, text in enumerate(objectives, start=1):
        ed.cell_set(3, i, 0, text)

    # ------------------------------------------------- D3.2 / D2.1 text ----
    ed.replace("RQ1 compares standard EvoHybrid-SLM with fixed-rule search and OBS-only search.",
               "with fixed-rule search and OBS-only search.", "with fixed-rule, OBS-only and SVD-only search.")
    ed.replace("The primary metric is held-out test KL divergence to the dense model.",
               "with fixed-rule search and OBS-only search. The conclusion names both rivals",
               "with fixed-rule, OBS-only and SVD-only search. The conclusion names all three rivals")
    ed.replace("The main comparison evaluates standard EvoHybrid-SLM against fixed-rule and OBS-only search.",
               "The main comparison evaluates standard EvoHybrid-SLM against fixed-rule and OBS-only search. A separate comparison starts two searches from the same fixed-rule parent to examine what changes when one search can switch operators.",
               "The main comparison evaluates standard EvoHybrid-SLM against fixed-rule, OBS-only and SVD-only search. A separate comparison initializes the hybrid baseline from a deterministic fixed-rule allocation to examine sensitivity to initialization.")
    ed.replace("The two hybrid searches differ only in how they obtain their first parent.",
               "The two hybrid searches differ only in how they obtain their first parent. Standard EvoHybrid-SLM screens allocations that may use either operator in each compressed block. The hybrid baseline with fixed-rule initialization starts from the parent selected by fixed-rule search. Both hybrid searches can change operators and compression levels during evolution.",
               "The two hybrid searches differ only in how they obtain their first parent. Standard EvoHybrid-SLM adopts the shared screened parent of Section 3.4.4; the hybrid baseline with fixed-rule initialization starts from the deterministic fixed-rule allocation described in Section 3.5.1. Both hybrid searches can change operators and compression levels during evolution.")
    ed.replace("The fixed-rule search applies whitened SVD to compressed attention blocks",
               "Section 3.5.5 compares the fixed rule with a hybrid search that begins from the same parent.",
               "Section 3.5.5 compares standard EvoHybrid-SLM with a hybrid search that begins from the deterministic fixed-rule allocation.")
    ed.replace("Random search starts from the same allocation as standard EvoHybrid-SLM",
               "After the final generation, the best screening candidate proceeds through the higher fidelities.",
               "After the final generation, the four best screening candidates proceed through the higher fidelities and the best of them is kept.")

    # D2.1: 3.4.4 initial parent
    ed.set_text("For each evolutionary search, the study draws three candidate allocations.",
                "For each budget and seed, the study draws three candidate allocations that may use either operator. "
                "For every block it samples a rung uniformly and, for a nonzero rung, selects an operator from the two permitted operators. "
                "Each draw is repaired into the feasible band before screening. The candidate with the lowest screening KL becomes the shared initial parent for every searching arm and receives one finalist evaluation. "
                "Each arm expresses that rung vector in its own permitted operators (SVD for attention and OBS for MLP in the fixed-rule search; one operator in the single-operator searches) and repairs it into the band if the substitution leaves it (Section 3.5.5). "
                "The study adapts random initialization from Sieberling et al. (2024) and sets the number of draws to three. "
                "Section 3.5.1 describes the two shared-level allocations separately.")

    # D2.1: 3.5.5 recast (hybrid_fixed_init is the initialization ablation)
    ed.set_text("A difference between standard EvoHybrid-SLM and the fixed rule may already be present",
                "A difference between standard EvoHybrid-SLM and the fixed rule may already be present before the first mutation. "
                "To identify departures that arise during evolution, Experiment 2 compares the hybrid baseline, initialized from a deterministic fixed-rule allocation, with standard EvoHybrid-SLM, whose parent is the screened shared start. "
                "The difference shows sensitivity to initialization. Because fixed-rule search and standard EvoHybrid-SLM share the same screened parent (Section 3.4.4), their difference isolates operator freedom.")
    ed.set_text("At each budget and seed, fixed-rule search and the hybrid baseline share three feasible starting allocations.",
                "The hybrid baseline starts from the fixed-rule allocation: the shared fraction floor-snapped and repaired under the fixed rule (Section 3.5.1), the same deterministic start for every seed. "
                "Standard EvoHybrid-SLM uses the shared screened parent of Section 3.4.4. Both searches count the initial parent evaluation in their evaluation budgets.")
    ed.set_text("The study verifies that every block in the two initial parents has the same dense status",
                "The study verifies that the hybrid baseline's parent is feasible and follows the rule in every compressed block: SVD for attention and OBS for MLP. "
                "A mismatch invalidates the run. Fixed-rule search retains its prescribed operators. The hybrid baseline uses the mutation and selection procedures of standard EvoHybrid-SLM.")
    ed.set_text("After cost matching, the study computes two differences in test KL and log-perplexity",
                "After cost matching, the study computes two differences in test KL and log-perplexity per budget and seed. "
                "It subtracts the fixed-rule score from the standard EvoHybrid-SLM score to assess the effect of allowing operator changes from a shared parent. "
                "It subtracts the standard EvoHybrid-SLM score from the hybrid baseline score to assess sensitivity to initialization, which can affect both operators and levels.")
    ed.replace("For each comparison, the study reports the paired differences by seed",
               "Only the two RQ1 comparisons specified in Section 3.6.1 determine superiority.",
               "Only the three RQ1 comparisons specified in Section 3.6.1 determine superiority.")
    # 3.6.1: shared-parent statement replaces the different-parents paragraph
    ed.set_text("RQ1 compares complete search procedures.",
                "RQ1 compares search procedures from a shared starting parent, so a score difference reflects operator choices and mutation paths during evolution, not initialization. "
                "Section 3.5.5 examines sensitivity to initialization. In both analyses, a block’s assignment depends on the budget left for other blocks. "
                "Selection frequency alone cannot establish which operator would perform better in isolation.")

    # D3.2: pair counts and budget p-value
    ed.set_text("Each budget contributes six confirmatory pairs, one for each combination of two rivals and three seeds.",
                "Each budget contributes nine confirmatory pairs, one for each combination of three rivals and three seeds. "
                "Across all budgets, 27 pairs address RQ1. Each standard EvoHybrid-SLM run also pairs with random search and both shared-level allocations. "
                "These 27 pairs and the 18 initialization comparisons in Section 3.5.5 give 45 supporting pairs. Each shared-level allocation serves as the reference for all three seeds at its budget.")
    ed.replace("Within a budget the claim is an intersection",
               "EvoHybrid-SLM must beat both confirmatory comparators and each cell requires three seeds to agree. The largest of the six component p-values",
               "EvoHybrid-SLM must beat all three confirmatory comparators and each cell requires three seeds to agree. The largest of the nine component p-values")
    ed.replace("The study reports the results for every budget and seed",
               "no budget yields a win against both confirmatory comparators under the full rule",
               "no budget yields a win against all three confirmatory comparators under the full rule")
    ed.replace("Each budget requires agreement across three seeds and two rivals.",
               "agreement across three seeds and two rivals. Section 3.6.1 uses the largest of the six component p-values",
               "agreement across three seeds and three rivals. Section 3.6.1 uses the largest of the nine component p-values")
    ed.replace("The actual study reuses the same passages across seeds",
               "requires agreement against both rivals", "requires agreement against all three rivals")

    # D30.1: decision-rule box at the start of 3.6.1
    p530 = ed.find("The primary metric is held-out test KL divergence to the dense model.")
    box = ("Decision rule (per budget). A hybrid-vs-comparator cell supports a claim only if (1) the paired 95% studentized interval for hybrid minus comparator is entirely below zero in every seed; "
           "(2) the seed-mean difference is more negative than minus the budget's materiality floor; and (3) the sign favours the hybrid in all three seeds and in the mean. "
           "A budget supports the RQ1 claim only if this holds against all three confirmatory rivals (fixed-rule, OBS-only, SVD-only). "
           "The budget p-value is the largest of the nine component p-values; no within-budget correction is applied. A claim spanning budgets carries Holm across 10/20/30%.")
    ed.new_before(p530, box)

    # D4.1: scope sentence after P552
    p552 = ed.find("Requiring agreement across all three seeds limits the power")
    ed.new_after(p552,
                 "A superiority claim refers to the allocations found by the three seeds. It does not estimate how often the search procedure would win over new seeds.")

    # D11.1: materiality floor clarification (3.6.1 and Appendix 3.G.5)
    p545 = ed.find("For each pair, the study records which allocation retains more MACs")
    ed.new_after(p545,
                 "The floor rules out gains that cost mismatch could explain. It is not a threshold for practical importance; "
                 "practical relevance is reported through the matching perplexity change (Equation 3.7) alongside the KL difference.")
    p718 = ed.find("For each pair, the study multiplies the absolute difference in realized reductions")
    ed.new_after(p718,
                 "The floor rules out gains that cost mismatch could explain. It is not a threshold for practical importance; "
                 "practical relevance is reported through the matching log-perplexity change (Equation 3.7) alongside the test KL difference.")

    # D7.1 / D7.2 staged-fitness appendix
    ed.cell_set(19, 0, 4, "Probability that at least one truly worse child scores better than the parent")
    ed.replace("The agreement of the 65,536-token budget with the reference is agreement of the reference with itself",
               "roughly 60% of the median move, so its own sign is uncertain for small moves.",
               "about 58% of the mean one-rung move (0.00145) and larger than the median move (0.00057), so the sign of a typical small move is uncertain.")

    # D10.1: random search promotes four screening candidates (paper = code)
    ed.cell_set(13, 17, 0, "The random control promotes a small finalist pool once")
    ed.cell_set(13, 17, 1,
                "Random search promotes its four best screening candidates through the higher fidelities and keeps the best of them. "
                "Evolutionary searches promote candidates each generation. Higher-fidelity evaluation counts therefore differ.")

    # ------------------------------------------------- D1.2 validation stream
    ed.replace("The corpus is WikiText-2, raw version",
               "reporting on the test split is the standard protocol for training-free compression",
               "reporting on a held-out split is the standard protocol for training-free compression")
    ed.replace("The corpus is WikiText-2, raw version",
               "The same tokenizer processes the test text. Preliminary checks used the test stream to verify scoring, examine dependence and inform the choice of bootstrap block length. The study excludes test scores from candidate construction, search fitness, selection and cost matching.",
               "The same tokenizer processes the held-out text. Preliminary checks used the test stream to verify scoring, examine dependence and inform the choice of bootstrap block length; one-seed pilot runs at the 20% budget were then scored on that stream (Appendix 3.G). "
               "The confirmatory evaluation therefore uses the WikiText-2 validation split, which the preliminary checks and pilots did not use, re-segmented into non-overlapping 2,048-token windows. "
               "The study excludes held-out scores from candidate construction, search fitness, selection and cost matching.")
    ed.cell_replace(4, 5, 0, "Test", "Test (confirmatory)")
    ed.cell_replace(4, 5, 1, "WikiText-2 test, whole stream, 146 windows × 2,048 tokens",
                    "WikiText-2 validation, whole stream, 128 windows × 2,048 tokens")
    ed.cell_replace(4, 5, 2, "298,862 scored positions", "262,016 scored positions")
    ed.cell_replace(4, 5, 3, "Protocol checks, test KL and perplexity", "Confirmatory test KL and perplexity")
    ed.replace("The study evaluates all complete windows of the WikiText-2 test stream",
               "The study evaluates all complete windows of the WikiText-2 test stream (Section 3.2.2). The 146 non-overlapping windows of 2,048 tokens leave 70 tokens unused. Resetting the context at each boundary gives 2,047 scored positions per window and 298,862 in all.",
               "The study evaluates all complete windows of the held-out WikiText-2 validation stream (Section 3.2.2). The 128 non-overlapping windows of 2,048 tokens leave 193 tokens unused. Resetting the context at each boundary gives 2,047 scored positions per window and 262,016 in all.")
    ed.set_text("The dense Qwen2.5-0.5B model yielded a test perplexity of 13.08",
                "The dense Qwen2.5-0.5B model yielded a held-out perplexity of 13.64 to two decimal places on the validation stream (Appendix 3.G.6). The study verifies that the dense reference reproduces this value before interpreting compressed results.")
    ed.replace("All conditions are evaluated on the same 146 test windows",
               "same 146 test windows", "same 128 held-out test windows")
    ed.replace("\tΔKL = (1/N) Σi=1N di, N = 146", "N = 146", "N = 128")
    ed.replace("Consecutive windows are segments of one stream",
               "14 complete blocks and the first six windows of a fifteenth, for 146 observations",
               "12 complete blocks and the first eight windows of a thirteenth, for 128 observations")
    ed.replace("In the initial simulations, the circular studentized interval had the highest coverage",
               "the first 146 observations are retained", "the first 128 observations are retained")
    # D8.1 / D8.2 in 3.5.2
    ed.replace("At each whole-model MAC reduction of 10%, 20% and 30%",
               "The Qwen2.5-1.5B scale check contributes no observations to the statistical analysis.",
               "The scale check runs hybrid, OBS-only, SVD-only and fixed-rule search at the 20% budget with seed 0, adding four configurations to the 60 of Qwen2.5-0.5B (64 across both models). "
               "It contributes no observations to the statistical analysis. A timed two-generation run of the hybrid search on the 1.5B database at this setting completed 44 evaluations in 243 s of search time (median 1.85 s per evaluation), with 5.6 GB of allocated GPU memory, 6.2 GB reserved and a 12.8 GB host peak working set; "
               "scaling the 0.5B full-search time of 3.02 h by the ratio of median evaluation times gives an extrapolated 6.4 h per full 1.5B search, or about 25 GPU-hours for the four configurations.")

    # D17.1: run hours and GPU count
    ed.replace("Each search uses one GPU for all fitness evaluations.",
               "Each search uses one GPU for all fitness evaluations.",
               "Each search uses one GPU for all fitness evaluations. The reference environment is one NVIDIA RTX 4060 GPU with 8 GB of memory (Appendix 3.E). A pilot search took about 3 hours on that GPU, so the 54 searches need at most about 163 GPU-hours if random search takes as long.")
    ed.replace("In Weeks 4–5, the team will verify the search engine",
               "Weeks 5–9 cover all 54 seeded searches, including the nine hybrid runs with fixed-rule initialization.",
               "Weeks 5–9 cover all 54 seeded searches, including the nine hybrid runs with fixed-rule initialization; on the reference RTX 4060 GPU (one GPU per run, 8 GB) this is about 163 GPU-hours at about 3 hours per search.")

    # -------------------------------------------- D1.2: Appendix 3.G updates
    ed.set_text("Table 3.G.5 identifies three preliminary evaluations by their archive numbers.",
                "Table 3.G.5 identifies three preliminary evaluations by their archive numbers. Check 16 varied context length, Check 25 compared scoring protocols and supplied ordered window results, and Check 27 verified the grid evaluator. "
                "The checks and the pilot runs described below used the earlier test stream, which is now exploratory; the confirmatory stream is the WikiText-2 validation split (Section 3.2.1). "
                "Their results describe the measurement procedure and do not establish which search performs best.")
    p697 = ed.find("Table 3.G.5 identifies three preliminary evaluations by their archive numbers.")
    ed.new_after(p697,
                 "Before the proposal was finalized, one-seed pilot runs at the 20% budget were also scored on the test stream. Fixed-rule search obtained a test KL of 0.3442 and EvoHybrid-SLM 0.3464. "
                 "Both searches began from a shared starting allocation. These pilot scores are exploratory and will not enter the confirmatory analysis. "
                 "The pilot records are docs/audit/methodology/fixed_operator_vs_hybrid_v4_t020_s0_2026-12-20.md and fixed_init_hybrid_ablation_results_2026-12-20.md.")
    ed.replace("Check 25 recorded three configurations at the 20% budget.",
               "For the 146 ordered window differences", "For the 146 ordered window differences of the archived test-stream series")
    ed.replace("The initial simulation used zero-mean autoregressive series of length 146",
               "series of length 146 with lag-one correlations",
               "series of length 146 (the earlier test-stream length; the simulations are being re-run at the 128-window length of the validation stream before the grid) with lag-one correlations")
    ed.set_text("Check 16 held the Qwen2.5-0.5B weights and test stream fixed",
                "The Qwen2.5-0.5B weights were held fixed while the number of tokens per window varied on the validation stream; the evaluator reset context at each boundary and scored all but the first token of every complete window. Table 3.G.4 gives the reference perplexity by context length. On the earlier test stream, Check 16 obtained 21.30, 17.20, 14.66 and 13.08 at the same four lengths.")
    # Table 3.G.4: validation-stream numbers (from docs/audit/probes/out/probe_validation_split_2026-12-23.json)
    for row, vals in ((1, ("256", "1,024", "261,120", "22.2621")),
                      (2, ("512", "512", "261,632", "17.9460")),
                      (3, ("1,024", "256", "261,888", "15.2876")),
                      (4, ("2,048", "128", "262,016", "13.6370"))):
        for col, v in enumerate(vals):
            ed.cell_set(28, row, col, v)
    ed.set_text("The stream contains 299,078 tokens.",
                "On the validation stream (262,337 tokens), 128 complete windows of 2,048 tokens cover 262,144 tokens and leave 193 unused. "
                "The evaluator scores 128 × 2,047 = 262,016 positions for both test KL and perplexity. The dense perplexity is 13.6370 (Table 3.G.4). "
                "The earlier test stream held 299,078 tokens; its 146 complete windows left 70 unused.")
    ed.set_text("Check 25 recorded a total negative log-likelihood of 768,316.3816 nats.",
                "The three preliminary evaluations in Table 3.G.5 were run on the earlier test stream (298,862 scored positions) and are exploratory. "
                "Check 25 recorded a total negative log-likelihood of 768,316.3816 nats; exp(768,316.3816 / 298,862) gives 13.076367 to six decimal places. "
                "All three scores round to 13.08. They check scoring consistency on the same model and text; a discrepancy calls for checking checkpoint and tokenizer revisions, window boundaries, masks and numerical precision.")
    ed.replace("Each of 10,000 circular resamples used its own mean.",
               "Each of 10,000 circular resamples used its own mean.",
               "Each of 10,000 circular resamples used its own mean. The archived series in Table 3.G.6 are from the earlier test stream and are not part of the confirmatory analysis.")
    ed.replace("The study divided each archived series into four consecutive groups of 37, 37, 36 and 36 windows.",
               "four consecutive groups of 37, 37, 36 and 36 windows",
               "four consecutive groups of 37, 37, 36 and 36 windows of the earlier test stream")
    # Table 3.F.1 test protocol row
    ed.cell_replace(24, 7, 1, "Whole test stream, 146 × 2,048 non-overlapping windows",
                    "Validation stream, whole, 128 × 2,048 non-overlapping windows")
    ed.cell_replace(24, 7, 2, "Reported KL and perplexity", "Confirmatory KL and perplexity")
    ed.cell_replace(24, 7, 3, "L", "L, D")

    # ---------------------------------------------------- D14.2 table widths
    set_grid(ed, 2, [1500, 1600, 1000, 950, 1050, 950, 1590])     # Table 2.3
    set_grid(ed, 3, [2400, 850, 1800, 1750, 1840])                # Table 3.1
    set_grid(ed, 14, [3577, 1225, 900, 2938])                     # Table 4.1

    ed.save(str(DOCX))
    print("saved", DOCX)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
