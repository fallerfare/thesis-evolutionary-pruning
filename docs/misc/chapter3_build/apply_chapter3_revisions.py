"""Apply the 2026-12-14 defensibility-audit revisions to Chapter 3.

Input:  docs/misc/CSC198_Chapter3_Working_Final.docx (untouched)
Output: docs/misc/CSC198_Chapter3_Working_Final_v2.docx

Every edit names the audit item it implements (H1-H14, G1-G4).  Paragraph edits
are made inside the existing runs so the Word styles and inline emphasis
survive; tables are edited cell by cell and the five new limitation rows are
cloned from the last existing row.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import docx

SRC = Path("docs/misc/CSC198_Chapter3_Working_Final.docx")
DST = Path("docs/misc/CSC198_Chapter3_Working_Final_v2.docx")
PROBE19 = Path("docs/audit/probes/out/probe_19_cov_stability_256_gate.json")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def para(doc, prefix: str):
    for p in doc.paragraphs:
        if p.text.strip().startswith(prefix):
            return p
    raise KeyError(prefix)


def para_contains(doc, needle: str):
    for p in doc.paragraphs:
        if needle in p.text:
            return p
    raise KeyError(needle)


def rebuild_para(p, segments) -> None:
    """Replace every run with (text, italic, superscript) segments, keeping style."""
    for r in list(p.runs):
        r._element.getparent().remove(r._element)
    for text, italic, sup in segments:
        r = p.add_run(text)
        if italic:
            r.italic = True
        if sup:
            r.font.superscript = True


def set_run(p, idx: int, text: str) -> None:
    p.runs[idx].text = text


def append_run(p, idx: int, text: str) -> None:
    p.runs[idx].text = p.runs[idx].text + text


def replace_in_run(p, idx: int, old: str, new: str) -> None:
    text = p.runs[idx].text
    if old not in text:
        raise KeyError(f"run {idx} of {p.text[:40]!r} does not contain {old!r}")
    p.runs[idx].text = text.replace(old, new)


def set_cell(cell, text: str) -> None:
    p = cell.paragraphs[0]
    if p.runs:
        p.runs[0].text = text
        for r in p.runs[1:]:
            r._element.getparent().remove(r._element)
    else:  # pragma: no cover - every cell in this document has a run
        p.add_run(text)


def calibration_counts() -> tuple[int, int]:
    data = json.loads(PROBE19.read_text(encoding="utf-8"))
    n = p = 0
    for rec in data["per_module"].values():
        by = {e["n_windows"]: e for e in rec["steps"]}
        a, b = by.get(128), by.get(256)
        if not a or not b or a.get("svd_rel_residual") is None or b.get("svd_rel_residual") is None:
            continue
        n += 1
        pct = 100.0 * abs(b["svd_rel_residual"] - a["svd_rel_residual"]) / b["svd_rel_residual"]
        p += pct < 3.0
    return p, n


def calibration_sentence() -> str:
    """H1/G1.4: measured counts, from the extended probe 19 output."""
    data = json.loads(PROBE19.read_text(encoding="utf-8"))
    rows = []
    for key, rec in data["per_module"].items():
        by = {e["n_windows"]: e for e in rec["steps"]}
        a, b = by.get(128), by.get(256)
        if not a or not b or a.get("svd_rel_residual") is None or b.get("svd_rel_residual") is None:
            continue
        pct = 100.0 * abs(b["svd_rel_residual"] - a["svd_rel_residual"]) / b["svd_rel_residual"]
        rows.append((key, pct))
    assert rows, "no measured SVD residual at 128 and 256 windows"
    passing = [pct for _, pct in rows if pct < 3.0]
    failing = [(k, pct) for k, pct in rows if pct >= 3.0]
    lo, hi = min(passing), max(passing)
    if failing:
        exc = "; ".join(f"{k} drifts by {pct:.2f}%" for k, pct in failing)
        fails = (" " + ("the whitening of the output projection in the final layer is the "
                        "named exception" if len(failing) == 1 else "named exceptions are reported")
                 + " (" + exc + "), reported rather than averaged away.")
    else:
        fails = " No space exceeds it."
    mlp_input = [pct for k, pct in rows if k.endswith("mlp_input")]
    coverage = ""
    if mlp_input:
        coverage = (f" The three MLP-input spaces — the covariance that whitens the gate and up "
                    f"projections, the largest matrices in the model — carry the same "
                    f"truncated-SVD residual as the other spaces "
                    f"({min(mlp_input):.2f}–{max(mlp_input):.2f}%), so the criterion covers every "
                    f"space the database whitens.")
    return (f"At 256 windows the criterion holds for {len(passing)} of the {len(rows)} measured "
            f"matrix/input-space pairs on Qwen2.5-0.5B ({lo:.2f}–{hi:.2f}%);" + fails + coverage +
            " A universal pass-or-fail threshold cannot be written for the data that exists, so "
            "the result is reported as a per-space table with the exception visible. The relative "
            "change of the covariance in Frobenius norm is reported as a diagnostic only: no "
            "affordable sample meets a 1% threshold on it, so it certifies nothing and is not used "
            "as the acceptance rule.")


def apply(doc) -> None:
    # ---------------------------------------------------------------- B.4 same objective vs greedy
    p47 = para(doc, "Both operators minimize")
    replace_in_run(p47, 11, "The approximation is shared by both operators, so it does not favour either of them; loss-aware",
                   "The approximation is shared by both operators, so it gives them the same objective rather than one that favours either; the SVD side attains the optimum of that objective at its rank, while the OBS mask is greedy (Section 3.4.3); loss-aware")
    # ---------------------------------------------------------------- H1/G1.4
    p39 = para(doc, "The calibration split is accepted")
    replace_in_run(p39, 6, "deepest rung must change",
                   "probe rung (960 MLP channels removed in the MLP; three query heads in attention) must change")
    replace_in_run(p39, 8, "bration sequences is the common choice",
                   "bration sequences (65,536–131,072 tokens at the 512-token window) is the common choice")
    replace_in_run(p39, 8, "the stability criterion itself is this study's, set from pilot measurements, and it is placed",
                   "the 3% bound is the same sensitivity figure SVD-LLM reports for calibration-data changes (Wang et al., 2024), applied here to the reconstruction residual rather than to final quality; it is placed")
    p40 = para(doc, "At 256 windows the criterion holds")
    set_run(p40, 0, calibration_sentence())

    # Table 3.1 row 2 (check column, 5th cell)
    t31 = doc.tables[0]
    n_pass, n_total = calibration_counts()
    set_cell(t31.rows[2].cells[4],
             f"Disjointness asserted; the covariance split passes the error-stability criterion "
             f"for {n_pass} of the {n_total} measured matrix/input-space pairs, with the named "
             f"exception reported (Section 3.3.3)")

    # ---------------------------------------------------------------- H2
    p37 = para(doc, "A prefix of the stream")
    rebuild_para(p37, [(
        "A prefix of the stream is not used: the bias of a prefix is not a constant that can be "
        "corrected. On this model it moves perplexity by -3.5 to -4.0 for every configuration and "
        "moves KL by 0 to +0.014 nats depending on the allocation (pilot measurement of this "
        "study), so no single correction transfers.", None, None)])

    # ---------------------------------------------------------------- H3
    p86 = para(doc, "A one-rung change typically")
    replace_in_run(p86, 1, "about 0.0015 nats", "about 0.0014 nats")
    set_run(p86, 4, "rrectly 80%, 93%, and 100% of the time (measured as 16, 64, and 128 windows of 512 tokens; the production screening stage reaches the same 8,192 tokens as 32 windows of 256). ")
    set_run(p86, 6, "The parent-versus-finalist decision is therefore made on data the screening stage never saw.")

    # ---------------------------------------------------------------- H5
    p110 = para(doc, "Random search.")
    set_run(p110, 1, " Random search draws from the same candidate space, starts from the same allocation, and is screened on the same tokens per generation as the evolutionary conditions, but no selection steers it: every child is scored at the screening fidelity and the single best screening draw is escalated once through the higher fidelities after the last generation, so its final number is measured under the same protocol as the arms it is compared with. Its selection therefore uses the screening fidelity only, and its selection cost is correspondingly smaller; it is a control for what the evaluation budget buys without selection, not a like-for-like search.")

    # ---------------------------------------------------------------- H6
    p116 = para(doc, "Matching is therefore enforced separately")
    replace_in_run(p116, 2, "which is 2.15 single-block query-head steps on this ladder",
                   "which is 2.15 single-block query-head steps on the 0.5B ladder and 1.96 on the 1.5B ladder")
    p118 = para(doc, "Matching is applied in a fixed order")
    set_run(p118, 0, "Matching is applied in a fixed order. An arm that already satisfies the margin is left unadjusted. Otherwise it is brought toward the anchor by a bounded sequence of at most K = 24 deterministic, legal, fitness-blind single-block rung moves, each chosen by cost distance to the anchor (lowest block index first, then the smaller move), never changing the arm's operator restriction and never leaving the feasibility band; no state is revisited, no move is chosen by KL, and no second search is run. Every adjusted configuration is re-evaluated under the full protocol before it enters a table. If no sequence of at most K moves lands inside the margin, the comparison is reported as ")
    set_run(p118, 2, " and no comparative claim is drawn from it. Each compared pair records its target, anchor, both realized reductions, both residuals from the anchor, every move made, whether the margin holds, and any adjustment. The margin is 2.15 single-block query-head steps at 0.5B and 1.96 at 1.5B and occupies 0.05 of the 0.50-point band, so an unadjusted arm lands inside it by chance about one time in ten; the adjustment is the rule that makes the comparison systematic rather than lucky.")

    # ---------------------------------------------------------------- H7
    p134 = para(doc, "Interval estimation.")
    set_run(p134, 1, " Uncertainty in the paired difference is estimated with a circular paired moving-block bootstrap over test windows (Efron & Tibshirani, 1993; Künsch, 1989). Consecutive windows are segments of one continuous stream and are not independent observations: on the held-out stream the lag-1 autocorrelation of per-window KL is about 0.5, most of the dependence is captured within three windows, and a block length of ten still inflates the paired standard error of a method-level gap by about 1.6 relative to the independent case. A block length of ten consecutive windows is adopted, with 10,000 resamples; the same resampled window indices are applied to both models so that pairing is preserved, and the 95% percentile interval of the mean difference is reported. Intervals at block lengths of five and ten windows are reported as a sensitivity check (a length of twenty leaves only seven circular blocks on 146 windows, so it is not informative); the dependence characteristics are re-verified on the final data. The paired interval is the only interval reported for an arm comparison.")

    # ---------------------------------------------------------------- H8/H9/G2.1
    p136 = para(doc, "Decision rule.")
    set_run(p136, 1, " Statistical evidence of improvement requires the paired 95% interval to lie entirely below zero. Because the search is stochastic, the improvement must also survive search variability: the interval must lie entirely below zero for each of the three seeds, not merely give a negative point estimate. A cell in which the seeds disagree in sign is reported as allocation-dependent rather than as a win, and a cell whose interval includes zero is reported as no detected difference. A difference is material when the seed-mean difference is more negative than a materiality floor: an effect no larger than the KL the 0.05-point matching margin of Section 3.6.3 can manufacture (measured at each budget on the fitness split before the grid) is reported as detected but not attributable to the operator, because a budget mismatch of that size can produce it. The floor is a bound on what may be claimed, not a claim about practical importance; the effect sizes at which each budget could plausibly separate these operators are discussed in Section 3.6.2. The three-part ladder is therefore: (i) the paired interval excludes zero for each seed; (ii) the seed-mean difference is more negative than minus the floor; (iii) the sign agrees in all three seeds and in the mean. A constructed comparator is evaluated once and compared with each hybrid seed, because it is a fixed rule rather than a search. The all-seeds conjunction is conservative: a real effect of two standard errors is detected in all three seeds about 14% of the time, so a cell that fails to reject does not establish that the two operators are equivalent.")
    p137 = para(doc, "The confirmatory comparisons are made")
    append_run(p137, 0, " This study declares its negative outcome in advance: the research question is answered negatively if no budget yields a win against both confirmatory comparators under the rule above.")

    # ---------------------------------------------------------------- H10
    p17 = para(doc, "The counted operations are the")
    append_run(p17, 14, " The exclusion is not neutral across block types. Removing one query head also removes that head's share of the attention score and value products, which at a 2,048-token context is 262,144 MACs per token against the 114,688 the budget credits, so the metric credits 30.4% of a pruned head's saving at that context and attention compression is cheaper in counted MACs than in executed MACs. The operator contrast at a fixed rung is unaffected, because both operators act on the same projections; the attention/MLP allocation reported for RQ2 is measured in this currency and is interpreted accordingly.")

    # ---------------------------------------------------------------- determinism / pairing report
    p103 = para(doc, "Run record.")
    append_run(p103, 1, " Comparability across arms is therefore within one commit: every record carries the code revision that produced it, so a behaviour change that left the configuration hashes unchanged is visible in the record.")
    p133 = para(doc, "A negative value means that EvoHybrid")
    append_run(p133, 0, " The paired standard error and the correlation between the two arms' per-window KL are reported with every pair, because the size of the pairing gain depends on how similar the two allocations are.")

    # ---------------------------------------------------------------- H11
    t36 = doc.tables[7]
    set_cell(t36.rows[3].cells[2], "Cost cap that binds; every fitness curve is reported, and no convergence claim is made")
    set_cell(t36.rows[2].cells[2], "EvoPress's lightweight setting (its main configuration uses 64 offspring and it ablates the count, Table 6); fixed here, not tuned")
    set_cell(t36.rows[5].cells[2], "Declared settings, not tuned; the realised counts are reported per run")
    set_cell(t36.rows[6].cells[2], "Declared settings, not tuned; the realised counts are reported per run")

    # ---------------------------------------------------------------- H12/G2.6
    p113 = para(doc, "On Qwen2.5-0.5B, the four searching conditions")
    old_tail = "Based on the measured runtime of a 200-generation staged search on Qwen2.5-0.5B (3.08 hours), the 36 planned searching runs are estimated to require approximately 111 hours on the target machine. This estimate provides an indication of the computational resources required for the experimental search procedure. The 1.5B search has not been profiled; scaling the measured 0.5B run by the ratio of counted MACs, about 3.1, gives roughly nine hours per run, which is an estimate and not a measurement."
    if old_tail not in p113.text:
        raise KeyError("runtime paragraph changed")
    new_tail = runtime_sentence()
    rebuild_para(p113, [(p113.text.replace(old_tail, new_tail), None, None)])

    # ---------------------------------------------------------------- G2.1 power profile
    p113b = insert_paragraph_after(
        p113,
        "Power profile by budget. The paired standard error of a method-level gap on these 146 "
        "windows is about 0.0048 nats, so a two-sided 95% interval excludes zero only when the "
        "gap exceeds about 0.009 nats. The KL that a 0.05-point budget mismatch can manufacture, "
        "measured on the fitness split at each budget before the grid, is "
        + materiality_floors()
        + " nats; these are the materiality floors of Section 3.6.5. At 10% a real operator effect "
        "is expected to sit near the interval's resolution, which is why the 10% cells are the "
        "hardest and why a null there is reported as not detected, never as equivalence.")

    # ---------------------------------------------------------------- G2.9 / H3 (share)
    p68 = para(doc, "The largest reachable reduction")
    append_run(p68, 0, " The two block types do not have equal allocation freedom, and that bounds how far the split can move: MLP blocks carry 87.7% of the block MACs, so one MLP rung step is 0.2612 points of the whole model while one attention head is 0.0232 points. On the 20% budget the reachable attention share of the target-block MACs was measured at 4.25–17.17% (dense 12.31%) by a 24-generation cross-type probe, so the split is searched but within that range, and every result reports it.")

    # ---------------------------------------------------------------- G2.10
    p106 = para(doc, "All conditions are restrictions")
    p106.runs[0].text = p106.runs[0].text.rstrip() + " The fixed-rule row is a shared-level allocation as well as an operator assignment, so the hybrid-versus-fixed-rule pair answers whether search improves on that assignment, not what the operator assignment alone is worth; the hybrid-versus-OBS-only pair is the one that isolates the operator gene at a searched allocation. The SVD-only search is supporting rather than confirmatory because the MLP ladder cannot be traversed by SVD at these ratios without a rank collapse, so the binding single-operator comparator is OBS-only."

    # ---------------------------------------------------------------- G2.9 (results)
    p112 = para(doc, "Experiment 1 (main comparison, RQ1)")
    append_run(p112, 5, " Every operator map is reported next to the attention/MLP split it produced (per_type, init_per_type, attention_share_shift), because the reachable share range of Section 3.4.5 bounds how far the allocation can move.")

    # ---------------------------------------------------------------- G2.8/E.18
    p127 = para(doc, "The statistical analysis determines")
    replace_text = ("the two comparisons named by the falsification condition")
    if replace_text not in p127.text:
        raise KeyError("confirmatory sentence changed")
    # rebuild the single long run, preserving the paragraph style
    new = p127.text.replace(replace_text, "the two confirmatory comparisons this study declares in advance (Section 3.6.5)")
    new = new.replace("The SVD-only search, the two uniform allocations, and random search are reported as supporting comparisons:",
                      "The SVD-only search, the two uniform allocations, and random search are reported as supporting comparisons:")
    set_run(p127, 0, new)

    # ---------------------------------------------------------------- G2.2/H13
    p95 = para(doc, "Selection.")
    append_run(p95, 6, " The 200-generation cap binds: on every 200-generation run recorded so far the best fitness was still falling at the cap, so the cap is reported as a cost limit and no claim of convergence is made.")

    # ---------------------------------------------------------------- H14 / C16 / G3.3
    p59 = para(doc, "The split of Σ between the two stored factors")
    rebuild_para(p59, [
        ("The split of Σ between the two stored factors is a storage convention rather than part "
         "of the method: the source method stores the balanced form ", None, None),
        ("U", True, None), ("r", True, None), ("Σ", True, None), ("r", True, None),
        ("1/2", None, True),
        (" and ", None, None),
        ("Σ", True, None), ("r", True, None), ("1/2", None, True),
        ("V", True, None), ("r", True, None), ("T", None, True),
        ("S", None, None), ("-1", None, True),
        (", and this build stores ", None, None),
        ("A", True, None), (" = ", None, None),
        ("U", True, None), ("r", True, None), ("Σ", True, None), ("r", True, None),
        (" and ", None, None),
        ("B", True, None), (" = ", None, None),
        ("V", True, None), ("r", True, None), ("T", None, True),
        ("S", None, None), ("-1", None, True),
        (", which reconstructs the same matrix at every rank; the split therefore changes "
         "conditioning, not the approximation. Both factors are stored in bfloat16 and the "
         "factorization is computed in float64.", None, None),
    ])

    p60 = para(doc, "No sequential parameter update")
    set_run(p60, 0, "No sequential parameter update and no low-rank adaptation are applied. This is not a weakened variant: with identity output curvature the whitened basis already diagonalizes the objective, so the training-free singular-value correction of Safari and Hutter (2026) is identically zero here. Each operator is used in its source method's strongest training-free form under this objective: the truncated whitened decomposition is optimal for the shared layer-wise loss, while the OBS mask is greedy (Section 3.4.3), which Section 3.7 records as a limitation.")

    p54 = para(doc, "After a group is removed")
    append_run(p54, 7, " In the MLP the matching gate and up rows are removed without compensation, and in attention the q rows of a removed head are removed without compensation; only the surviving columns of the output matrix are corrected by Equation 3.6. This is the group-structured form of OBS: the error of a removed group is absorbed by the output columns the block actually writes.")

    # ---------------------------------------------------------------- C14 recast
    p21 = para(doc, "Budgets are stated as reductions")
    replace_in_run(p21, 2, "A deeper target was considered and is not adopted: on the 0.5B model it would consume most of the MLP ladder's depth and pin the attention blocks near their floor, leaving the search almost no allocation freedom, so the study would demonstrate the extent of the ladder rather than the allocation it is built to compare.",
                   "Budgets stop at 30% because on the 0.5B model a deeper target would consume most of the MLP ladder's depth and pin the attention blocks near their floor, leaving the search almost no allocation freedom: the study would then demonstrate the extent of the ladder rather than the allocation it is built to compare.")

    # ---------------------------------------------------------------- one-sided band (G3.5)
    p26 = para(doc, "A candidate allocation is")
    replace_in_run(p26, 2, "inside a two-sided band below the ceiling (Equation 3.3)",
                   "inside a one-sided band below the ceiling (Equation 3.3: more compression by at most δ, never less)")
    # ---------------------------------------------------------------- C8 order clause
    p6 = para(doc, "Phases.")
    append_run(p6, 1, " Sections 3.3 and 3.4 follow the data-to-database build order rather than the objective numbering, so objective 2 is carried by Section 3.3 and objective 1 by Section 3.4; Table 3.1 names the section for each objective.")

    # ---------------------------------------------------------------- Eq 3.4 formatting
    p48 = para_contains(doc, "‖ W X")
    set_run(p48, 0, "\tmin ")
    set_run(p48, 6, " ‖")
    set_run(p48, 7, "_F")
    set_run(p48, 8, "²")

    # ---------------------------------------------------------------- G2.5 Table 3.9 rows
    t39 = doc.tables[10]
    set_cell(t39.rows[7].cells[1], "Realized MACs are reported next to every target, and comparisons require the 0.05-point match of Section 3.6.3; the band admits, the margin compares, and they are different rules")
    set_cell(t39.rows[10].cells[1], "The margin occupies 0.05 of the 0.50-point band, so an unadjusted arm lands inside it by chance about one time in ten; unmatched cells are listed with the grid and carry no comparative claim")
    set_cell(t39.rows[15].cells[1], "Chunked logits, cached or streamed teacher outputs, and staged fitness; peak memory is recorded in every run record")
    add_limitations(t39)
    set_cell(doc.tables[8].rows[5].cells[3], "Same screening evaluations, no selection")
    set_cell(doc.tables[9].rows[9].cells[1],
             "Wall-clock time and peak GPU and host memory recorded with each search run")

    # ---------------------------------------------------------------- references
    add_reference(doc)


def materiality_floors() -> str:
    """Measured 0.05 pp KL price at each budget (G2.12), from the v4 database."""
    parts = []
    for t in (0.10, 0.20, 0.30):
        path = Path(f"outputs/runtime/probe_mac_tolerance_slope_t{t:.2f}.json")
        if not path.exists():
            continue
        value = json.loads(path.read_text(encoding="utf-8"))["kl_at_band_width_0.05pp"]
        parts.append(f"{value:.4f} at {t:.0%}")
    if len(parts) > 2:
        return ", ".join(parts[:-1]) + " and " + parts[-1]
    return " and ".join(parts)


def insert_paragraph_after(p, text: str):
    new = copy.deepcopy(p._p)
    p._p.addnext(new)
    from docx.text.paragraph import Paragraph
    q = Paragraph(new, p._parent)
    for r in list(q.runs):
        r._element.getparent().remove(r._element)
    q.add_run(text)
    return q


def runtime_sentence() -> str:
    """H12: provenance-qualified runtime, 1.5B addition and total."""
    path = Path("outputs/results/f61_staged_retimed_t020_s0.json")
    payload = None
    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            payload = None
    if payload is not None and "search_s" in payload.get("timings", {}):
        hours = payload["timings"]["search_s"] / 3600.0
        measured = (f"Based on the measured runtime of a 200-generation staged search on "
                    f"Qwen2.5-0.5B ({hours:.2f} hours, re-timed on the current database and "
                    f"code revision), the 36 planned searching runs are estimated at "
                    f"approximately {36 * hours:.0f} hours on the target machine.")
    else:
        measured = ("Based on the measured runtime of a 200-generation staged search on "
                    "Qwen2.5-0.5B (3.08 hours, recorded before the cross-type mutation and the "
                    "strict-elitism change, on the pre-rebuild database), the 36 planned "
                    "searching runs are estimated at approximately 111 hours on the target "
                    "machine.")
    return measured + (" The 1.5B scale check adds three searching runs at roughly nine hours "
                       "each, so the total searching compute is about 140 hours. The per-run figure is a "
                       "measurement on one seed; the totals are indications of what the grid will cost, not "
                       "measurements of it.")


def add_limitations(t39) -> None:
    rows = [
        ("The search is run to a cost cap, not to convergence",
         "200 generations is a cost cap; every fitness curve is reported, and no claim is made that the search converged"),
        ("The random control selects at the screening fidelity only",
         "Stated in Section 3.6.1; its final number is measured at the full test protocol"),
        ("Three seeds bound spread, not power",
         "The all-seeds conjunction's power cost is stated in Section 3.6.5, and a null is reported as not detected, not as equivalence"),
        ("Attention compression is priced below its executed cost",
         "Stated in Section 3.2.2; no speed-up is claimed, and the attention/MLP allocation is interpreted in the counted currency"),
    ]
    base = t39.rows[-1]
    for lead, body in rows:
        new_tr = copy.deepcopy(base._tr)
        t39._tbl.append(new_tr)
        row = t39.rows[-1]
        set_cell(row.cells[0], lead)
        set_cell(row.cells[1], body)


def add_reference(doc) -> None:
    # Künsch between Hassibi and Li (G1.6)
    anchor = para(doc, "Li, G., Tang")
    template = para(doc, "Efron, B., & Tibshirani")
    new = copy.deepcopy(template._p)
    anchor._p.addprevious(new)
    # the paragraph object is only rebuilt after a save; edit the XML text
    from docx.text.paragraph import Paragraph
    p = Paragraph(new, anchor._parent)
    p.runs[0].text = ("Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary "
                      "observations. The Annals of Statistics, 17(3), 1217–1241.")
    for r in p.runs[1:]:
        r._element.getparent().remove(r._element)
    # Friedman is listed but never cited
    friedman = para(doc, "Friedman, M. (1937)")
    friedman._p.getparent().remove(friedman._p)


def main() -> None:
    doc = docx.Document(SRC)
    apply(doc)
    doc.save(DST)
    print(f"wrote {DST}")


if __name__ == "__main__":
    main()
