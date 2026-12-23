"""Apply the Chapter 1-2 decisions of the 2026-12-23 review to the paper .docx.

Run from the repo root:
    ./.venv/Scripts/python.exe docs/audit/final_paper/apply_review_2026_12_23_paper_p1.py

Covers D3.2 (RQ1 wording), D4 (scope of claim), D5.1 (search-studies paragraphs +
softened P229), D6.1/D6.2 (E2/E3), D15.1/D31.1 (objective wording + RQ tags),
D20.1 (LoRAPrune label), D22.1 (OATS, ARMOR, OptiShear, LS-PRISM), D23.1
(Crismundo sentence), D27.1 (LowRankArena), D28.1 (move statistics out of 1.4),
D29.1 (2.3 retitle, new 2.4, renumber 2.4-2.6 -> 2.5-2.7), D32.1 (G = I closing
sentence), D14.1 (Eq. 2.7 and the variance formula).
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph

sys.path.insert(0, str(Path(__file__).resolve().parent))
from docx_edit_lib import Editor, xtext_replace, xtext_replace_all  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
DOCX = REPO / "docs/thesis/HaganasSerateVillanueva_Thesis.docx"
WP = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def replace_many(ed: Editor, old: str, new: str, minimum: int = 1) -> int:
    hits = [p for p in ed.doc.paragraphs if old in p.text]
    assert len(hits) >= minimum, f"no paragraph contains {old!r}"
    for p in hits:
        xtext_replace_all(p._p, old, new)
    return len(hits)


def replace_in_tables(ed: Editor, old: str, new: str, minimum: int = 1) -> int:
    n = 0
    p_old = lambda s: s  # noqa: E731
    for t in ed.doc.tables:
        for row in t.rows:
            for c in row.cells:
                if old in c.text:
                    xtext_replace(c._tc, old, new)
                    n += 1
    assert n >= minimum, f"no table cell contains {old!r}"
    return n


def main() -> int:
    ed = Editor(str(DOCX))

    # ---------------------------------------------------- TOC & headings --
    def set_number(title_substr: str, old: str, new: str, expect: int = 2) -> None:
        """Rename the leading w:t number in TOC + heading paragraphs that carry `title_substr`."""
        hits = [p for p in ed.doc.paragraphs if title_substr in p.text]
        done = 0
        for p in hits:
            for t in p._p.iter(qn("w:t")):
                if (t.text or "").strip() == old:
                    t.text = new
                    done += 1
                    break
        assert done == expect, (title_substr, old, done)

    set_number("Single-Operator Non-Uniform and Evolutionary Search Spaces", "2.3",
               "2.3")  # no-op guard; title is renamed below
    # retitle 2.3 (TOC entry + heading both carry the title in one w:t)
    for p in ed.doc.paragraphs:
        if "Single-Operator Non-Uniform and Evolutionary Search Spaces" in p.text:
            xtext_replace(p._p, "Single-Operator Non-Uniform and Evolutionary Search Spaces", "Search-Based Allocation")

    # insert the new 2.4 line into the Table of Contents right after the 2.3 line
    toc23 = ed.find("2.3\tSearch-Based Allocation\t12")
    new_toc = copy.deepcopy(toc23._p)
    ts = list(new_toc.iter(qn("w:t")))
    assert [t.text for t in ts[:3]] == ["2.3", "Search-Based Allocation", "12"], [t.text for t in ts]
    ts[0].text = "2.4"
    ts[1].text = "Methods That Combine Pruning and Low-Rank Compression"
    ts[2].text = "13"
    toc23._p.addnext(new_toc)

    # renumber old 2.4/2.5/2.6 and their subsections in the TOC and the headings
    for title, old, new in [
        ("Second-Order Information in Post-Training Compression", "2.4", "2.5"),
        ("Synthesis and Identification of the Research Gap", "2.5", "2.6"),
        ("Theoretical Framework", "2.6", "2.7"),
        ("Transformer Architecture", "2.6.1", "2.7.1"),
        ("Computational Complexity and Multiply-Accumulate Operations", "2.6.2", "2.7.2"),
        ("Training-Free Compression and Layer-Wise Reconstruction", "2.6.3", "2.7.3"),
        ("Optimal Brain Surgeon and Structured Pruning", "2.6.4", "2.7.4"),
        ("Activation-Aware Singular Value Decomposition", "2.6.5", "2.7.5"),
        ("Evolutionary Optimization", "2.6.6", "2.7.6"),
        ("Language Model Evaluation Metrics", "2.6.7", "2.7.7"),
        ("Statistical Foundations", "2.6.8", "2.7.8"),
    ]:
        # after the new 2.4 TOC entry there is one extra paragraph; headings + TOC = 2 hits
        set_number(title, old, new, expect=2)

    # ---------------------------------------------------------- Chapter 1 --
    # D3.2 / D4: RQ1 now names SVD-only; the claim covers three rivals
    ed.replace("RQ1. At which of the three whole-model MAC budgets",
               "than both the fixed-rule and OBS-only searches at matched cost?",
               "than the fixed-rule, OBS-only and SVD-only searches at matched cost?")
    ed.replace("The gaps identified in Section 2.5",
               "The gaps identified in Section 2.5", "The gaps identified in Section 2.6")
    ed.replace("or a search restricted to pruning.",
               "or a search restricted to pruning.",
               "or a search restricted to one operator family (OBS-only or SVD-only).")
    ed.replace("This study will develop and evaluate EvoHybrid-SLM",
               "than both fixed-rule search and OBS-only search at matched whole-model MAC budgets.",
               "than fixed-rule, OBS-only and SVD-only searches at matched whole-model MAC budgets.")

    # D31.1: RQ tags on the five specific objectives
    for anchor, tag in [
        ("against its executable matrix dimensions.", " Serves RQ1."),
        ("and assess the stability of the calibration estimates.", " Serves RQ1."),
        ("satisfies its whole-model MAC budget.", " Serves RQ3."),
        ("and compression level of each block.", " Serves RQ1 and RQ2."),
        ("across attention and MLP blocks.", " Serves RQ1, RQ2 and RQ3."),
    ]:
        ed.replace("Specific Objectives" if False else anchor, anchor, anchor + tag)

    # D23.1: Crismundo supports the CAIR launch only; the roadmap clause is dropped
    ed.replace("In July 2024, the Philippine Department of Trade and Industry launched",
               "In July 2024, the Philippine Department of Trade and Industry launched the National AI Strategy Roadmap 2.0 and the Center for AI Research (Crismundo, 2024).",
               "In July 2024, the Philippine Department of Trade and Industry launched the Center for AI Research (Crismundo, 2024).")

    # D28.1: shorten 1.4 (statistics move to 3.6); D1.1/D1.2 disclosure; D2.1 recast
    ed.set_text("The study will use separate portions of the WikiText-2 training text for covariance estimation and search fitness.",
                "The study will use separate portions of the WikiText-2 training text for covariance estimation and search fitness. "
                "Preliminary evaluations used the test stream to check scoring, coverage, and dependence between neighboring windows (Appendix 3.G). "
                "Before this proposal was finalized, one-seed pilot runs at the 20% budget were also scored on the test stream; they are exploratory and are not part of the confirmatory analysis. "
                "The confirmatory evaluation uses the WikiText-2 validation split, which the preliminary checks did not use. "
                "The study will exclude test outcomes from candidate selection, fitness evaluation, and budget matching.")
    ed.set_text("At each budget, five evolutionary searches use seeds 0, 1 and 2.",
                "At each budget, five evolutionary searches use seeds 0, 1 and 2. The OBS-only and SVD-only searches each use one operator family. "
                "Fixed-rule search uses SVD for attention and OBS for MLP blocks. For each budget and seed, every searching arm starts from the same screened allocation, "
                "expressed in its own permitted operators and repaired into the band. Standard EvoHybrid-SLM receives that parent and allows both operators during evolution; "
                "a hybrid baseline with fixed-rule initialization instead starts from a deterministic fixed-rule allocation and then allows either operator. "
                "All five searches use the same staged fitness schedule without fine-tuning.")
    ed.set_text("At each budget and seed, the study compares standard EvoHybrid-SLM",
                "At each budget and seed, the study compares standard EvoHybrid-SLM with fixed-rule, OBS-only and SVD-only search to answer RQ1. "
                "Random search and the two allocations built from a shared compression fraction provide supporting comparisons. "
                "Budget repair may leave individual blocks at different levels. Section 3.5.5 compares standard EvoHybrid-SLM with a hybrid search "
                "initialized from the fixed rule to examine sensitivity to initialization.")
    ed.delete(ed.find("Test KL divergence and perplexity will use the same scored positions"))  # old P196
    ed.delete(ed.find("At a given budget, EvoHybrid-SLM must have lower test KL than both confirmatory rivals"))  # old P197

    # ---------------------------------------------------------- Chapter 2 --
    ed.set_text("This chapter reviews how prior studies choose compression operators",
                "This chapter reviews how prior studies choose compression operators and allocate reductions across a model. "
                "Section 2.1 describes the systematic review. Sections 2.2–2.5 examine fixed assignments, search-based allocation, "
                "methods that combine pruning and low-rank compression, and second-order information. "
                "Section 2.6 identifies the questions that motivate the comparison, and Section 2.7 defines the concepts used in Chapter 3. "
                "An asterisk in Appendix A identifies each of the 40 studies included in the review.")
    ed.replace("the thematic analysis in Sections 2.2 to 2.5.", "Sections 2.2 to 2.5.", "Sections 2.2 to 2.6.")

    # D6.1 / D6.2: exclusion rules E3 and E2
    ed.cell_replace(0, 3, 1,
                    "E3. Uses uniform or heuristic compression levels without a search, or addresses none of the review tracks",
                    "E3. Track B only: uses uniform or heuristic levels without a search; or addresses none of the review tracks")
    ed.cell_replace(0, 2, 1,
                    "E2. Relies only on quantization, distillation, unstructured or N:M sparsity, token or KV-cache compression, or derives the compressed structure from training itself (learned masks, distillation, continued pre-training)",
                    "E2. Relies only on quantization, distillation, unstructured or N:M sparsity, token or KV-cache compression, or derives the compressed structure from training itself (learned masks, distillation, continued pre-training), except under Track D (foundational OBS-family weight-update methods, including unstructured second-order pruning such as SparseGPT)")

    # D5.1: representative studies, not all 40, are discussed in the text
    ed.set_text("As illustrated in Table 2.2, the included studies fall into five categories.",
                "As illustrated in Table 2.2, the included studies fall into five categories. "
                "Representative studies are discussed in Sections 2.2 to 2.6; Table 2.2 lists all included studies by category.")

    # D29.1: 2.3 retitled; search-studies paragraphs; new 2.4; reorder
    p240 = ed.find("EvoPress uses an elitist (1+λ) search over precomputed layer candidates")
    p241 = ed.find("In contrast, other studies have explored combining different compression modalities")
    p242 = ed.find("A related study outside the 40-paper review set, LS-PRISM")
    p243 = ed.find("The comparison here concerns two structured alternatives at the level of a complete attention or MLP block")

    q1 = ("Several other studies search the allocation of structured pruning across layers or blocks. LLaMA-NAS searches sub-network architectures "
          "(Sarah et al., 2024), and the training-free architecture search of Shen et al. (2024) identifies subnets that keep the original weights and "
          "then rectifies them with a small calibrated pass. Self-Pruner uses a large language model to generate and select candidates for the layer-wise "
          "pruning rate (Huang et al., 2025). Týr-the-Pruner builds a supernet of locally pruned layers and searches for the sparsity distribution under a "
          "global target (Li et al., 2025). EvoP searches pruning patterns with a cluster-based calibration sample (Wu et al., 2025), and SliMOO searches "
          "depth-pruning masks with a multi-objective evolutionary algorithm guided by a task–layer importance map (Li et al., 2026b). GeLaCo searches "
          "layers to collapse under a fitness that combines residual-update similarity with KL divergence (Ponce et al., 2025). OptiShear searches the "
          "pruning metric and the layer-wise sparsity ratios jointly with an evolutionary algorithm (Liu et al., 2025). Across this group the search space "
          "is a configuration of layer, head, channel or rank levels; candidates are scored by the model's loss or by a local reconstruction, similarity "
          "or gradient proxy; and the budget is a parameter count, a latency target or a measured runtime.")
    q2 = ("A further group allocates compression through search procedures other than an evolutionary population. Bayesian optimization allocates low-rank "
          "dimensions per layer (Ji et al., 2024). Automated sub-network search prunes attention heads, neurons and layers under an on-device latency "
          "objective (Sukthanker et al., 2024). GPTailor treats depth pruning as layer cutting, selection and merging from fine-tuned variants, optimized by "
          "zero-order search (Su et al., 2025). A multi-objective framework removes latency-costly components and then applies parallel Bayesian optimization "
          "to allocate layer-wise sparsity under a latency constraint (Ali et al., 2026). SNIPER solves a binary knapsack over depth and width components "
          "and then prunes finely to meet a compression budget (Goel et al., 2026), and an exact enumeration of layer subsets shows that the best layers to "
          "remove depend on whether the removed layers are repaired (Su et al., 2026). Joint structural pruning and mixed-precision quantization is learnt "
          "within one search space (La et al., 2026). TraceNAS searches depth and width pruning with a training-free gradient-correlation proxy (Malettira et "
          "al., 2026). For SVD-based compression, a layer-wise error-model search allocates ranks with an integer program guided by local and global error "
          "surrogates (Thoma et al., 2026). These procedures differ in the budget they enforce (parameters, latency or compute) and in the signal used to rank "
          "candidates, but each returns one compressed model for a fixed global target rather than a choice among different operators for each block.")

    n1 = ed.new_after(p240, q1)
    n2 = ed.new_after(n1, q2)
    # move the 2.3 closing paragraph before the new heading
    ed.move_after(p243, n2)

    # new heading 2.4 (clone the 2.3 heading shell)
    h23 = next(p for p in ed.doc.paragraphs
               if p.style is not None and p.style.name.startswith("Heading 2")
               and p.text.strip() == "2.3\tSearch-Based Allocation")
    h_new = copy.deepcopy(h23._p)
    hts = list(h_new.iter(qn("w:t")))
    assert len(hts) == 2, [t.text for t in hts]
    hts[0].text = "2.4"
    hts[1].text = "Methods That Combine Pruning and Low-Rank Compression"
    p243._p.addnext(h_new)

    # D20.1: LoRAPrune is outside the 40-paper review set
    xtext_replace(p241._p,
                  "LoRAPrune combines pruning with low-rank parameter-efficient fine-tuning (Zhang et al., 2023).",
                  "A related study outside the 40-paper review set, LoRAPrune, combines pruning with low-rank parameter-efficient fine-tuning (Zhang et al., 2023).")

    q3 = ("Other methods combine the two ideas in a fixed form. Wang et al. (2019) parameterize each weight matrix by a low-rank factorization and remove "
          "rank-1 components during training. Olica compresses attention with principal component analysis of the query–key and value–output products and "
          "calibrates the pruned feed-forward layers with low-rank residuals (He & Lin, 2025). SoLA keeps the components that contribute most to the "
          "activation pattern and compresses the remainder by low-rank decomposition, with truncation positions allocated per weight matrix (Huang et al., 2026). "
          "FlexiGPT prunes blocks and replaces them with shared-weight blocks and low-rank adapters learned on a small amount of tokenized data (Smith et al., 2025). "
          "OATS decomposes a weight matrix into a sparse component plus a low-rank component using input second-moment information (Zhang & Papyan, 2025), and "
          "ARMOR factorizes each weight matrix into a 2:4 sparse core wrapped by block-diagonal error-correcting factors (Liu et al., 2026). These methods fix "
          "the combination by construction—a sum, a sequence, or a per-matrix rule—rather than offering structured pruning and low-rank approximation as "
          "alternative operators for the same attention or MLP block at a matched cost, which is the comparison of this study (Section 2.6).")
    ed.new_after(p242, q3)

    # old 2.4 is now 2.5; D27.1 LowRankArena; D32.1 closing sentence
    p247 = ed.find("Despite these advances, the use of second-order information and local approximation objectives")
    q4 = ("A standardized evaluation of five SVD-based methods at matched compression ratios reports unstable rankings and no consistent advantage over "
          "structured pruning under the same budget and precision (Shao et al., 2026). That comparison places each method as a whole against pruning; "
          "it does not offer both operators as alternatives for the same block at a matched counted cost.")
    ed.new_after(p247, q4)
    p249 = ed.find("The study therefore evaluates each selected allocation on the complete model.")
    closing = ("This study uses this local reconstruction objective with output-side curvature fixed to the identity (G = I), the same choice for both "
               "operators (Sections 2.7.3 and 3.3.3); improvements from output-side curvature are outside the scope.")
    ed.new_after(p249, closing)

    # -------------------------------------------------- Table 2.3 additions --
    # (Table index 2 = Table 2.3; row 2 examples gain OptiShear; new row before Proposed study)
    ed.cell_replace(2, 2, 1, "EvoPress (Sieberling et al., 2024) and DarwinLM (Tang et al., 2025)",
                    "EvoPress (Sieberling et al., 2024), DarwinLM (Tang et al., 2025) and OptiShear (Liu et al., 2025)")
    t23 = ed.doc.tables[2]
    src_tr = t23.rows[3]._tr  # Operator design row is a full-width body row (7 cells)
    new_tr = copy.deepcopy(src_tr)
    t23.rows[4]._tr.addprevious(new_tr)
    t23 = ed.doc.tables[2]
    cells = ["Sequential, composite or per-matrix combination",
             "LoSparse (Li et al., 2023), LPAF (Ren & Zhu, 2023), LS-PRISM (Tao et al., 2025), OATS (Zhang & Papyan, 2025) and ARMOR (Liu et al., 2026)",
             "Fixed by the method or chosen per matrix", "Weight matrix or layer",
             "Method-specific ratio, rank or accuracy change", "Weight, activation or accuracy statistics",
             "Does a fixed combination outperform choosing the operator per block under one budget?"]
    for j, txt in enumerate(cells):
        ed.cell_set(2, 4, j, txt)

    # D29.1: remaining cross-references to the shifted sections
    ed.replace("Section 2.6 defines the underlying concepts", "Section 2.6 defines", "Section 2.7 defines")
    for n in range(1, 9):
        replace_many(ed, f"Section 2.6.{n}", f"Section 2.7.{n}", minimum=0)
        replace_many(ed, f"Sections 2.6.{n}", f"Sections 2.7.{n}", minimum=0)
    replace_many(ed, "given in Section 2.6, and the detailed", "given in Section 2.7, and the detailed")

    # --------------------------------------------------------- D14.1 maths --
    # Equation 2.7: X is used where S (the whitening matrix) is meant
    p291 = ed.find("\tA = UrΣr, B = VrTS, Ŵ = AB, ‖ WXŴX ‖2F = Σi>r σi2")
    xtext_replace(p291._p, "‖ WX − ŴX ‖", "‖ (W − Ŵ) S ‖")

    # 2.7.8 variance formula: rebuild the sdt-wrapped paragraph with real sub/superscripts
    sdt = None
    for s in ed.doc.element.body.iter(qn("w:sdt")):
        txt = "".join(t.text or "" for t in s.iter(qn("w:t")))
        if "autocovariances" in txt:
            sdt = s
            break
    assert sdt is not None
    p_el = sdt.getparent()          # the sdt wraps a run inside the w:p
    assert p_el.tag == qn("w:p"), p_el.tag
    r_old = sdt.find(".//" + qn("w:r"))
    rpr = copy.deepcopy(r_old.find(qn("w:rPr")))
    for child in list(p_el):
        if child.tag != qn("w:pPr"):
            p_el.remove(child)

    segments = [
        ("Intervals that assume independent observations can understate uncertainty when neighboring windows share a topic or writing style. For a stationary series with autocovariances ", ""),
        ("γ", ""), ("k", "sub"),
        (", the variance of the mean of ", ""),
        ("N", ""),
        (" observations is ", ""),
        ("(1/N)[γ", ""), ("0", "sub"),
        (" + 2Σ", ""), ("k=1", "sub"), ("N−1", "sup"),
        ("(1 − k/N)", ""), ("γ", ""), ("k", "sub"),
        ("], which exceeds γ", ""), ("0", "sub"), ("/N when the weighted sum of lagged autocovariances is positive.", ""),
    ]
    for text, mode in segments:
        r = OxmlElement("w:r")
        rr = copy.deepcopy(rpr)
        if mode:
            va = OxmlElement("w:vertAlign")
            va.set(qn("w:val"), "subscript" if mode == "sub" else "superscript")
            rr.append(va)
        r.append(rr)
        t = OxmlElement("w:t")
        t.text = text
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        r.append(t)
        p_el.append(r)

    # ---------------------------------------------- bibliography entries --
    bib_template = ed.find("Tao, R., Chen, H., Guo, Y.")

    def add_ref(after_substr: str, text: str) -> None:
        ref = ed.find(after_substr)
        par = ed.new_after(ref, text)
        # references use the body style of the template paragraph (all runs)
        assert par is not None

    add_ref("Sarah, A., Sridhar, S. N.",
            "Shao, Z., Zhang, L., Cui, K., Wu, W., Kim, J., Wang, Y., Jiang, T., Ye, H., Wang, Q., Yang, F., Zhuo, D., Chen, Y., & Li, H. (2026). LowRankArena: A standardized evaluation platform for SVD-based LLM compression (arXiv:2608.26389). arXiv. https://arxiv.org/abs/2608.26389")
    add_ref("Ling, G., Wang, Z., Yan, Y.",
            "Liu, L., Liu, A., Wang, M., Zhao, T., & Yang, L. F. (2026). ARMOR: High-performance semi-structured pruning via adaptive matrix factorization (arXiv:2510.05528). arXiv. https://arxiv.org/abs/2510.05528")
    add_ref("ARMOR: High-performance semi-structured pruning",
            "Liu, S., He, B., Wu, H., & Song, L. (2025). OptiShear: Beyond one-size-fits-all pruning via evolutionary metric search for large language models (arXiv:2502.10735). arXiv. https://arxiv.org/abs/2502.10735")
    add_ref("Zhang, M., Shen, C., Yang, Z.",
            "Zhang, S., & Papyan, V. (2025). OATS: Outlier-aware pruning through sparse and low rank decomposition (arXiv:2409.13652). arXiv. https://arxiv.org/abs/2409.13652")

    ed.save(str(DOCX))
    print("saved", DOCX)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
