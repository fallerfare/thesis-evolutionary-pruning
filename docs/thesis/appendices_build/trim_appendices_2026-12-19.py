"""Trim the Chapter 3 appendices (revised-3) to the load-bearing set.

Input : docs/thesis/appendices_build/CSC198_Chapter3_Appendices_revised-3.pre-trim.docx
Output: docs/thesis/CSC198_Chapter3_Appendices_trimmed.docx

Rules applied (see docs/audit/chapter3/chapter3_external_copy_audit_2026-12-19.md §7 and the
selection note in docs/thesis/appendices_build/trim_mapping.md):
  * drop rejected/removed alternatives: 3.C.4 "Rejected alternative" paragraph and the 3.G
    "Removed omnibus test" paragraph, with the now-orphaned citations they alone carried
    (Appendix 3.C sentence in ch.3; 3.F cross-type basis cell);
  * shrink 3.E to the run-time settings table only (drop 3.E.2, 3.E.3 incl. Table 3.E.2,
    3.E.4 and the 3.E.1 closing paragraph), renaming the heading;
  * drop the two implementation-test rows of Table 3.D.1 and the two implementation rows
    (group + rows) of Table 3.F.1;
  * 3.B.3: keep the one-seed staged-versus-flat result as one sentence, drop Table 3.B.2 and
    the cost extrapolation;
  * 3.C.2: drop the "Level-switch residual" probe paragraph (not a derivation);
  * 3.C.3: reword the chance-of-landing-in-margin clause ("at most about one in ten");
  * drop Appendix-only reference entries that no remaining appendix text cites:
    Hedin? no - Holm, Künsch, Moritz, Politis & Romano (they stay in the chapter reference list).
The docx is edited in place (runs preserved) with python-docx; nothing else is touched.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

from docx import Document

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SRC = HERE / "CSC198_Chapter3_Appendices_revised-3.pre-trim.docx"
DST = HERE.parent / "CSC198_Chapter3_Appendices_trimmed.docx"


def ptext(p):
    return p.text.strip()


def find_para(doc, startswith=None, contains=None):
    hits = []
    for i, p in enumerate(doc.paragraphs):
        t = ptext(p)
        if startswith is not None and t.startswith(startswith):
            hits.append(i)
        elif contains is not None and contains in t:
            hits.append(i)
    return hits


def delete_para(p):
    el = p._p
    el.getparent().remove(el)


def delete_table_after_para(doc, para):
    """Delete the first table element following the paragraph element."""
    el = para._p
    nxt = el.getnext()
    while nxt is not None and nxt.tag.split("}")[1] != "tbl":
        nxt = nxt.getnext()
    if nxt is None:
        raise RuntimeError("no table after: " + para.text[:50])
    nxt.getparent().remove(nxt)


def delete_empty_after(el):
    nxt = el.getnext()
    if nxt is not None and nxt.tag.split("}")[1] == "p":
        from docx.text.paragraph import Paragraph
        par = Paragraph(nxt, el.getparent())
        if not ptext(par):
            delete_para(par)


def delete_para_and_table(doc, para):
    delete_table_after_para(doc, para)
    delete_para(para)
    delete_empty_after(para._p) if para._p.getparent() is not None else None


def set_paragraph_text(par, new_text):
    """Replace the text of a paragraph, keeping the first run's formatting."""
    runs = par.runs
    if not runs:
        par.add_run(new_text)
        return
    runs[0].text = new_text
    for r in runs[1:]:
        r.text = ""


def delete_row(table, row):
    tr = row._tr
    tr.getparent().remove(tr)


def main():
    doc = Document(str(SRC))
    log = []

    # ---------- 3.B.3: one sentence, no table, no cost extrapolation ----------
    i = find_para(doc, startswith="A full 200-generation search with the staged schedule")[0]
    set_paragraph_text(doc.paragraphs[i],
                       "A full 200-generation search with the staged schedule was compared with one scored at "
                       "the screening fidelity only (8,192 tokens), from the same start and seed: the staged "
                       "finalist was 0.0137 nats per token better on a held-out 65,536-token block (95% CI "
                       "0.0108 to 0.0165), at 3.77 times the wall-clock cost. This is a one-seed result and "
                       "does not show that the stage sizes are optimal.")
    log.append("3.B.3: result paragraph reduced to one sentence (Table 3.B.2 and cost extrapolation dropped)")
    # caption + table
    cap = find_para(doc, startswith="Table 3.B.2.")[0]
    delete_para_and_table(doc, doc.paragraphs[cap])
    # closing paragraph (now redundant with the sentence above)
    j = find_para(doc, startswith="The staged search produced a measurably better allocation")[0]
    delete_para(doc.paragraphs[j])
    log.append("3.B.3: Table 3.B.2 and closing paragraph deleted")

    # ---------- 3.C.2: drop Level-switch residual ----------
    j = find_para(doc, startswith="Level-switch residual.")[0]
    delete_para(doc.paragraphs[j])
    log.append("3.C.2: 'Level-switch residual' paragraph deleted (probe result, not a derivation)")

    # ---------- 3.C.3: reword the chance clause ----------
    j = find_para(doc, contains="chance about one time in ten")[0]
    par = doc.paragraphs[j]
    old = "The margin occupies a tenth of the band, so an unadjusted arm falls inside it by chance about one time in ten;"
    if old in par.text:
        # paraphrase within its single run
        for r in par.runs:
            if old in r.text:
                r.text = r.text.replace(
                    old,
                    "The margin occupies a tenth of the band, so an unadjusted arm that is otherwise near the "
                    "ceiling can fall inside it by chance, at most about one time in ten;")
                break
        else:
            # text split across runs: rewrite whole paragraph
            txt = par.text.replace(old,
                    "The margin occupies a tenth of the band, so an unadjusted arm that is otherwise near the "
                    "ceiling can fall inside it by chance, at most about one time in ten;")
            set_paragraph_text(par, txt)
        log.append("3.C.3: 'one time in ten' reworded to 'at most about one time in ten'")
    else:
        raise RuntimeError("3.C.3 clause not found")

    # ---------- 3.C.4: drop the Rejected alternative paragraph ----------
    j = find_para(doc, startswith="Rejected alternative.")[0]
    delete_para(doc.paragraphs[j])
    log.append("3.C.4: 'Rejected alternative' paragraph deleted")

    # ---------- 3.D: drop the two implementation rows ----------
    t3d = None
    for t in doc.tables:
        if t.rows[0].cells[0].text.strip() == "Check":
            t3d = t
            break
    assert t3d is not None
    for name in ("Attention module", "Cached generation"):
        for row in list(t3d.rows):
            if row.cells[0].text.strip().startswith(name):
                delete_row(t3d, row)
                log.append(f"3.D Table 3.D.1: row '{name}' deleted")
                break

    # ---------- 3.E: shrink to settings table ----------
    # heading
    h = find_para(doc, startswith="Appendix 3.E ")[0]
    set_paragraph_text(doc.paragraphs[h], "Appendix 3.E Run-Time Evaluation Settings")
    log.append("3.E heading renamed to 'Appendix 3.E Run-Time Evaluation Settings'")
    # drop everything from '3.E.2 Distributed Backend' up to (not including) 'Appendix 3.F'
    start = find_para(doc, startswith="3.E.2 Distributed Backend")[0]
    end = find_para(doc, startswith="Appendix 3.F")[0]
    # collect paragraphs and tables between those element positions in body order
    body = doc.element.body
    paras = list(doc.paragraphs)
    start_el = paras[start]._p
    end_el = paras[end]._p
    el = start_el
    removed = 0
    while el is not None and el is not end_el:
        nxt = el.getnext()
        parent = el.getparent()
        parent.remove(el)
        removed += 1
        el = nxt
    log.append(f"3.E: 3.E.2, 3.E.3 (+Table 3.E.2), 3.E.4 deleted ({removed} body elements)")
    # the 3.E.1 closing paragraph (chunk-size defaults) keeps one factual sentence
    j = find_para(doc, startswith="The KL estimator is mathematically independent")[0]
    set_paragraph_text(doc.paragraphs[j],
        "The KL estimator is independent of the dense-reference chunk size: the KL sum is accumulated per "
        "window and divided by the same token count, so the chunk size changes memory use and setup passes "
        "only. The value used for the grid is recorded in every run record.")
    log.append("3.E.1 closing paragraph: reduced to the independence statement + recorded value")

    # ---------- 3.F table: drop implementation rows, fix two cells ----------
    tf = None
    for t in doc.tables:
        if t.rows[0].cells[0].text.strip() == "Parameter":
            tf = t
            break
    assert tf is not None
    for row in list(tf.rows):
        if row.cells[0].text.strip().startswith("Implementation ("):
            delete_row(tf, row)
            log.append("3.F Table 3.F.1: 'Implementation' group row deleted")
            continue
        label = row.cells[0].text.strip()
        if label.startswith("Batch sizes, chunks, precision") or label == "Scheduler":
            delete_row(tf, row)
            log.append(f"3.F Table 3.F.1: row '{label}' deleted")
            continue
        if label.startswith("Cross-type probability"):
            row.cells[4].text = "One-rung variant with band repair; declared, not tuned"
            log.append("3.F Table 3.F.1: cross-type basis cell no longer cites a rejected variant")
        if label.startswith("Matching move limit"):
            row.cells[4].text = "Section 3.5.3"
            log.append("3.F Table 3.F.1: matching move limit reference kept as Section 3.5.3")

    # ---------- 3.G: drop Removed omnibus test ----------
    j = find_para(doc, startswith="Removed omnibus test.")[0]
    delete_para(doc.paragraphs[j])
    log.append("3.G: 'Removed omnibus test' paragraph deleted")

    # ---------- references: drop entries no surviving text cites ----------
    refs_start = find_para(doc, startswith="References Cited in the Appendices")[0]
    body_text = "\n".join(p.text for p in doc.paragraphs[:refs_start])
    for key, label in (("Holm,", "Holm"), ("Künsch,", "Künsch"), ("Moritz,", "Moritz"),
                       ("Politis,", "Politis")):
        for p in list(doc.paragraphs):
            if ptext(p).startswith(key):
                surname = label
                if surname in body_text:
                    raise RuntimeError(f"stray citation of {surname} still in body; not deleting ref")
                delete_para(p)
                log.append(f"References: entry '{label}' deleted (no surviving appendix text cites it)")
                break

    # ---------- sanity: no dangling refs ----------
    body_text = "\n".join(p.text for p in doc.paragraphs)
    for token in ("Appendix 3.C.4", "Table 3.E.2", "3.E.2", "3.E.3", "3.E.4"):
        if token in body_text:
            raise RuntimeError(f"dangling token still present: {token}")

    doc.save(str(DST))
    for line in log:
        print("-", line)
    print("saved", DST, "paragraphs:", len(doc.paragraphs), "tables:", len(doc.tables))


if __name__ == "__main__":
    main()
