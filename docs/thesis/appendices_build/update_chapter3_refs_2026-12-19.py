"""Update the Chapter 3 appendix references to the trimmed appendices (2026-12-19).

Input : docs/thesis/appendices_build/Chapter3_updated.pre-fix.docx
Output: docs/thesis/Chapter3_updated.docx

The trimmed appendices (docs/thesis/CSC198_Chapter3_Appendices_trimmed.docx) removed:
  - 3.C.4's "Rejected alternative" paragraph;
  - 3.E's 3.E.2 Distributed Backend, 3.E.3 Validation Status, 3.E.4 Run Record Fields (3.E is now
    "Run-Time Evaluation Settings" with one table, 3.E.1);
  - Table 3.B.2 (3.B.3 is one sentence now);
  - Table 3.D.1's two implementation rows, Table 3.F.1's implementation group.

So the chapter is edited where a reference or a promise now points at something absent:
  1. §3.4.5, para "The distributed architecture, preliminary engineering trials, and outstanding
     validation requirements are documented in Appendix 3.E." — Appendix 3.E no longer contains
     any of that; the sentence is deleted (the preceding paragraph already says the backend is
     experimental and single-GPU is the reference environment).
  2. §3.4.4 cross-type bullet — the rejected-variant sentence with its "(Appendix 3.C.4)" was
     already rewritten in this copy (no "cost-matched variant" sentence remains); check it.
  3. §3.5.3, the sentence "Appendix 3.B gives the pilot design, the agreement at each budget,
     and the staged-versus-flat comparison." — 3.B.3 no longer has a table but the comparison
     result sentence remains, and 3.B.1-3.B.2 gives the design + agreement; keeps pointing to 3.B.
     No edit needed (still true).
  4. §3.1.1 "Run-time settings are listed in Appendix 3.E." — still true (3.E.1 table). No edit.
  5. §3.4.2 "(Appendix 3.E)" for batch/chunk settings — still true (Table 3.E.1). No edit.
  6. §3.5.3 "Appendix 3.C shows that the margin is representable on both ladders and how often
     an unadjusted arm falls inside it." — 3.C.3 still has the representability and the reworded
     chance clause; keep, but "how often" now points at "at most about one time in ten" (a bound).
     Reword to "how often an unadjusted arm can land inside it". (wording only)
  7. §3.3.4 level-switch bullet "(Appendix 3.C)" for the SVD-rank residual — 3.C.2 keeps
     "SVD pairing" (the measured mismatch); the "Level-switch residual" paragraph was removed,
     so the residual claim itself is no longer in the appendix. Reword the reference to the
     measured pairing mismatch: "the rank residual is bounded by the pairing tolerance
     (Appendix 3.C.2)" -> simpler: keep "(Appendix 3.C)" because 3.C.2's SVD pairing paragraph
     states the worst-case mismatch; acceptable. Leave.
  8. Collapse the §3.4.4 sentence that references Appendix 3.C.4? None exists in this copy
     (rewritten already). Check.
"""
from __future__ import annotations

from pathlib import Path

from docx import Document

HERE = Path(__file__).resolve().parent
SRC = HERE / "Chapter3_updated.pre-fix.docx"
HERESUB = HERE.parent
DST = HERESUB / "Chapter3_updated.docx"


def replace_in_runs(par, old, new):
    """Replace `old` with `new` inside a paragraph, crossing run boundaries."""
    full = par.text
    if old not in full:
        return False
    if len(par.runs) == 0:
        par.add_run(new)
        return True
    # simple case: old sits inside one run
    for r in par.runs:
        if old in r.text:
            r.text = r.text.replace(old, new)
            return True
    # cross-run: rebuild text in first run of the span
    # find which runs cover the span
    pos = 0
    spans = []
    for r in par.runs:
        spans.append((pos, pos + len(r.text), r))
        pos += len(r.text)
    start = full.index(old)
    end = start + len(old)
    touched = [r for (a, b, r) in spans if b > start and a < end]
    if not touched:
        return False
    # put the new text into the first touched run, trim the others
    first = touched[0]
    first_start = next(a for (a, b, r) in spans if r is first)
    prefix = first.text[: start - first_start]
    last = touched[-1]
    last_start = next(a for (a, b, r) in spans if r is last)
    suffix = last.text[end - last_start:]
    first.text = prefix + new + (suffix if len(touched) == 1 else "")
    for r in touched[1:]:
        if r is last:
            r.text = suffix
        else:
            r.text = ""
    return True


def main():
    doc = Document(str(SRC))
    log = []

    # 1. drop the Appendix 3.E promise in 3.4.5
    for i, p in enumerate(doc.paragraphs):
        if p.text.strip().startswith("The distributed architecture, preliminary engineering trials"):
            p._p.getparent().remove(p._p)
            log.append(f"deleted para {i}: 3.4.5 Appendix 3.E promise")
            break

    # 2. 'how often an unadjusted arm falls inside it' -> 'can land inside it' (3.C.3 reworded to a bound)
    for i, p in enumerate(doc.paragraphs):
        if "how often an unadjusted arm falls inside it" in p.text:
            ok = replace_in_runs(p, "how often an unadjusted arm falls inside it",
                                 "how often an unadjusted arm can land inside it")
            log.append(f"para {i}: reworded the 3.C.3 pointer ({ok})")
            break

    # 3. paragraph "Run-time settings are listed in Appendix 3.E." — 3.E is now settings only; still true.
    # 4. verify no other dangling references to the removed appendix parts
    body = "\n".join(p.text for p in doc.paragraphs)
    for t in doc.tables:
        for row in t.rows:
            for c in row.cells:
                body += "\n" + c.text
    for tok in ("Appendix 3.C.4", "3.E.2", "3.E.3", "3.E.4", "Table 3.E.2", "Table 3.B.2"):
        if tok in body:
            raise RuntimeError(f"dangling token still present: {tok}")

    doc.save(str(DST))
    for line in log:
        print("-", line)
    print("saved", DST, "paras", len(doc.paragraphs), "tables", len(doc.tables))


if __name__ == "__main__":
    main()
