"""Helpers for in-place edits of the thesis .docx (python-docx + lxml)."""

from __future__ import annotations

import copy

from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph


def xtext_replace(element, old: str, new: str, allow_multiple: bool = False) -> None:
    """Replace `old` (must occur exactly once) across all w:t nodes under element.

    Inserts the new text into the first touched w:t node, so run formatting
    (bold/italic/sub/superscript) survives around the replaced span.
    """
    ts = list(element.iter(qn("w:t")))
    texts = [t.text or "" for t in ts]
    full = "".join(texts)
    got = full.count(old)
    assert got == 1 or (allow_multiple and got >= 1), f"expected 1 hit, found {got}: {old[:80]!r}"
    i = full.find(old)
    j = i + len(old)
    pos = 0
    spans = []
    for t, tx in zip(ts, texts):
        spans.append((pos, pos + len(tx)))
        pos += len(tx)
    touched = [k for k, (a, b) in enumerate(spans) if b > i and a < j and b > a]
    assert touched, f"no text node for {old[:50]!r}"
    k0, klast = touched[0], touched[-1]
    a0, b0 = spans[k0]
    aL, bL = spans[klast]

    def put(k: int, s: str) -> None:
        t = ts[k]
        t.text = s
        if s != s.strip() or "  " in s:
            t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")

    prefix = texts[k0][: i - a0]
    suffix = texts[klast][j - aL:]
    if k0 == klast:
        put(k0, prefix + new + suffix)
    else:
        put(k0, prefix + new)
        for k in range(k0 + 1, klast):
            put(k, "")
        put(klast, suffix)


def xtext_replace_all(element, old: str, new: str) -> int:
    """Apply xtext_replace once per occurrence of `old` in the element's w:t text."""
    n = 0
    for _ in range(50):
        full = "".join(t.text or "" for t in element.iter(qn("w:t")))
        if old not in full:
            break
        xtext_replace(element, old, new, allow_multiple=True)
        n += 1
    return n


class Editor:
    def __init__(self, path: str):
        from docx import Document
        self.doc = Document(path)

    # -- locating ---------------------------------------------------------
    def find(self, substr: str, nth: int = 0):
        hits = [p for p in self.doc.paragraphs if substr in p.text]
        assert hits, f"no paragraph contains {substr!r}"
        assert len(hits) == 1 or nth < len(hits), f"{len(hits)} paragraphs contain {substr!r}"
        return hits[nth]

    def replace(self, substr: str, old: str, new: str) -> Paragraph:
        p = self.find(substr)
        xtext_replace(p._p, old, new)
        return p

    def set_text(self, substr: str, new_text: str) -> Paragraph:
        """Replace the whole paragraph text, keeping the first run's formatting."""
        p = self.find(substr)
        ts = list(p._p.iter(qn("w:t")))
        assert ts
        ts[0].text = new_text
        ts[0].set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        for t in ts[1:]:
            t.text = ""
        return p

    # -- inserting / deleting --------------------------------------------
    def new_after(self, ref_para: Paragraph, text: str) -> Paragraph:
        el = copy.deepcopy(ref_para._p)
        for child in list(el):
            if child.tag != qn("w:pPr"):
                el.remove(child)
        runs = ref_para._p.findall(qn("w:r"))
        rpr = None
        for r in runs:
            if r.find(qn("w:rPr")) is not None and not (r.findtext(qn("w:t")) or "").strip() == "":
                if r.find(qn("w:rPr")) is not None:
                    rpr = copy.deepcopy(r.find(qn("w:rPr")))
                break
        r = OxmlElement("w:r")
        if rpr is not None:
            r.append(rpr)
        t = OxmlElement("w:t")
        t.text = text
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        r.append(t)
        el.append(r)
        ref_para._p.addnext(el)
        return Paragraph(el, ref_para._parent)

    def new_before(self, ref_para: Paragraph, text: str) -> Paragraph:
        p = self.new_after(ref_para, text)
        ref_para._p.addprevious(p._p)
        return p

    def clone_heading_after(self, ref_heading: Paragraph, text: str) -> Paragraph:
        """Clone a heading paragraph's style/pPr and set the given text."""
        el = copy.deepcopy(ref_heading._p)
        runs = el.findall(qn("w:r"))
        ts = list(el.iter(qn("w:t")))
        assert ts
        # keep only the first run shell (rPr + one w:t) like the heading has one run
        ts[0].text = text
        ts[0].set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        for t in ts[1:]:
            t.text = ""
        ref_heading._p.addnext(el)
        return Paragraph(el, ref_heading._parent)

    def delete(self, para: Paragraph) -> None:
        para._p.getparent().remove(para._p)

    def move_after(self, para: Paragraph, anchor: Paragraph) -> None:
        anchor._p.addnext(para._p)

    # -- tables -----------------------------------------------------------
    def cell_replace(self, table_i: int, row: int, col: int, old: str, new: str) -> None:
        tc = self.doc.tables[table_i].rows[row].cells[col]._tc
        xtext_replace(tc, old, new)

    def cell_set(self, table_i: int, row: int, col: int, new: str) -> None:
        tc = self.doc.tables[table_i].rows[row].cells[col]._tc
        ts = list(tc.iter(qn("w:t")))
        assert ts
        ts[0].text = new
        ts[0].set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        for t in ts[1:]:
            t.text = ""

    def table_text(self, table_i: int) -> list[list[str]]:
        return [[c.text for c in r.cells] for r in self.doc.tables[table_i].rows]

    def save(self, path: str) -> None:
        self.doc.save(path)
