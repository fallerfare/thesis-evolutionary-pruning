#!/usr/bin/env python
"""Check that the markdown draft and the docx deliverable agree.

The markdown (CSC198_Chapter3_draft.md) is the source for quick content iteration and the
docx (CSC198_Chapter3.docx) is the deliverable. This reports, paragraph by paragraph and
table by table, where the two have drifted, so an edit made in one and not the other is
visible before the docx is handed over.

Usage:  ./.venv/Scripts/python.exe docs/thesis/sync_check.py [--verbose]

Exit code 0 = in sync, 1 = drift. Equations are compared by number only, because the
markdown holds LaTeX and the docx holds the rendered text.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import docx
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

HERE = Path(__file__).resolve().parent
DOCX = HERE / "CSC198_Chapter3.docx"
MD = HERE / "CSC198_Chapter3_draft.md"

EQUATION = re.compile(r"\(3\.\d+\)\s*$")
NORMALISE = [
    (re.compile(r"\*+"), ""),        # markdown emphasis
    (re.compile(r"`+"), ""),
    (re.compile(r"^#+\s*"), ""),
    (re.compile(r"^\s*[-*+]\s+"), ""),
    (re.compile(r"\s+"), " "),
]


def norm(text: str) -> str:
    t = text.replace("\r", "").replace("\x07", "").replace("\u00a0", " ")
    for pat, rep in NORMALISE:
        t = pat.sub(rep, t)
    return t.strip()


def docx_blocks(path: Path):
    d = docx.Document(str(path))
    for child in d.element.body.iterchildren():
        if child.tag == qn("w:p"):
            yield Paragraph(child, d)
        elif child.tag == qn("w:tbl"):
            yield Table(child, d)


def md_blocks(path: Path):
    """Yield ('p', text) and ('t', rows) blocks, skipping fenced chunks and images."""
    lines = path.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("$$"):
            i += 1
            continue
        if line.startswith("!["):
            i += 1
            continue
        if line.lstrip().startswith("|"):
            rows = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                protected = lines[i].strip().replace("\\|", "\x00")
                cells = [c.strip().replace("\x00", "|")
                         for c in protected.strip("|").split("|")]
                if not all(re.fullmatch(r"-{3,}", c) for c in cells):
                    rows.append(cells)
                i += 1
            yield ("t", rows)
            continue
        if line.strip():
            yield ("p", norm(line))
        i += 1


def main() -> int:
    verbose = "--verbose" in sys.argv
    for f in (DOCX, MD):
        if not f.exists():
            print(f"missing: {f}")
            return 1

    d_paras, d_tables, d_eqs, d_figs = [], [], [], 0
    for b in docx_blocks(DOCX):
        if isinstance(b, Table):
            d_tables.append([[norm(c.text) for c in r.cells] for r in b.rows])
            continue
        txt = b.text
        if EQUATION.search(txt.strip()):
            m = re.search(r"\(3\.(\d+)\)", txt)
            d_eqs.append(int(m.group(1)))
            continue
        if "graphicData" in b._p.xml or "w:drawing" in b._p.xml:
            d_figs += 1
            continue
        if norm(txt):
            d_paras.append(norm(txt))

    m_paras, m_tables, m_eqs = [], [], 0
    for kind, payload in md_blocks(MD):
        if kind == "t":
            m_tables.append([[norm(c) for c in row] for row in payload])
        else:
            m_paras.append(payload)
    m_eqs = len(re.findall(r"^\$\$.*\(3\.\d+\)", MD.read_text(encoding="utf-8"), re.M))

    missing_in_md = [p for p in d_paras if p not in set(m_paras)]
    extra_in_md = [p for p in m_paras if p not in set(d_paras)]

    print(f"paragraphs  docx {len(d_paras):>4}   md {len(m_paras):>4}   "
          f"missing-in-md {len(missing_in_md)}   extra-in-md {len(extra_in_md)}")
    print(f"tables      docx {len(d_tables):>4}   md {len(m_tables):>4}")
    print(f"equations   docx {len(d_eqs):>4}   md {m_eqs:>4}")
    print(f"figures     docx {d_figs:>4}   md {MD.read_text(encoding='utf-8').count('!['):>4}")

    bad = False
    for p in missing_in_md:
        bad = True
        print(f"  docx only: {p[:150]}")
    for p in extra_in_md:
        bad = True
        print(f"  md only  : {p[:150]}")

    if len(d_tables) != len(m_tables):
        bad = True
        print(f"  table count differs: docx {len(d_tables)} vs md {len(m_tables)}")
    for i, (dt, mt) in enumerate(zip(d_tables, m_tables), 1):
        dset = [norm(c) for row in dt for c in row if norm(c)]
        mset = [norm(c) for row in mt for c in row if norm(c)]
        if len(dt) != len(mt):
            bad = True
            print(f"  table {i}: rows docx {len(dt)} vs md {len(mt)}")
        lost = [c for c in dset if c not in set(mset)]
        gained = [c for c in mset if c not in set(dset)]
        if lost or gained:
            bad = True
            print(f"  table {i}: cells only in docx {len(lost)}, only in md {len(gained)}")
            if verbose:
                for c in lost[:4]:
                    print(f"      docx: {c[:130]}")
                for c in gained[:4]:
                    print(f"      md  : {c[:130]}")

    if d_eqs != sorted(d_eqs):
        print("  note: docx equation numbers out of order")
    if not bad:
        print("IN SYNC")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
