#!/usr/bin/env python
"""Export the markdown draft from the docx deliverable.

  ./.venv/Scripts/python.exe docs/thesis/md_export.py

Writes docs/thesis/CSC198_Chapter3_draft.md and extracts the embedded figure to
docs/thesis/figures/. Run it when the docx is the file that changed; when the markdown
changed instead, port the edit into the docx and confirm with docs/thesis/sync_check.py.

Why this direction exists: Word holds the CSC198 template's styles, numbering and page
setup, so the docx cannot be regenerated from markdown without losing formatting. The
markdown is therefore a *view* of the docx for fast reading, diffing and quick edits,
not the source that rebuilds it.

Equations: the docx stores them as tab-aligned plain text. This exporter maps each
(3.x) number to its LaTeX form in the EQ table below; an equation with no entry is
emitted as its plain text so nothing is silently dropped.
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

import docx
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

HERE = Path(__file__).resolve().parent
SRC = HERE / "CSC198_Chapter3.docx"
OUT = HERE / "CSC198_Chapter3_draft.md"
FIGDIR = HERE / "figures"

EQ = {
    "3.1": r"M_{\mathrm{lin}} = d_{\mathrm{in}} \cdot d_{\mathrm{out}}",
    "3.2": r"M_{\max} = \lfloor (1-R)\,M \rfloor, \qquad \rho_{\mathrm{blocks}} = 1 - (M_{\max} - L)/B",
    "3.3": r"M_{\max} - \delta M \;\le\; L + \sum_i M_i(g_i) \;\le\; M_{\max}",
    "3.4": r"\min_{\hat{W}} \lVert WX - \hat{W}X \rVert_F^2",
    "3.5": r"s_G = \operatorname{tr}\!\left( W_{:,G}\,\bigl([H^{-1}]_{GG}\bigr)^{-1} W_{:,G}^{\top} \right)",
    "3.6": r"\Delta W = -\,W_{:,G}\,\bigl([H^{-1}]_{GG}\bigr)^{-1}\,[H^{-1}]_{G,:}",
    "3.7": r"A = U_r \Sigma_r, \qquad B = V_r^{\top} S^{-1}, \qquad \hat{W} = AB",
    "3.8": r"M(c) = M_{\mathrm{fixed}} + \sum_i M_i(c_i)",
    "3.9": r"F(c) = \frac{1}{|T|}\sum_{t\in T}\sum_{v} P(v \mid x_{<t}) \log \frac{P(v \mid x_{<t})}{Q_c(v \mid x_{<t})}",
    "3.10": r"\bigl|M_c(a) - M_{\mathrm{anchor}}\bigr| / M_{\mathrm{dense}} \le 0.0005, \quad \text{for every compared arm } a",
    "3.11": r"d_i = \mathrm{KL}_i(\text{EvoHybrid}) - \mathrm{KL}_i(\text{Comparator})",
    "3.12": r"\Delta\mathrm{KL} = \frac{1}{N}\sum_{i=1}^{N} d_i, \qquad N = 146",
    "3.13": r"\Delta \log \mathrm{PPL} = \log\!\left( \mathrm{PPL}_{\text{EvoHybrid}} / \mathrm{PPL}_{\text{Comparator}} \right)",
}
EQRE = re.compile(r"\(3\.(\d+)\)\s*$")


def blocks(doc):
    for child in doc.element.body.iterchildren():
        if child.tag == qn("w:p"):
            yield Paragraph(child, doc)
        elif child.tag == qn("w:tbl"):
            yield Table(child, doc)


def clean(t: str) -> str:
    return t.replace("\r", "").replace("\x07", "").strip()


def runs_to_md(p: Paragraph) -> str:
    """Render a paragraph, keeping *italic* and **bold** and honouring w:tab / w:br.

    Run.text only concatenates w:t, so a tab inserted with the Tab key (w:tab) or a
    manual line break would be lost. Rebuild each run from its XML children instead.
    """
    out = []
    for r in p.runs:
        parts = []
        for node in r._r.iterchildren():
            if node.tag == qn("w:t"):
                parts.append(node.text or "")
            elif node.tag == qn("w:tab"):
                parts.append("\t")
            elif node.tag == qn("w:br"):
                parts.append(" ")
        t = "".join(parts).replace("\r", "")
        if not t:
            continue
        if r.italic and t.strip():
            lead = t[: len(t) - len(t.lstrip())]
            trail = t[len(t.rstrip()):]
            core = t.strip()
            out.append(f"{lead}*{core}*{trail}" if core else t)
        elif r.bold and t.strip():
            lead = t[: len(t) - len(t.lstrip())]
            trail = t[len(t.rstrip()):]
            core = t.strip()
            out.append(f"{lead}**{core}**{trail}" if core else t)
        else:
            out.append(t)
    return clean("".join(out))


def table_md(t: Table) -> str:
    rows = []
    for row in t.rows:
        cells, prev = [], None
        for c in row.cells:
            txt = clean(c.text).replace("|", "\\|")
            txt = re.sub(r"\s*\n\s*", " ", txt)
            if txt == prev and txt:
                cells.append("")  # horizontally merged continuation
            else:
                cells.append(txt)
            prev = txt if txt else prev
        rows.append(cells)
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "|".join(["---"] * width) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def main() -> None:
    doc = docx.Document(str(SRC))
    md, fig_no = [], 0
    for b in blocks(doc):
        if isinstance(b, Table):
            if md and md[-1].strip():
                md.append("")
            md.append(table_md(b))
            md.append("")
            continue
        text = b.text.replace("\r", "")
        style = (b.style.name or "").lower()
        m = EQRE.search(text.strip())
        if m and f"3.{m.group(1)}" in EQ:
            num = f"3.{m.group(1)}"
            md.append(f"$$ {EQ[num]} \\qquad ({num}) $$")
            md.append("")
            continue
        if "graphicData" in b._p.xml or "w:drawing" in b._p.xml:
            fig_no += 1
            md.append(f"![Figure 3.{fig_no}](figures/fig3_{fig_no}.png)")
            md.append("")
            continue
        body = runs_to_md(b)
        if not body:
            md.append("")
            continue
        plain = re.sub(r"^\*\*(.*)\*\*$", r"\1", body)
        if style == "heading 1":
            md.append(f"## {plain}")
        elif style == "heading 2":
            md.append(f"### {plain}")
        elif style == "heading 3":
            md.append(f"#### {plain}")
        elif re.match(r"^(Table|Figure) 3\.\d+\.", body):
            md.append(f"**{body}**")
        else:
            md.append(body)
        md.append("")

    if md and md[0].strip() and not md[0].startswith("#"):
        md[0] = "# " + re.sub(r"^\*\*(.*)\*\*$", r"\1", md[0])

    out = []
    for line in md:
        if line == "" and out and out[-1] == "":
            continue
        out.append(line)
    OUT.write_text("\n".join(out).strip() + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT.relative_to(HERE.parent.parent)} ({OUT.stat().st_size} bytes)")

    FIGDIR.mkdir(exist_ok=True)
    with zipfile.ZipFile(SRC) as z:
        media = sorted(n for n in z.namelist() if n.startswith("word/media/"))
        for i, name in enumerate(media, start=1):
            dest = FIGDIR / f"fig3_{i}{Path(name).suffix}"
            dest.write_bytes(z.read(name))
            print(f"figure -> {dest.relative_to(HERE.parent.parent)} ({dest.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
