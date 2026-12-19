"""Cross-reference check of the external chapter copy (pass 11).

For every 'Section x.y', 'Appendix 3.X', 'Table N', 'Figure N' pointer in the
body, verify the named heading/caption exists in the same .docx, and list the
internal prose references of the Appendices-*.md packet against Chapter3.md's
heading tree.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
THESIS = ROOT / "docs" / "thesis"
OUT = Path(__file__).resolve().parent / "out" / "probe_chapter3_external_xref_2026-12-19.json"

from docx import Document  # noqa: E402


def body_text_and_structure(path: Path):
    doc = Document(str(path))
    paras = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    heads = [p for p in paras if re.match(r"^\d+(\.\d+)*\s+[A-Z]", p) or re.match(r"^\d+(\.\d+)+\s", p)]
    caps = [p for p in paras if re.match(r"^(Table|Figure|Algorithm)\s+\d+", p)]
    return paras, heads, caps


def main():
    path = THESIS / "CSC198_Chapter3_External.docx"
    paras, heads, caps = body_text_and_structure(path)
    secnums = set()
    for h in heads:
        m = re.match(r"^(\d+(?:\.\d+)+)\s", h)
        if m:
            secnums.add(m.group(1))
        m = re.match(r"^(\d+)\s+[A-Z]", h)
        if m:
            secnums.add(m.group(1))
    capnums = set()
    for c in caps:
        m = re.match(r"^(Table|Figure|Algorithm)\s+(\d+)", c)
        if m:
            capnums.add((m.group(1), m.group(2)))
    body = "\n".join(paras)
    # section pointers
    refs = re.findall(r"Sections? (\d+(?:\.\d+)+)(?:\s*[–-]\s*(\d+(?:\.\d+)+))?", body)
    missing_sec = []
    for a, b in refs:
        for s in (a, b):
            if s and s not in secnums:
                missing_sec.append(s)
    app = re.findall(r"Appendix 3\.([A-G])", body)
    missing_app = sorted({a for a in app if not re.search(rf"Appendix 3\.{a}\b", body)})
    tab = re.findall(r"\b(Table|Figure|Algorithm) (\d+)\b", body)
    # captions are 'Table 3.1.' style with a chapter-dot; body refs like 'Table 3.1'
    missing_cap = []
    cap_strings = {c for c in caps}
    for kind, num in tab:
        if not any(c.startswith(f"{kind} {num}") for c in cap_strings):
            missing_cap.append(f"{kind} {num}")
    res = {
        "docx": str(path),
        "n_paragraphs": len(paras),
        "headings": heads,
        "captions": caps,
        "section_refs": sorted(set(missing_sec)),
        "appendix_refs": sorted(set(app)),
        "missing_captions": sorted(set(missing_cap)),
    }

    # Appendix/Body structure of the working packet (evohybrid-revision): prose refs
    rev = THESIS / "evohybrid-revision"
    ch3 = (rev / "Chapter3.md").read_text(encoding="utf-8")
    app_md = "".join((rev / n).read_text(encoding="utf-8") for n in ("Appendices-AD.md", "Appendices-EG.md"))
    ch3_heads = set(re.findall(r"^#+\s+(\d+\.\d+(?:\.\d+)*)\b", ch3, flags=re.M))
    ch3_sec_refs = re.findall(r"Sections? (\d+(?:\.\d+)+)", app_md)
    res["packet"] = {
        "chapter3_headings": sorted(ch3_heads),
        "appendix_section_refs_missing_in_chapter3": sorted({s for s in ch3_sec_refs if s not in ch3_heads}),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
