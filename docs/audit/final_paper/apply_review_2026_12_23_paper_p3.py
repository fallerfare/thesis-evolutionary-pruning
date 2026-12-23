"""Small follow-up fixes for the 2026-12-23 paper edits (2.7.1 table ref, 3.5.5 wording)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from docx_edit_lib import Editor, xtext_replace  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
DOCX = REPO / "docs/thesis/HaganasSerateVillanueva_Thesis.docx"

ed = Editor(str(DOCX))
ed.replace("To compare the two searches that share a parent",
           "To compare the two searches that share a parent",
           "To compare the two hybrid searches with different initializations")
ed.cell_replace(24, 14, 4, "(Section 2.6.1)", "(Section 2.7.1)")
ed.save(str(DOCX))
print("saved")
