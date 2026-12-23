"""Reconcile the 1.5B timing sentence with the earlier 10-generation 1.5B profile."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from docx_edit_lib import Editor, xtext_replace  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
DOCX = REPO / "docs/thesis/HaganasSerateVillanueva_Thesis.docx"
ed = Editor(str(DOCX))
p = ed.find("A timed two-generation run of the hybrid search on the 1.5B database")
xtext_replace(p._p,
              "scaling the 0.5B full-search time of 3.02 h by the ratio of median evaluation times gives an extrapolated 6.4 h per full 1.5B search, or about 25 GPU-hours for the four configurations.",
              "an earlier 10-generation staged profile (995 s, 212 evaluations) extrapolates linearly to about 5.5 h per full search, and scaling the 0.5B full-search time of 3.02 h by the ratio of median evaluation times gives 6.4 h; the four configurations therefore need about 22–25 GPU-hours.")
ed.save(str(DOCX))
print("saved")
