"""D1.2 follow-up: section 3.1.2 split-role sentence (final evaluation stream)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from docx_edit_lib import Editor, xtext_replace  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
DOCX = REPO / "docs/thesis/HaganasSerateVillanueva_Thesis.docx"
ed = Editor(str(DOCX))
p = ed.find("The covariance split supplies operator inputs and reconstruction diagnostics.")
xtext_replace(p._p,
              "The study uses the test stream for the preliminary protocol checks in Appendix 3.G and for final evaluation.",
              "The study uses the earlier test stream for the preliminary protocol checks in Appendix 3.G, and the WikiText-2 validation split for final evaluation (Section 3.2.1).")
ed.save(str(DOCX))
print("saved")
