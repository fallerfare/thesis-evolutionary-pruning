"""D1.2 follow-up: state that the 1.5B scale check is evaluated on the same held-out stream."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from docx_edit_lib import Editor, xtext_replace  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
DOCX = REPO / "docs/thesis/HaganasSerateVillanueva_Thesis.docx"
ed = Editor(str(DOCX))
p = ed.find("The primary comparisons use Qwen2.5-0.5B on WikiText-2.")
xtext_replace(p._p, "The one-seed scale check on Qwen2.5-1.5B at 20% is reported separately.",
              "The one-seed scale check on Qwen2.5-1.5B at 20% is reported separately on the same held-out stream.")
ed.save(str(DOCX))
print("saved")
