# Chapter 3 — Research Methodology (final manuscript)

Tracked home of the manuscript. `docs/misc/` is gitignored and holds working material, drafts and
the literature PDFs; nothing here depends on it.

## Files

| File | Role |
|---|---|
| `CSC198_Chapter3.docx` | **The deliverable.** Word file on the CSC198 template; this is what is handed in. |
| `CSC198_Chapter3_draft.md` | Markdown view of the same text, for quick iteration, reading and diffing. |
| `sync_check.py` | Reports where the markdown and the docx have drifted. |
| `md_export.py` | Regenerates the markdown (and the figure) from the docx. |
| `figures/fig3_1.png` | The pipeline figure, extracted from the docx. |
| `chapter3_revision_log.md` | Append-only revision log: one dated entry per change pass, each with before/after and word-level fragments. Newest first. |

Version suffixes are retired: the docx is `CSC198_Chapter3.docx`, not `…_Working_Final_v2.docx`.

## Workflow

The markdown is the fast lane; the docx is the record.

1. **Quick iteration** in `CSC198_Chapter3_draft.md` — reading, restructuring sentences and testing
   wording is cheap there, and the diff is readable.
2. **Port the change into the docx** before anything is called done. The docx is the deliverable,
   and Word holds the template's styles, numbering and page setup, so it cannot be regenerated from
   markdown without losing formatting.
3. **Confirm the two agree:**

   ```bash
   ./.venv/Scripts/python.exe docs/thesis/sync_check.py            # expect "IN SYNC"
   ./.venv/Scripts/python.exe docs/thesis/sync_check.py --verbose  # show the differing text
   ```

   Every paragraph, table cell, equation number and figure is compared; exit code 1 means drift.
4. **If the docx changed** (a Word edit, a new figure, a re-port), regenerate the markdown:

   ```bash
   ./.venv/Scripts/python.exe docs/thesis/md_export.py
   ```

   then re-run `sync_check.py`; it should print `IN SYNC` immediately afterwards.
5. **Log the change** at the top of `chapter3_revision_log.md`: a dated pass entry with the before
   text, the after text, and the word-level fragments. The log is append-only — never rewrite an
   earlier pass; add a new one and make the superseded entry point at it. Every change block carries
   an empty `- [ ] ported to docx` box, left unticked so you decide when a change has actually landed
   in the deliverable. Ticking it records that judgement; `sync_check.py` is what proves the two files
   match.
6. **Stage them together** (`git add docs/thesis/`) so a commit always carries a docx, a markdown
   and a log entry that match.

Editing the docx: work inside the existing runs (python-docx) so styles and inline emphasis
survive, as `docs/misc/chapter3_build/apply_chapter3_revisions.py` does. Keep a `…pre-<change>.docx`
copy before a structural edit.

## Status of the current text

`CSC198_Chapter3.docx` is the output of the 2026-12-14 defensibility-audit remediation
(`docs/audit/chapter3/chapter3_remediation_report_2026-12-14.md`, items W1–W6 / C1–C16 / G1–G5), plus one
later wording fix in §3.2.2: the two attention products are now excluded "because they depend on
sequence length", while normalization, activations, softmax, RoPE and residual additions are
excluded "because neither operator edits them". That removes the contradiction with the paragraph
that follows it, since a pruned head *does* remove its share of the attention score and value
products.

Superseded lineage, left in `docs/misc/` so the historical audit reports keep working:

| File | Status |
|---|---|
| `CSC198_Chapter3_Working_Final.docx` | audited v1; the input to `chapter3_build/apply_chapter3_revisions.py` |
| `CSC198_Chapter3_Working_Final_v2.pre-3.2.2reword.docx` | the docx immediately before the §3.2.2 rewording |
| `CSC198_Methodology_v4.docx` / `.pdf`, `…_v4_1_fixed.docx` | earlier draft lineage |
| `chapter3_draft/CSC198_Chapter3_draft_v3.md`, `_v4.md` | markdown drafts of the pre-remediation lineage |
| `methodology_v4_working_report.md` | build/provenance notes for the v4 lineage |

## Path drift disclosure

Audit and remediation reports written before this directory existed cite the manuscript as
`docs/misc/CSC198_Chapter3_Working_Final_v2.docx` or `docs/misc/CSC198_Chapter3_Working_Final.docx`.
Those paths are now stale; the reports are dated records and are not rewritten. Read them as this
directory's `CSC198_Chapter3.docx`.

## Not tracked here

`.pdf` and `.txt` are globally gitignored, so a PDF export will not be committed. Commit the
`.docx` and the `.md` only.
