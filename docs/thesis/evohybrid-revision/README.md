# EvoHybrid-SLM thesis revision packet

This directory is a separate editorial revision. It does not replace the source PDFs, the existing CSC198 Chapter 3 master, the active adviser-annotated draft, or the repository’s methodological decision records.

| File | Contents |
|---|---|
| `Chapter2-Revised.docx` | PRISMA-based review and the integrated theoretical framework |
| `Chapter3-Revised.docx` | Research methodology organized around Objectives 1–4 |
| `Supporting-Appendices.docx` | Appendices 3.A–3.G accompanying Chapter 3 |
| `Chapter1-Proposed-Corrections.docx` | Proposed consistency corrections, not edits to the source |
| `Change-Summary.md` | Relocation map, source precedence, and items still requiring confirmation |
| `Verification-Checklist.md` | Editorial and implementation checks, with outstanding items identified |
| `Word-Count-Comparison.md` | Before-and-after chapter counts and separate appendix counts |

The Markdown companions are the sources for this packet only. To regenerate the Word files, run `build_documents.py` with a Python interpreter that has `python-docx` and with Pandoc on the path. The builder derives page geometry, styles, and table rules from `../CSC198_Chapter3.docx` and uses native Word math for equations. It does not modify the master. If you edit a Word file directly, carry the corresponding edit back to the Markdown source before rebuilding.

`verify_packet.py` opens and checks the generated Word packages and recomputes the body counts from the supplied PDFs using `pdftotext`. `render_review.ps1` uses desktop Word to repaginate and export review PDFs to a scratch directory, not to overwrite any source exports.
