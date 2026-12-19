"""Check Word packages, numbered structure and source-derived word counts."""
from pathlib import Path
import re
import subprocess
import zipfile
from docx import Document
from docx.oxml.ns import qn

HERE = Path(__file__).resolve().parent
ATT = Path.home() / 'AppData/Local/hermes/attachments'
TOKEN = re.compile(r"[^\W_]+(?:[’'.\-–][^\W_]+)*", re.UNICODE)
STOP = re.compile(r'^\s*(?:\d+(?:\.\d+)*\s+)?References(?: Cited in This Chapter)?\s*$', re.I)
APP = re.compile(r'^\s*Appendix\s+(?:3\.)?[A-G][.\s—:]+', re.I)


def count(text):
    return len(TOKEN.findall(text))


def read_doc(path):
    doc = Document(str(path))
    lines = []
    for child in doc.element.body:
        if child.tag == qn('w:p'):
            if child.xpath('.//m:oMath') and not child.xpath('.//w:r/w:t[not(starts-with(text(), "("))]'):
                continue
            lines.append(''.join(t.text or '' for t in child.xpath('.//w:t')))
        elif child.tag == qn('w:tbl'):
            for row in child.xpath('./w:tr'):
                lines.append(' '.join(''.join(t.text or '' for t in cell.xpath('.//w:t')) for cell in row.xpath('./w:tc')))
    return doc, lines


def read_pdf(path):
    result = subprocess.run(['pdftotext', '-enc', 'UTF-8', '-layout', str(path), '-'], capture_output=True, check=True)
    pages = result.stdout.decode('utf-8-sig').split('\f')
    lines = []
    for page in pages:
        cells = page.splitlines()
        # Footer is numeric, when present; never remove numeric rows from the body.
        while cells and not cells[-1].strip():
            cells.pop()
        if cells and re.fullmatch(r'\s*\d{1,3}\s*', cells[-1]):
            cells.pop()
        lines.extend(cells)
    return lines


def split_original(lines):
    parts = {'body': [], 'references': [], 'appendices': []}
    where = 'body'
    for line in lines:
        if STOP.fullmatch(line):
            where = 'references'
        elif where == 'references' and APP.match(line):
            where = 'appendices'
        parts[where].append(line)
    return {k: count('\n'.join(v)) for k, v in parts.items()}


def inspect(chapter, expected):
    path = HERE / (chapter + '.docx')
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None
    doc, lines = read_doc(path)
    body = '\n'.join(lines)
    assert not re.search(r'(?m)^(FIG |TBL |EQ |#{1,5} |```|\ufffd)', body), chapter
    assert '\ufffd' not in body, chapter
    assert not doc.element.xpath('.//w:commentReference | .//w:ins | .//w:del'), chapter
    assert len({x for x in re.findall(r'(?m)^\s*(?:Table|Figure)\s+[23](?:\.[A-G])?\.\d+\.', body)}) == len(re.findall(r'(?m)^\s*(?:Table|Figure)\s+[23](?:\.[A-G])?\.\d+\.', body)), chapter
    for p in doc.paragraphs:
        if p.style.name.startswith('Heading') and p.text.strip():
            assert p.paragraph_format.keep_with_next is True, p.text
    if expected:
        n, k = expected
        actual = [p.text.split()[0] for p in doc.paragraphs if p.style.name == 'Heading 1' and re.match(fr'^{n}\.\d+\s', p.text)]
        assert actual == [f'{n}.{i}' for i in range(1, k+1)], actual
        assert len(doc.inline_shapes) >= 1
    print(f'{path.name}: paragraphs={len(doc.paragraphs)}, tables={len(doc.tables)}, figures={len(doc.inline_shapes)}, editable equations={len(doc.element.xpath(".//m:oMath"))}')
    return lines


def run():
    for ch, sections in ((2,6), (3,4)):
        now = split_original(inspect(f'Chapter{ch}-Revised', (ch,sections)))
        old = split_original(read_pdf(ATT / f'Chapter{ch}.pdf'))
        b, a = old['body'], now['body']
        print(f'Chapter {ch}: attachment {old}; revised {now}; body {a-b:+,} ({(a-b)/b:+.1%})')
    _, working = read_doc(HERE.parent / 'CSC198_Chapter3_External.docx')
    print('Chapter 3 pass-11 Word baseline:', split_original(working))
    lines = inspect('Supporting-Appendices', None)
    current = None
    parts = {}
    for line in lines:
        if re.match(r'^Appendix 3\.[A-G](?:\s|[.—:])', line):
            key = line.split()[1][:3]
            if key not in parts:
                current = key
                parts[current] = []
        if current:
            parts[current].append(line)
    assert list(parts) == [f'3.{a}' for a in 'ABCDEFG'], list(parts)
    counts = {k: count('\n'.join(v)) for k,v in parts.items()}
    print('Appendices:', counts, 'Total:', sum(counts.values()))
    inspect('Chapter1-Proposed-Corrections', None)


if __name__ == '__main__':
    run()
