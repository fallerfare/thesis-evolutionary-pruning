"""Build the editorial packet on the existing CSC198 Word master (python-docx + Pandoc)."""
from copy import deepcopy
from pathlib import Path
import re
import subprocess
import tempfile
import zipfile
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from lxml import etree

HERE = Path(__file__).resolve().parent
MASTER = HERE.parent / 'CSC198_Chapter3.docx'
PACKET = {
    'Chapter2-Revised': ['Chapter2'],
    'Chapter3-Revised': ['Chapter3'],
    'Supporting-Appendices': ['Appendices-AD', 'Appendices-EG'],
    'Chapter1-Proposed-Corrections': ['Chapter1-Corrections'],
}
INLINE = re.compile(r'(\$[^$\n]+\$|\*\*[^*\n]+\*\*|`[^`\n]+`|(?<!\w)\*[^*\n]+\*)')
EQUATION = re.compile(r'^EQ\s+(\([^)]*\))\s+(.+)$')


def omml(formulas):
    if not formulas:
        return {}
    ordered = list(dict.fromkeys(formulas))
    with tempfile.TemporaryDirectory() as work:
        dest = Path(work) / 'math.docx'
        result = subprocess.run(['pandoc', '-f', 'markdown+tex_math_dollars', '-t', 'docx', '-o', str(dest)],
                                input='\n\n'.join(f'${f}$' for f in ordered), text=True,
                                encoding='utf-8', capture_output=True, check=True)
        if result.stderr.strip():
            raise RuntimeError(result.stderr)
        with zipfile.ZipFile(dest) as archive:
            xml = etree.fromstring(archive.read('word/document.xml'))
    values = xml.findall('.//' + qn('m:oMath'))
    if len(values) != len(ordered):
        raise ValueError(f'{len(values)} Word equations for {len(ordered)} source equations')
    return dict(zip(ordered, values))


def add_field(p, field):
    fld = OxmlElement('w:fldSimple')
    fld.set(qn('w:instr'), field)
    p._p.append(fld)


def tbl_cells(line):
    return [x.replace(r'\|', '|').strip() for x in re.split(r'(?<!\\)\|', line.strip()[1:-1])]


def build(stem, pieces):
    text = '\n\n'.join((HERE / (part + '.md')).read_text(encoding='utf-8-sig').strip() for part in pieces)
    all_lines = text.splitlines()
    formulas = []
    for line in all_lines:
        eq = EQUATION.match(line)
        formulas.extend([eq[2].strip().strip('$')] if eq else [s[1:-1] for s in INLINE.findall(line) if s.startswith('$')])
    maths = omml(formulas)
    doc = Document(str(MASTER))
    template_table = deepcopy(doc.tables[0]._tbl.tblPr)
    for child in list(doc.element.body):
        if child.tag != qn('w:sectPr'):
            doc.element.body.remove(child)
    for key, rel in list(doc.part.rels.items()):
        if rel.reltype.endswith(('/image', '/hyperlink')):
            del doc.part.rels[key]
    section = doc.sections[0]
    width = section.page_width - section.right_margin - section.left_margin
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    add_field(footer, 'PAGE')
    doc.core_properties.title = stem.replace('-', ' ')
    doc.core_properties.subject = 'EvoHybrid-SLM thesis'
    doc.core_properties.author = ''
    doc.core_properties.last_modified_by = ''
    doc.core_properties.comments = ''
    refs = False
    code = False
    counter = dict(equations=0, tables=0, figures=0)

    def emit(p, content, *, size=11, bold=False):
        for t in INLINE.split(content):
            if not t:
                continue
            if t.startswith('$') and t.endswith('$') and t[1:-1] in maths:
                p._p.append(deepcopy(maths[t[1:-1]]))
                continue
            is_bold = t.startswith('**') and t.endswith('**')
            italic = not is_bold and t.startswith('*') and t.endswith('*') and len(t) > 2
            mono = t.startswith('`') and t.endswith('`') and len(t) > 2
            r = p.add_run(t[2:-2] if is_bold else t[1:-1] if italic or mono else t)
            r.font.name = 'Consolas' if mono else 'Times New Roman'
            r.font.size = Pt(size)
            r.bold = is_bold or bold
            r.italic = italic

    def caption(label, *, figure=False):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(5 if figure else 10)
        p.paragraph_format.space_after = Pt(9 if figure else 4)
        p.paragraph_format.keep_with_next = not figure
        m = re.match(r'^((?:Table|Figure|Algorithm)\s+[\w.]+?\.)(?:\s+|$)(.*)', label)
        emit(p, f'**{m[1]}** {m[2]}' if m else label, size=11)
        if figure:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        return p

    def add_table(lines, label):
        items = [tbl_cells(line) for line in lines]
        values = [r for r in items if not all(re.fullmatch(r':?-+:?', c) for c in r)]
        n = len(values[0]); assert all(len(r) == n for r in values), (stem, label, values)
        t = doc.add_table(rows=len(values), cols=n)
        old = t._tbl.tblPr
        t._tbl.replace(old, deepcopy(template_table))
        t._tbl.tblPr.find(qn('w:tblW')).set(qn('w:w'), str(round(width / 635)))
        if n == 5 and ('Selection basis' in ' '.join(values[0])):
            weights = [1.12, .90, 1.03, 1.07, 1.22]
        else:
            # A long prose column gets more space; allow space for a compact label or number column.
            weights = [max(.82, min(2.1, (max(len(v[i]) for v in values) / 36)**.46)) for i in range(n)]
        lengths = [round(width * w/sum(weights)) for w in weights]
        for i, col in enumerate(t.columns):
            col.width = lengths[i]
        for j, row in enumerate(t.rows):
            trpr = row._tr.get_or_add_trPr()
            nosplit = OxmlElement('w:cantSplit')
            trpr.append(nosplit)
            if j == 0:
                trpr.append(OxmlElement('w:tblHeader'))
            for i, cell in enumerate(row.cells):
                cell.width = lengths[i]
                p = cell.paragraphs[0]
                p.paragraph_format.space_before = Pt(3)
                p.paragraph_format.space_after = Pt(3)
                p.paragraph_format.line_spacing = 1.04
                p.paragraph_format.keep_with_next = False
                emit(p, values[j][i].replace('<br>', '\n').replace('<br/>', '\n'), bold=j == 0, size=10 if n < 7 else 9)
        counter['tables'] += 1

    i = 0
    while i < len(all_lines):
        raw = all_lines[i]; i += 1
        line = raw.strip()
        if not line:
            continue
        if line.startswith('```'):
            code = not code
            continue
        if code:
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(.12)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1
            r = p.add_run(raw.rstrip()); r.font.name = 'Consolas'; r.font.size = Pt(9.5)
            continue
        if re.fullmatch('---+', line):
            continue
        h = re.match(r'^(#{1,5})\s+(.+)$', line)
        if h:
            level = len(h[1]); heading = h[2]
            refs = bool(re.match(r'(?i)(?:\d+(?:\.\d+)*\s+)?(?:references|sources)\b', heading))
            p = doc.add_paragraph(style=f'Heading {min(3, level-1)}' if level > 1 else None)
            if level == 1:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                if i > 1 and stem == 'Supporting-Appendices':
                    p.paragraph_format.page_break_before = True
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.space_before = Pt(14 if level > 1 else 0)
            p.paragraph_format.space_after = Pt(12 if level == 1 else 5)
            p.paragraph_format.line_spacing = 1.0
            emit(p, heading, bold=True, size={1:14, 2:13, 3:12}.get(level, 11))
            continue
        if line.startswith('FIG '):
            name, title = line[4:].split('|', 1)
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next = True
            shape = p.add_run().add_picture(str(HERE / name.strip()))
            ratio = min(width/shape.width, Inches(6.7)/shape.height)
            shape.width = round(shape.width * ratio); shape.height = round(shape.height * ratio)
            shape._inline.docPr.set('descr', title.strip())
            caption(title.strip(), figure=True)
            counter['figures'] += 1
            continue
        if line.startswith('TBL ') or line.startswith('|'):
            label = line[4:] if line.startswith('TBL ') else ''
            lines = [] if label else [line]
            if label:
                caption(label)
            while i < len(all_lines) and (all_lines[i].strip().startswith('|') or (not lines and not all_lines[i].strip())):
                if all_lines[i].strip():
                    lines.append(all_lines[i].strip())
                i += 1
            if lines:
                add_table(lines, label)
            continue
        m = EQUATION.match(line)
        if m:
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.tab_stops.add_tab_stop(width//2, WD_TAB_ALIGNMENT.CENTER)
            p.paragraph_format.tab_stops.add_tab_stop(width, WD_TAB_ALIGNMENT.RIGHT)
            p.add_run('\t')
            p._p.append(deepcopy(maths[m[2].strip().strip('$')]))
            emit(p, '\t'+m[1]); counter['equations'] += 1
            continue
        if line.startswith('**Algorithm ') or line.startswith('Algorithm '):
            p = caption(line.replace('**', ''))
            continue
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_after = Pt(7)
        p.paragraph_format.widow_control = True
        if refs:
            p.paragraph_format.left_indent = Inches(.5)
            p.paragraph_format.first_line_indent = Inches(-.5)
        elif line.startswith(('- ', '* ', '> ')):
            p.paragraph_format.left_indent = Inches(.22)
            if not line.startswith('> '):
                p.paragraph_format.first_line_indent = Inches(-.16)
            line = ('•  ' if not line.startswith('> ') else '') + line[2:]
        elif not re.match(r'^\d+[.)]\s', line):
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        emit(p, line)
    if code:
        raise ValueError(f'Unclosed code fence: {stem}')
    out = HERE / (stem + '.docx')
    doc.save(out)
    check = Document(out)
    assert len(check.tables) == counter['tables'] and len(check.inline_shapes) == counter['figures']
    assert len(check.element.xpath('.//m:oMath')) >= counter['equations']
    print(out.name, len(check.paragraphs), counter)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('documents', nargs='*')
    for name in (parser.parse_args().documents or PACKET):
        build(name, PACKET.get(name, [name]))
