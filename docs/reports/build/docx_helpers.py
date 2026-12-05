"""보고서 서식 도우미 (python-docx).

가독성 원칙
- 본문 10.5pt, 줄 간격 1.45, 문단 아래 여백, 왼쪽 정렬(균등 배치 안 함)
- 제목은 색 띠와 여백으로 구분, 표는 머리글 색 + 줄무늬, 핵심 행은 강조색
- 박스(요약·왜·주의)로 훑어 읽는 길을 만든다
"""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

FONT = "맑은 고딕"
NAVY = "1F3A5F"
BLUE = "257DE0"
INK = "222222"
GREY = "666666"
LINE = "D0D7DE"
ZEBRA = "F5F7FA"
HL = "E8F1FC"
CONTENT_W = 16.6  # cm, 본문 폭 (A4, 좌우 여백 2.2cm)

KIND = {  # 박스 종류: (배경, 띠 색, 제목 색)
    "key": ("EEF2FB", "257DE0", "1F5FB0"),
    "why": ("E9F7F2", "00A888", "007A64"),
    "warn": ("FFF5DD", "F2A600", "9A6A00"),
    "note": ("F3F0FC", "6A4CE2", "4B33B0"),
    "plain": ("F5F7FA", "9AA5B1", "444444"),
}


def rgb(hexstr: str) -> RGBColor:
    return RGBColor.from_string(hexstr)


# ---------------------------------------------------------------- 글꼴
def force_fonts(rpr, name: str = FONT) -> None:
    """rPr 안의 글꼴을 한글 글꼴로 고정한다 (테마 글꼴 속성은 지운다)."""
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rfonts.get(qn(attr)) is not None:
            del rfonts.attrib[qn(attr)]
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(attr), name)


def style_font(style, size=None, bold=None, color=None, italic=None) -> None:
    f = style.font
    f.name = FONT
    if size is not None:
        f.size = Pt(size)
    if bold is not None:
        f.bold = bold
    if italic is not None:
        f.italic = italic
    if color is not None:
        f.color.rgb = rgb(color)
    force_fonts(style.element.get_or_add_rPr())


def run_font(run, size=None, bold=None, color=None, italic=None) -> None:
    run.font.name = FONT
    force_fonts(run._r.get_or_add_rPr())
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    if color is not None:
        run.font.color.rgb = rgb(color)


def add_rich(par, text: str, size=None, color=None, bold=None, italic=None) -> None:
    """**굵게**, `코드` 표기를 해석해서 run을 추가한다. 코드는 백틱 없이 Consolas로 쓰고 옅은 배경을 깐다."""
    for chunk in re.split(r"(\*\*.+?\*\*|`[^`]+`)", text):
        if not chunk:
            continue
        if chunk.startswith("**") and chunk.endswith("**") and len(chunk) > 4:
            r = par.add_run(chunk[2:-2])
            run_font(r, size=size, color=color, bold=True, italic=italic)
        elif chunk.startswith("`") and chunk.endswith("`") and len(chunk) > 2:
            r = par.add_run(chunk[1:-1])
            run_font(r, size=(size or 10.5) - 0.5, color=color or "9A3412", bold=bold, italic=italic)
            rpr = r._r.get_or_add_rPr()
            fonts = rpr.find(qn("w:rFonts"))
            if fonts is not None:
                fonts.set(qn("w:ascii"), "Consolas")
                fonts.set(qn("w:hAnsi"), "Consolas")
            shd = OxmlElement("w:shd")
            shd.set(qn("w:val"), "clear")
            shd.set(qn("w:color"), "auto")
            shd.set(qn("w:fill"), "F3F4F6")
            rpr.append(shd)
        else:
            r = par.add_run(chunk)
            run_font(r, size=size, color=color, bold=bold, italic=italic)


# ---------------------------------------------------------------- 문서 초기화
def new_document() -> Document:
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.2)
    sec.top_margin, sec.bottom_margin = Cm(2.2), Cm(2.0)
    sec.footer_distance = Cm(1.0)

    styles = doc.styles
    # docDefaults: 글꼴·언어
    rpr_default = styles.element.find(qn("w:docDefaults")).find(qn("w:rPrDefault")).find(qn("w:rPr"))
    force_fonts(rpr_default)
    lang = rpr_default.find(qn("w:lang"))
    if lang is None:
        lang = OxmlElement("w:lang")
        rpr_default.append(lang)
    lang.set(qn("w:val"), "ko-KR")
    lang.set(qn("w:eastAsia"), "ko-KR")

    normal = styles["Normal"]
    style_font(normal, size=10.5, color=INK)
    pf = normal.paragraph_format
    pf.line_spacing = 1.4
    pf.space_after = Pt(6)
    pf.space_before = Pt(0)

    for name, size, color, before, after in (
        ("Heading 1", 18, NAVY, 26, 10),
        ("Heading 2", 13.5, "2B5C9E", 16, 5),
        ("Heading 3", 11.5, "333333", 12, 3),
    ):
        st = styles[name]
        style_font(st, size=size, bold=True, color=color)
        st.paragraph_format.space_before = Pt(before)
        st.paragraph_format.space_after = Pt(after)
        st.paragraph_format.keep_with_next = True
        st.paragraph_format.line_spacing = 1.2

    for name in ("List Bullet", "List Number"):
        st = styles[name]
        style_font(st, size=10.5, color=INK)
        st.paragraph_format.space_after = Pt(3)
        st.paragraph_format.line_spacing = 1.4

    cp = doc.core_properties
    cp.title = "지능형 소프트웨어 최종 보고서 — M(EBA)"
    cp.author = "3조 (고용민, 이현성, 심동섭, 조환호)"
    cp.language = "ko-KR"
    return doc


# ---------------------------------------------------------------- 문단·제목
def h1(doc, text: str, page_break: bool = False):
    p = doc.add_heading(text, level=1)
    p.paragraph_format.page_break_before = page_break
    # 제목 아래 색 줄
    ppr = p._p.get_or_add_pPr()
    bdr = OxmlElement("w:pBdr")
    b = OxmlElement("w:bottom")
    b.set(qn("w:val"), "single")
    b.set(qn("w:sz"), "10")
    b.set(qn("w:space"), "4")
    b.set(qn("w:color"), BLUE)
    bdr.append(b)
    ppr.append(bdr)
    return p


def h2(doc, text: str):
    return doc.add_heading(text, level=2)


def h3(doc, text: str):
    return doc.add_heading(text, level=3)


def para(doc, text: str, size=None, color=None, align=None, after=None, keep_next=False, italic=None):
    p = doc.add_paragraph()
    add_rich(p, text, size=size, color=color, italic=italic)
    if align == "center":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.keep_with_next = keep_next
    return p


def bullets(doc, items, style="List Bullet", size=None):
    for it in items:
        p = doc.add_paragraph(style=style)
        add_rich(p, it, size=size)


def shade_paragraph(p, fill: str, bar: str | None = None) -> None:
    ppr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    ppr.append(shd)
    if bar:
        bdr = OxmlElement("w:pBdr")
        left = OxmlElement("w:left")
        left.set(qn("w:val"), "single")
        left.set(qn("w:sz"), "24")
        left.set(qn("w:space"), "6")
        left.set(qn("w:color"), bar)
        bdr.append(left)
        ppr.append(bdr)


def takeaway(doc, text: str, label: str = "요점"):
    """표·그림 아래에 붙이는 한 줄 해설."""
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.3)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(10)
    r = p.add_run(f"{label}  ")
    run_font(r, size=10, bold=True, color=KIND["key"][2])
    add_rich(p, text, size=10)
    shade_paragraph(p, KIND["key"][0], KIND["key"][1])
    return p


# ---------------------------------------------------------------- 표
def _set_cell_margins(table, top=55, bottom=55, left=90, right=90):
    tblpr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for k, v in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        el = OxmlElement(f"w:{k}")
        el.set(qn("w:w"), str(v))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tblpr.append(mar)


def _set_table_borders(table, color=LINE, inner=True):
    tblpr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    spec = {"top": "single", "bottom": "single", "insideH": "single" if inner else "nil",
            "left": "nil", "right": "nil", "insideV": "nil"}
    for k, v in spec.items():
        el = OxmlElement(f"w:{k}")
        el.set(qn("w:val"), v)
        if v != "nil":
            el.set(qn("w:sz"), "4")
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), color)
        borders.append(el)
    tblpr.append(borders)


def _fix_layout(table, widths_cm):
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    tblpr = table._tbl.tblPr
    lay = OxmlElement("w:tblLayout")
    lay.set(qn("w:type"), "fixed")
    tblpr.append(lay)
    w = OxmlElement("w:tblW")
    w.set(qn("w:w"), str(int(sum(widths_cm) * 567)))
    w.set(qn("w:type"), "dxa")
    old = tblpr.find(qn("w:tblW"))
    if old is not None:
        tblpr.remove(old)
    tblpr.append(w)
    grid = table._tbl.tblGrid
    for gc, wcm in zip(grid.findall(qn("w:gridCol")), widths_cm):
        gc.set(qn("w:w"), str(int(wcm * 567)))
    for row in table.rows:
        for cell, wcm in zip(row.cells, widths_cm):
            cell.width = Cm(wcm)


def shade_cell(cell, fill: str) -> None:
    tcpr = cell._tc.get_or_add_tcPr()
    for old in tcpr.findall(qn("w:shd")):
        tcpr.remove(old)
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcpr.append(shd)


def _row_flags(row, header=False):
    trpr = row._tr.get_or_add_trPr()
    cs = OxmlElement("w:cantSplit")
    trpr.append(cs)
    if header:
        th = OxmlElement("w:tblHeader")
        trpr.append(th)


def _write_cell(cell, text, size, align, bold=False, color=None):
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    par = cell.paragraphs[0]
    par.paragraph_format.space_after = Pt(0)
    par.paragraph_format.line_spacing = 1.25
    lines = str(text).split("\n")
    for i, line in enumerate(lines):
        if i > 0:
            par.add_run().add_break(WD_BREAK.LINE)
        add_rich(par, line, size=size, color=color, bold=bold if bold else None)
    par.alignment = {"l": WD_ALIGN_PARAGRAPH.LEFT, "c": WD_ALIGN_PARAGRAPH.CENTER,
                     "r": WD_ALIGN_PARAGRAPH.RIGHT}[align]


def add_table(doc, header, rows, widths, aligns=None, size=9, hl_rows=(), first_bold=True,
              keep_together=True, header_fill=NAVY):
    """rows의 항목: 문자열 리스트, 또는 {"section": "소제목"} (가로로 합쳐진 구분 행)."""
    n = len(header)
    aligns = aligns or ["l"] * n
    table = doc.add_table(rows=1, cols=n)
    _set_table_borders(table)
    _set_cell_margins(table)
    # 머리글
    for i, h in enumerate(header):
        c = table.rows[0].cells[i]
        shade_cell(c, header_fill)
        _write_cell(c, h, size, "c" if aligns[i] != "l" else "l", bold=True, color="FFFFFF")
    _row_flags(table.rows[0], header=True)
    data_i = 0
    for row in rows:
        r = table.add_row()
        _row_flags(r)
        if isinstance(row, dict) and "section" in row:
            merged = r.cells[0].merge(r.cells[n - 1])
            shade_cell(merged, "E3E9F2")
            _write_cell(merged, row["section"], size, "l", bold=True, color=NAVY)
            continue
        is_hl = data_i in hl_rows
        for i, v in enumerate(row):
            c = r.cells[i]
            if is_hl:
                shade_cell(c, HL)
            elif data_i % 2 == 1:
                shade_cell(c, ZEBRA)
            _write_cell(c, v, size, aligns[i], bold=(first_bold and i == 0) or is_hl)
        data_i += 1
    _fix_layout(table, widths)
    # 머리글 행이 혼자 쪽 아래에 남지 않도록 머리글 + 처음 두 행은 항상 같이 둔다
    limit = len(table.rows) - 1 if (keep_together and len(table.rows) <= 6) else min(2, len(table.rows) - 1)
    if limit > 0:
        for r in table.rows[:limit]:
            for c in r.cells:
                for p in c.paragraphs:
                    p.paragraph_format.keep_with_next = True
    # 표 아래 여백
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(2)
    sp.paragraph_format.line_spacing = 0.6
    return table


# ---------------------------------------------------------------- 박스
def _box_table(doc, kind: str, widths=(CONTENT_W,)):
    fill, bar, _ = KIND[kind]
    t = doc.add_table(rows=1, cols=len(widths))
    tblpr = t._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for k in ("top", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{k}")
        el.set(qn("w:val"), "nil")
        borders.append(el)
    left = OxmlElement("w:left")
    left.set(qn("w:val"), "single")
    left.set(qn("w:sz"), "30")
    left.set(qn("w:space"), "0")
    left.set(qn("w:color"), bar)
    borders.insert(0, left)
    tblpr.append(borders)
    _set_cell_margins(t, top=110, bottom=110, left=200, right=160)
    for c in t.rows[0].cells:
        shade_cell(c, fill)
    _fix_layout(t, list(widths))
    return t


def callout(doc, kind: str, title: str, lines, size=10.5):
    """lines: 문자열 또는 ("b", 문자열) = 글머리 기호."""
    t = _box_table(doc, kind)
    cell = t.rows[0].cells[0]
    first = cell.paragraphs[0]
    first.paragraph_format.space_after = Pt(3)
    first.paragraph_format.keep_with_next = True
    r = first.add_run(title)
    run_font(r, size=size + 0.5, bold=True, color=KIND[kind][2])
    for ln in lines:
        if isinstance(ln, tuple):
            p = cell.add_paragraph(style="List Bullet")
            add_rich(p, ln[1], size=size)
        else:
            p = cell.add_paragraph()
            add_rich(p, ln, size=size)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.4
    _row_flags(t.rows[0])
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(2)
    sp.paragraph_format.line_spacing = 0.6
    return t


def why_box(doc, title: str, choice: str, why: str, alt: str | None = None, result: str | None = None):
    """'선택 / 왜 / 버린 대안 / 결과' 박스."""
    items = [("선택", choice), ("왜", why)]
    if alt:
        items.append(("버린 대안", alt))
    if result:
        items.append(("결과", result))
    t = _box_table(doc, "why", widths=(CONTENT_W,))
    cell = t.rows[0].cells[0]
    first = cell.paragraphs[0]
    first.paragraph_format.space_after = Pt(4)
    first.paragraph_format.keep_with_next = True
    r = first.add_run(title)
    run_font(r, size=11, bold=True, color=KIND["why"][2])
    for i, (lab, txt) in enumerate(items):
        p = cell.add_paragraph()
        p.paragraph_format.left_indent = Cm(2.1)
        p.paragraph_format.first_line_indent = Cm(-2.1)
        p.paragraph_format.space_after = Pt(2.5)
        p.paragraph_format.line_spacing = 1.4
        p.paragraph_format.keep_with_next = i < len(items) - 1
        rl = p.add_run(f"{lab}\t")
        run_font(rl, size=10, bold=True, color=KIND["why"][2])
        p.paragraph_format.tab_stops.add_tab_stop(Cm(2.1))
        add_rich(p, txt, size=10.5)
    _row_flags(t.rows[0])
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)
    sp.paragraph_format.line_spacing = 0.6
    return t


def metric_tiles(doc, tiles):
    """tiles: [(라벨, 큰 숫자, 보조 문구, 강조색 hex)] 4개를 한 줄로."""
    n = len(tiles)
    w = CONTENT_W / n
    t = doc.add_table(rows=1, cols=n)
    tblpr = t._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for k in ("top", "bottom", "left", "right", "insideH"):
        el = OxmlElement(f"w:{k}")
        el.set(qn("w:val"), "nil")
        borders.append(el)
    iv = OxmlElement("w:insideV")
    iv.set(qn("w:val"), "single")
    iv.set(qn("w:sz"), "24")
    iv.set(qn("w:color"), "FFFFFF")
    borders.append(iv)
    tblpr.append(borders)
    _set_cell_margins(t, top=120, bottom=120, left=120, right=100)
    for cell, (label, big, sub, color) in zip(t.rows[0].cells, tiles):
        shade_cell(cell, "F5F7FA")
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        p0 = cell.paragraphs[0]
        p0.paragraph_format.space_after = Pt(2)
        p0.paragraph_format.line_spacing = 1.2
        run_font(p0.add_run(label), size=9, color=GREY)
        p1 = cell.add_paragraph()
        p1.paragraph_format.space_after = Pt(2)
        p1.paragraph_format.line_spacing = 1.1
        run_font(p1.add_run(big), size=21, bold=True, color=color)
        p2 = cell.add_paragraph()
        p2.paragraph_format.space_after = Pt(0)
        p2.paragraph_format.line_spacing = 1.3
        add_rich(p2, sub, size=8.8, color=GREY)
    _fix_layout(t, [w] * n)
    _row_flags(t.rows[0])
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)
    sp.paragraph_format.line_spacing = 0.6
    return t


# ---------------------------------------------------------------- 캡션·그림
def caption_table(doc, label: str, title: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r1 = p.add_run(f"{label}.  ")
    run_font(r1, size=10, bold=True, color=BLUE)
    r2 = p.add_run(title)
    run_font(r2, size=10, bold=True, color=NAVY)
    return p


def add_figure(doc, path: Path, width_cm: float, label: str, title: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    c = doc.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    c.paragraph_format.space_after = Pt(8)
    r1 = c.add_run(f"{label}.  ")
    run_font(r1, size=9.5, bold=True, color=BLUE)
    r2 = c.add_run(title)
    run_font(r2, size=9.5, bold=True, color=NAVY)
    return c


# ---------------------------------------------------------------- 필드 (목차·쪽 번호)
def _field(par, instr: str, placeholder: str = "", size=9, color=GREY):
    def fc(kind):
        r = par.add_run()
        el = OxmlElement("w:fldChar")
        el.set(qn("w:fldCharType"), kind)
        r._r.append(el)
        return r

    fc("begin")
    r = par.add_run()
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = f" {instr} "
    r._r.append(it)
    fc("separate")
    rp = par.add_run(placeholder)
    run_font(rp, size=size, color=color)
    fc("end")


def add_toc(doc):
    p = doc.add_paragraph()
    _field(p, 'TOC \\o "1-1" \\h \\z \\u', "목차는 Word에서 문서를 열고 F9를 누르면 갱신됩니다.", size=10.5, color=INK)


def add_footer(doc, text: str):
    sec = doc.sections[0]
    sec.different_first_page_header_footer = True
    p = sec.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(f"{text}   |   ")
    run_font(r, size=8.5, color=GREY)
    _field(p, "PAGE", "1", size=8.5)


def page_break(doc):
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
