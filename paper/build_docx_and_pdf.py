#!/usr/bin/env python3
"""
Build the AT4 Final Research Paper for《数据科学前沿分析研究》in BOTH:
1. Official City University of Macau Word format (`paper.docx`), updating the cover course
   title to《数据科学前沿分析研究》and instructor to 刘文坚, enforcing large clear table/figure
   typography, zero CJK-ASCII spaces, clickable GitHub link, and sequential superscript citations.
2. Vector academic PDF (`paper.pdf`) via LibreOffice headless export + per-page PNG previews.
"""
import os
import re
import shutil
import subprocess
import zipfile
from PIL import Image
from lxml import etree

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
WP_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
PIC_NS = "http://schemas.openxmlformats.org/drawingml/2006/picture"
REL_PKG_NS = "http://schemas.openxmlformats.org/package/2006/relationships"

W = f"{{{W_NS}}}"
R = f"{{{R_NS}}}"
NS = {"w": W_NS, "r": R_NS}

CONTENT_W_DXA = 9346   # 11906 - 2 * 1280 margins (~16.49 cm)
BODY_SZ = "24"         # 12.0 pt (小四, exact user requirement!)
BODY_LINE = "314"      # 15.7 pt clean line height for 12pt Xiaosi body
BODY_AFTER = "24"
ABS_SZ = "21"          # 10.5 pt (五号) for Abstract block
ABS_LINE = "265"
H1_SZ = "28"           # 14.0 pt (四号) bold 黑体
H2_SZ = "26"           # 13.0 pt bold 黑体
TBL_SZ = "20"          # 10.0 pt clear, large table text (宋体 / header 黑体)
CAP_SZ = "21"          # 10.5 pt (五号) bold 黑体 captions
REF_SZ = "19"          # 9.5 pt 宋体 references
REF_LINE = "238"


def w_el(tag, attrib=None, parent=None):
    el = etree.Element(W + tag, attrib or {})
    if parent is not None:
        parent.append(el)
    return el


def set_rfonts(rPr, ascii_f="Times New Roman", east_f="宋体"):
    w_el("rFonts", {
        W + "ascii": ascii_f,
        W + "hAnsi": ascii_f,
        W + "eastAsia": east_f,
        W + "cs": ascii_f,
    }, rPr)


def add_run(p, text, ascii_f="Times New Roman", east_f="宋体", sz=BODY_SZ, bold=False, italic=False, sup=False, color=None, underline=False):
    if not text:
        return
    r = w_el("r", parent=p)
    rPr = w_el("rPr", parent=r)
    set_rfonts(rPr, ascii_f, east_f)
    if bold:
        w_el("b", parent=rPr)
        w_el("bCs", parent=rPr)
    else:
        w_el("b", {W + "val": "0"}, rPr)
    if italic:
        w_el("i", parent=rPr)
    else:
        w_el("i", {W + "val": "0"}, rPr)
    if underline:
        w_el("u", {W + "val": "single"}, rPr)
    if color:
        w_el("color", {W + "val": color}, rPr)
    w_el("sz", {W + "val": str(sz)}, rPr)
    w_el("szCs", {W + "val": str(sz)}, rPr)
    if sup:
        w_el("vertAlign", {W + "val": "superscript"}, rPr)
    t = w_el("t", parent=r)
    if text.startswith(" ") or text.endswith(" ") or "  " in text:
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    t.text = text


TOKEN_RE = re.compile(r"(https://[^\s。，；）)]+|\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\[\d+(?:[-,，–]\s*\d+)*\])")


def append_rich_runs(p, text, ascii_f="Times New Roman", east_f="宋体", sz=BODY_SZ, default_bold=False, default_italic=False, link_registrar=None):
    pos = 0
    for m in TOKEN_RE.finditer(text):
        if m.start() > pos:
            add_run(p, text[pos:m.start()], ascii_f, east_f, sz, bold=default_bold, italic=default_italic)
        tok = m.group(0)
        if tok.startswith("https://"):
            if link_registrar is not None:
                hl_rid = link_registrar(tok)
                hl = w_el("hyperlink", {R + "id": hl_rid}, parent=p)
                add_run(hl, tok, "Times New Roman", east_f, sz, bold=False, color="1D4ED8", underline=True)
            else:
                add_run(p, tok, "Times New Roman", east_f, sz, bold=False, color="1D4ED8", underline=True)
        elif tok.startswith("**") and tok.endswith("**"):
            inner = tok[2:-2].replace("`", "")
            c_pos = 0
            for cm in re.finditer(r"\[\d+(?:[-,，–]\s*\d+)*\]", inner):
                if cm.start() > c_pos:
                    add_run(p, inner[c_pos:cm.start()], ascii_f, east_f, sz, bold=True, italic=default_italic)
                add_run(p, cm.group(0), ascii_f, east_f, sz, bold=True, sup=True)
                c_pos = cm.end()
            if c_pos < len(inner):
                add_run(p, inner[c_pos:], ascii_f, east_f, sz, bold=True, italic=default_italic)
        elif tok.startswith("*") and tok.endswith("*"):
            add_run(p, tok[1:-1], ascii_f, east_f, sz, bold=default_bold, italic=True)
        elif tok.startswith("`") and tok.endswith("`"):
            add_run(p, tok[1:-1], "Times New Roman", east_f, sz, bold=default_bold, italic=default_italic)
        elif tok.startswith("[") and tok.endswith("]"):
            add_run(p, tok, ascii_f, east_f, sz, bold=default_bold, sup=True)
        pos = m.end()
    if pos < len(text):
        add_run(p, text[pos:], ascii_f, east_f, sz, bold=default_bold, italic=default_italic)


def disable_autospace(pPr):
    """Insert autoSpaceDE=0 and autoSpaceDN=0 BEFORE snapToGrid/spacing per ECMA-376 CT_PPrBase order."""
    for tag in ("autoSpaceDE", "autoSpaceDN"):
        old = pPr.find(W + tag)
        if old is not None:
            pPr.remove(old)
    # Find insertion index before snapToGrid, spacing, ind, or jc
    anchor_tags = {W + "snapToGrid", W + "spacing", W + "ind", W + "jc"}
    ins_idx = len(pPr)
    for idx_c, ch in enumerate(pPr):
        if ch.tag in anchor_tags:
            ins_idx = idx_c
            break
    el_dn = etree.Element(W + "autoSpaceDN", {W + "val": "0"})
    el_de = etree.Element(W + "autoSpaceDE", {W + "val": "0"})
    pPr.insert(ins_idx, el_dn)
    pPr.insert(ins_idx, el_de)


def make_title_p(text):
    p = w_el("p")
    pPr = w_el("pPr", parent=p)
    disable_autospace(pPr)
    w_el("snapToGrid", {W + "val": "0"}, pPr)
    w_el("spacing", {W + "before": "15", W + "after": "90", W + "line": "380", W + "lineRule": "exact"}, pPr)
    w_el("jc", {W + "val": "center"}, pPr)
    add_run(p, text, "Arial", "黑体", sz="32", bold=True)
    return p


def make_abstract_p(label, content, is_en=False, is_kw=False):
    p = w_el("p")
    pPr = w_el("pPr", parent=p)
    w_el("snapToGrid", {W + "val": "0"}, pPr)
    disable_autospace(pPr)
    after = "45" if is_kw else "25"
    w_el("spacing", {W + "before": "0", W + "after": after, W + "line": ABS_LINE, W + "lineRule": "exact"}, pPr)
    w_el("ind", {W + "left": "160", W + "right": "160", W + "firstLine": "0"}, pPr)
    w_el("jc", {W + "val": "both"}, pPr)
    if is_en:
        add_run(p, label, "Times New Roman", "宋体", sz=ABS_SZ, bold=True)
        append_rich_runs(p, content, "Times New Roman", "宋体", sz=ABS_SZ)
    else:
        add_run(p, label, "Arial", "黑体", sz=ABS_SZ, bold=True)
        append_rich_runs(p, content, "Times New Roman", "宋体", sz=ABS_SZ)
    return p


def make_h1_p(text):
    p = w_el("p")
    pPr = w_el("pPr", parent=p)
    w_el("keepNext", parent=pPr)
    w_el("snapToGrid", {W + "val": "0"}, pPr)
    disable_autospace(pPr)
    w_el("spacing", {W + "before": "140", W + "after": "50", W + "line": "340", W + "lineRule": "exact"}, pPr)
    w_el("ind", {W + "firstLine": "0"}, pPr)
    w_el("jc", {W + "val": "left"}, pPr)
    add_run(p, text, "Arial", "黑体", sz=H1_SZ, bold=True)
    return p


def make_h2_p(text):
    p = w_el("p")
    pPr = w_el("pPr", parent=p)
    w_el("keepNext", parent=pPr)
    w_el("snapToGrid", {W + "val": "0"}, pPr)
    disable_autospace(pPr)
    w_el("spacing", {W + "before": "100", W + "after": "35", W + "line": "320", W + "lineRule": "exact"}, pPr)
    w_el("ind", {W + "firstLine": "0"}, pPr)
    w_el("jc", {W + "val": "left"}, pPr)
    add_run(p, text, "Arial", "黑体", sz=H2_SZ, bold=True)
    return p


def make_body_p(text, link_registrar=None):
    p = w_el("p")
    pPr = w_el("pPr", parent=p)
    w_el("snapToGrid", {W + "val": "0"}, pPr)
    disable_autospace(pPr)
    w_el("spacing", {W + "before": "0", W + "after": BODY_AFTER, W + "line": BODY_LINE, W + "lineRule": "exact"}, pPr)
    w_el("ind", {W + "firstLine": "480"}, pPr)
    w_el("jc", {W + "val": "both"}, pPr)
    append_rich_runs(p, text, "Times New Roman", "宋体", sz=BODY_SZ, link_registrar=link_registrar)
    return p


def make_ref_header_p(text="参 考 文 献"):
    p = w_el("p")
    pPr = w_el("pPr", parent=p)
    w_el("keepNext", parent=pPr)
    w_el("snapToGrid", {W + "val": "0"}, pPr)
    disable_autospace(pPr)
    w_el("spacing", {W + "before": "130", W + "after": "65"}, pPr)
    w_el("jc", {W + "val": "center"}, pPr)
    add_run(p, text, "Arial", "黑体", sz=H1_SZ, bold=True)
    return p


def make_ref_item_p(text):
    p = w_el("p")
    pPr = w_el("pPr", parent=p)
    w_el("snapToGrid", {W + "val": "0"}, pPr)
    disable_autospace(pPr)
    w_el("spacing", {W + "before": "0", W + "after": "18", W + "line": REF_LINE, W + "lineRule": "exact"}, pPr)
    w_el("ind", {W + "left": "420", W + "hanging": "420"}, pPr)
    w_el("jc", {W + "val": "left"}, pPr)
    add_run(p, text, "Times New Roman", "宋体", sz=REF_SZ, bold=False)
    return p


def make_caption_p(text, is_table=False):
    p = w_el("p")
    pPr = w_el("pPr", parent=p)
    w_el("snapToGrid", {W + "val": "0"}, pPr)
    disable_autospace(pPr)
    if is_table:
        w_el("keepNext", parent=pPr)
        w_el("spacing", {W + "before": "85", W + "after": "35"}, pPr)
    else:
        w_el("spacing", {W + "before": "25", W + "after": "80"}, pPr)
    w_el("jc", {W + "val": "center"}, pPr)
    add_run(p, text, "Arial", "黑体", sz=CAP_SZ, bold=True)
    return p


def make_image_p(rel_id, doc_pr_id, img_path, width_cm=15.4, before="45", after="18", keep_next=True):
    with Image.open(img_path) as im:
        px_w, px_h = im.size
    cx = int(width_cm * 360000)
    cy = int(cx * (px_h / float(px_w)))

    xml_str = f"""
    <w:p xmlns:w="{W_NS}" xmlns:r="{R_NS}" xmlns:wp="{WP_NS}" xmlns:a="{A_NS}" xmlns:pic="{PIC_NS}">
      <w:pPr>
        {"<w:keepNext/>" if keep_next else ""}
        <w:snapToGrid w:val="0"/>
        <w:spacing w:before="{before}" w:after="{after}"/>
        <w:jc w:val="center"/>
      </w:pPr>
      <w:r>
        <w:drawing>
          <wp:inline distT="0" distB="0" distL="114300" distR="114300">
            <wp:extent cx="{cx}" cy="{cy}"/>
            <wp:effectExtent l="0" t="0" r="0" b="0"/>
            <wp:docPr id="{doc_pr_id}" name="Picture {doc_pr_id}"/>
            <wp:cNvGraphicFramePr>
              <a:graphicFrameLocks noChangeAspect="1"/>
            </wp:cNvGraphicFramePr>
            <a:graphic>
              <a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">
                <pic:pic>
                  <pic:nvPicPr>
                    <pic:cNvPr id="{doc_pr_id}" name="Picture {doc_pr_id}"/>
                    <pic:cNvPicPr><a:picLocks noChangeAspect="1"/></pic:cNvPicPr>
                  </pic:nvPicPr>
                  <pic:blipFill>
                    <a:blip r:embed="{rel_id}"/>
                    <a:stretch><a:fillRect/></a:stretch>
                  </pic:blipFill>
                  <pic:spPr>
                    <a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>
                    <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
                  </pic:spPr>
                </pic:pic>
              </a:graphicData>
            </a:graphic>
          </wp:inline>
        </w:drawing>
      </w:r>
    </w:p>
    """
    return etree.fromstring(xml_str)


def compute_col_widths(rows, total_w=CONTENT_W_DXA):
    ncols = len(rows[0])
    if ncols == 5:
        if "代表" in rows[0][1] or "方向" in rows[0][0]:
            fracs = [0.15, 0.21, 0.23, 0.16, 0.25]
        else:
            fracs = [0.28, 0.18, 0.18, 0.18, 0.18]
    elif ncols == 7:
        fracs = [0.18, 0.12, 0.12, 0.12, 0.12, 0.17, 0.17]
    elif ncols == 8:
        fracs = [0.150, 0.128, 0.116, 0.116, 0.116, 0.120, 0.132, 0.122]
    elif ncols == 6:
        fracs = [0.255, 0.150, 0.155, 0.150, 0.150, 0.140]
    else:
        fracs = [1.0 / ncols] * ncols
    widths = [int(round(f * total_w)) for f in fracs]
    widths[-1] += total_w - sum(widths)
    return widths


def make_three_line_table(rows, aligns):
    total_w = CONTENT_W_DXA
    col_widths = compute_col_widths(rows, total_w)

    tbl = w_el("tbl")
    tblPr = w_el("tblPr", parent=tbl)
    w_el("tblStyle", {W + "val": "32"}, tblPr)
    w_el("tblW", {W + "w": str(total_w), W + "type": "dxa"}, tblPr)
    w_el("jc", {W + "val": "center"}, tblPr)
    w_el("tblLayout", {W + "type": "fixed"}, tblPr)
    cellMar = w_el("tblCellMar", parent=tblPr)
    for side, val in [("top", "45"), ("left", "70"), ("bottom", "45"), ("right", "70")]:
        w_el(side, {W + "w": val, W + "type": "dxa"}, cellMar)

    tblGrid = w_el("tblGrid", parent=tbl)
    for cw in col_widths:
        w_el("gridCol", {W + "w": str(cw)}, tblGrid)

    num_rows = len(rows)
    for r_idx, row in enumerate(rows):
        tr = w_el("tr", parent=tbl)
        trPr = w_el("trPr", parent=tr)
        w_el("cantSplit", parent=trPr)
        if r_idx == 0:
            w_el("tblHeader", parent=trPr)
        w_el("jc", {W + "val": "center"}, trPr)

        for c_idx, cell_txt in enumerate(row):
            tc = w_el("tc", parent=tr)
            tcPr = w_el("tcPr", parent=tc)
            w_el("tcW", {W + "w": str(col_widths[c_idx]), W + "type": "dxa"}, tcPr)
            w_el("vAlign", {W + "val": "center"}, tcPr)

            tcBorders = w_el("tcBorders", parent=tcPr)
            if r_idx == 0:
                w_el("top", {W + "val": "single", W + "color": "000000", W + "sz": "12", W + "space": "0"}, tcBorders)
                w_el("bottom", {W + "val": "single", W + "color": "000000", W + "sz": "6", W + "space": "0"}, tcBorders)
            elif r_idx == num_rows - 1:
                w_el("top", {W + "val": "nil"}, tcBorders)
                w_el("bottom", {W + "val": "single", W + "color": "000000", W + "sz": "12", W + "space": "0"}, tcBorders)
            else:
                w_el("top", {W + "val": "nil"}, tcBorders)
                w_el("bottom", {W + "val": "nil"}, tcBorders)
            w_el("left", {W + "val": "nil"}, tcBorders)
            w_el("right", {W + "val": "nil"}, tcBorders)

            p = w_el("p", parent=tc)
            pPr = w_el("pPr", parent=p)
            w_el("snapToGrid", {W + "val": "0"}, pPr)
            disable_autospace(pPr)
            w_el("spacing", {W + "before": "20", W + "after": "20", W + "line": "255", W + "lineRule": "exact"}, pPr)
            jc_val = "center" if (r_idx == 0 or aligns[c_idx] == "center") else "left"
            w_el("jc", {W + "val": jc_val}, pPr)

            if r_idx == 0:
                append_rich_runs(p, cell_txt, "Arial", "黑体", sz=TBL_SZ, default_bold=True)
            else:
                append_rich_runs(p, cell_txt, "Times New Roman", "宋体", sz=TBL_SZ, default_bold=False)
    return tbl


def update_cover_page(cover_tbl, cn_title: str, en_title: str):
    """Update Course Name to《数据科学前沿分析研究》, Instructor to 刘文坚, Report Title, and Date."""
    ps = cover_tbl.findall(".//w:p", NS)
    for idx_s, (bf, af) in [(0, ("20", "20")), (1, ("40", "40")), (2, ("120", "160"))]:
        sp = ps[idx_s].find("w:pPr/w:spacing", NS)
        if sp is not None:
            sp.set(W + "before", bf)
            sp.set(W + "after", af)

    # Update Top Course Header: ps[2] -> 《数据科学前沿分析研究》
    for r in list(ps[2].findall("w:r", NS)):
        ps[2].remove(r)
    add_run(ps[2], "《数据科学前沿分析研究》", "Arial", "黑体", sz="46", bold=True, color="000000")

    # Update Chinese Report Title: ps[3]
    sp3 = ps[3].find("w:pPr/w:spacing", NS)
    if sp3 is not None:
        sp3.set(W + "before", "0")
        sp3.set(W + "after", "80")
    for r in list(ps[3].findall("w:r", NS)):
        ps[3].remove(r)
    add_run(ps[3], cn_title, "Arial", "黑体", sz="30", bold=True, color="000000")

    # Update English Report Title: ps[4]
    for r in list(ps[4].findall("w:r", NS)):
        ps[4].remove(r)
    add_run(ps[4], en_title, "Times New Roman", "宋体", sz="24", bold=True, color="000000")

    # Remove redundant blank paragraph ps[6]
    parent6 = ps[6].getparent()
    if parent6 is not None:
        parent6.remove(ps[6])

    # Update Course row AND Instructor row inside student info sub-table
    for sub_tbl in cover_tbl.findall(".//w:tbl", NS):
        for tr in sub_tbl.findall("w:tr", NS):
            row_txt = "".join(tr.itertext()).strip()
            if row_txt == "":
                for p in tr.findall(".//w:p", NS):
                    sp = p.find("w:pPr/w:spacing", NS)
                    if sp is not None:
                        sp.set(W + "before", "0")
                        sp.set(W + "after", "0")
                        sp.set(W + "line", "100")
                        sp.set(W + "lineRule", "exact")
            elif "智慧城市" in row_txt or "Course" in row_txt:
                tcs = tr.findall("w:tc", NS)
                if len(tcs) >= 4:
                    p_val = tcs[3].find("w:p", NS)
                    if p_val is not None:
                        for r in list(p_val.findall("w:r", NS)):
                            p_val.remove(r)
                        add_run(p_val, "数据科学前沿分析研究", "Times New Roman", "宋体", sz="28", bold=False, color="000000")
            elif "朱家伟" in row_txt or "Instructor" in row_txt or "授課教師" in row_txt:
                tcs = tr.findall("w:tc", NS)
                if len(tcs) >= 4:
                    p_val = tcs[3].find("w:p", NS)
                    if p_val is not None:
                        for r in list(p_val.findall("w:r", NS)):
                            p_val.remove(r)
                        add_run(p_val, "刘文坚", "Times New Roman", "宋体", sz="28", bold=False, color="000000")

    # Update submission date
    for p in cover_tbl.findall(".//w:p", NS):
        txt = "".join(p.itertext()).strip()
        if "2026年" in txt:
            prev = p.getprevious()
            if prev is not None and "".join(prev.itertext()).strip() == "":
                sp_prev = prev.find("w:pPr/w:spacing", NS)
                if sp_prev is not None:
                    sp_prev.set(W + "before", "40")
                    sp_prev.set(W + "after", "20")
            pPr_date = p.find("w:pPr", NS)
            if pPr_date is not None:
                disable_autospace(pPr_date)
            for r in list(p.findall("w:r", NS)):
                p.remove(r)
            add_run(p, "2026年11月30日", "Times New Roman", "宋体", sz="28", bold=False, color="000000")


def validate_manuscript_quality(md_text: str):
    """Strictly verify citation order, uniqueness, zero CJK-ASCII spaces, GitHub link, and forbidden terms."""
    body_part, ref_part = md_text.split("## 参 考 文 献", 1)

    # 1. Forbidden terms check
    forbidden = [
        "破解", "智慧城市", "朱家伟", "模块 1", "模块 2", "模块 3", "模块1", "模块2",
        "模块 A", "模块 B", "模块A", "模块B", "路线 A", "路线 B", "过零率", "窄带固话",
        "Agent", "CMN", "TWM", "SWM", "YUE", "DAC"
    ]
    for bad in forbidden:
        assert bad not in md_text, f"Forbidden term found in manuscript: {bad!r}"

    # 2. GitHub link check
    assert "https://github.com/sea-ocean/dialect-speech-antispoofing-at4" in body_part, (
        "Missing GitHub repository link in paper body!"
    )

    # 3. Zero spaces between Chinese characters and English/digits in body prose & tables!
    for idx_ln, raw_ln in enumerate(body_part.splitlines(), 1):
        ln = raw_ln.strip()
        if not ln or ln.startswith("## ") or ln.startswith("### ") or ln.startswith("<!--"):
            continue
        # Remove structural double-space after caption prefix like "表1  ..." or "![图1  ..."
        chk = re.sub(r"^(!?\[?)(图|表)\d+\s{2,}", "", ln)
        m1 = re.search(r"[\u4e00-\u9fff]\s+[A-Za-z0-9]", chk)
        m2 = re.search(r"[A-Za-z0-9%]\s+[\u4e00-\u9fff]", chk)
        assert not m1, f"Space between Chinese and English/number on line {idx_ln}: {m1.group(0)!r} in {ln!r}"
        assert not m2, f"Space between English/number and Chinese on line {idx_ln}: {m2.group(0)!r} in {ln!r}"

    # 4. Extract references [1]..[N] and check uniqueness
    ref_lines = [ln.strip() for ln in ref_part.strip().splitlines() if ln.strip().startswith("[")]
    ref_ids = []
    ref_titles = set()
    for rl in ref_lines:
        m = re.match(r"^\[(\d+)\]\s+(.+)$", rl)
        assert m, f"Malformed reference line: {rl}"
        ref_ids.append(int(m.group(1)))
        norm_title = re.sub(r"\W+", "", m.group(2).lower())[:60]
        assert norm_title not in ref_titles, f"Duplicate reference detected: {rl}"
        ref_titles.add(norm_title)
    expected_ids = list(range(1, len(ref_lines) + 1))
    assert ref_ids == expected_ids, f"Reference numbering mismatch: {ref_ids}"

    # 5. Verify strict sequential first-appearance order of citations in body
    clean_body = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", body_part)
    first_seen = []
    for cm in re.finditer(r"\[(\d+(?:[-,，–]\s*\d+)*)\]", clean_body):
        raw = cm.group(1)
        for part in re.split(r"[,，]", raw):
            part = part.strip()
            if "-" in part or "–" in part:
                a, b = re.split(r"[-–]", part)
                nums = list(range(int(a), int(b) + 1))
            else:
                nums = [int(part)]
            for n in nums:
                if n not in first_seen:
                    first_seen.append(n)

    assert first_seen == expected_ids, (
        f"Citations NOT in sequential first-appearance order!\n"
        f"  First-seen order: {first_seen}\n"
        f"  Expected order:   {expected_ids}"
    )

    # 6. Check Chinese parenthesis count in body prose
    cn_parens = clean_body.count("（")
    assert cn_parens == 0, f"Expected 0 Chinese parentheses in body, found {cn_parens}"
    print(f"[Validator PASSED] {len(ref_lines)} unique refs in sequential order 1..{len(ref_lines)}; CJK-ASCII spaces = 0; parens = {cn_parens}")


def build_docx_and_pdf():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    paper_dir = os.path.join(base_dir, "paper")
    res_dir = os.path.join(base_dir, "results")
    eq_dir = os.path.join(paper_dir, "equations")
    tpl_docx = os.path.join(paper_dir, "cityu_macau_template.docx")
    md_path = os.path.join(paper_dir, "manuscript.md")
    out_docx = os.path.join(base_dir, "paper.docx")
    out_pdf = os.path.join(base_dir, "paper.pdf")
    preview_dir = os.path.join(paper_dir, "page_previews")

    with open(md_path, "r", encoding="utf-8") as f:
        md_full = f.read()
    validate_manuscript_quality(md_full)
    lines = [ln.rstrip("\n") for ln in md_full.splitlines()]

    cn_title = lines[0].lstrip("# ").strip()
    en_title = lines[1].strip("* ").strip()

    zip_items = {}
    with zipfile.ZipFile(tpl_docx, "r") as zin:
        for name in zin.namelist():
            if name in ("word/media/image2.png", "word/media/image3.png", "word/media/image4.png"):
                continue
            zip_items[name] = zin.read(name)

    doc_root = etree.fromstring(zip_items["word/document.xml"])
    rels_root = etree.fromstring(zip_items["word/_rels/document.xml.rels"])
    if "word/styles.xml" in zip_items:
        styles_root = etree.fromstring(zip_items["word/styles.xml"])
        doc_defs = styles_root.find("w:docDefaults", NS)
        if doc_defs is not None:
            ppr_def = doc_defs.find("w:pPrDefault", NS)
            if ppr_def is None:
                ppr_def = w_el("pPrDefault", parent=doc_defs)
            ppr_d = ppr_def.find("w:pPr", NS)
            if ppr_d is None:
                ppr_d = w_el("pPr", parent=ppr_def)
            disable_autospace(ppr_d)
        for pPr_st in styles_root.findall(".//w:pPr", NS):
            disable_autospace(pPr_st)
        zip_items["word/styles.xml"] = etree.tostring(styles_root, xml_declaration=True, encoding="UTF-8", standalone="yes")
    if "word/settings.xml" in zip_items:
        settings_root = etree.fromstring(zip_items["word/settings.xml"])
        for bad_brk in settings_root.findall(".//w:doNotUseEastAsianBreakRules", NS):
            bad_brk.getparent().remove(bad_brk)
        zip_items["word/settings.xml"] = etree.tostring(settings_root, xml_declaration=True, encoding="UTF-8", standalone="yes")

    for rel in list(rels_root):
        if rel.get("Target") in ("media/image2.png", "media/image3.png", "media/image4.png"):
            rels_root.remove(rel)

    body = doc_root.find("w:body", NS)
    cover_tbl = body[0]
    cover_sect_p = body[1]
    final_sect_pr = body[-1]

    pgMar = final_sect_pr.find("w:pgMar", NS)
    if pgMar is not None:
        pgMar.set(W + "top", "1190")      # 2.1 cm
        pgMar.set(W + "bottom", "1190")   # 2.1 cm
        pgMar.set(W + "left", "1280")     # 2.25 cm
        pgMar.set(W + "right", "1280")    # 2.25 cm
        pgMar.set(W + "footer", "700")
    docGrid = final_sect_pr.find("w:docGrid", NS)
    if docGrid is not None:
        final_sect_pr.remove(docGrid)

    update_cover_page(cover_tbl, cn_title, en_title)
    for p_cov in cover_tbl.findall(".//w:p", NS):
        ppr_cov = p_cov.find("w:pPr", NS)
        if ppr_cov is None:
            ppr_cov = etree.Element(W + "pPr")
            p_cov.insert(0, ppr_cov)
        disable_autospace(ppr_cov)

    for child in list(body):
        if child not in (cover_tbl, cover_sect_p, final_sect_pr):
            body.remove(child)

    next_rid_num = 20
    next_docpr_id = 10
    added_media = {}
    added_links = {}

    def register_image(abs_img_path):
        nonlocal next_rid_num
        if abs_img_path in added_media:
            return added_media[abs_img_path]
        rid = f"rId{next_rid_num}"
        next_rid_num += 1
        media_name = f"fig_{next_rid_num}_{os.path.basename(abs_img_path)}"
        with open(abs_img_path, "rb") as imgf:
            zip_items[f"word/media/{media_name}"] = imgf.read()
        rel_el = etree.Element(f"{{{REL_PKG_NS}}}Relationship", {
            "Id": rid,
            "Type": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image",
            "Target": f"media/{media_name}",
        })
        rels_root.append(rel_el)
        added_media[abs_img_path] = rid
        return rid

    def register_hyperlink(url):
        nonlocal next_rid_num
        if url in added_links:
            return added_links[url]
        rid = f"rId{next_rid_num}"
        next_rid_num += 1
        rel_el = etree.Element(f"{{{REL_PKG_NS}}}Relationship", {
            "Id": rid,
            "Type": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
            "Target": url,
            "TargetMode": "External",
        })
        rels_root.append(rel_el)
        added_links[url] = rid
        return rid

    new_elements = [make_title_p(cn_title)]
    in_refs = False
    i = 2
    while i < len(lines):
        s = lines[i].strip()
        if not s or s.startswith("- **") or s == "---" or s.startswith("## 摘"):
            i += 1
            continue

        if s.startswith("**摘  要**："):
            new_elements.append(make_abstract_p("摘  要：", s.split("**：", 1)[1], is_en=False, is_kw=False))
            i += 1
            continue
        if s.startswith("**关键词**："):
            new_elements.append(make_abstract_p("关键词：", s.split("**：", 1)[1], is_en=False, is_kw=True))
            i += 1
            continue
        if s.startswith("**Abstract**:"):
            new_elements.append(make_abstract_p("Abstract: ", s.split("**:", 1)[1].strip(), is_en=True, is_kw=False))
            i += 1
            continue
        if s.startswith("**Keywords**:"):
            new_elements.append(make_abstract_p("Keywords: ", s.split("**:", 1)[1].strip(), is_en=True, is_kw=True))
            i += 1
            continue

        if s.startswith("## 参 考 文 献"):
            in_refs = True
            new_elements.append(make_ref_header_p("参 考 文 献"))
            i += 1
            continue
        if s.startswith("## "):
            in_refs = False
            new_elements.append(make_h1_p(s[3:].strip()))
            i += 1
            continue
        if s.startswith("### "):
            new_elements.append(make_h2_p(s[4:].strip()))
            i += 1
            continue

        if s.startswith("<!-- EQ:") and s.endswith("-->"):
            eq_file = s[len("<!-- EQ:"):-3].strip()
            eq_path = os.path.join(eq_dir, eq_file)
            rid = register_image(eq_path)
            next_docpr_id += 1
            new_elements.append(make_image_p(rid, next_docpr_id, eq_path, width_cm=10.8, before="28", after="32", keep_next=True))
            i += 1
            continue

        if s.startswith("![") and "](" in s and s.endswith(")"):
            cap = s[2:s.index("](")].strip()
            fname = s[s.index("](") + 2:-1].strip()
            fpath = os.path.join(res_dir, fname)
            rid = register_image(fpath)
            next_docpr_id += 1
            w_cm = 15.8 if "fig2" in fname else 15.4
            new_elements.append(make_image_p(rid, next_docpr_id, fpath, width_cm=w_cm, before="45", after="16", keep_next=True))
            new_elements.append(make_caption_p(cap, is_table=False))
            i += 1
            continue

        if re.match(r"^表\s*\d+\s{2,}", s) and not s.endswith("。") and not s.endswith("："):
            new_elements.append(make_caption_p(s, is_table=True))
            i += 1
            continue

        if s.startswith("|"):
            t_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                t_lines.append(lines[i].strip())
                i += 1
            if len(t_lines) >= 3:
                hdr = [c.strip() for c in t_lines[0].strip("|").split("|")]
                sep = [c.strip() for c in t_lines[1].strip("|").split("|")]
                aligns = ["center" if (c.startswith(":") and c.endswith(":")) else "left" for c in sep]
                data_rows = [hdr] + [[c.strip() for c in tl.strip("|").split("|")] for tl in t_lines[2:]]
                new_elements.append(make_three_line_table(data_rows, aligns))
                sp_p = w_el("p")
                sp_pr = w_el("pPr", parent=sp_p)
                w_el("snapToGrid", {W + "val": "0"}, sp_pr)
                w_el("spacing", {W + "before": "0", W + "after": "45", W + "line": "80", W + "lineRule": "exact"}, sp_pr)
                new_elements.append(sp_p)
            continue

        if in_refs and s.startswith("["):
            new_elements.append(make_ref_item_p(s))
        else:
            new_elements.append(make_body_p(s, link_registrar=register_hyperlink))
        i += 1

    insert_idx = list(body).index(final_sect_pr)
    for offset, el in enumerate(new_elements):
        body.insert(insert_idx + offset, el)

    zip_items["word/document.xml"] = etree.tostring(doc_root, xml_declaration=True, encoding="UTF-8", standalone="yes")
    zip_items["word/_rels/document.xml.rels"] = etree.tostring(rels_root, xml_declaration=True, encoding="UTF-8", standalone="yes")

    with zipfile.ZipFile(out_docx, "w", zipfile.ZIP_DEFLATED) as zout:
        for name, data in zip_items.items():
            zout.writestr(name, data)
    print(f"Saved Word report: {out_docx} ({os.path.getsize(out_docx)/1024:.1f} KB)")

    import tempfile
    with tempfile.TemporaryDirectory() as tmpd:
        subprocess.run(
            ["/opt/homebrew/bin/soffice", "--headless", "--convert-to", "fodt", "--outdir", tmpd, out_docx],
            check=True,
        )
        fodt_path = os.path.join(tmpd, "paper.fodt")
        with open(fodt_path, "r", encoding="utf-8") as ff:
            fodt_xml = (
                ff.read()
                .replace('text-autospace="ideograph-alpha"', 'text-autospace="none"')
                .replace("宋体", "Songti SC")
                .replace("黑体", "Heiti SC")
            )
        with open(fodt_path, "w", encoding="utf-8") as ff:
            ff.write(fodt_xml)
        subprocess.run(
            ["/opt/homebrew/bin/soffice", "--headless", "--convert-to", "pdf", "--outdir", base_dir, fodt_path],
            check=True,
        )
    print(f"Saved PDF report:  {out_pdf} ({os.path.getsize(out_pdf)/(1024*1024):.2f} MB)")

    import pymupdf
    if os.path.exists(preview_dir):
        shutil.rmtree(preview_dir)
    os.makedirs(preview_dir, exist_ok=True)
    doc = pymupdf.open(out_pdf)
    print(f"Total PDF pages: {len(doc)} (1 Cover Page + {len(doc)-1} Numbered Body Pages)")
    full_pdf_txt = ""
    for idx, page in enumerate(doc):
        txt = page.get_text()
        full_pdf_txt += txt + "\n"
        assert "$" not in txt, f"Unrendered '$' on page {idx+1}"
        assert "智慧城市" not in txt, f"Old course name found on page {idx+1}"
        assert "朱家伟" not in txt, f"Old instructor name found on page {idx+1}"
        if idx == 0:
            assert "刘文坚" in txt, "Instructor 刘文坚 missing from Cover Page!"
            assert "数据科学前沿分析研究" in txt, "Course name missing from Cover Page!"
        lines_p = [l for l in txt.strip().splitlines() if l.strip()]
        first_l = lines_p[0] if lines_p else "(empty)"
        last_l = lines_p[-1] if lines_p else "(empty)"
        print(f"  PDF Page {idx+1:02d}: first={first_l[:40]!r} | last={last_l[:25]!r}")
        pix = page.get_pixmap(dpi=165)
        pix.save(os.path.join(preview_dir, f"page_{idx+1:02d}.png"))

    assert "github.com/sea-ocean/dialect-speech-antispoofing-at4" in re.sub(r"\s+", "", full_pdf_txt), "GitHub link missing from PDF!"
    print("[PDF Verification PASSED] Cover instructor = 刘文坚, GitHub URL verified in PDF!")


if __name__ == "__main__":
    build_docx_and_pdf()
