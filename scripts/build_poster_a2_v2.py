# -*- coding: utf-8 -*-
"""Build the merged single-slide A2 portrait poster (v2) for F-OAL.

Based on ``build_poster_a2_pptx.py`` (lab2 poster): same layout grammar (header, pipeline +
strengths, two axes with theory on the left and evidence on the right, synthesis table),
same palette. Changes:
* Axis I (class imbalance, lab2 E1) is kept, with the formula stated for what it shows,
  the hyper-parameters of FD1 disclosed and the cross-check from P4;
* Axis II is the label-swap stress test (P8) with the domain-drift counter-check (P5);
  the O(D^2) / double-descent results of lab2 E3 move to the synthesis table;
* body text >= 14 pt, captions and table >= 12 pt, figures drawn at placed size
  (``build_poster_assets_v2.py``), W&B run ids in small grey after each number.

Outputs ``poster/F-OAL_Poster_A2_v2.pptx`` and a PNG preview; lab2 files are untouched.
Needs ``python-pptx`` and ``Pillow``.

Usage:
    python scripts/build_poster_assets_v2.py
    python scripts/build_poster_a2_v2.py
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from typing import Sequence

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Mm, Pt

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS = REPO_ROOT / "poster" / "assets_v2"
LAB2_ASSETS = REPO_ROOT / "poster" / "assets"  # QR codes only (read, not written)
OUT_PPTX = REPO_ROOT / "poster" / "F-OAL_Poster_A2_v2.pptx"
OUT_PNG = REPO_ROOT / "poster" / "F-OAL_Poster_A2_v2_preview.png"

W_MM, H_MM = 420.0, 594.0

CANVAS = RGBColor(0xF1, 0xF5, 0xF9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
NAVY = RGBColor(0x0F, 0x29, 0x42)
TEAL = RGBColor(0x0F, 0x76, 0x6E)
TEAL_BRIGHT = RGBColor(0x2D, 0xD4, 0xBF)
VERM = RGBColor(0x9A, 0x34, 0x12)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
ICE = RGBColor(0xF8, 0xFA, 0xFC)
TEXT = RGBColor(0x1E, 0x29, 0x3B)
MUTED = RGBColor(0x47, 0x55, 0x69)
RUN_ID = RGBColor(0x94, 0xA3, 0xB8)
LIGHT = RGBColor(0xE2, 0xE8, 0xF0)
GOLD = RGBColor(0xFD, 0xE6, 0x8A)
FONT = "Segoe UI"

RUN_ID_RE = re.compile(r"(\[[0-9a-z, ]{6,}\])")


def rect(slide, x, y, w, h, fill=WHITE, border=BORDER, border_pt=1.0, rounded=True):
    """Card or band in millimetres."""
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
                                 Mm(x), Mm(y), Mm(w), Mm(h))
    if rounded and len(shp.adjustments):
        shp.adjustments[0] = 0.02
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if border is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = border
        shp.line.width = Pt(border_pt)
    shp.shadow.inherit = False
    return shp


def run(p, text, size, color=TEXT, bold=False, italic=False):
    """Append one formatted run to a paragraph."""
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = color
    return r


def body_runs(p, text, size, color=TEXT):
    """Body text where W&B run ids like ``[g34o8awx]`` are set small and grey."""
    for part in RUN_ID_RE.split(text):
        if not part:
            continue
        if RUN_ID_RE.fullmatch(part):
            run(p, part, size - 2.5, RUN_ID)
        else:
            run(p, part, size, color)


def textbox(slide, x, y, w, h, margin=1.0):
    """Word-wrapped text frame with small margins."""
    tf = slide.shapes.add_textbox(Mm(x), Mm(y), Mm(w), Mm(h)).text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Mm(margin)
    tf.margin_top = tf.margin_bottom = Mm(0.5)
    return tf


def header_bar(slide, x, y, w, badge, title, bg=NAVY, h=11.0):
    """Section banner on top of a card."""
    tf = rect(slide, x, y, w, h, fill=bg, border=None, rounded=False).text_frame
    tf.word_wrap = True
    tf.margin_left = Mm(3.5)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    run(p, f"{badge}  |  ", 15, TEAL_BRIGHT if bg == NAVY else GOLD, bold=True)
    run(p, title, 16, WHITE, bold=True)


def bullets(slide, x, y, w, h, items: Sequence[tuple[str, str]], size=14.0, lead=NAVY, gap=6.0):
    """Paragraphs with a bold coloured lead-in."""
    tf = textbox(slide, x, y, w, h)
    for i, (head, text) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        p.line_spacing = 1.12
        run(p, f"{head}: ", size, lead, bold=True)
        body_runs(p, text, size)


def caption(slide, x, y, w, h, label, text, size=12.0):
    """Figure caption: bold label then muted text."""
    p = textbox(slide, x, y, w, h).paragraphs[0]
    p.line_spacing = 1.08
    run(p, f"{label} ", size, NAVY, bold=True)
    body_runs(p, text, size, MUTED)


def picture(slide, path: Path, x, y, w, h):
    """Picture centred in a box, aspect ratio kept."""
    with Image.open(path) as im:
        ratio = im.size[0] / im.size[1]
    pw, ph = (w, w / ratio) if ratio > w / h else (h * ratio, h)
    slide.shapes.add_picture(str(path), Mm(x + (w - pw) / 2), Mm(y + (h - ph) / 2), width=Mm(pw), height=Mm(ph))


def build() -> Path:
    """Lay out the poster; the asset sizes match build_poster_assets_v2.py."""
    prs = Presentation()
    prs.slide_width, prs.slide_height = Mm(W_MM), Mm(H_MM)
    s = prs.slides.add_slide(prs.slide_layouts[6])
    rect(s, 0, 0, W_MM, H_MM, fill=CANVAS, border=None, rounded=False)

    # ---- header (0..50) ----
    rect(s, 0, 0, W_MM, 50, fill=NAVY, border=None, rounded=False)
    rect(s, 0, 0, W_MM, 2.5, fill=TEAL_BRIGHT, border=None, rounded=False)
    tf = textbox(s, 10, 4, 318, 44, margin=0.5)
    p = tf.paragraphs[0]
    p.space_after = Pt(2)
    run(p, "TRƯỜNG ĐH KHTN, ĐHQG-HCM  ·  NHẬP MÔN HỌC MÁY  ·  CRITICAL ANALYSIS & EMPIRICAL DEMONSTRATION", 12, TEAL_BRIGHT, bold=True)
    p = tf.add_paragraph()
    p.line_spacing = 1.0
    p.space_after = Pt(3)
    run(p, "F-OAL không quên, nhưng nghiêng về lớp đông và không bỏ được nhãn cũ", 30, WHITE, bold=True)
    p = tf.add_paragraph()
    p.space_after = Pt(2)
    run(p, "Phân tích phản biện và kiểm chứng F-OAL (Zhuang et al., NeurIPS 2024 [1]) trên CIFAR-100, DTD, FGVC-Aircraft", 14, LIGHT, italic=True)
    p = tf.add_paragraph()
    run(p, "Nguyễn Cao Bản · Nguyễn Thái Thành · Phan Thế Phong (24122014 · 24122029 · 24122050)  |  github.com/caoban123/F-OAL", 12.5, GOLD, bold=True)
    for i, (qr, label) in enumerate([("qr_github.png", "GitHub"), ("qr_wandb.png", "W&B runs")]):
        qx = 337 + i * 38
        rect(s, qx, 5, 34.5, 41, fill=WHITE, border=TEAL_BRIGHT, border_pt=1.2)
        picture(s, LAB2_ASSETS / qr, qx + 3, 6.5, 28.5, 28.5)
        p = textbox(s, qx, 36, 34.5, 8).paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        run(p, label, 12, NAVY, bold=True)

    # ---- band 1: pipeline + strengths (55..152) ----
    rect(s, 8, 55, 208, 97)
    header_bar(s, 8, 55, 208, "01", "F-OAL LÀM GÌ, VÀ CHỖ NÀO CÓ VẤN ĐỀ")
    picture(s, ASSETS / "pipeline.png", 10.5, 67.5, 203, 76)
    caption(s, 10.5, 144, 203, 7.5, "Hình 1.", "Tự vẽ lại từ [1]. Hai trục chính bên dưới đều nằm ở bước RLS.")

    rect(s, 221, 55, 191, 97)
    header_bar(s, 221, 55, 191, "02", "BA ĐIỂM MẠNH, ĐÃ KIỂM LẠI", bg=TEAL)
    bullets(s, 224, 68, 185, 83, [
        ("S1 · Học từng batch = học một lần",
         "RLS cho đúng nghiệm ridge trên toàn bộ dữ liệu: W lệch tương đối 7,4·10⁻¹⁰ [nsindbbk]. "
         "CIFAR-100: F-OAL quên 5,2% [3v53tmq5], ER 16,7% [xlcme1c3]."),
        ("S2 · Nhẹ, không lưu ảnh cũ",
         "Không backward; ma trận R 1000 × 1000 chỉ 7,6 MB. Cả luồng CIFAR-100 (5.000 batch) học trong 28 s trên CPU [s3cbnbat]."),
        ("S3 · FF + chiếu phi tuyến giúp ảnh khó",
         "Tái lập Table 4, 3 seed: bỏ cả hai mất 10,6 điểm trên DTD và 6,5 điểm trên Aircraft [2qksp3kv]."),
    ], size=14, lead=TEAL, gap=7)

    # ---- band 2: axis I (157..320) ----
    rect(s, 8, 157, 162, 163, border=VERM, border_pt=1.3)
    header_bar(s, 8, 157, 162, "03A", "TRỤC I · LÝ THUYẾT: LỆCH LỚP", bg=VERM)
    picture(s, ASSETS / "eq_axis1.png", 13, 170, 152, 50)
    bullets(s, 11, 223, 156, 96, [
        ("Paper ngầm cho rằng", "luồng cân bằng. Fig. 3 khoe ‖w_c‖ đều nhau, nhưng chỉ đo trên dữ liệu cân bằng."),
        ("Hệ quả", "lớp ít ảnh có ‖w_c‖ nhỏ nên điểm thấp hơn lớp đông, dù đặc trưng không bị quên. "
                   "Công thức ≈ trên đúng cho lớp ít ảnh; lớp rất đông thì ‖w_c‖ bão hoà."),
        ("Bác bỏ nếu (đặt trước khi chạy)", "ở ρ ≥ 50, 1/3 lớp hiếm tụt dưới 35 điểm hoặc ‖w_c‖ không tương quan với N_c."),
        ("Chưa chắc", "β = 0,65, τ = 0,55 cố định, chưa chọn trên validation; FD1 mới chạy CIFAR-100. "
                      "Trên Aircraft, trọng số lớp kiểu AIR [3] (P4) chỉ nâng Ā 26,1% → 34,6% [gsskpowl]."),
    ], size=14, lead=VERM, gap=6)

    rect(s, 175, 157, 237, 163, border=NAVY, border_pt=1.3)
    header_bar(s, 175, 157, 237, "03B", "TRỤC I · THỰC NGHIỆM: CIFAR-100, 3 SEED")
    picture(s, ASSETS / "axis1.png", 178, 170, 231, 128)
    caption(s, 178, 300, 231, 19, "Hình 2.",
            "Mỗi task trộn lớp đông và lớp hiếm, ρ = N_max / N_min. Ở ρ = 100, 1/3 lớp hiếm của F-OAL rơi 87,5% → 26,6% "
            "và ‖w_c‖ tương quan +0,89 với N_c [g34o8awx]. FD1 lấy lại 69,3% [fqahbyt4]; chỉ chuẩn hoá cột: 55,1% [kafjjzio]. "
            "Kiểm chéo: P4 dựng luồng theo cách khác (giữ thứ tự lớp của phần tái lập) vẫn ra Ā 72,4% và lớp hiếm 26,1% [fim2gobp].")

    # ---- band 3: axis II (325..489) ----
    rect(s, 8, 325, 162, 164, border=VERM, border_pt=1.3)
    header_bar(s, 8, 325, 162, "04A", "TRỤC II · LÝ THUYẾT: NHÃN ĐỔI", bg=VERM)
    picture(s, ASSETS / "eq_axis2.png", 13, 338, 152, 50)
    bullets(s, 11, 391, 156, 97, [
        ("Paper ngầm cho rằng", "nhãn của ảnh không đổi theo thời gian, nên không quên lúc nào cũng có lợi."),
        ("Hệ quả", "khi nhãn đổi giữa luồng, nhãn cũ vẫn nặng ngang nhãn mới, nên F-OAL kẹt giữa hai cách gán nhãn."),
        ("Bác bỏ nếu (đặt trước khi chạy)", "λ = 0,99 không hơn F-OAL ít nhất 2 điểm trên ảnh sau khi đổi nhãn. "
                                            "P8 thêm sau khi P5 (chỉ đổi miền ảnh) bác bỏ bản đầu của giả thuyết này."),
        ("Đánh đổi", "nhãn không đổi thì quên là thiệt: λ = 0,99 mất 3,3 điểm [zk1h1abj]. Chọn λ phải biết luồng có đổi nhãn không [2]."),
    ], size=14, lead=VERM, gap=6)

    rect(s, 175, 325, 237, 164, border=NAVY, border_pt=1.3)
    header_bar(s, 175, 325, 237, "04B", "TRỤC II · THỰC NGHIỆM: DTD, 3 SEED")
    picture(s, ASSETS / "axis2.png", 178, 338, 231, 128)
    caption(s, 178, 468, 231, 20, "Hình 3.",
            "P8: 40 lớp DTD; giai đoạn 1 học 20 ảnh mỗi lớp với nhãn gốc, giai đoạn 2 học 20 ảnh còn lại nhưng 20 lớp bị đổi nhãn vòng tròn. "
            "F-OAL còn 56,3%, λ = 0,99 đạt 70,0% (+13,7) [huy3g0s0]. "
            "P5: 5 miền sạch → mờ → nhiễu → xám → giảm phân giải, nhãn giữ nguyên [zk1h1abj].")

    # ---- band 4: table + references (494..588) ----
    rect(s, 8, 494, 282, 94)
    p = textbox(s, 10.5, 496, 277, 8).paragraphs[0]
    run(p, "Bảng 1. Giới hạn khác đã kiểm ", 14, NAVY, bold=True)
    run(p, "(chi tiết và luật bác bỏ trong poster/README.md)", 13, MUTED)
    rows = [
        ("Giới hạn", "Kết quả", "Run"),
        ("γ, D chọn trên tập test (P6)", "Cao hơn chọn trên validation 4,5 điểm (Aircraft), 2,4 (DTD); γ chọn bằng GCV [5], không nhìn test, ≈ mặc định", "j2oi0qze, kvkijtum"),
        ("Chi phí Θ(D²), double descent (E3)", "Thời gian ∝ D^2,11; D 1000 → 6000 chỉ +0,8 điểm. Sập 72,6% khi γ = 10⁻³ và D ≈ số ảnh (1 seed); γ = 1 không sập", "nbr04hu5, kyj36qk9"),
        ("Chiếu N(0, 1) không chia số chiều (C1)", "81% đầu ra sigmoid bão hoà; chiếu đúng phương sai: +16,5 điểm DTD, +18,8 Aircraft", "C1"),
        ("Điểm số phụ thuộc backbone (P3)", "Giữ F-OAL, đổi sang DINOv2 [4]: Aircraft 64,2% → 79,8%; backbone yếu hơn (in1k) mất 6,7–14,2 điểm", "tywxbku2"),
        ("RLS ở float32 (P7)", "Cấu hình paper (γ = 1) không lệch; chỉ vỡ khi γ ≤ 0,01 (CIFAR γ = 0,001: 8,1% so với 90,5% ở float64)", "gmd10cim, quyy8ena"),
    ]
    tbl = s.shapes.add_table(len(rows), 3, Mm(10.5), Mm(505), Mm(277), Mm(80)).table
    for i, cw in enumerate((70, 170, 37)):
        tbl.columns[i].width = Mm(cw)
    for r_i, row in enumerate(rows):
        for c_i, val in enumerate(row):
            cell = tbl.cell(r_i, c_i)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left, cell.margin_right = Mm(1.5), Mm(1.0)
            cell.margin_top = cell.margin_bottom = Mm(0.8)
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if r_i == 0 else (ICE if r_i % 2 else WHITE)
            p = cell.text_frame.paragraphs[0]
            if r_i == 0:
                run(p, val, 13, WHITE, bold=True)
            elif c_i == 2:
                run(p, val, 11, RUN_ID)
            else:
                run(p, val, 12.5, VERM if c_i == 0 else TEXT, bold=c_i == 0)

    rect(s, 295, 494, 117, 94)
    tf = textbox(s, 297, 496, 113, 90, margin=1.0)
    run(tf.paragraphs[0], "TÀI LIỆU THAM KHẢO", 14, NAVY, bold=True)
    for ref in [
        "[1] H. Zhuang et al., F-OAL: Forward-only Online Analytic Learning, NeurIPS 2024.",
        "[2] S. Haykin, Adaptive Filter Theory, 4th ed., Prentice Hall, 2002 (RLS có hệ số quên).",
        "[3] Y. Fang et al., AIR, arXiv:2408.10349, 2024.",
        "[4] M. Oquab et al., DINOv2, TMLR 2024.",
        "[5] G. Golub, M. Heath, G. Wahba, Generalized Cross-Validation, Technometrics, 1979.",
        "W&B hcmus-foal-reproduction, tag lab2-empirical-demo và poster.",
    ]:
        p = tf.add_paragraph()
        p.space_after = Pt(3)
        run(p, ref, 12, MUTED)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    return OUT_PPTX


def export_preview(pptx: Path, png: Path) -> bool:
    """PNG preview through PowerPoint COM (Windows); skipped when PowerPoint is missing."""
    ps = (f"$ErrorActionPreference='Stop'; $a = New-Object -ComObject PowerPoint.Application; "
          f"try {{ $p = $a.Presentations.Open('{pptx.resolve()}', $true, $false, $false); "
          f"$p.Slides.Item(1).Export('{png.resolve()}', 'PNG', 2480, 3508); $p.Close() }} finally {{ $a.Quit() }}")
    try:
        subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True, capture_output=True, timeout=90)
        return png.exists()
    except Exception as exc:  # noqa: BLE001
        print(f"preview skipped: {exc}")
        return False


def main() -> None:
    """Build the poster, check it is one A2 portrait slide, export the preview."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    out = build()
    prs = Presentation(str(out))
    print(f"{out.relative_to(REPO_ROOT).as_posix()}: {len(prs.slides)} slide, "
          f"{prs.slide_width / 36000:.1f} x {prs.slide_height / 36000:.1f} mm, {out.stat().st_size / 2**20:.2f} MB")
    if export_preview(out, OUT_PNG):
        print("preview:", OUT_PNG.relative_to(REPO_ROOT).as_posix())


if __name__ == "__main__":
    main()
