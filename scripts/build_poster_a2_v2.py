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
OUT_PPTX = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO_ROOT / "poster" / "F-OAL_Poster_A2_v2.pptx"
OUT_PNG = OUT_PPTX.with_name(OUT_PPTX.stem + "_preview.png")

W_MM, H_MM = 420.0, 594.0

CANVAS = RGBColor(0xF4, 0xF3, 0xEF)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
NAVY = RGBColor(0x2E, 0x3F, 0x57)
TEAL = RGBColor(0x2E, 0x7D, 0x62)
TEAL_BRIGHT = RGBColor(0x9F, 0xD8, 0xC4)
VERM = RGBColor(0xA8, 0x53, 0x36)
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
    if badge:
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
    run(p, "F-OAL: học một lượt không quên, nhưng dựa trên hai giả định ngầm: "
           "dữ liệu cân bằng và nhãn không đổi", 27, WHITE, bold=True)
    p = tf.add_paragraph()
    p.space_after = Pt(2)
    run(p, "Phản biện và kiểm chứng F-OAL (Zhuang et al., NeurIPS 2024 [1]) · ViT-B/16 như paper · CIFAR-100, DTD, FGVC-Aircraft", 14, LIGHT, italic=True)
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
    picture(s, ASSETS / "foal_fig1_paper.png", 10, 67.5, 158, 73.5)
    tf = textbox(s, 169, 69, 45.5, 72, margin=0.5)
    for i, (head, body) in enumerate([
        ("Cả hai điểm yếu nằm ở bước cập nhật R, W bằng RLS:", ""),
        ("① ", "mọi ảnh nặng như nhau → W nghiêng về lớp nhiều ảnh (điểm yếu 1)."),
        ("② ", "mọi batch nặng như nhau → khó theo nhãn mới (điểm yếu 2)."),
    ]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(5)
        p.line_spacing = 1.08
        run(p, head, 12.5, VERM if i else NAVY, bold=True)
        if body:
            run(p, body, 12.5, TEXT)
    caption(s, 10.5, 141.5, 203, 10, "Hình 1.",
            "Figure 1 của [1]. Ký hiệu: γ hệ số ridge (paper: 1), D số chiều sau chiếu (1000), N_c số ảnh lớp c, "
            "A_avg / A_last độ chính xác trung bình qua các task / sau task cuối, như [1].", size=11.5)

    rect(s, 221, 55, 191, 97)
    header_bar(s, 221, 55, 191, "02", "BA ĐIỂM MẠNH, ĐÃ KIỂM LẠI", bg=TEAL)
    bullets(s, 224, 68, 185, 83, [
        ("Điểm mạnh 1 · Học từng batch = học một lần",
         "Cuối luồng CIFAR-100, W của RLS lệch 7,4·10⁻¹⁰ (tương đối) so với ridge học một lần trên toàn bộ dữ liệu, "
         "dự đoán trùng 100%; Aircraft lệch 3,2·10⁻¹¹ [nsindbbk]."),
        ("Điểm mạnh 2 · Không lưu ảnh cũ mà vẫn ít quên",
         "F-OAL không giữ ảnh nào để ôn lại (exemplar-free). Độ quên task cũ trên CIFAR-100 là 5,2% [3v53tmq5], "
         "trong khi ER giữ 5.000 ảnh cũ vẫn quên 16,7% [xlcme1c3]."),
        ("Điểm mạnh 3 · Nhẹ và nhanh, không lan truyền ngược",
         "Bộ nhớ chỉ có R 1000 × 1000 (7,6 MB, float64) và W, không tăng theo số ảnh đã thấy. Phần RLS của cả luồng "
         "CIFAR-100 (5.000 batch, kể cả chấm điểm) chạy 28 s trên CPU, đặc trưng ViT trích sẵn [s3cbnbat]."),
    ], size=13.5, lead=TEAL, gap=4)

    # ---- band 2: axis I (157..320) ----
    rect(s, 8, 157, 162, 163, border=VERM, border_pt=1.3)
    header_bar(s, 8, 157, 162, "03", "ĐIỂM YẾU 1: DỮ LIỆU LỆCH LỚP", bg=VERM)
    picture(s, ASSETS / "eq_axis1.png", 13, 170, 152, 52.5)
    bullets(s, 11, 224, 156, 95, [
        ("Giả định ngầm", "luồng cân bằng. Paper giải thích ‖w_c‖ các lớp đều nhau (Fig. 3) bằng việc RLS "
                          "“xử lý mọi mẫu như nhau”, nhưng Fig. 3 đo trên dữ liệu cân bằng."),
        ("Vì sao có vấn đề", "như nhau theo từng ảnh ≠ như nhau theo từng lớp. Lớp 5 ảnh có ít “phiếu” hơn lớp 500 ảnh "
                             "100 lần → ‖w_c‖ nhỏ, điểm thấp, dù đặc trưng không bị quên."),
        ("Dự đoán (bác bỏ nếu sai)", "ở ρ ≥ 50, A_last của 1/3 lớp ít ảnh nhất tụt hơn 35 điểm so với ρ = 1."),
        ("Kết quả", "tụt 49,6 (ρ = 50) và 60,8 điểm (ρ = 100); ‖w_c‖ tương quan +0,89 với N_c → dự đoán đúng."),
        ("Giới hạn của hướng 1", "β, τ đặt tay; mới chạy CIFAR-100. Trên Aircraft (ρ = 100), trọng số lớp kiểu AIR [3] "
                                 "chỉ nâng A_avg 26,1% → 34,6% [gsskpowl]."),
    ], size=13.5, lead=VERM, gap=4)

    rect(s, 175, 157, 237, 163, border=NAVY, border_pt=1.3)
    header_bar(s, 175, 157, 237, "", "KIỂM CHỨNG: CIFAR-100, 3 SEED")
    picture(s, ASSETS / "axis1.png", 178, 170, 231, 128)
    caption(s, 178, 300, 231, 19, "Hình 2.",
            "Cắt bớt ảnh để lớp nhiều nhất gấp ρ lần lớp ít nhất, thứ tự lớp ngẫu nhiên, 3 seed (hình phải: seed 42). "
            "ρ = 100: A_last của 1/3 lớp ít ảnh nhất 26,6% (ρ = 1: 87,5%) [g34o8awx]; hướng 1: 69,3% [fqahbyt4]; "
            "chỉ chuẩn hoá cột: 55,1% [kafjjzio]. Dựng luồng cách khác vẫn ra A_avg 72,4% (cách trên: 72,8%) [fim2gobp].")

    # ---- band 3: axis II (325..489) ----
    rect(s, 8, 325, 162, 164, border=VERM, border_pt=1.3)
    header_bar(s, 8, 325, 162, "04", "ĐIỂM YẾU 2: NHÃN THAY ĐỔI GIỮA LUỒNG", bg=VERM)
    picture(s, ASSETS / "eq_axis2.png", 13, 338, 152, 57)
    bullets(s, 11, 397, 156, 91, [
        ("Giả định ngầm", "chỉ có lớp mới đến, nhãn của ảnh đã học không bao giờ đổi, nên “không quên” luôn có lợi."),
        ("Vì sao có vấn đề", "với λ = 1, 20 ảnh mang nhãn cũ và 20 ảnh mang nhãn mới nặng như nhau → W kẹt giữa hai cách gán."),
        ("Dự đoán (đặt trước khi chạy)", "khi nhãn đổi, λ = 0,99 hơn F-OAL ít nhất 2 điểm A_last. Thí nghiệm đổi miền ảnh "
                                         "chạy trước: λ < 1 không giúp, nên mới đặt thí nghiệm đổi nhãn."),
        ("Kết quả", "+13,7 điểm (56,3% → 70,0%) [huy3g0s0] → dự đoán đúng."),
        ("Giới hạn của hướng 2", "nhãn giữ nguyên thì quên là thiệt: đổi miền ảnh mất 3,3 điểm [zk1h1abj]. Đánh đổi đã biết "
                                 "của RLS [2]; phải biết trước luồng có đổi nhãn không."),
    ], size=13.5, lead=VERM, gap=4)

    rect(s, 175, 325, 237, 164, border=NAVY, border_pt=1.3)
    header_bar(s, 175, 325, 237, "", "KIỂM CHỨNG: DTD, 3 SEED")
    picture(s, ASSETS / "axis2.png", 178, 338, 231, 128)
    caption(s, 178, 468, 231, 20, "Hình 3.",
            "Đổi nhãn: 40 lớp DTD. Giai đoạn 1 học 20 ảnh đầu mỗi lớp với nhãn gốc; giai đoạn 2 học 20 ảnh còn lại, "
            "20 lớp bị đổi nhãn vòng tròn (a → b, b → c, …); chấm mọi ảnh test theo nhãn mới [huy3g0s0]. "
            "Đổi miền ảnh: sạch → mờ → nhiễu → xám → giảm phân giải, nhãn giữ nguyên, chấm trung bình 5 miền cuối luồng [zk1h1abj].")

    # ---- band 4: table + references (494..588) ----
    rect(s, 8, 494, 282, 94)
    p = textbox(s, 10.5, 496, 277, 8).paragraphs[0]
    run(p, "Bảng 1. Các giới hạn phụ đã kiểm ", 14, NAVY, bold=True)
    run(p, "(nhẹ hơn hai điểm yếu chính; chi tiết trong poster/README.md)", 13, MUTED)
    rows = [
        ("Giới hạn", "Kết quả", "Run"),
        ("γ, D chọn theo điểm test", "Paper không tách validation. Chọn theo test cao hơn chọn theo validation 4,5 điểm "
         "(Aircraft), 2,4 (DTD); GCV [5], không nhìn test, cho γ ≈ 1", "j2oi0qze, kvkijtum"),
        ("Chi phí tăng theo D²", "Thời gian ∝ D^2,11; R 7,6 → 275 MB khi D 1000 → 6000, chỉ thêm 0,8 điểm", "nbr04hu5"),
        ("Tụt khi D ≈ số ảnh (double descent)", "1.600 ảnh, γ = 10⁻³: A_last 81,5% (D = 500) → 72,6% (D = 2000) → 78,5% "
         "(D = 4000), 1 seed. γ = 1 như paper: 82,9%, không tụt", "kyj36qk9"),
        ("Chiếu N(0, 1) không chia theo số chiều", "81% đầu ra sigmoid bão hoà (≈ 0 hoặc 1); chiếu đúng phương sai: "
         "+16,5 điểm DTD, +18,8 Aircraft", "u7apoirr, do82b0k3"),
        ("Điểm số phụ thuộc backbone", "Giữ nguyên F-OAL, đổi backbone sang DINOv2 [4]: Aircraft 64,2% → 79,8%; "
         "ViT in1k yếu hơn mất 6,7–14,2 điểm", "tywxbku2"),
        ("RLS ở float32", "γ = 1 như paper: không lệch. Chỉ vỡ khi γ ≤ 0,01 (CIFAR γ = 0,001: 8,1% so với 90,5% ở float64)",
         "gmd10cim, quyy8ena"),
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
                run(p, val, 12, VERM if c_i == 0 else TEXT, bold=c_i == 0)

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
    print(f"{out.as_posix()}: {len(prs.slides)} slide, "
          f"{prs.slide_width / 36000:.1f} x {prs.slide_height / 36000:.1f} mm, {out.stat().st_size / 2**20:.2f} MB")
    if export_preview(out, OUT_PNG):
        print("preview:", OUT_PNG.as_posix())


if __name__ == "__main__":
    main()
