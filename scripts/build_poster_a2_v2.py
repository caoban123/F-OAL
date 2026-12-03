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
FONT_HEAD = FONT

sys.path.insert(0, str(Path(__file__).resolve().parent))
import poster_theme  # noqa: E402

THEME_NAME, THEME = poster_theme.active()
THEMED_ASSETS = None
if THEME:
    globals().update({k: RGBColor.from_string(v.lstrip("#")) for k, v in THEME["pptx"].items()})
    FONT, FONT_HEAD = THEME["font_body"], THEME["font_head"]
    THEMED_ASSETS = ASSETS / f"theme_{THEME_NAME}"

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


def run(p, text, size, color=TEXT, bold=False, italic=False, head=False):
    """Append one formatted run to a paragraph (``head``: title font)."""
    r = p.add_run()
    r.text = text
    r.font.name = FONT_HEAD if head else FONT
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
        run(p, f"{badge}  |  ", 15, TEAL_BRIGHT if bg == NAVY else GOLD, bold=True, head=True)
    run(p, title, 16, WHITE, bold=True, head=True)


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
    """Picture centred in a box, aspect ratio kept (themed copy of the figure if one exists)."""
    if THEMED_ASSETS is not None and (THEMED_ASSETS / path.name).exists():
        path = THEMED_ASSETS / path.name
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
           "dữ liệu cân bằng và ảnh gần ảnh pretrain", 27, WHITE, bold=True, head=True)
    p = tf.add_paragraph()
    p.space_after = Pt(2)
    run(p, "Phản biện và kiểm chứng F-OAL (Zhuang et al., NeurIPS 2024 [1])", 14, LIGHT, italic=True)
    p = tf.add_paragraph()
    run(p, "Nguyễn Cao Bản · Võ Thái Thành · Phan Thế Phong  |  github.com/caoban123/F-OAL", 12.5, GOLD, bold=True)
    for i, (qr, label) in enumerate([("qr_github.png", "GitHub"), ("qr_wandb.png", "W&B runs")]):
        qx = 337 + i * 38
        rect(s, qx, 5, 34.5, 41, fill=WHITE, border=TEAL_BRIGHT, border_pt=1.2)
        picture(s, LAB2_ASSETS / qr, qx + 3, 6.5, 28.5, 28.5)
        p = textbox(s, qx, 36, 34.5, 8).paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        run(p, label, 12, NAVY, bold=True)

    # ---- band 1: pipeline + strengths (55..152) ----
    rect(s, 8, 55, 208, 97)
    header_bar(s, 8, 55, 208, "01", "KIẾN TRÚC F-OAL VÀ ĐIỂM YẾU CÓ THỂ GẶP")
    picture(s, ASSETS / "foal_fig1_paper.png", 10, 67.5, 158, 73.5)
    tf = textbox(s, 169, 69, 45.5, 72, margin=0.5)
    for i, (head, body) in enumerate([
        ("Hai điểm yếu nằm ở hai khối của hình:", ""),
        ("① Khối RLS: ", "ảnh nào cũng góp như nhau vào W, nên lớp nhiều ảnh có cột W to hơn và "
                        "lấn lớp ít ảnh (điểm yếu 1)."),
        ("② Khối ViT: ", "đóng băng, không học thêm. Ảnh càng khác ảnh pretrain, đặc trưng càng kém, "
                        "W không bù được (điểm yếu 2)."),
    ]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(5)
        p.line_spacing = 1.08
        run(p, head, 12.5, VERM if i else NAVY, bold=True)
        if body:
            run(p, body, 12.5, TEXT)
    caption(s, 10.5, 141.5, 203, 10, "Hình 1.",
            "Quy trình học của F-OAL (Figure 1 trong [1]).", size=11.5)

    rect(s, 221, 55, 191, 97)
    header_bar(s, 221, 55, 191, "02", "BA ĐIỂM MẠNH", bg=TEAL)
    bullets(s, 224, 68, 185, 83, [
        ("Điểm mạnh 1 · Học từng batch cho ra đúng nghiệm học một lần",
         "W học từng batch trùng với ridge giải một lần trên cả tập (nghiệm đóng), chỉ lệch cỡ sai số làm tròn: "
         "7,4·10⁻¹⁰ (CIFAR-100), 9,6·10⁻¹² (DTD), 3,2·10⁻¹¹ (Aircraft); dự đoán trùng 100% [nsindbbk, 2ws7bvma]."),
        ("Điểm mạnh 2 · Không lưu dữ liệu cũ nào mà vẫn ít quên",
         "Chỉ giữ R và W, không giữ dữ liệu cũ để ôn. CIFAR-100: F-OAL quên 5,7%, ít hơn ER (16,9%) và "
         "DER++ (20,6%) dù hai cách này ôn lại 5.000 đặc trưng cũ, 3 seed [rkp8i5x3]."),
        ("Điểm mạnh 3 · Nhẹ, không lan truyền ngược",
         "Bộ nhớ là R 1000 × 1000 (7,6 MB) và W, không tăng theo số ảnh; bộ đệm ER là 14,6 MB. Nhưng trên đặc trưng "
         "trích sẵn F-OAL không nhanh hơn: 34 s, ER 5 s [rkp8i5x3]. NCM, SLDA cũng nhẹ, kém 8,6 và 0,8 điểm [s3cbnbat]."),
    ], size=13.5, lead=TEAL, gap=4)

    # ---- band 2: axis I (157..320) ----
    rect(s, 8, 157, 162, 163, border=VERM, border_pt=1.3)
    header_bar(s, 8, 157, 162, "03", "ĐIỂM YẾU 1: DỮ LIỆU LỆCH LỚP", bg=VERM)
    picture(s, ASSETS / "eq_axis1.png", 13, 170, 152, 59)
    bullets(s, 11, 231, 156, 88, [
        ("Giả định ngầm", "luồng cân bằng. Paper dựa vào Fig. 3 của [1] (độ lớn cột W các lớp đều nhau) để nói RLS "
                          "“xử lý mọi mẫu như nhau”, nhưng Fig. 3 đo trên DTD, lớp nào cũng 40 ảnh."),
        ("Vì sao có vấn đề", "lớp 5 ảnh có ít “phiếu” hơn lớp 500 ảnh 100 lần → cột w_c nhỏ, điểm thấp."),
        ("Dự đoán (bác bỏ nếu sai)", "khi lớp đông nhất gấp ρ ≥ 50 lần lớp ít nhất, A_last (độ chính xác cuối luồng) "
                                     "của 1/3 lớp ít ảnh nhất tụt hơn 35 điểm."),
        ("Kết quả", "tụt 49,6 (ρ = 50) và 60,8 điểm (ρ = 100); ‖w_c‖ tương quan +0,89 với N_c → đúng dự đoán."),
        ("Giới hạn của hướng 1", "số mũ đặt tay; mới chạy CIFAR-100. Trên Aircraft, cách cân lớp của AIR [3] "
                                 "chỉ nâng 26,1% → 34,6% [gsskpowl]."),
    ], size=13.5, lead=VERM, gap=4)

    rect(s, 175, 157, 237, 163, border=NAVY, border_pt=1.3)
    header_bar(s, 175, 157, 237, "", "KIỂM CHỨNG: CIFAR-100, 3 SEED")
    picture(s, ASSETS / "axis1.png", 178, 170, 231, 128)
    caption(s, 178, 300, 231, 19, "Hình 2.",
            "Cắt bớt ảnh để lớp nhiều nhất gấp ρ lần lớp ít nhất, thứ tự lớp ngẫu nhiên, 3 seed (hình phải: seed 42). "
            "ρ = 100: A_last của 1/3 lớp ít ảnh nhất 26,6% (ρ = 1: 87,5%) [g34o8awx]; hướng 1: 69,3% [fqahbyt4]; "
            "chỉ chia cột (bước ②): 55,1% [kafjjzio].")

    # ---- band 3: axis II (325..489) ----
    rect(s, 8, 325, 162, 164, border=VERM, border_pt=1.3)
    header_bar(s, 8, 325, 162, "04", "ĐIỂM YẾU 2: BACKBONE ĐÓNG BĂNG", bg=VERM)
    picture(s, ASSETS / "eq_axis2_frozen.png", 13, 338, 152, 52.5)
    bullets(s, 11, 393, 156, 95, [
        ("Giả định ngầm", "đặc trưng ViT pretrain đủ tốt cho mọi luồng, không cần cập nhật θ."),
        ("Vì sao có vấn đề", "W đã tối ưu (điểm mạnh 1), nên điểm bị chặn bởi đặc trưng; ảnh càng xa ảnh pretrain "
                             "càng khó tách lớp."),
        ("Dự đoán (đặt trước khi chạy)", "khoảng cách tới trần (fine-tune cả ViT) trên ImageNet-R lớn hơn "
                                         "CIFAR-100 ít nhất 5 điểm."),
        ("Kết quả", "7,3 (CIFAR-100) và 15,8 điểm (ImageNet-R) → đúng dự đoán. "
                    "Hướng 2: +4,4 (ImageNet-R), +1,0 (CIFAR-100) [7vxtw5kg, mgdaw99i]."),
        ("Giới hạn của hướng 2", "phá luật một lượt ở task 1; trần chạy 1 lần, chưa chỉnh. "
                                 "RanPAC, SLDA cũng đóng băng nên cũng chịu."),
    ], size=13.5, lead=VERM, gap=4)

    rect(s, 175, 325, 237, 164, border=NAVY, border_pt=1.3)
    header_bar(s, 175, 325, 237, "", "KIỂM CHỨNG: CIFAR-100, IMAGENET-R, AIRCRAFT · 3 SEED")
    picture(s, ASSETS / "axis2_frozen.png", 178, 338, 231, 128)
    caption(s, 178, 468, 231, 20, "Hình 3.",
            "Trái: ImageNet-R [8] 200 lớp, chia 80/20 mỗi lớp, 10 task. Trần: fine-tune cả ViT trên mọi ảnh train, "
            "5 epoch, công thức chốt trước khi chạy [7vxtw5kg, mgdaw99i]. "
            "Phải: Aircraft, đổi head [wb2rsfl3]; giữ F-OAL, đổi backbone sang DINOv2 [4] [tywxbku2].")

    # ---- band 4: table + references (494..588) ----
    rect(s, 8, 494, 282, 94)
    tf = textbox(s, 10.5, 495.5, 277, 12)
    p = tf.paragraphs[0]
    run(p, "Bảng 1. Các giới hạn khác đã kiểm ", 14, NAVY, bold=True, head=True)
    run(p, "(chi tiết: poster/README.md)", 12.5, MUTED)
    p = tf.add_paragraph()
    run(p, "γ: hệ số ridge (paper đặt 1).  D: số chiều sau phép chiếu ngẫu nhiên (paper đặt 1000).  "
           "Số là độ chính xác (%).", 12, MUTED, italic=True)
    rows = [
        ("Giới hạn", "Đã đo được gì", "Run"),
        ("Chọn γ, D bằng chính tập test", "Paper không có tập validation. Chọn theo test cao hơn chọn theo validation "
         "4,5 điểm (Aircraft), 2,4 (DTD); GCV [5] (không nhìn test) vẫn ra γ ≈ 1.",
         "j2oi0qze, kvkijtum"),
        ("D lớn: tốn nhiều, lợi ít", "D 1000 → 6000: bộ nhớ R 7,6 → 275 MB, thời gian tăng gần theo D², "
         "điểm chỉ thêm 0,8.", "nbr04hu5"),
        ("Tụt khi D ≈ số ảnh (double descent)", "1.600 ảnh, γ = 0,001: 81,5% (D = 500) → 72,6% (D = 2000) → "
         "78,5% (D = 4000), 1 seed. γ = 1 như paper: không tụt.", "kyj36qk9"),
        ("Paper không ghi phương sai phép chiếu", "Code gốc dùng Kaiming uniform. Cài theo chữ “phân phối chuẩn” N(0, 1): "
         "81% đầu ra sigmoid dính 0 hoặc 1, thấp hơn 16,5 điểm (DTD), 18,8 (Aircraft).",
         "u7apoirr, do82b0k3"),
        ("Nhãn cũ bị đổi (ngoài phạm vi paper)", "DTD: F-OAL 56,3%, NCM 48,1%, SLDA 53,1%, đều kẹt nhãn cũ. "
         "Cho batch cũ nhẹ dần (λ = 0,99 [2]): 70,0%, nhưng mất 3,3 điểm khi nhãn không đổi.", "huy3g0s0, zk1h1abj"),
        ("Tính bằng float32 thay float64", "γ = 1 như paper: không đổi. Chỉ hỏng khi γ ≤ 0,01 "
         "(CIFAR-100, γ = 0,001: 8,1% so với 90,5%).", "gmd10cim, quyy8ena"),
    ]
    tbl = s.shapes.add_table(len(rows), 3, Mm(10.5), Mm(508.5), Mm(277), Mm(77)).table
    for i, cw in enumerate((60, 194, 23)):
        tbl.columns[i].width = Mm(cw)
    for r_i, row in enumerate(rows):
        for c_i, val in enumerate(row):
            cell = tbl.cell(r_i, c_i)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left, cell.margin_right = Mm(1.5), Mm(1.0)
            cell.margin_top = cell.margin_bottom = Mm(0.6)
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if r_i == 0 else (ICE if r_i % 2 else WHITE)
            p = cell.text_frame.paragraphs[0]
            if r_i == 0:
                run(p, val, 13, WHITE, bold=True)
            elif c_i == 2:
                run(p, val, 10.5, RUN_ID)
            else:
                run(p, val, 12, VERM if c_i == 0 else TEXT, bold=c_i == 0)

    rect(s, 295, 494, 117, 94)
    tf = textbox(s, 297, 496, 113, 90, margin=1.0)
    run(tf.paragraphs[0], "TÀI LIỆU THAM KHẢO", 14, NAVY, bold=True, head=True)
    for ref in [
        "[1] H. Zhuang et al., F-OAL: Forward-only Online Analytic Learning, NeurIPS 2024.",
        "[2] S. Haykin, Adaptive Filter Theory, 4th ed., Prentice Hall, 2002 (RLS có hệ số quên).",
        "[3] Y. Fang et al., AIR, arXiv:2408.10349, 2024.",
        "[4] M. Oquab et al., DINOv2, TMLR 2024.",
        "[5] G. Golub, M. Heath, G. Wahba, Generalized Cross-Validation, Technometrics, 1979.",
        "[6] D.-W. Zhou et al., APER, IJCV 2024 (arXiv:2303.07338).",
        "[7] M. McDonnell et al., RanPAC, NeurIPS 2023.",
        "[8] D. Hendrycks et al., The Many Faces of Robustness (ImageNet-R), ICCV 2021.",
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
