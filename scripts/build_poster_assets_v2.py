# -*- coding: utf-8 -*-
"""Figures and formula plates for the merged A2 poster (v2).

Copy of ``build_poster_assets.py`` (lab2 poster) with three changes:
* every figure is drawn at the size it is placed on the poster, so the font sizes set
  here are the printed sizes (ticks >= 12 pt, titles 14 pt);
* Axis I keeps two panels (tail accuracy vs rho, weight norms vs class rank);
* Axis II is the label-swap stress test (P8) with the domain-drift counter-check (P5),
  read from ``results/poster``.

Outputs go to ``poster/assets_v2/``; the lab2 assets in ``poster/assets/`` are untouched.

Usage:
    python scripts/build_poster_assets_v2.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "poster" / "assets_v2"
E1_JSON = REPO_ROOT / "results" / "lab2_empirical" / "e1_longtail" / "cifar100" / "e1_longtail_summary.json"
P5_JSON = REPO_ROOT / "results" / "poster" / "p5_domain_drift" / "summary.json"
P8_JSON = REPO_ROOT / "results" / "poster" / "p8_label_swap" / "summary.json"

NAVY = "#0F2942"
SLATE = "#334155"
MUTED = "#64748B"
VERMILION = "#C2410C"
SAPPHIRE = "#0284C7"
TEAL = "#0F766E"
AMBER = "#D97706"
ICE_BG = "#F8FAFC"
WARM_BG = "#FFF7ED"
TEAL_BG = "#F0FDFA"
BORDER = "#CBD5E1"

MM = 1 / 25.4  # inches per millimetre


def configure_matplotlib() -> None:
    """Fonts in real points: the figures are saved at their placed size."""
    plt.rcParams.update({
        "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.titlecolor": NAVY,
        "axes.labelsize": 13,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 11.5,
        "mathtext.fontset": "cm",
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def save(fig, name: str) -> Path:
    """Save a figure at 300 dpi without trimming, so the placed size stays exact."""
    path = OUT_DIR / name
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def pipeline_schematic(w_mm: float, h_mm: float) -> Path:
    """F-OAL pipeline with the two axes and the README limits pointing at their component."""
    fig = plt.figure(figsize=(w_mm * MM, h_mm * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc, ec, tc=NAVY, lw=1.8, fs=13, sfs=11.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.10",
                                    facecolor=fc, edgecolor=ec, linewidth=lw))
        ax.text(x + w / 2, y + h * 0.70, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=sfs, color=SLATE, linespacing=1.25)

    def arrow(x1, x2, y=3.05):
        ax.add_patch(FancyArrowPatch((x1, y), (x2, y), arrowstyle="-|>", mutation_scale=16, lw=2.0, color=NAVY))

    box(0.05, 2.35, 1.95, 1.4, "Luồng ảnh", "mỗi ảnh thấy 1 lần\nbatch 10 ảnh", ICE_BG, BORDER)
    arrow(2.03, 2.37)
    box(2.4, 2.35, 2.35, 1.4, "ViT-B/16 đóng băng", "FF: trung bình CLS\ncủa 12 block", "#EFF6FF", SAPPHIRE)
    arrow(4.78, 5.12)
    box(5.15, 2.35, 2.15, 1.4, "Chiếu ngẫu nhiên", r"$\phi = \sigma(hP)$, D = 1000", TEAL_BG, TEAL)
    arrow(7.33, 7.67)
    box(7.7, 2.35, 2.25, 1.4, "RLS (ridge online)", "cập nhật W mỗi batch\nγ = 1, không lưu ảnh", "#FEF3C7", AMBER)

    box(0.05, 0.1, 3.0, 1.55, "Giới hạn khác (Bảng 1)", "γ, D chọn trên test · Θ(D²)\nchiếu N(0,1) bão hoà sigmoid",
        "#F8FAFC", MUTED, tc=SLATE, lw=1.4, fs=12.5, sfs=11)
    box(3.3, 0.1, 3.2, 1.55, "Trục I: lệch lớp", "mọi ảnh nặng như nhau\n→ W nghiêng về lớp đông",
        WARM_BG, VERMILION, tc=VERMILION, fs=13)
    box(6.75, 0.1, 3.2, 1.55, "Trục II: nhãn đổi", "mọi batch nặng như nhau (λ = 1)\n→ không bỏ được nhãn cũ",
        WARM_BG, VERMILION, tc=VERMILION, fs=13)
    ax.plot([6.2, 1.55], [2.33, 1.67], ls="--", lw=1.3, color=MUTED)
    ax.plot([8.5, 4.9], [2.33, 1.67], ls="--", lw=1.6, color=VERMILION)
    ax.plot([8.9, 8.35], [2.33, 1.67], ls="--", lw=1.6, color=VERMILION)
    return save(fig, "pipeline.png")


def plate(w_mm: float, h_mm: float, name: str, top: tuple[str, str], bottom: tuple[str, str]) -> Path:
    """Two stacked formula boxes: the critique (warm) above the remedy (teal)."""
    fig = plt.figure(figsize=(w_mm * MM, h_mm * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for (y0, fc, ec, (head, formula)) in [(0.515, WARM_BG, VERMILION, top), (0.015, TEAL_BG, TEAL, bottom)]:
        ax.add_patch(FancyBboxPatch((0.008, y0), 0.984, 0.47, boxstyle="round,pad=0.005,rounding_size=0.03",
                                    facecolor=fc, edgecolor=ec, lw=1.5))
        ax.text(0.03, y0 + 0.37, head, fontsize=12.5, fontweight="bold", color=ec, va="center")
        ax.text(0.5, y0 + 0.15, formula, fontsize=14.5, ha="center", va="center", color=NAVY)
    return save(fig, name)


def axis1_figure(w_mm: float, h_mm: float) -> Path:
    """Tail-third accuracy vs rho and per-class weight norms (lab2 E1, CIFAR-100)."""
    data = json.loads(E1_JSON.read_text(encoding="utf-8"))
    agg, runs = data["aggregated"], data["runs"]
    fig, axes = plt.subplots(1, 2, figsize=(w_mm * MM, h_mm * MM))
    specs = [("vanilla_foal", "F-OAL (paper)", VERMILION, "o", "-"),
             ("norm_calibrated", "Chỉ chuẩn hoá cột (FD1b)", SAPPHIRE, "s", "--"),
             ("balanced_woodbury", "FD1 đủ (trọng số + chuẩn hoá)", TEAL, "^", "-")]

    ax = axes[0]
    for m_id, label, col, mk, ls in specs:
        rows = sorted([r for r in agg if r["method"] == m_id], key=lambda r: r["rho"])
        ax.errorbar([r["rho"] for r in rows], [r["tail_acc_mean"] for r in rows],
                    yerr=[r["tail_acc_std"] for r in rows], label=label, color=col, marker=mk, ls=ls,
                    lw=2.4, markersize=7, capsize=3)
    ax.set_xscale("log")
    ax.set_xlabel(r"Độ lệch $\rho = N_{\max}/N_{\min}$")
    ax.set_ylabel("1/3 lớp hiếm nhất (%)")
    ax.set_title("Lớp hiếm sập: 87,5% → 26,6%")
    ax.grid(True, alpha=0.25, ls="--")
    ax.legend(loc="lower left", frameon=True)

    ax = axes[1]
    seed0 = data["seeds"][0]
    pick = lambda m, rho: next(r for r in runs if r["method"] == m and r["rho"] == rho and r["seed"] == seed0)  # noqa: E731
    bal, lt, fix = pick("vanilla_foal", 1.0), pick("vanilla_foal", 100.0), pick("balanced_woodbury", 100.0)
    order = np.argsort(-np.asarray(lt["quotas"], dtype=float))
    ranks = np.arange(1, len(order) + 1)
    bn = np.asarray(bal["raw_column_norms"])
    vn = np.asarray(lt["raw_column_norms"])[order]
    en = np.asarray(fix["effective_column_norms"])[order]
    ax.plot(ranks, bn / bn.mean(), color=MUTED, ls=":", lw=2.0, label=r"F-OAL, cân bằng (như Fig. 3)")
    ax.plot(ranks, vn / vn.mean(), color=VERMILION, lw=2.2, label=r"F-OAL, $\rho = 100$")
    ax.plot(ranks, en / en.mean(), color=TEAL, lw=2.2, label=r"FD1, $\rho = 100$")
    ax.set_xlabel("Lớp, xếp từ đông → hiếm")
    ax.set_ylabel(r"$\|w_c\|$ / trung bình")
    ax.set_title("Fig. 3 chỉ đúng khi cân bằng")
    ax.grid(True, alpha=0.25, ls="--")
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout(pad=0.6, w_pad=2.0)
    return save(fig, "axis1.png")


def axis2_figure(w_mm: float, h_mm: float) -> Path:
    """Forgetting factor sweep on both drifts (P5, P8) and the P8 breakdown, DTD, 3 seeds."""
    p5 = json.loads(P5_JSON.read_text(encoding="utf-8"))["per_head"]
    p8 = json.loads(P8_JSON.read_text(encoding="utf-8"))["per_head"]
    lams = [1.0, 0.999, 0.995, 0.99, 0.98]
    key = lambda lam: "foal" if lam == 1.0 else f"foal_lam{lam:g}"  # noqa: E731
    fig, axes = plt.subplots(1, 2, figsize=(w_mm * MM, h_mm * MM), gridspec_kw={"width_ratios": [1.1, 1]})

    ax = axes[0]
    x = np.arange(len(lams))
    y8 = [p8[key(l)]["stage2_all"] for l in lams]
    y5 = [p5[key(l)]["final_all_domains"] for l in lams]
    ax.plot(x, y8, color=VERMILION, marker="o", lw=2.4, markersize=8, label="Nhãn đổi giữa luồng (P8)")
    ax.plot(x, y5, color=SAPPHIRE, marker="s", lw=2.4, markersize=8, ls="--", label="Chỉ đổi miền ảnh (P5)")
    for xi, v in [(0, y8[0]), (3, y8[3]), (0, y5[0]), (3, y5[3])]:
        ax.annotate(f"{v + 1e-6:.1f}".replace(".", ","), (xi, v), textcoords="offset points", xytext=(0, 9),
                    ha="center", fontsize=11.5, fontweight="bold", color=SLATE)
    ax.set_xticks(x)
    ax.set_xticklabels(["1\n(F-OAL)", "0,999", "0,995", "0,99", "0,98"])
    ax.set_xlabel("Hệ số quên λ mỗi batch")
    ax.set_ylabel("Độ chính xác cuối (%)")
    ax.set_ylim(50, 80)
    ax.set_title("Quên giúp khi nhãn đổi, hại khi không")
    ax.grid(True, alpha=0.25, ls="--")
    ax.legend(loc="lower left", frameon=True)

    ax = axes[1]
    groups = ["Lớp bị\nđổi nhãn", "Lớp giữ\nnhãn", "Ảnh còn bị\nđoán nhãn cũ"]
    fields = ["stage2_relabelled", "stage2_unchanged", "stage2_predicts_old_label"]
    xg = np.arange(len(groups))
    for i, (k, lbl, col) in enumerate([("foal", "F-OAL (λ = 1)", VERMILION), ("foal_lam0.99", "λ = 0,99", TEAL)]):
        vals = [p8[k][f] for f in fields]
        bars = ax.bar(xg + (i - 0.5) * 0.38, vals, 0.36, color=col, label=lbl)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.0f}",
                    ha="center", va="bottom", fontsize=11.5, fontweight="bold", color=SLATE)
    ax.set_xticks(xg)
    ax.set_xticklabels(groups)
    ax.set_ylim(0, 100)
    ax.set_ylabel("% (P8, sau giai đoạn 2)")
    ax.set_title("F-OAL vẫn đoán nhãn cũ cho 36% ảnh")
    ax.grid(True, axis="y", alpha=0.25, ls="--")
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout(pad=0.6, w_pad=2.0)
    return save(fig, "axis2.png")


def main() -> None:
    """Build every v2 asset at its placed size (sizes must match build_poster_a2_v2.py)."""
    configure_matplotlib()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pipeline_schematic(203, 76)
    plate(152, 50, "eq_axis1.png",
          ("Ridge cộng đều mọi ảnh: vế phải của lớp c tăng theo số ảnh $N_c$",
           r"$(\Phi^\top\Phi + \gamma I)\,\hat w_c = N_c\,\hat\mu_c,\qquad "
           r"\|\hat w_c\| \approx \frac{N_c\,\alpha}{N_c\,\alpha^2 + V\sigma^2 + \gamma}$"),
          ("FD1: tăng trọng số ảnh lớp hiếm, chuẩn hoá cột khi dự đoán",
           r"$\omega_i = (N_{\mathrm{ref}}/\hat N_{y_i})^{\beta},\qquad "
           r"\tilde s_c(x) = \phi(x)\,\hat w_c / \|\hat w_c\|^{\tau}$"))
    plate(152, 50, "eq_axis2.png",
          ("RLS có hệ số quên λ; F-OAL dùng λ = 1",
           r"$W_t = \left(\sum_{s \leq t} \lambda^{t-s}\Phi_s^\top\Phi_s + \gamma I\right)^{-1}"
           r"\sum_{s \leq t} \lambda^{t-s}\Phi_s^\top Y_s$"),
          ("FD2: λ < 1, batch cũ nhẹ dần, vẫn 1 lượt, không lưu ảnh",
           r"$\lambda = 0{,}99:\ \ $batch cách 80 bước còn nặng $0{,}99^{80} \approx 0{,}45$"))
    axis1_figure(231, 128)
    axis2_figure(231, 128)
    print("assets written to", OUT_DIR.relative_to(REPO_ROOT).as_posix())


if __name__ == "__main__":
    main()
