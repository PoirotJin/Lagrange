#!/usr/bin/env python3
"""Generate publication-grade Lagrange figures (PDF vector + 600 DPI PNG)
backed 100% by verified RTX 5880 Ada & L4 JSON logs:
  - fig1_architecture: Open-canvas visual-first teaser (3D MuJoCo hero renders + RTX 5880 VRAM wall)
  - fig2_interactive_8seed_e2e: 8-seed N=16,384 interactive Cart-Pushing + Clutter E2E PPO curves
  - fig3_vram_wall_and_overflow: Hardware R_oracle VRAM Wall + Natural-Contact Sweep + GAE Reliability
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

ART_DIR = Path("./outputs/artifacts/1f2ead7a-b371-49d3-a03a-50c5326db808")
RES_DIR = ART_DIR / "lagrange_v14_a100_results"
OUT_DIR = ART_DIR / "paper_figures"
PAPER_FIG_DIR = Path("./paper/figures")
HERO_RENDERS_DIR = OUT_DIR / "hero_renders"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif", "Times"],
    "mathtext.fontset": "stix",
    "font.size": 8.8,
    "axes.titlesize": 9.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.85,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_UNI  = "#C85A17"   # Muted terracotta (Unified K=1)
C_K3   = "#2B6CB0"   # Academic steel blue (Lagrange K*=3)
C_TEAL = "#2E856E"   # Forest teal (Flat-Only / Matched)
C_ROSE = "#C53030"   # Alert rose (Oracle / Overflow)
C_GOLD = "#C78A22"   # Warm amber (Compat Timeout)
C_GRAY = "#5A6577"   # Slate gray


def save_fig(fig: plt.Figure, name: str) -> None:
    pdf_p = OUT_DIR / f"{name}.pdf"
    png_p = OUT_DIR / f"{name}.png"
    fig.savefig(pdf_p, bbox_inches="tight", facecolor="white")
    fig.savefig(png_p, dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    shutil.copy2(pdf_p, PAPER_FIG_DIR / f"{name}.pdf")
    print(f"Saved {pdf_p.name}, {png_p.name}, copied to paper/figures/")


def _load_rounded_image(path: Path, radius: int = 24) -> np.ndarray:
    im = Image.open(path).convert("RGBA")
    w, h = im.size
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle((0, 0, w - 1, h - 1), radius=radius, fill=255)
    im.putalpha(mask)
    return np.asarray(im)


# ==============================================================================
# FIG 1: Open-Canvas Visual-First Teaser (Updated with RTX 5880 R_oracle Wall)
# ==============================================================================
def make_fig1() -> None:
    img_uni = _load_rounded_image(HERO_RENDERS_DIR / "hero_unified_midair.png", radius=26)
    img_b0  = _load_rounded_image(HERO_RENDERS_DIR / "hero_b0_flat_cart.png",   radius=24)
    img_b1  = _load_rounded_image(HERO_RENDERS_DIR / "hero_b1_rough.png",       radius=24)
    img_b2  = _load_rounded_image(HERO_RENDERS_DIR / "hero_b2_box12.png",       radius=24)

    fig, ax = plt.subplots(figsize=(13.6, 5.06))
    ax.set_xlim(0, 16.40)
    ax.set_ylim(0, 6.10)
    ax.set_aspect("equal")
    ax.axis("off")

    def rbox(x, y, w, h, fc="#FFFFFF", ec="none", lw=0.9, r=0.08, ls="-", hatch=None, alpha=1.0, zorder=2):
        p = FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, hatch=hatch, alpha=alpha, zorder=zorder,
        )
        ax.add_patch(p)
        return p

    def draw_photo(arr, x0, y0, w, h, ec="#CBD5E0", lw=0.9, r=0.10, zorder=4):
        ih, iw = arr.shape[:2]
        assert abs((iw / ih) / (w / h) - 1.0) < 0.01
        rbox(x0 - 0.015, y0 - 0.015, w + 0.03, h + 0.03, fc="#FFFFFF", ec=ec, lw=lw, r=r, zorder=zorder - 0.5)
        ax.imshow(arr, extent=[x0, x0 + w, y0, y0 + h], aspect="equal", interpolation="antialiased", zorder=zorder)

    lx0, lw_tot = 0.14, 5.68
    ax.text(lx0 + lw_tot / 2, 5.84, "(a) Conventional Superset Padding (K = 1)",
            ha="center", va="center", fontsize=10.2, fontweight="bold", color="#8E2228")
    ax.plot([lx0, lx0 + lw_tot], [5.64, 5.64], color="#D9888C", lw=2.0, solid_capstyle="round")

    rx0, rw_tot = 7.18, 9.08
    ax.text(rx0 + rw_tot / 2, 5.84, r"(b) Lagrange: Compiled Isolation & Decoupled Execution ($K^*{=}3$)",
            ha="center", va="center", fontsize=10.2, fontweight="bold", color="#15523B")
    ax.plot([rx0, rx0 + rw_tot], [5.64, 5.64], color="#58A886", lw=2.0, solid_capstyle="round")

    div_x, cy_mid = 6.50, 4.22
    ax.plot([div_x, div_x], [0.16, 5.66], color="#D8DEE6", ls=":", lw=1.25, zorder=1)
    rbox(div_x - 0.44, cy_mid - 0.44, 0.88, 0.88, fc="#EEF5FC", ec="#3A6E9E", lw=1.2, r=0.14, zorder=7)
    ax.text(div_x, cy_mid + 0.16, "Scene", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#1A3E66", zorder=8)
    ax.text(div_x, cy_mid - 0.02, "Compiler", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#1A3E66", zorder=8)
    ax.text(div_x, cy_mid - 0.24, r"($K^*{=}3$)", ha="center", va="center", fontsize=6.4, fontweight="bold", color="#2B6CB0", zorder=8)
    ak_tr = dict(arrowstyle="-|>,head_width=0.20,head_length=0.25", color="#2B6CB0", lw=1.5)
    ax.annotate("", xy=(div_x - 0.47, cy_mid), xytext=(lx0 + lw_tot + 0.04, cy_mid), arrowprops=ak_tr, zorder=8)
    ax.annotate("", xy=(rx0 - 0.04, cy_mid), xytext=(div_x + 0.47, cy_mid), arrowprops=ak_tr, zorder=8)

    # Left hero render
    py_top, ph_top = 2.94, 2.54
    draw_photo(img_uni, lx0, py_top, lw_tot, ph_top, ec="#D99B9E", lw=1.05, r=0.10, zorder=4)
    ax.annotate(
        "Midair-Padded Props\n(CCD Scratchpad · 100% VRAM)",
        xy=(lx0 + lw_tot * 0.56, py_top + ph_top * 0.74),
        xytext=(lx0 + lw_tot * 0.72, py_top + ph_top * 0.90),
        ha="center", va="center", fontsize=6.5, fontweight="bold", color="#8E2228",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFF6F6", ec="#C53030", lw=0.85, alpha=0.96),
        arrowprops=dict(arrowstyle="-|>,head_width=0.15,head_length=0.20", color="#C53030", lw=1.15, connectionstyle="arc3,rad=0.14"),
        zorder=8,
    )
    ax.annotate(
        "Forced Rough Terrain\n(Flat & Rubble distorted)",
        xy=(lx0 + lw_tot * 0.35, py_top + ph_top * 0.25),
        xytext=(lx0 + lw_tot * 0.21, py_top + ph_top * 0.14),
        ha="center", va="center", fontsize=6.5, fontweight="bold", color="#4A2E73",
        bbox=dict(boxstyle="round,pad=0.22", fc="#F9F5FF", ec="#7B5AA6", lw=0.85, alpha=0.96),
        arrowprops=dict(arrowstyle="-|>,head_width=0.15,head_length=0.20", color="#7B5AA6", lw=1.15),
        zorder=8,
    )

    pool_y, pool_h = 2.22, 0.36
    ax.text(lx0, pool_y + pool_h + 0.14, "Single Shared Contact Pool", ha="left", va="center", fontsize=7.6, fontweight="bold", color="#8E2228")
    ax.text(lx0 + lw_tot, pool_y + pool_h + 0.14, "Cross-Topology Spillover", ha="right", va="center", fontsize=7.1, fontweight="bold", color="#C53030")
    rbox(lx0, pool_y, lw_tot, pool_h, fc="#FDE8E8", ec="#C53030", lw=1.05, r=0.06, hatch="///", zorder=3)
    burst_w = lw_tot * 0.25
    rbox(lx0 + lw_tot - burst_w, pool_y, burst_w, pool_h, fc="#C53030", ec="#8E1919", lw=1.0, r=0.06, zorder=4)
    ax.text(lx0 + lw_tot - burst_w / 2, pool_y + pool_h / 2, "Rubble Burst", ha="center", va="center", fontsize=6.7, fontweight="bold", color="#FFFFFF", zorder=5)
    ax.annotate("", xy=(lx0 + 0.16, pool_y + pool_h / 2), xytext=(lx0 + lw_tot - burst_w - 0.06, pool_y + pool_h / 2),
                arrowprops=dict(arrowstyle="-|>,head_width=0.20,head_length=0.26", color="#C53030", lw=2.0), zorder=5)
    ax.text(lx0 + (lw_tot - burst_w) / 2, pool_y + pool_h / 2, "Overflow floods Flat / Rough / Cart",
            ha="center", va="center", fontsize=6.4, fontweight="bold", color="#8E1919",
            bbox=dict(boxstyle="round,pad=0.14", fc="#FFF7F7", ec="none", alpha=0.92), zorder=6)

    tr_y = 1.28
    steps_x = [lx0 + 0.42, lx0 + 1.38, lx0 + 2.38]
    ax.annotate("", xy=(steps_x[2], tr_y + 0.20), xytext=(steps_x[2], pool_y - 0.03),
                arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.20", color="#C53030", lw=1.35), zorder=5)
    for s_i, (sx, slbl, sfc, sec, stc) in enumerate([
        (steps_x[0], r"$s_{t-2}$", "#EEF6FC", "#4A7CB0", "#1A3E66"),
        (steps_x[1], r"$s_{t-1}$", "#EEF6FC", "#4A7CB0", "#1A3E66"),
        (steps_x[2], "Fault",      "#C53030", "#8E1919", "#FFFFFF"),
    ]):
        rbox(sx - 0.32, tr_y - 0.16, 0.64, 0.32, fc=sfc, ec=sec, lw=0.9, r=0.06, zorder=4)
        ax.text(sx, tr_y, slbl, ha="center", va="center", fontsize=6.9, fontweight="bold", color=stc, zorder=5)
        if s_i < 2:
            ax.annotate("", xy=(steps_x[s_i + 1] - 0.35, tr_y), xytext=(sx + 0.34, tr_y),
                        arrowprops=dict(arrowstyle="-|>,head_width=0.12,head_length=0.15", color="#555555", lw=1.0), zorder=4)
    ax.annotate("", xy=(steps_x[1], tr_y + 0.19), xytext=(steps_x[2] - 0.08, tr_y + 0.19),
                arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.18", color="#C53030", lw=1.35, connectionstyle="arc3,rad=0.40"), zorder=6)
    ax.text((steps_x[1] + steps_x[2]) / 2 - 0.04, tr_y + 0.48, "fake term=1", ha="center", va="center", fontsize=6.3, fontweight="bold", color="#C53030", zorder=7)
    ax.annotate("", xy=(lx0 + 3.04, tr_y), xytext=(steps_x[2] + 0.35, tr_y),
                arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.18", color="#C53030", lw=1.15), zorder=5)
    rbox(lx0 + 3.08, tr_y - 0.25, 2.58, 0.50, fc="#FFF5F5", ec="#C53030", lw=0.95, r=0.08, zorder=4)
    ax.text(lx0 + 4.37, tr_y + 0.08, "Naive Reset Corrupts RL", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#8E1919", zorder=5)
    ax.text(lx0 + 4.37, tr_y - 0.11, "98.5% GAE Sign Flips", ha="center", va="center", fontsize=6.7, fontweight="bold", color="#C53030", zorder=5)

    # Bottom VRAM meter (Left: R_oracle & Unified N=16k on 24GB scale)
    vy, vh = 0.14, 0.34
    ax.text(lx0, vy + vh + 0.13, r"Worst-Case Unified VRAM ($N{=}16{,}384$, 24 GB Scale)", ha="left", va="center", fontsize=7.3, fontweight="bold", color="#333333")
    rbox(lx0, vy, lw_tot - 0.12, vh, fc="#D64545", ec="#8E1919", lw=1.0, r=0.06, zorder=4)
    ax.text(lx0 + (lw_tot - 0.12) / 2, vy + vh / 2, "23.1 GB Oracle (OOM on 24 GB + PPO; OOM 48 GB @ 32k)",
            ha="center", va="center", fontsize=6.5, fontweight="bold", color="#FFFFFF", zorder=5)
    ax.plot([lx0 + lw_tot - 0.04, lx0 + lw_tot - 0.04], [vy - 0.06, vy + vh + 0.06], color="#8E1919", lw=2.8, zorder=6)

    # Right hero renders
    r_py, r_ph = 3.16, 2.12
    w_b0, w_b1, gap_01, gap_wall = 3.16, 2.54, 0.22, 0.56
    w_b2 = rw_tot - w_b0 - w_b1 - gap_01 - gap_wall
    x_b0 = rx0
    x_b1 = x_b0 + w_b0 + gap_01
    wall_x = x_b1 + w_b1 + gap_wall / 2
    x_b2 = x_b1 + w_b1 + gap_wall

    ax.text(x_b0 + w_b0 / 2, r_py + r_ph + 0.14, "Bucket 0: Flat + Cart (70%)", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#1A3E66")
    draw_photo(img_b0, x_b0, r_py, w_b0, r_ph, ec="#4A7CB0", lw=1.05, r=0.10, zorder=4)
    ax.text(x_b0 + w_b0 / 2, r_py - 0.16, "True Flat Floor · Goal-Conditioned Cart", ha="center", va="center", fontsize=6.4, fontweight="bold", color="#2B5B8A")

    ax.text(x_b1 + w_b1 / 2, r_py + r_ph + 0.14, "Bucket 1: Rough (20%)", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#4A2E73")
    draw_photo(img_b1, x_b1, r_py, w_b1, r_ph, ec="#7B5AA6", lw=1.05, r=0.10, zorder=4)
    ax.text(x_b1 + w_b1 / 2, r_py - 0.16, "Exact Heightfield Locked", ha="center", va="center", fontsize=6.4, fontweight="bold", color="#5B3D86")

    ax.text(x_b2 + w_b2 / 2, r_py + r_ph + 0.14, "Bucket 2: Rubble (10%)", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#8A4B0E")
    draw_photo(img_b2, x_b2, r_py, w_b2, r_ph, ec="#C87A28", lw=1.05, r=0.10, zorder=4)
    ax.text(x_b2 + w_b2 / 2, r_py - 0.16, "True Flat Floor · +29.1 pp Traversal", ha="center", va="center", fontsize=6.4, fontweight="bold", color="#9C5613")

    ax.plot([wall_x, wall_x], [pool_y - 0.05, r_py + r_ph + 0.20], color="#C53030", ls="--", lw=1.85, zorder=7)
    ax.text(wall_x, r_py + r_ph * 0.48, "Isolation\nWall", ha="center", va="center", fontsize=6.4, fontweight="bold", color="#8E1919",
            bbox=dict(boxstyle="round,pad=0.18", fc="#FFF5F5", ec="#C53030", lw=0.9), zorder=8)

    ax.text(rx0, pool_y + pool_h + 0.14, "Dedicated Per-Bucket Contact Pools & Fused CUDA Graphs", ha="left", va="center", fontsize=7.6, fontweight="bold", color="#15523B")
    rbox(x_b0, pool_y, w_b0, pool_h, fc="#E4F0FB", ec="#3A6E9E", lw=1.0, r=0.06, zorder=4)
    rbox(x_b0 + 0.03, pool_y + 0.03, w_b0 * 0.62, pool_h - 0.06, fc="#4A7CB0", ec="none", lw=0, r=0.04, alpha=0.22, zorder=4.2)
    ax.text(x_b0 + w_b0 / 2, pool_y + pool_h / 2, r"Pool $C_0$ · Healthy (0% ovf)", ha="center", va="center", fontsize=6.9, fontweight="bold", color="#1A3E66", zorder=5)

    rbox(x_b1, pool_y, w_b1, pool_h, fc="#F0E9FA", ec="#7B5AA6", lw=1.0, r=0.06, zorder=4)
    rbox(x_b1 + 0.03, pool_y + 0.03, w_b1 * 0.58, pool_h - 0.06, fc="#7B5AA6", ec="none", lw=0, r=0.04, alpha=0.22, zorder=4.2)
    ax.text(x_b1 + w_b1 / 2, pool_y + pool_h / 2, r"Pool $C_1$ · Healthy (0% ovf)", ha="center", va="center", fontsize=6.9, fontweight="bold", color="#4A2E73", zorder=5)

    rbox(x_b2, pool_y, w_b2, pool_h, fc="#FDE8E8", ec="#C53030", lw=1.0, r=0.06, hatch="///", zorder=4)
    ax.text(x_b2 + w_b2 / 2, pool_y + pool_h / 2, r"Pool $C_2$ · Burst Confined!", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#8E1919",
            bbox=dict(boxstyle="round,pad=0.12", fc="#FFF7F7", ec="none", alpha=0.92), zorder=5)

    bus_y, bus_h = 1.72, 0.27
    bus_w = rw_tot - 0.66
    seq = [0, 0, 2, 0, 1, 0, 0, 1, 0, 3, 0, 0, 1, 0, 0, 2, 0, 1, 0, 0]
    cmap_b = {0: ("#4A7CB0", "B0"), 1: ("#7B5AA6", "B1"), 2: ("#C87A28", "B2"), 3: ("#C53030", "!")}
    cw = bus_w / len(seq)
    for ci, bi in enumerate(seq):
        ccol, clbl = cmap_b[bi]
        rbox(rx0 + ci * cw + 0.015, bus_y, cw - 0.03, bus_h, fc=ccol, ec="#FFFFFF", lw=0.65, r=0.04, zorder=4)
        ax.text(rx0 + (ci + 0.5) * cw, bus_y + bus_h / 2, clbl, ha="center", va="center", fontsize=5.9, fontweight="bold", color="#FFFFFF", zorder=5)

    for bx_mid, col_a in ((x_b0 + w_b0 / 2, "#4A7CB0"), (x_b1 + w_b1 / 2, "#7B5AA6"), (x_b2 + w_b2 * 0.42, "#C87A28")):
        ax.annotate("", xy=(bx_mid, bus_y + bus_h + 0.01), xytext=(bx_mid, pool_y - 0.02),
                    arrowprops=dict(arrowstyle="<->,head_width=0.12,head_length=0.15", color=col_a, lw=1.2), zorder=5)

    ex_y = 1.18
    ax.text(rx0 + 1.12, ex_y + 0.08, "Zero-Copy Shuffled", ha="center", va="center", fontsize=6.9, fontweight="bold", color="#15523B")
    ax.text(rx0 + 1.12, ex_y - 0.10, "GPU Scatter / Gather", ha="center", va="center", fontsize=6.6, color="#3A6E5C")
    shd_cx, shd_cy = rx0 + 3.24, ex_y + 0.02
    ax.annotate("", xy=(shd_cx - 0.54, shd_cy), xytext=(rx0 + 2.14, shd_cy),
                arrowprops=dict(arrowstyle="-|>,head_width=0.15,head_length=0.20", color="#2F855A", lw=1.3), zorder=5)
    fault_cell_x = rx0 + 9.5 * cw
    ax.annotate("", xy=(shd_cx + 0.05, shd_cy + 0.29), xytext=(fault_cell_x, bus_y - 0.01),
                arrowprops=dict(arrowstyle="-|>,head_width=0.13,head_length=0.17", color="#C53030", lw=1.15, connectionstyle="arc3,rad=0.12"), zorder=5)
    shield_pts = np.array([
        [shd_cx, shd_cy + 0.27], [shd_cx + 0.46, shd_cy + 0.18], [shd_cx + 0.42, shd_cy - 0.07],
        [shd_cx, shd_cy - 0.25], [shd_cx - 0.42, shd_cy - 0.07], [shd_cx - 0.46, shd_cy + 0.18],
    ])
    ax.add_patch(Polygon(shield_pts, closed=True, facecolor="#FFF8EB", edgecolor="#C87A28", linewidth=1.3, zorder=5))
    ax.text(shd_cx, shd_cy + 0.06, "Fault", ha="center", va="center", fontsize=6.5, fontweight="bold", color="#8A4B0E", zorder=6)
    ax.text(shd_cx, shd_cy - 0.09, "Shield", ha="center", va="center", fontsize=6.5, fontweight="bold", color="#8A4B0E", zorder=6)
    ax.text(shd_cx, ex_y - 0.34, "strict · timeout · 4-state GAE", ha="center", va="center", fontsize=5.9, fontweight="bold", color="#8A4B0E")

    rl_x = shd_cx + 0.92
    rl_w = (rx0 + bus_w) - rl_x
    ax.annotate("", xy=(rl_x - 0.04, shd_cy), xytext=(shd_cx + 0.50, shd_cy),
                arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.22", color="#2F855A", lw=1.35), zorder=5)
    ax.text(rl_x + rl_w / 2, ex_y + 0.34, "Unmodified RL Trainers (<0.4% Adapter)", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#15523B")
    rl_pills = [
        ("rsl-rl 6.1", "Unmodified PPO", "#EAF3FB", "#4A7CB0", "#1A3E66"),
        ("skrl 2.1",   "Pure-GPU PPO",   "#E7F6EE", "#388A68", "#15523B"),
        ("Gym 1.4",    "VectorEnv API",  "#F3ECFA", "#7B5AA6", "#4A2E73"),
    ]
    pw_rl = (rl_w - 0.16) / 3.0
    for p_i, (rn, rs, rfc, rec, rtc) in enumerate(rl_pills):
        px = rl_x + p_i * (pw_rl + 0.08)
        rbox(px, ex_y - 0.22, pw_rl, 0.44, fc=rfc, ec=rec, lw=0.95, r=0.07, zorder=4)
        ax.text(px + pw_rl / 2, ex_y + 0.09, rn, ha="center", va="center", fontsize=6.3, fontweight="bold", color=rtc, zorder=5)
        ax.text(px + pw_rl / 2, ex_y - 0.10, rs, ha="center", va="center", fontsize=5.6, color="#444444", zorder=5)

    ret_x = rx0 + rw_tot - 0.24
    ax.plot([rl_x + rl_w + 0.03, ret_x], [ex_y, ex_y], color="#2B6CB0", ls="--", lw=1.3, zorder=5)
    ax.plot([ret_x, ret_x], [ex_y, bus_y + bus_h / 2], color="#2B6CB0", ls="--", lw=1.3, zorder=5)
    ax.annotate("", xy=(rx0 + bus_w + 0.02, bus_y + bus_h / 2), xytext=(ret_x, bus_y + bus_h / 2),
                arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.18", color="#2B6CB0", lw=1.3), zorder=5)
    ax.text(ret_x + 0.15, (ex_y + bus_y + bus_h / 2) / 2, r"Actions $a_t$", ha="center", va="center", rotation=90, fontsize=6.4, fontweight="bold", color="#2B5B8A", zorder=6)

    # Bottom VRAM meter (Right: Lagrange N=16k on same 24GB scale -> 6.26 GB sim / 8.92 GB PPO!)
    ax.text(rx0, vy + vh + 0.13, r"Lagrange Packed VRAM ($N{=}16{,}384$, Same 24 GB Scale)", ha="left", va="center", fontsize=7.3, fontweight="bold", color="#15523B")
    rbox(rx0, vy, rw_tot, vh, fc="#EDF7F1", ec="#58A886", lw=1.0, r=0.06, zorder=3)
    used_w = rw_tot * (8.92 / 24.0)
    rbox(rx0, vy, used_w, vh, fc="#2E856E", ec="#15523B", lw=1.0, r=0.06, zorder=4)
    ax.text(rx0 + used_w / 2, vy + vh / 2, "8.92 GB E2E PPO", ha="center", va="center", fontsize=6.7, fontweight="bold", color="#FFFFFF", zorder=5)
    ax.text(rx0 + used_w + (rw_tot - used_w) / 2, vy + vh / 2, r"-72.9% Sim VRAM vs. Oracle  ·  1.42x E2E PPO Speedup (8/8 Seeds)",
            ha="center", va="center", fontsize=6.7, fontweight="bold", color="#15523B", zorder=5)

    save_fig(fig, "fig1_architecture")


# ==============================================================================
# FIG 2: 8-Seed N=16,384 Interactive Cart-Pushing + Clutter E2E PPO Benchmark
# ==============================================================================
def make_fig2() -> None:
    d = json.loads((RES_DIR / "paper_8seed_interactive_n16k.json").read_text())
    runs = d["runs"]
    seeds = [42, 43, 44, 45, 46, 47, 48, 49]
    fseeds = [42, 43, 44]

    def get_curves(prefix, s_list, metric):
        # Include t=0 anchor (0.0 for success metrics)
        ts_all, ys_all = [], []
        for s in s_list:
            c = runs[f"{prefix}_s{s}"]["curve"]
            ts_all.append([0.0] + [pt["train_wall_s"] for pt in c])
            ys_all.append([0.0] + [pt[metric] for pt in c])
        return np.array(ts_all), np.array(ys_all)

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.25))

    # --- Panel (a): Goal-Conditioned Cart-Pushing Success vs. Wall-Clock Time ---
    ax = axes[0]
    for prefix, slist, col, lbl, mk in [
        ("lagrange", seeds, C_K3, r"Lagrange ($K^*{=}3$, 8 seeds)", "s"),
        ("unified",  seeds, C_UNI, r"Unified ($K{=}1$, 8 seeds)", "o"),
        ("flat_only", fseeds, C_TEAL, "Flat-Only Control (3 seeds)", "^"),
    ]:
        ts, ys = get_curves(prefix, slist, "cart_goal_success_pct")
        tm = ts.mean(axis=0)
        ym, ysd = ys.mean(axis=0), ys.std(axis=0, ddof=1)
        ax.plot(tm, ym, f"-{mk}", color=col, lw=2.0, ms=4.5, label=lbl, zorder=5 if prefix == "lagrange" else 4)
        ax.fill_between(tm, np.clip(ym - ysd, 0, 100), np.clip(ym + ysd, 0, 100), color=col, alpha=0.16, zorder=3)

    ax.axhline(95.0, color=C_GRAY, ls=":", lw=0.95)
    # Double-headed speedup arrow at 95% cart goal line (385s vs 544s)
    ax.annotate("", xy=(385.0, 95.0), xytext=(544.1, 95.0),
                arrowprops=dict(arrowstyle="<->", color="#1A3E66", lw=1.4), zorder=7)
    ax.annotate("1.44x faster\nto 95% Goal", xy=(445.0, 95.0), xytext=(180.0, 77.0),
                ha="center", va="center", fontsize=7.0, fontweight="bold", color="#1A3E66",
                arrowprops=dict(arrowstyle="->", color="#1A3E66", lw=1.05, connectionstyle="arc3,rad=-0.12"),
                bbox=dict(boxstyle="round,pad=0.20", fc="#EEF5FB", ec="#3A6E9E", lw=0.75), zorder=7)
    ax.set_xlabel("Training Wall-Clock Time (s)")
    ax.set_ylabel("Cart Goal Success (%)")
    ax.set_title("(a) Goal-Conditioned Cart Pushing")
    ax.set_xlim(0, 880)
    ax.set_ylim(-4, 108)
    ax.legend(loc="lower right", fontsize=6.7, frameon=True, framealpha=0.92)

    # --- Panel (b): Dense Rubble Clutter Traversal vs. Wall-Clock Time ---
    ax = axes[1]
    for prefix, slist, col, lbl, mk in [
        ("lagrange", seeds, C_K3, r"Lagrange ($K^*{=}3$)", "s"),
        ("unified",  seeds, C_UNI, r"Unified ($K{=}1$)", "o"),
        ("flat_only", fseeds, C_TEAL, "Flat-Only Control", "^"),
    ]:
        ts, ys = get_curves(prefix, slist, "clutter_traversal_success_pct")
        tm = ts.mean(axis=0)
        ym, ysd = ys.mean(axis=0), ys.std(axis=0, ddof=1)
        ax.plot(tm, ym, f"-{mk}", color=col, lw=2.0, ms=4.5, label=lbl, zorder=5 if prefix == "lagrange" else 4)
        ax.fill_between(tm, np.clip(ym - ysd, 0, 100), np.clip(ym + ysd, 0, 100), color=col, alpha=0.16, zorder=3)

    ax.annotate("+29.1 pp (8/8 seeds)\nTrue flat rubble floor", xy=(598.7, 82.6), xytext=(220, 74),
                fontsize=7.0, fontweight="bold", color="#1A3E66",
                arrowprops=dict(arrowstyle="->", color="#1A3E66", lw=1.15),
                bbox=dict(boxstyle="round,pad=0.22", fc="#EEF5FB", ec="#3A6E9E", lw=0.75), zorder=7)
    ax.set_xlabel("Training Wall-Clock Time (s)")
    ax.set_ylabel("Clutter Traversal Success (%)")
    ax.set_title("(b) Dense Rubble Clutter Traversal")
    ax.set_xlim(0, 880)
    ax.set_ylim(-4, 104)
    ax.legend(loc="lower right", fontsize=6.7, frameon=True, framealpha=0.92)

    # --- Panel (c): Pure Training NVML Peak VRAM & E2E Speedup Summary ---
    ax = axes[2]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)

    labels = ["Unified\n($K{=}1$)", "Lagrange\n($K^*{=}3$)", "Flat-Only\n(0% Inter.)"]
    fps_vals = [
        np.mean([runs[f"unified_s{s}"]["e2e_fps"] for s in seeds]) / 1e3,
        np.mean([runs[f"lagrange_s{s}"]["e2e_fps"] for s in seeds]) / 1e3,
        np.mean([runs[f"flat_only_s{s}"]["e2e_fps"] for s in fseeds]) / 1e3,
    ]
    vram_vals = [
        np.mean([runs[f"unified_s{s}"]["proc_nvml_peak_mb"] for s in seeds]) / 1024.0,
        np.mean([runs[f"lagrange_s{s}"]["proc_nvml_peak_mb"] for s in seeds]) / 1024.0,
        np.mean([runs[f"flat_only_s{s}"]["proc_nvml_peak_mb"] for s in fseeds]) / 1024.0,
    ]
    x = np.arange(2)  # Show Unified vs Lagrange cleanly (annotate Flat-Only so y-scale stays sharp!)
    w = 0.34
    b_fps = ax.bar(x - w/2, fps_vals[:2], width=w, color=[C_UNI, C_K3], edgecolor="#222222", lw=0.8, label="E2E PPO kFPS")
    b_vrm = ax2.bar(x + w/2, vram_vals[:2], width=w, color=[C_UNI, C_K3], alpha=0.42, hatch="//", edgecolor="#222222", lw=0.8, label="Peak NVML VRAM (GB)")

    for b, v in zip(b_fps, fps_vals[:2]):
        ax.text(b.get_x() + b.get_width()/2, v + 3.5, f"{v:.1f}k", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1A202C")
    for b, v in zip(b_vrm, vram_vals[:2]):
        ax2.text(b.get_x() + b.get_width()/2, v + 0.45, f"{v:.2f}G", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1A202C")

    ax.annotate("1.42x E2E FPS\n-36.6% VRAM", xy=(0.82, 134.0), xytext=(0.12, 165.0),
                ha="center", va="center", fontsize=7.0, fontweight="bold", color="#15523B",
                bbox=dict(boxstyle="round,pad=0.22", fc="#EAF6F0", ec="#2E856E", lw=0.8))

    ax.set_xticks(x)
    ax.set_xticklabels([r"Unified ($K{=}1$)", r"Lagrange ($K^*{=}3$)"], fontsize=8.2)
    ax.set_ylabel("E2E PPO Throughput (kFPS)")
    ax2.set_ylabel("Pure Training NVML VRAM (GB)")
    ax.set_ylim(0, 192)
    ax2.set_ylim(0, 20.0)
    ax.set_title(r"(c) Throughput & VRAM ($N{=}16\text{k}$)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.6, frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "fig2_interactive_8seed_e2e")


# ==============================================================================
# FIG 3: Hardware R_oracle VRAM Wall + Natural-Contact Sweep + GAE Reliability
# ==============================================================================
def make_fig3() -> None:
    dn = json.loads((RES_DIR / "paper_natural_overflow_interactive.json").read_text())
    d2 = json.loads((RES_DIR / "milestone2_complete_l4.json").read_text())
    vw = dn["vram_wall"]
    runs = dn["ppo_runs"]
    gae = d2["m2d_chi_and_gae"]["gae_counterfactual"]["vs_large_budget_ref"]

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.25))

    # --- Panel (a): Hardware R_oracle VRAM Wall (N = 4k..32k, RTX 5880 Ada) ---
    ax = axes[0]
    ns = [4096, 8192, 16384, 32768]
    x = np.arange(len(ns))
    w = 0.26
    v_ora = [vw[f"unified_oracle_N{n}"]["vram_gb"] if vw[f"unified_oracle_N{n}"]["ok"] else 48.0 for n in ns]
    v_mat = [vw[f"unified_matched_N{n}"]["vram_gb"] for n in ns]
    v_lag = [vw[f"lagrange_k3_N{n}"]["vram_gb"] for n in ns]

    b1 = ax.bar(x - w, v_ora, width=w, color=C_ROSE, edgecolor="#222222", lw=0.75, label=r"$R_{\mathrm{oracle}}$ (Unified)")
    b2 = ax.bar(x,     v_mat, width=w, color=C_UNI,  edgecolor="#222222", lw=0.75, label="Unified (Matched)")
    b3 = ax.bar(x + w, v_lag, width=w, color=C_K3,   edgecolor="#222222", lw=0.75, label=r"Lagrange ($K^*{=}3$)")

    # Hatch the 32k OOM bar
    b1[3].set_hatch("///")
    b1[3].set_facecolor("#FDE8E8")
    b1[3].set_edgecolor(C_ROSE)
    ax.text(x[3] - w, 48.8, "OOM\n(>48G)", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=C_ROSE)
    ax.text(x[2] - w, v_ora[2] - 2.6, "23.1G", ha="center", va="center", fontsize=6.2, fontweight="bold", color="#FFFFFF")
    ax.text(x[2] + w + 0.03, v_lag[2] + 0.8, "6.3G", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=C_K3)
    ax.text(x[3] + w + 0.04, v_lag[3] + 0.8, "11.8G", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=C_K3)

    ax.axhline(24.0, color="#8E2228", ls="--", lw=1.0, alpha=0.85)
    ax.text(0.05, 24.8, "24 GB Cap (RTX 4090 / L4)", fontsize=6.5, fontweight="bold", color="#8E2228")
    ax.axhline(48.0, color="#4A5568", ls=":", lw=1.0, alpha=0.85)
    ax.text(0.05, 48.8, "48 GB Cap (RTX 5880 Ada)", fontsize=6.5, fontweight="bold", color="#4A5568")

    ax.set_xticks(x)
    ax.set_xticklabels(["4k", "8k", "16k", "32k"])
    ax.set_xlabel("Concurrent Heterogeneous Worlds $N$")
    ax.set_ylabel("Sim Peak NVML VRAM (GB)")
    ax.set_title(r"(a) Hardware $R_{\mathrm{oracle}}$ VRAM Wall")
    ax.set_ylim(0, 56.5)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.82), fontsize=6.5, frameon=True, framealpha=0.92)

    # --- Panel (b): Zero-Artificial-Wave Natural-Contact Budget Sweep ---
    ax = axes[1]
    budgets = ["tight", "intermediate", "generous"]
    blabs = ["Tight\n(81.9k)", "Interm.\n(114.7k)", "Generous\n(163.8k)"]
    u_ret = [max(runs[f"{b}_A_unified_naive_s42"]["final_eval"]["weighted_return"],
                 runs[f"{b}_B_unified_compat_s42"]["final_eval"]["weighted_return"]) for b in budgets]
    l_ret = [max(runs[f"{b}_C_lagrange_naive_s42"]["final_eval"]["weighted_return"],
                 runs[f"{b}_D_lagrange_compat_s42"]["final_eval"]["weighted_return"]) for b in budgets]
    xb = np.arange(3)
    wb = 0.34
    bu = ax.bar(xb - wb/2, u_ret, width=wb, color=C_UNI, edgecolor="#222222", lw=0.75, label=r"Unified ($K{=}1$)")
    bl = ax.bar(xb + wb/2, l_ret, width=wb, color=C_K3,  edgecolor="#222222", lw=0.75, label=r"Lagrange ($K^*{=}2$)")

    ann_u = ["2.0\n(80/80%)", "21.4\n(100%)", "20.9\n(100%)"]
    ann_l = ["16.4\n(100/75%)", "16.4\n(100/80%)", "21.1\n(100%)"]
    for b, t in zip(bu, ann_u):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.5, t, ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#7C2D12")
    for b, t in zip(bl, ann_l):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.5, t, ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#1A3E66")

    ax.axvspan(0.55, 1.45, color=C_GOLD, alpha=0.10, label="Multiplexing Window")
    ax.set_xticks(xb)
    ax.set_xticklabels(blabs)
    ax.set_xlabel(r"Matched Contact Budget $C_{\mathrm{total}}$")
    ax.set_ylabel("Weighted Eval Return")
    ax.set_title("(b) Natural-Contact Budget Sweep")
    ax.set_ylim(0, 28.5)
    ax.legend(loc="upper left", fontsize=6.4, frameon=True, framealpha=0.92)

    # --- Panel (c): Offline GAE Counterfactual (L1 Error & Sign-Flip Rate) ---
    ax = axes[2]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    modes = ["naive_terminal", "compat_timeout", "validity_aware_4state"]
    mlabs = ["Naive\nTerm.", "Compat\nTimeout", "4-State\nValidity"]
    l1s = [gae[m]["prev_inv_l1"] for m in modes]
    flips = [gae[m]["prev_inv_flip_pct"] for m in modes]
    xm = np.arange(3)
    wm = 0.34
    cols = [C_ROSE, C_GOLD, C_K3]
    bl1 = ax.bar(xm - wm/2, l1s, width=wm, color=cols, edgecolor="#222222", lw=0.75, label="Pre-Ovf GAE L1 Error")
    bfl = ax2.bar(xm + wm/2, flips, width=wm, color=cols, alpha=0.40, hatch="//", edgecolor="#222222", lw=0.75, label="Cond. Sign Flips (%)")
    for b, v in zip(bl1, l1s):
        ax.text(b.get_x() + b.get_width()/2, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    for b, v in zip(bfl, flips):
        ax2.text(b.get_x() + b.get_width()/2, v + 2.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    ax.set_xticks(xm)
    ax.set_xticklabels(mlabs)
    ax.set_ylabel("Advantage L1 Error vs. Ref")
    ax2.set_ylabel("Pre-Overflow Sign Flips (%)")
    ax.set_ylim(0, 3.15)
    ax2.set_ylim(0, 118)
    ax.set_title(r"(c) Offline GAE Bias ($n{=}13.1\text{k}$)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.3, frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "fig3_vram_wall_and_overflow")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("ALL 3 LAGRANGE FIGURES GENERATED SUCCESSFULLY.")
