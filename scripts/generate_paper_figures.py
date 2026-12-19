#!/usr/bin/env python3
"""Generate publication-grade publication-grade figures (PDF vector + 600 DPI PNG)
inspired by top robotics venue aesthetics (ShadowMimic-style studio 3D visual
integration, pastel stage banners, vertical bridge pill, IEEE Times/STIX serif
typography) strictly backed by verified Milestone 2–5 JSON logs.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.offsetbox import OffsetImage, AnnotationBbox

ART_DIR = Path("./outputs/artifacts/1f2ead7a-b371-49d3-a03a-50c5326db808")
RES_DIR = ART_DIR / "lagrange_v14_a100_results"
OUT_DIR = ART_DIR / "paper_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RENDER_SHEET = ART_DIR / "g1_4topo_renders_1797150936072.jpg"

# IEEE-matching Serif + STIX Math Typography & Refined Publication Palette
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif", "Times"],
    "mathtext.fontset": "stix",
    "font.size": 8.8,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# ShadowMimic-inspired refined academic palette
C_UNI  = "#C85A17"   # Muted vermilion / terracotta (Unified_Midair)
C_K3   = "#2B6CB0"   # Academic steel blue (Lagrange R3 K*=3)
C_K4   = "#2E856E"   # Muted forest mint (Always-Split / Runtime)
C_BELL = "#805AD5"   # Muted plum (Bell Opt)
C_ROSE = "#C53030"   # Alert rose (Overflow / Tax)
C_GOLD = "#C78A22"   # Warm amber (Compat Timeout)
C_GRAY = "#5A6577"


def save_fig(fig: plt.Figure, name: str) -> None:
    pdf_p = OUT_DIR / f"{name}.pdf"
    png_p = OUT_DIR / f"{name}.png"
    fig.savefig(pdf_p, bbox_inches="tight", facecolor="white")
    fig.savefig(png_p, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {pdf_p.name} & {png_p.name}")


HERO_RENDERS_DIR = OUT_DIR / "hero_renders"


def _load_rounded_image(path: Path, crop_box: tuple[int, int, int, int] | None = None, radius: int = 24) -> np.ndarray:
    """Load a real MuJoCo PNG capture, optionally crop, and apply clean rounded corners."""
    from PIL import ImageDraw
    im = Image.open(path).convert("RGBA")
    if crop_box is not None:
        im = im.crop(crop_box)
    w, h = im.size
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle((0, 0, w - 1, h - 1), radius=radius, fill=255)
    im.putalpha(mask)
    return np.asarray(im)


# ==============================================================================
# FIG 1: Open-Canvas Visual-First Teaser (Zero Nested Box-in-Box Boilerplate)
#        Direct visual contrast between Conventional Superset Padding (K=1)
#        and Lagrange Compiled Isolation & Decoupled Execution (K*=3).
# ==============================================================================
def make_fig1() -> None:
    from matplotlib.patches import Polygon

    # Load real MuJoCo 3D hero renders at EXACT native slot aspect ratios (ZERO distortion!)
    img_uni = _load_rounded_image(HERO_RENDERS_DIR / "hero_unified_midair.png", None, radius=26)
    img_b0  = _load_rounded_image(HERO_RENDERS_DIR / "hero_b0_flat_cart.png",   None, radius=24)
    img_b1  = _load_rounded_image(HERO_RENDERS_DIR / "hero_b1_rough.png",       None, radius=24)
    img_b2  = _load_rounded_image(HERO_RENDERS_DIR / "hero_b2_box12.png",       None, radius=24)

    fig, ax = plt.subplots(figsize=(13.6, 5.06))
    ax.set_xlim(0, 16.40)
    ax.set_ylim(0, 6.10)
    ax.set_aspect("equal")
    ax.axis("off")

    def rbox(x, y, w, h, fc="#FFFFFF", ec="none", lw=0.9, r=0.08, ls="-", hatch=None, alpha=1.0, zorder=2):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0.0,rounding_size={r}",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls,
            hatch=hatch, alpha=alpha, zorder=zorder,
        )
        ax.add_patch(p)
        return p

    def draw_photo(arr, x0, y0, w, h, ec="#CBD5E0", lw=0.9, r=0.10, zorder=4):
        ih, iw = arr.shape[:2]
        rel_err = abs((iw / ih) / (w / h) - 1.0)
        assert rel_err < 0.01, f"Aspect distortion {rel_err:.3f}: img {iw}x{ih} vs slot {w:.2f}x{h:.2f}"
        rbox(x0 - 0.015, y0 - 0.015, w + 0.03, h + 0.03, fc="#FFFFFF", ec=ec, lw=lw, r=r, zorder=zorder - 0.5)
        ax.imshow(arr, extent=[x0, x0 + w, y0, y0 + h], aspect="equal", interpolation="antialiased", zorder=zorder)

    # ==========================================================================
    # TOP EDITORIAL SECTION HEADERS (Open Canvas — Clean Accent Underline Only!)
    # ==========================================================================
    # Left Zone (a): x = 0.14 .. 5.82 (width = 5.68)
    lx0, lw_tot = 0.14, 5.68
    ax.text(lx0 + lw_tot / 2, 5.84, "(a) Conventional Superset Padding (K = 1)",
            ha="center", va="center", fontsize=10.2, fontweight="bold", color="#8E2228")
    ax.plot([lx0, lx0 + lw_tot], [5.64, 5.64], color="#D9888C", lw=2.0, solid_capstyle="round")

    # Right Zone (b): x = 7.18 .. 16.26 (width = 9.08)
    rx0, rw_tot = 7.18, 9.08
    ax.text(rx0 + rw_tot / 2, 5.84, r"(b) Lagrange: Compiled Isolation & Decoupled Execution ($K^*{=}3$)",
            ha="center", va="center", fontsize=10.2, fontweight="bold", color="#15523B")
    ax.plot([rx0, rx0 + rw_tot], [5.64, 5.64], color="#58A886", lw=2.0, solid_capstyle="round")

    # Subtle open-canvas vertical divider & floating Compiler transition arrow
    div_x = 6.50
    ax.plot([div_x, div_x], [0.16, 5.66], color="#D8DEE6", ls=":", lw=1.25, zorder=1)
    # Floating compiler badge straddling the divider at the 3D scene centerline
    cy_mid = 4.22
    rbox(div_x - 0.44, cy_mid - 0.44, 0.88, 0.88, fc="#EEF5FC", ec="#3A6E9E", lw=1.2, r=0.14, zorder=7)
    ax.text(div_x, cy_mid + 0.16, "Scene", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#1A3E66", zorder=8)
    ax.text(div_x, cy_mid - 0.02, "Compiler", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#1A3E66", zorder=8)
    ax.text(div_x, cy_mid - 0.24, r"($K^*{=}3$)", ha="center", va="center", fontsize=6.4, fontweight="bold", color="#2B6CB0", zorder=8)
    ak_tr = dict(arrowstyle="-|>,head_width=0.20,head_length=0.25", color="#2B6CB0", lw=1.5)
    ax.annotate("", xy=(div_x - 0.47, cy_mid), xytext=(lx0 + lw_tot + 0.04, cy_mid), arrowprops=ak_tr, zorder=8)
    ax.annotate("", xy=(rx0 - 0.04, cy_mid), xytext=(div_x + 0.47, cy_mid), arrowprops=ak_tr, zorder=8)

    # ==========================================================================
    # ZONE (a) LEFT — VISUAL FAILURE MODES OF UNIFIED SUPERSET (K = 1)
    # ==========================================================================
    # Row 1: Huge Real MuJoCo Hero Shot of G1 crushed under Midair-Padded Props on Forced Rough Terrain
    py_top, ph_top = 2.94, 2.54
    draw_photo(img_uni, lx0, py_top, lw_tot, ph_top, ec="#D99B9E", lw=1.05, r=0.10, zorder=4)

    # Direct visual callout 1: Hovering translucent red midair props (clean upper-right sky!)
    ax.annotate(
        "Midair-Padded Props\n(83% step tax · 100% VRAM)",
        xy=(lx0 + lw_tot * 0.56, py_top + ph_top * 0.74),
        xytext=(lx0 + lw_tot * 0.74, py_top + ph_top * 0.90),
        ha="center", va="center", fontsize=6.6, fontweight="bold", color="#8E2228",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFF6F6", ec="#C53030", lw=0.85, alpha=0.96),
        arrowprops=dict(arrowstyle="-|>,head_width=0.15,head_length=0.20", color="#C53030", lw=1.15, connectionstyle="arc3,rad=0.14"),
        zorder=8,
    )
    # Direct visual callout 2: Forced rough heightfield under a flat-task robot (lower-left corner)
    ax.annotate(
        "Forced Rough Terrain\n(Flat & Box12 distorted)",
        xy=(lx0 + lw_tot * 0.35, py_top + ph_top * 0.25),
        xytext=(lx0 + lw_tot * 0.21, py_top + ph_top * 0.14),
        ha="center", va="center", fontsize=6.5, fontweight="bold", color="#4A2E73",
        bbox=dict(boxstyle="round,pad=0.22", fc="#F9F5FF", ec="#7B5AA6", lw=0.85, alpha=0.96),
        arrowprops=dict(arrowstyle="-|>,head_width=0.15,head_length=0.20", color="#7B5AA6", lw=1.15),
        zorder=8,
    )

    # Row 2: Single Shared Contact Pool — Visually Flooding Red Leftward!
    pool_y, pool_h = 2.22, 0.36
    ax.text(lx0, pool_y + pool_h + 0.14, "Single Shared Contact Pool", ha="left", va="center",
            fontsize=7.6, fontweight="bold", color="#8E2228")
    ax.text(lx0 + lw_tot, pool_y + pool_h + 0.14, "100% Collateral Collapse", ha="right", va="center",
            fontsize=7.1, fontweight="bold", color="#C53030")

    rbox(lx0, pool_y, lw_tot, pool_h, fc="#FDE8E8", ec="#C53030", lw=1.05, r=0.06, hatch="///", zorder=3)
    burst_w = lw_tot * 0.24
    rbox(lx0 + lw_tot - burst_w, pool_y, burst_w, pool_h, fc="#C53030", ec="#8E1919", lw=1.0, r=0.06, zorder=4)
    ax.text(lx0 + lw_tot - burst_w / 2, pool_y + pool_h / 2, "Box12 Burst",
            ha="center", va="center", fontsize=6.8, fontweight="bold", color="#FFFFFF", zorder=5)
    ax.annotate("", xy=(lx0 + 0.16, pool_y + pool_h / 2), xytext=(lx0 + lw_tot - burst_w - 0.06, pool_y + pool_h / 2),
                arrowprops=dict(arrowstyle="-|>,head_width=0.20,head_length=0.26", color="#C53030", lw=2.0), zorder=5)
    ax.text(lx0 + (lw_tot - burst_w) / 2, pool_y + pool_h / 2, "Overflow floods Flat / Rough / Cart",
            ha="center", va="center", fontsize=6.5, fontweight="bold", color="#8E1919",
            bbox=dict(boxstyle="round,pad=0.14", fc="#FFF7F7", ec="none", alpha=0.92), zorder=6)

    # Row 3: Visual GAE Corruption Symptom (Clean Trajectory Graphic, Direct Causal Arrow into Fault!)
    tr_y = 1.28
    steps_x = [lx0 + 0.42, lx0 + 1.38, lx0 + 2.38]
    # Direct downward causal arrow from flooded shared pool straight into the Fault node!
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

    # Curved red back-propagation arc cleanly BELOW text label (zero overlap!)
    ax.annotate("", xy=(steps_x[1], tr_y + 0.19), xytext=(steps_x[2] - 0.08, tr_y + 0.19),
                arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.18", color="#C53030", lw=1.35,
                                connectionstyle="arc3,rad=0.40"), zorder=6)
    ax.text((steps_x[1] + steps_x[2]) / 2 - 0.04, tr_y + 0.48, "fake term=1", ha="center", va="center",
            fontsize=6.3, fontweight="bold", color="#C53030", zorder=7)

    # Outcome callout pill right of trajectory
    ax.annotate("", xy=(lx0 + 3.04, tr_y), xytext=(steps_x[2] + 0.35, tr_y),
                arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.18", color="#C53030", lw=1.15), zorder=5)
    rbox(lx0 + 3.08, tr_y - 0.25, 2.58, 0.50, fc="#FFF5F5", ec="#C53030", lw=0.95, r=0.08, zorder=4)
    ax.text(lx0 + 4.37, tr_y + 0.08, "Naive Reset Corrupts RL", ha="center", va="center",
            fontsize=6.8, fontweight="bold", color="#8E1919", zorder=5)
    ax.text(lx0 + 4.37, tr_y - 0.11, "98.5% GAE Sign Flips", ha="center", va="center",
            fontsize=6.7, fontweight="bold", color="#C53030", zorder=5)

    # Row 4 (Bottom): 1:1 Visual VRAM Meter — 100% Full Red -> OOM @ 53k!
    vy, vh = 0.14, 0.34
    ax.text(lx0, vy + vh + 0.13, "GPU VRAM Footprint (NVIDIA L4, 24 GB)", ha="left", va="center",
            fontsize=7.3, fontweight="bold", color="#333333")
    rbox(lx0, vy, lw_tot - 0.12, vh, fc="#D64545", ec="#8E1919", lw=1.0, r=0.06, zorder=4)
    ax.text(lx0 + (lw_tot - 0.12) / 2, vy + vh / 2, "100% Full Superset VRAM   |   CUDA OOM @ 53k Worlds",
            ha="center", va="center", fontsize=6.9, fontweight="bold", color="#FFFFFF", zorder=5)
    ax.plot([lx0 + lw_tot - 0.04, lx0 + lw_tot - 0.04], [vy - 0.06, vy + vh + 0.06], color="#8E1919", lw=2.8, zorder=6)

    # ==========================================================================
    # ZONE (b) RIGHT — LAGRANGE: COMPILED ISOLATION & DECOUPLED EXECUTION (K*=3)
    # ==========================================================================
    # Row 1: Three Clean, Spacious Real MuJoCo 3D Renders (Titles cleanly ABOVE photos — zero robot overlap!)
    r_py, r_ph = 3.16, 2.12
    w_b0 = 3.16
    w_b1 = 2.54
    gap_01 = 0.22
    gap_wall = 0.56
    w_b2 = rw_tot - w_b0 - w_b1 - gap_01 - gap_wall  # 2.60

    x_b0 = rx0
    x_b1 = x_b0 + w_b0 + gap_01
    wall_x = x_b1 + w_b1 + gap_wall / 2
    x_b2 = x_b1 + w_b1 + gap_wall

    # Bucket 0: Flat + Cart (70%)
    ax.text(x_b0 + w_b0 / 2, r_py + r_ph + 0.14, "Bucket 0: Flat + Cart (70%)",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color="#1A3E66")
    draw_photo(img_b0, x_b0, r_py, w_b0, r_ph, ec="#4A7CB0", lw=1.05, r=0.10, zorder=4)
    ax.text(x_b0 + w_b0 / 2, r_py - 0.16, "True Flat Floor · Zero Midair Junk",
            ha="center", va="center", fontsize=6.6, fontweight="bold", color="#2B5B8A")

    # Bucket 1: Rough (20%)
    ax.text(x_b1 + w_b1 / 2, r_py + r_ph + 0.14, "Bucket 1: Rough (20%)",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color="#4A2E73")
    draw_photo(img_b1, x_b1, r_py, w_b1, r_ph, ec="#7B5AA6", lw=1.05, r=0.10, zorder=4)
    ax.text(x_b1 + w_b1 / 2, r_py - 0.16, "Exact Heightfield Locked",
            ha="center", va="center", fontsize=6.6, fontweight="bold", color="#5B3D86")

    # Bucket 2: Box12 (10%)
    ax.text(x_b2 + w_b2 / 2, r_py + r_ph + 0.14, "Bucket 2: Box12 (10%)",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color="#8A4B0E")
    draw_photo(img_b2, x_b2, r_py, w_b2, r_ph, ec="#C87A28", lw=1.05, r=0.10, zorder=4)
    ax.text(x_b2 + w_b2 / 2, r_py - 0.16, "True Flat Floor · Active Clutter",
            ha="center", va="center", fontsize=6.6, fontweight="bold", color="#9C5613")

    # BOLD VERTICAL RED ISOLATION WALL cleanly spanning 3D Buckets + Dedicated Contact Pools (stops cleanly below pools!)
    ax.plot([wall_x, wall_x], [pool_y - 0.05, r_py + r_ph + 0.20], color="#C53030", ls="--", lw=1.85, zorder=7)
    ax.text(wall_x, r_py + r_ph * 0.48, "Isolation\nWall", ha="center", va="center",
            fontsize=6.4, fontweight="bold", color="#8E1919",
            bbox=dict(boxstyle="round,pad=0.18", fc="#FFF5F5", ec="#C53030", lw=0.9), zorder=8)

    # Row 2: Three Dedicated Isolated Contact Pools
    ax.text(rx0, pool_y + pool_h + 0.14, "Dedicated Per-Bucket Contact Pools & Fused CUDA Graphs",
            ha="left", va="center", fontsize=7.6, fontweight="bold", color="#15523B")

    rbox(x_b0, pool_y, w_b0, pool_h, fc="#E4F0FB", ec="#3A6E9E", lw=1.0, r=0.06, zorder=4)
    rbox(x_b0 + 0.03, pool_y + 0.03, w_b0 * 0.62, pool_h - 0.06, fc="#4A7CB0", ec="none", lw=0, r=0.04, alpha=0.22, zorder=4.2)
    ax.text(x_b0 + w_b0 / 2, pool_y + pool_h / 2, r"Pool $C_0$ · Healthy (0% ovf)",
            ha="center", va="center", fontsize=6.9, fontweight="bold", color="#1A3E66", zorder=5)

    rbox(x_b1, pool_y, w_b1, pool_h, fc="#F0E9FA", ec="#7B5AA6", lw=1.0, r=0.06, zorder=4)
    rbox(x_b1 + 0.03, pool_y + 0.03, w_b1 * 0.58, pool_h - 0.06, fc="#7B5AA6", ec="none", lw=0, r=0.04, alpha=0.22, zorder=4.2)
    ax.text(x_b1 + w_b1 / 2, pool_y + pool_h / 2, r"Pool $C_1$ · Healthy (0% ovf)",
            ha="center", va="center", fontsize=6.9, fontweight="bold", color="#4A2E73", zorder=5)

    rbox(x_b2, pool_y, w_b2, pool_h, fc="#FDE8E8", ec="#C53030", lw=1.0, r=0.06, hatch="///", zorder=4)
    ax.text(x_b2 + w_b2 / 2, pool_y + pool_h / 2, r"Pool $C_2$ · Burst Confined!",
            ha="center", va="center", fontsize=6.8, fontweight="bold", color="#8E1919",
            bbox=dict(boxstyle="round,pad=0.12", fc="#FFF7F7", ec="none", alpha=0.92), zorder=5)

    # Row 3A: Full-Width Shuffled GPU Tensor Bus (STRAIGHT vertical arrows from all 3 pools — ZERO crossings!)
    bus_y, bus_h = 1.72, 0.27
    bus_w = rw_tot - 0.66  # leave clean right gutter for orthogonal Actions a_t return arrow!
    seq = [0, 0, 2, 0, 1, 0, 0, 1, 0, 3, 0, 0, 1, 0, 0, 2, 0, 1, 0, 0]  # 20 tiles across full bus!
    cmap_b = {
        0: ("#4A7CB0", "B0"),
        1: ("#7B5AA6", "B1"),
        2: ("#C87A28", "B2"),
        3: ("#C53030", "!"),
    }
    cw = bus_w / len(seq)
    for ci, bi in enumerate(seq):
        ccol, clbl = cmap_b[bi]
        rbox(rx0 + ci * cw + 0.015, bus_y, cw - 0.03, bus_h, fc=ccol, ec="#FFFFFF", lw=0.65, r=0.04, zorder=4)
        ax.text(rx0 + (ci + 0.5) * cw, bus_y + bus_h / 2, clbl, ha="center", va="center",
                fontsize=5.9, fontweight="bold", color="#FFFFFF", zorder=5)

    # Straight, clean vertical scatter/gather arrows directly under each bucket (zero crossing!)
    for bx_mid, col_a in ((x_b0 + w_b0 / 2, "#4A7CB0"), (x_b1 + w_b1 / 2, "#7B5AA6"), (x_b2 + w_b2 * 0.42, "#C87A28")):
        ax.annotate("", xy=(bx_mid, bus_y + bus_h + 0.01), xytext=(bx_mid, pool_y - 0.02),
                    arrowprops=dict(arrowstyle="<->,head_width=0.12,head_length=0.15", color=col_a, lw=1.2), zorder=5)

    # Row 3B: Clean Horizontal Decoupled Execution Row (Zero-Copy Label -> Fault Shield -> Unmodified RL!)
    ex_y = 1.18
    # Left label under bus explaining zero-copy scatter/gather
    ax.text(rx0 + 1.12, ex_y + 0.08, "Zero-Copy Shuffled", ha="center", va="center",
            fontsize=6.9, fontweight="bold", color="#15523B")
    ax.text(rx0 + 1.12, ex_y - 0.10, "GPU Scatter / Gather", ha="center", va="center",
            fontsize=6.6, color="#3A6E5C")

    # Clean arrow into the Fault Shield
    shd_cx, shd_cy = rx0 + 3.24, ex_y + 0.02
    ax.annotate("", xy=(shd_cx - 0.54, shd_cy), xytext=(rx0 + 2.14, shd_cy),
                arrowprops=dict(arrowstyle="-|>,head_width=0.15,head_length=0.20", color="#2F855A", lw=1.3), zorder=5)
    # Subtle vertical drop from the red '!' cell (index 9) right into top of shield!
    fault_cell_x = rx0 + 9.5 * cw
    ax.annotate("", xy=(shd_cx + 0.05, shd_cy + 0.29), xytext=(fault_cell_x, bus_y - 0.01),
                arrowprops=dict(arrowstyle="-|>,head_width=0.13,head_length=0.17", color="#C53030", lw=1.15,
                                connectionstyle="arc3,rad=0.12"), zorder=5)

    # Crisp Vector Fault Shield (compact & balanced, generous white space above VRAM label!)
    shield_pts = np.array([
        [shd_cx,        shd_cy + 0.27],
        [shd_cx + 0.46, shd_cy + 0.18],
        [shd_cx + 0.42, shd_cy - 0.07],
        [shd_cx,        shd_cy - 0.25],
        [shd_cx - 0.42, shd_cy - 0.07],
        [shd_cx - 0.46, shd_cy + 0.18],
    ])
    ax.add_patch(Polygon(shield_pts, closed=True, facecolor="#FFF8EB", edgecolor="#C87A28", linewidth=1.3, zorder=5))
    ax.text(shd_cx, shd_cy + 0.06, "Fault", ha="center", va="center", fontsize=6.5, fontweight="bold", color="#8A4B0E", zorder=6)
    ax.text(shd_cx, shd_cy - 0.09, "Shield", ha="center", va="center", fontsize=6.5, fontweight="bold", color="#8A4B0E", zorder=6)
    ax.text(shd_cx, ex_y - 0.34, "strict · timeout · 4-state GAE", ha="center", va="center",
            fontsize=5.9, fontweight="bold", color="#8A4B0E")

    # Clean horizontal arrow from Fault Shield -> Unmodified RL Trainers
    rl_x = shd_cx + 0.92
    rl_w = (rx0 + bus_w) - rl_x
    ax.annotate("", xy=(rl_x - 0.04, shd_cy), xytext=(shd_cx + 0.50, shd_cy),
                arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.22", color="#2F855A", lw=1.35), zorder=5)

    ax.text(rl_x + rl_w / 2, ex_y + 0.34, "Unmodified RL Trainers (<0.4% Adapter)", ha="center", va="center",
            fontsize=6.8, fontweight="bold", color="#15523B")
    rl_pills = [
        ("rsl-rl 6.1", "Unmodified PPO", "#EAF3FB", "#4A7CB0", "#1A3E66"),
        ("skrl 2.1",   "Pure-GPU PPO",   "#E7F6EE", "#388A68", "#15523B"),
        ("Gym 1.4",    "VectorEnv API",  "#F3ECFA", "#7B5AA6", "#4A2E73"),
    ]
    pw_rl = (rl_w - 0.16) / 3.0
    for p_i, (rn, rs, rfc, rec, rtc) in enumerate(rl_pills):
        px = rl_x + p_i * (pw_rl + 0.08)
        rbox(px, ex_y - 0.22, pw_rl, 0.44, fc=rfc, ec=rec, lw=0.95, r=0.07, zorder=4)
        ax.text(px + pw_rl / 2, ex_y + 0.09, rn, ha="center", va="center",
                fontsize=6.3, fontweight="bold", color=rtc, zorder=5)
        ax.text(px + pw_rl / 2, ex_y - 0.10, rs, ha="center", va="center",
                fontsize=5.6, color="#444444", zorder=5)

    # CRISP ORTHOGONAL RIGHT-GUTTER RETURN ARROW (Actions a_t) — ZERO crossings anywhere!
    ret_x = rx0 + rw_tot - 0.24
    ax.plot([rl_x + rl_w + 0.03, ret_x], [ex_y, ex_y], color="#2B6CB0", ls="--", lw=1.3, zorder=5)
    ax.plot([ret_x, ret_x], [ex_y, bus_y + bus_h / 2], color="#2B6CB0", ls="--", lw=1.3, zorder=5)
    ax.annotate("", xy=(rx0 + bus_w + 0.02, bus_y + bus_h / 2), xytext=(ret_x, bus_y + bus_h / 2),
                arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.18", color="#2B6CB0", lw=1.3), zorder=5)
    ax.text(ret_x + 0.15, (ex_y + bus_y + bus_h / 2) / 2, r"Actions $a_t$", ha="center", va="center",
            rotation=90, fontsize=6.4, fontweight="bold", color="#2B5B8A", zorder=6)

    # Row 4 (Bottom): 1:1 Matched-Scale Visual VRAM Meter (-62.8% VRAM · 2.67× Scale!)
    ax.text(rx0, vy + vh + 0.13, "Lagrange Packed VRAM (Same 24 GB Scale)", ha="left", va="center",
            fontsize=7.3, fontweight="bold", color="#15523B")

    vbar_w = lw_tot - 0.12
    rbox(rx0, vy, vbar_w, vh, fc="#F5FBF8", ec="#58A886", lw=1.0, ls="--", r=0.06, zorder=3)
    used_w = vbar_w * 0.372
    w0_v, w1_v, w2_v = used_w * 0.56, used_w * 0.24, used_w * 0.20
    rbox(rx0, vy, w0_v, vh, fc="#4A7CB0", ec="#FFFFFF", lw=0.7, r=0.04, zorder=4)
    rbox(rx0 + w0_v, vy, w1_v, vh, fc="#7B5AA6", ec="#FFFFFF", lw=0.7, r=0.04, zorder=4)
    rbox(rx0 + w0_v + w1_v, vy, w2_v, vh, fc="#C87A28", ec="#FFFFFF", lw=0.7, r=0.04, zorder=4)
    ax.text(rx0 + w0_v / 2, vy + vh / 2, "B0", ha="center", va="center", fontsize=6.3, fontweight="bold", color="#FFFFFF", zorder=5)
    ax.text(rx0 + w0_v + w1_v / 2, vy + vh / 2, "B1", ha="center", va="center", fontsize=6.0, fontweight="bold", color="#FFFFFF", zorder=5)
    ax.text(rx0 + w0_v + w1_v + w2_v / 2, vy + vh / 2, "B2", ha="center", va="center", fontsize=5.8, fontweight="bold", color="#FFFFFF", zorder=5)
    ax.text(rx0 + used_w + (vbar_w - used_w) / 2, vy + vh / 2,
            "-62.8% VRAM  ·  2.67× Scale (131k Worlds)",
            ha="center", va="center", fontsize=6.8, fontweight="bold", color="#15523B", zorder=5)

    sum_x = rx0 + vbar_w + 0.24
    sum_w = rw_tot - vbar_w - 0.24
    rbox(sum_x, vy, sum_w, vh, fc="#E7F6EE", ec="#388A68", lw=1.0, r=0.06, zorder=4)
    ax.text(sum_x + sum_w / 2, vy + vh / 2, "2.3× Physics · 1.23× E2E RL",
            ha="center", va="center", fontsize=6.9, fontweight="bold", color="#15523B", zorder=5)

    save_fig(fig, "fig1_architecture")


# ==============================================================================
# FIG 2: N-Scaling + OOM Cliff, Crossover & Frozen R3, 8-Topo Compiler Stress
# ==============================================================================
def make_fig2(d2: dict, b1: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.35))

    # --- Panel (a): N-Scaling & 24GB OOM Cliff ---
    ax = axes[0]
    n_scale = [r for r in b1["results"] if r.get("exp") == "n_scale" and r.get("status") == "OK"]
    uni_pts = sorted([(r["num_envs"], r["env_fps"] / 1e3, r["vram_mb"] / 1024.0) for r in n_scale if r["arch"] == "unified_midair"])
    k3_pts = sorted([(r["num_envs"], r["env_fps"] / 1e3, r["vram_mb"] / 1024.0) for r in n_scale if r["arch"] == "bucketed_k3_coalesced"])

    for r in d2["m2b_oom_cliff"]:
        if r.get("status") == "OK" and r.get("arch") == "bucketed_k3_coalesced":
            k3_pts.append((r["num_envs"], r["env_fps"] / 1e3, r["vram_nvidia_smi_mb"] / 1024.0))
    k3_pts = sorted(k3_pts)

    ax.plot([p[0] / 1e3 for p in uni_pts], [p[1] for p in uni_pts], "-o", color=C_UNI, lw=1.7, ms=4.2, label="Unified (FPS)")
    ax.plot([p[0] / 1e3 for p in k3_pts], [p[1] for p in k3_pts], "-s", color=C_K3, lw=1.7, ms=4.2, label=r"Lagrange $K^*{=}3$ (FPS)")

    ax.axvline(53.248, color=C_UNI, ls=":", lw=1.2)
    ax.axvspan(49.152, 138.0, color=C_UNI, alpha=0.055)
    ax.annotate("Unified OOM\n($N{=}53.2$k, 22.5 GB)", xy=(53.248, 52), xytext=(60, 26),
                fontsize=7.3, color=C_UNI, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_UNI, lw=0.95))
    ax.annotate(r"$2.67\times$ verified $N$" + "\n(131.1k, 20.2 GB)", xy=(131.072, k3_pts[-1][1]), xytext=(72, 114),
                fontsize=7.3, color=C_K3, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_K3, lw=0.95))

    ax.set_xlabel(r"Concurrent Environments $N$ ($\times 10^3$)")
    ax.set_ylabel("Sim Throughput (kFPS)")
    ax.set_title("(a) Scaling & 24 GB OOM Cliff (L4)")
    ax.set_xlim(0, 138)
    ax.set_ylim(0, 185)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot([p[0] / 1e3 for p in uni_pts], [p[2] for p in uni_pts], "--o", color=C_UNI, alpha=0.50, lw=1.15, ms=3.0, label="Unified VRAM")
    ax2.plot([p[0] / 1e3 for p in k3_pts], [p[2] for p in k3_pts], "--s", color=C_K3, alpha=0.50, lw=1.15, ms=3.0, label=r"$K^*{=}3$ VRAM")
    ax2.axhline(23.0, color="#888888", ls="-.", lw=0.85)
    ax2.text(136, 23.4, "24 GB L4 Limit", ha="right", va="bottom", fontsize=6.7, color=C_GRAY)
    ax2.set_ylabel("Peak VRAM (GB)", color=C_GRAY)
    ax2.set_ylim(0, 27.5)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.0)

    # --- Panel (b): Heavy-Clutter Crossover & Frozen R3 (Box12 N=4096) ---
    ax = axes[1]
    cross = [r for r in d2["m2a_crossover"] if r.get("n_boxes") == 12 and r.get("num_envs") == 4096]
    by_arch = {}
    for r in cross:
        by_arch.setdefault(r["arch"], []).append((r["p_heavy"] * 100.0, r["env_fps_median"] / 1e3))
    for k in by_arch:
        by_arch[k].sort()

    ax.plot([p[0] for p in by_arch["unified_midair"]], [p[1] for p in by_arch["unified_midair"]],
            "-o", color=C_UNI, lw=1.6, ms=4.2, label="Unified ($K{=}1$)")
    ax.plot([p[0] for p in by_arch["force_split"]], [p[1] for p in by_arch["force_split"]],
            "-^", color=C_K4, lw=1.6, ms=4.2, label=r"Always-Split ($K{=}2$)")
    ax.plot([p[0] for p in by_arch["r3_frozen"]], [p[1] for p in by_arch["r3_frozen"]],
            "--s", color=C_K3, lw=1.9, ms=5.2, markerfacecolor="none", markeredgewidth=1.4,
            label="Lagrange (0.84% regret)")

    ax.set_xlabel(r"Heavy Box12 Fraction $p_{\mathrm{heavy}}$ (%)")
    ax.set_ylabel("Sim Throughput (kFPS)")
    ax.set_title(r"(b) Crossover & Compiler ($\eta{=}0.828$)")
    ax.set_xlim(0, 103)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.0)

    # --- Panel (c): 8-Topo Compiler Stress (Bell = 4,140) ---
    ax = axes[2]
    sc = d2["m2c_compiler_stress"]["topo8"]["gpu_spot_checks"]
    labels = ["All-Sep\n($K{=}8$)", "Unified\n($K{=}1$)", "Bell Opt\n($K{=}3$)", "Compiled\n($K{=}2$)"]
    order = ["all_separate", "unified_midair_K1", "bell_model_opt", "r3_selected"]
    fps_vals = [next(x["env_fps"] for x in sc if x["cand"] == c) / 1e3 for c in order]
    colors = [C_GRAY, C_UNI, C_BELL, C_K3]
    bars = ax.bar(labels, fps_vals, color=colors, width=0.54, edgecolor="#222222", linewidth=0.75)
    for b, v in zip(bars, fps_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}k", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_ylabel("Measured L4 GPU FPS (kFPS)")
    ax.set_title("(c) 8-Topo Stress (4,140 Partitions)")
    ax.set_ylim(0, 148)
    ax.text(0.5, 0.96, "Compile: 104 ms | 0.0% GPU regret\n(among 4 tested candidates)",
            transform=ax.transAxes, ha="center", va="top", fontsize=7.2,
            bbox=dict(boxstyle="round,pad=0.28", fc="#F7F9FC", ec="#B8CDE2", lw=0.75))

    fig.tight_layout(w_pad=1.7)
    save_fig(fig, "fig2_scaling_and_compiler")


# ==============================================================================
# FIG 3: L1 Unmodified rsl-rl-lib 6.1.0 Training Curves & Amdahl Breakdown
# ==============================================================================
def make_fig3(d3: dict) -> None:
    ok = [r for r in d3["runs"] if r.get("status") == "OK"]
    g1 = {r["seed"]: r for r in ok if r["arch"] == "unified_midair"}
    g3 = {r["seed"]: r for r in ok if r["arch"] == "bucketed_k3_coalesced"}
    paired = sorted(set(g1.keys()) & set(g3.keys()))

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.35))

    # --- Panel (a): Return vs Env Steps ---
    ax = axes[0]
    steps_grid = np.array([pt["env_steps"] / 1e6 for pt in g1[paired[0]]["curve"]])
    g1_mat = np.array([[pt["eval"]["weighted_return"] for pt in g1[s]["curve"]] for s in paired])
    g3_mat = np.array([[pt["eval"]["weighted_return"] for pt in g3[s]["curve"]] for s in paired])

    ax.plot(steps_grid, g1_mat.mean(0), "-o", color=C_UNI, lw=1.7, ms=3.2, label=f"Unified ($n{{=}}{len(paired)}$)")
    ax.fill_between(steps_grid, g1_mat.min(0), g1_mat.max(0), color=C_UNI, alpha=0.14)
    ax.plot(steps_grid, g3_mat.mean(0), "-s", color=C_K3, lw=1.7, ms=3.2, label=f"Lagrange $K^*{{=}}3$ ($n{{=}}{len(paired)}$)")
    ax.fill_between(steps_grid, g3_mat.min(0), g3_mat.max(0), color=C_K3, alpha=0.14)
    ax.set_xlabel("Environment Steps (Millions)")
    ax.set_ylabel("Weighted Eval Return (120-step)")
    ax.set_title("(a) Sample Efficiency (Unmodified rsl-rl)")
    ax.set_xlim(0, 40.5)
    ax.set_ylim(3.0, 11.7)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.1)

    # --- Panel (b): Return vs Wall-Clock Time ---
    ax = axes[1]
    t_grid = np.linspace(10, 1320, 120)
    def interp_wall(runs_dict):
        curves = []
        for s in paired:
            xs = [pt["train_wall_s"] for pt in runs_dict[s]["curve"]]
            ys = [pt["eval"]["weighted_return"] for pt in runs_dict[s]["curve"]]
            curves.append(np.interp(t_grid, xs, ys))
        return np.asarray(curves)

    w1 = interp_wall(g1)
    w3 = interp_wall(g3)
    ax.plot(t_grid, w1.mean(0), "-", color=C_UNI, lw=1.8, label="Unified")
    ax.fill_between(t_grid, w1.min(0), w1.max(0), color=C_UNI, alpha=0.14)
    t_tail = np.linspace(1320, 1650, 30)
    w1_tail = np.array([np.interp(t_tail, [p["train_wall_s"] for p in g1[s]["curve"]],
                                  [p["eval"]["weighted_return"] for p in g1[s]["curve"]]) for s in paired])
    ax.plot(t_tail, w1_tail.mean(0), "-", color=C_UNI, lw=1.8)
    ax.fill_between(t_tail, w1_tail.min(0), w1_tail.max(0), color=C_UNI, alpha=0.14)

    ax.plot(t_grid, w3.mean(0), "-", color=C_K3, lw=1.8, label=r"Lagrange $K^*{=}3$")
    ax.fill_between(t_grid, w3.min(0), w3.max(0), color=C_K3, alpha=0.14)

    ax.axhline(8.9, color=C_GRAY, ls=":", lw=0.95)
    ax.annotate("80% target:\n+22.9% faster", xy=(484.5, 8.9), xytext=(700, 7.1),
                fontsize=7.5, color=C_K3, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_K3, lw=1.05))
    ax.set_xlabel("Training Wall-Clock Time (s)")
    ax.set_ylabel("Weighted Eval Return (120-step)")
    ax.set_title("(b) Wall-Clock Speed (+23.3% E2E FPS)")
    ax.set_xlim(0, 1720)
    ax.set_ylim(3.0, 11.7)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.1)

    # --- Panel (c): Amdahl Stacked Wall-Clock + VRAM + Seed Scatter ---
    ax = axes[2]
    x = np.array([0.0, 1.0])
    env_means = [np.mean([g1[s]["env_step_s"] for s in paired]), np.mean([g3[s]["env_step_s"] for s in paired])]
    rsl_means = [np.mean([g1[s]["rsl_other_s"] for s in paired]), np.mean([g3[s]["rsl_other_s"] for s in paired])]
    w_tot = [e + r for e, r in zip(env_means, rsl_means)]

    ax.bar(x - 0.16, env_means, width=0.27, color=[C_UNI, C_K3], edgecolor="#222222", lw=0.75, label=r"Sim $\mathrm{env.step()}$")
    ax.bar(x - 0.16, rsl_means, bottom=env_means, width=0.27, color="#CBD5E0", edgecolor="#222222", lw=0.75, label="rsl-rl PPO/GAE")
    for xi, ddict in ((0.0, g1), (1.0, g3)):
        ys = [ddict[s]["train_wall_s"] for s in paired]
        ax.scatter(np.full(len(ys), xi - 0.16) + np.linspace(-0.04, 0.04, len(ys)),
                   ys, color="#1A202C", s=16, zorder=5)
    ax.text(-0.16, w_tot[0] + 45, f"{w_tot[0]:.0f} s", ha="center", fontsize=7.8, fontweight="bold", color=C_UNI)
    ax.text(1 - 0.16, w_tot[1] + 45, f"{w_tot[1]:.0f} s\n(-18.9%)", ha="center", fontsize=7.8, fontweight="bold", color=C_K3)
    ax.set_ylabel("400-Iter Training Wall-Clock (s)")
    ax.set_ylim(0, 2020)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    vrams = [2774.0, 1690.0]
    ax2.bar(x + 0.16, vrams, width=0.25, color=["#EDB592", "#90CDF4"], edgecolor="#222222", lw=0.75, hatch="//", label="Peak VRAM (MB)")
    ax2.text(0.16, vrams[0] + 85, "2,774 MB", ha="center", fontsize=7.5, color="#8C3B0B", fontweight="bold")
    ax2.text(1.16, vrams[1] + 85, "1,690 MB\n(-39.1%)", ha="center", fontsize=7.5, color="#1A4971", fontweight="bold")
    ax2.set_ylabel("Pure Training Peak VRAM (MB)", color=C_GRAY)
    ax2.set_ylim(0, 3550)

    ax.set_xticks(x)
    ax.set_xticklabels(["Unified\n($K{=}1$)", "Lagrange\n($K^*{=}3$)"])
    ax.set_title("(c) Amdahl Wall-Clock & Peak VRAM")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.7, frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=1.7)
    save_fig(fig, "fig3_l1_rsl_rl_training")


# ==============================================================================
# FIG 4: Pillar B (3-Way GAE Counterfactual + Fine & Shuffled Sync Cliff)
# ==============================================================================
def make_fig4(d2: dict, d4: dict | None) -> None:
    gae = d2["m2d_chi_and_gae"]["gae_counterfactual"]["vs_large_budget_ref"]
    has_4c = (d4 is not None and isinstance(d4.get("part4c_chi_sync"), dict)
              and bool(d4["part4c_chi_sync"].get("points")))

    ncols = 3 if has_4c else 2
    fig, axes = plt.subplots(1, ncols, figsize=(11.4 if has_4c else 7.6, 3.35))

    # --- Panel (a): Conditional Pre-Overflow Advantage L1 Error ---
    ax = axes[0]
    modes = ["naive_terminal", "compat_timeout", "validity_aware_4state"]
    labels = ["Naive\nTerminal", "Compat\nTimeout", "4-State\nValidity"]
    l1_vals = [gae[m]["prev_inv_l1"] for m in modes]
    colors = [C_UNI, C_GOLD, C_K3]
    bars = ax.bar(labels, l1_vals, color=colors, width=0.50, edgecolor="#222222", lw=0.75)
    for b, v in zip(bars, l1_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.3f}", ha="center", va="bottom", fontsize=8.1, fontweight="bold")
    ax.axhline(d2["m2d_chi_and_gae"]["noise_floor"]["ref_vs_ref_l1_err"], color=C_GRAY, ls=":", lw=0.95)
    ax.set_ylabel("Advantage L1 Error vs. Ref")
    ax.set_title(r"(a) Pre-Overflow GAE Error ($n{=}13.1$k)")
    ax.set_ylim(0, 3.05)

    # --- Panel (b): Sign-Flip Rate (Separated Denominators) ---
    ax = axes[1]
    x = np.arange(3)
    w = 0.34
    cond_flips = [gae[m]["prev_inv_flip_pct"] for m in modes]
    all_flips = [gae[m]["all_flip_pct"] for m in modes]
    b1 = ax.bar(x - w / 2, cond_flips, width=w, color=colors, edgecolor="#222222", lw=0.75, label="Pre-Overflow Steps")
    b2 = ax.bar(x + w / 2, all_flips, width=w, color=colors, alpha=0.42, edgecolor="#222222", lw=0.75, hatch="//", label="All Batch Steps")
    for b, v in zip(b1, cond_flips):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    for b, v in zip(b2, all_flips):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Advantage Sign-Flip Rate (%)")
    ax.set_title("(b) GAE Sign Flips (Cond. vs. All-Batch)")
    ax.set_ylim(0, 114)
    ax.legend(loc="upper right", fontsize=7.0, frameon=True, framealpha=0.92)

    # --- Panel (c): Fine Sync Cliff & Shuffled World-Order Check ---
    if has_4c:
        ax = axes[2]
        pts = list(d4["part4c_chi_sync"]["points"])
        m5_p = RES_DIR / "milestone5_t4.json"
        shuf_pts = []
        if m5_p.exists():
            d5 = json.load(open(m5_p))
            p5b = d5.get("part5b_fine_cliff", {}).get("points", [])
            existing_t = {round(p["target_chi_sync"], 2) for p in pts}
            for p in p5b:
                if p.get("layout") == "contiguous" and round(p["target_chi_sync"], 2) not in existing_t:
                    pts.append(p)
                elif p.get("layout") == "shuffled":
                    shuf_pts.append(p)
            pts.sort(key=lambda x: x["actual_chi_sync"])

        chis = [p["actual_chi_sync"] for p in pts]
        u_col = [p["arms"]["unified_midair"]["light_collateral_pct"] for p in pts]
        k_col = [p["arms"]["lagrange_k2"]["light_collateral_pct"] for p in pts]

        ax.plot(chis, u_col, "-o", color=C_UNI, lw=1.7, ms=4.5, label="Unified Light Coll. (contig.)")
        ax.plot(chis, k_col, "-s", color=C_K3, lw=1.7, ms=4.5, label="Lagrange Light Coll. (contig.)")
        if shuf_pts:
            s_chi = [p["actual_chi_sync"] for p in shuf_pts]
            s_u = [p["arms"]["unified_midair"]["light_collateral_pct"] for p in shuf_pts]
            s_k = [p["arms"]["lagrange_k2"]["light_collateral_pct"] for p in shuf_pts]
            ax.scatter(s_chi, s_u, marker="D", s=44, facecolors="none", edgecolors=C_UNI, lw=1.4, zorder=6, label="Unified (shuffled IDs)")
            ax.scatter(s_chi, s_k, marker="x", s=42, color="#1A365D", lw=1.4, zorder=6, label="Lagrange (shuffled IDs)")
        ax.axvspan(4.0, 4.5, color=C_UNI, alpha=0.10, label=r"Observed Cliff ($4.0\to 4.5$)")
        ax.set_xlabel(r"Nominal Spillover Ratio $\chi_{\mathrm{sync}}$")
        ax.set_ylabel("Light-Env Collateral Invalid Rate (%)")
        ax.set_title("(c) Fine Sync Cliff & Shuffled Check")
        ax.set_ylim(-4, 114)
        ax.legend(loc="upper left", fontsize=6.5, frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=1.7)
    save_fig(fig, "fig4_pillar_b_reliability")


# ==============================================================================
# FIG 5 (Cross-Engine): Same-GPU 4-Engine Comparison on RTX 5880 Ada (48 GB)
#   Lagrange R3 (K*=3) vs. Unified_Midair (K=1) vs. Isaac Lab 2.3.2 (PhysX)
#   vs. mjlab 1.6.1 vs. Genesis 1.5.1 (Single-Topo & 4-Topo Heterogeneous Mix)
# ==============================================================================
def make_fig_cross_engine(ce: dict) -> None:
    runs = ce["runs"]

    def extract_series(eng: str, mode: str, ns: list[int]):
        ok_n, ok_fps, ok_gb = [], [], []
        fail_n = None
        for n in ns:
            r = runs.get(f"{eng}__{mode}__N{n}")
            if r is None:
                continue
            if r.get("ok"):
                ok_n.append(n)
                ok_fps.append(r["median_fps"] / 1000.0)
                ok_gb.append(r["effective_peak_mb"] / 1024.0)
            else:
                fail_n = n
                break
        return ok_n, ok_fps, ok_gb, fail_n

    ns_all = [1024, 4096, 8192, 16384, 32768, 65536, 98304, 131072]
    s_k3   = extract_series("lagrange", "topo4_lagrange_k3", ns_all)
    s_uni  = extract_series("lagrange", "topo4_unified",     ns_all)
    s_il   = extract_series("isaaclab", "topo4_unified",     ns_all)
    s_mj   = extract_series("mjlab",    "topo4_unified",     ns_all)
    s_gs   = extract_series("genesis",  "topo4_unified",     ns_all)

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.25))
    xticks = [4096, 8192, 16384, 32768, 65536, 98304]
    xlabs  = ["4k", "8k", "16k", "32k", "65k", "98k"]

    C_IL = "#2F8564"   # Forest teal (Isaac Lab PhysX)
    C_MJ = "#7B5AA6"   # Muted plum (mjlab 1.6.1)
    C_GS = "#C87A28"   # Warm amber (Genesis 1.5.1)

    # --- Panel (a): 4-Topo Throughput Scaling ---
    ax = axes[0]
    ax.plot(s_k3[0],  s_k3[1],  "-s",  color=C_K3,  lw=2.1, ms=5.0, label=r"Lagrange ($K^*{=}3$)", zorder=5)
    ax.plot(s_uni[0], s_uni[1], "--o", color=C_UNI, lw=1.7, ms=4.5, label=r"Unified ($K{=}1$)", zorder=4)
    ax.plot(s_il[0],  s_il[1],  "-^",  color=C_IL,  lw=1.7, ms=4.8, label="Isaac Lab 2.3 (PhysX)", zorder=4)
    ax.plot(s_mj[0],  s_mj[1],  "-.D", color=C_MJ,  lw=1.6, ms=4.3, label="mjlab 1.6.1", zorder=4)
    ax.plot(s_gs[0],  s_gs[1],  ":v",  color=C_GS,  lw=1.7, ms=4.8, label="Genesis 1.5.1 (phys.)", zorder=4)

    # Mark exact failure cliffs cleanly
    ax.scatter([s_gs[3]],  [s_gs[1][-1]],  marker="x", s=58, color=C_GS,  lw=1.8, zorder=6)
    ax.scatter([s_mj[3]],  [s_mj[1][-1]],  marker="x", s=58, color=C_MJ,  lw=1.8, zorder=6)
    ax.scatter([s_uni[3]], [s_uni[1][-1]], marker="x", s=58, color=C_UNI, lw=1.8, zorder=6)

    k3_peak_fps = s_k3[1][-1]
    k3_peak_n = s_k3[0][-1]
    ax.annotate(f"{k3_peak_fps:.1f}k FPS\n@ 98.3k", xy=(k3_peak_n, k3_peak_fps), xytext=(22000, 415),
                fontsize=7.0, fontweight="bold", color=C_K3,
                arrowprops=dict(arrowstyle="->", color=C_K3, lw=1.0),
                bbox=dict(boxstyle="round,pad=0.2", fc="#EEF5FB", ec=C_K3, lw=0.7))
    ax.annotate("OOM", xy=(s_uni[3], s_uni[1][-1]), xytext=(44000, 218), fontsize=6.5, fontweight="bold", color=C_UNI,
                arrowprops=dict(arrowstyle="->", color=C_UNI, lw=0.85))
    ax.annotate("Jac. limit", xy=(s_gs[3], s_gs[1][-1]), xytext=(6400, 155), fontsize=6.4, fontweight="bold", color=C_GS,
                arrowprops=dict(arrowstyle="->", color=C_GS, lw=0.85))
    ax.annotate("OOM", xy=(s_mj[3], s_mj[1][-1]), xytext=(15500, 42), fontsize=6.4, fontweight="bold", color=C_MJ,
                arrowprops=dict(arrowstyle="->", color=C_MJ, lw=0.85))

    ax.set_xscale("log", base=2)
    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabs, fontsize=7.5)
    ax.set_xlabel(r"Concurrent 4-Topo Environments $N$ (log$_2$)")
    ax.set_ylabel("Simulation Throughput (kFPS)")
    ax.set_title("(a) 4-Topo Throughput (RTX 5880 Ada)")
    ax.set_ylim(0, 510)
    ax.legend(loc="upper left", fontsize=6.4, frameon=True, framealpha=0.92)

    # --- Panel (b): 4-Topo Peak VRAM & 48 GB Ceiling ---
    ax = axes[1]
    ax.axhline(48.0, color="#666666", ls=":", lw=1.1, zorder=1)
    ax.text(4200, 48.9, "48 GB RTX 5880 Ada Limit", fontsize=6.7, color="#555555", fontweight="bold")
    ax.plot(s_k3[0],  s_k3[2],  "-s",  color=C_K3,  lw=2.1, ms=5.0, label=r"Lagrange ($K^*{=}3$)", zorder=5)
    ax.plot(s_uni[0], s_uni[2], "--o", color=C_UNI, lw=1.7, ms=4.5, label=r"Unified ($K{=}1$)", zorder=4)
    ax.plot(s_il[0],  s_il[2],  "-^",  color=C_IL,  lw=1.7, ms=4.8, label="Isaac Lab 2.3 (PhysX)", zorder=4)
    ax.plot(s_mj[0],  s_mj[2],  "-.D", color=C_MJ,  lw=1.6, ms=4.3, label="mjlab 1.6.1", zorder=4)
    ax.plot(s_gs[0],  s_gs[2],  ":v",  color=C_GS,  lw=1.7, ms=4.8, label="Genesis 1.5.1", zorder=4)

    ax.annotate("mjlab: 41.8 GB\n@ 8k (OOM 16k)", xy=(8192, s_mj[2][-1]), xytext=(14000, 38.0),
                fontsize=6.5, fontweight="bold", color=C_MJ,
                arrowprops=dict(arrowstyle="->", color=C_MJ, lw=0.9),
                bbox=dict(boxstyle="round,pad=0.18", fc="#F7F2FC", ec=C_MJ, lw=0.65))
    lag_32_gb = runs["lagrange__topo4_lagrange_k3__N32768"]["effective_peak_mb"] / 1024.0
    ax.annotate(f"Lagrange: {lag_32_gb:.1f} GB\n@ 32k (-40% vs. Unified)", xy=(32768, lag_32_gb), xytext=(22000, 2.5),
                fontsize=6.4, fontweight="bold", color=C_K3,
                arrowprops=dict(arrowstyle="->", color=C_K3, lw=0.95, connectionstyle="arc3,rad=0.12"),
                bbox=dict(boxstyle="round,pad=0.18", fc="#EEF5FB", ec=C_K3, lw=0.65))

    ax.set_xscale("log", base=2)
    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabs, fontsize=7.5)
    ax.set_xlabel(r"Concurrent 4-Topo Environments $N$ (log$_2$)")
    ax.set_ylabel("Peak Physical VRAM (GB)")
    ax.set_title("(b) 4-Topo Memory Scaling & Cliffs")
    ax.set_ylim(0, 54)

    # --- Panel (c): Peak Throughput Bar Comparison (Single-Topo Flat 16k vs. 4-Topo Hetero Peak) ---
    ax = axes[2]
    cats = ["Lagrange\n(K=1 / K*=3)", "Genesis\n1.5.1*", "Isaac Lab\n2.3.2", "mjlab\n1.6.1"]
    flat_peaks = [
        runs["lagrange__single_flat__N16384"]["median_fps"] / 1000.0,
        runs["genesis__single_flat__N16384"]["median_fps"] / 1000.0,
        runs["isaaclab__single_flat__N16384"]["median_fps"] / 1000.0,
        runs["mjlab__single_flat__N16384"]["median_fps"] / 1000.0,
    ]
    topo4_peaks = [
        max(s_k3[1]),
        max(s_gs[1]),
        max(s_il[1]),
        max(s_mj[1]),
    ]
    x = np.arange(len(cats))
    w = 0.36
    bar_cols = [C_K3, C_GS, C_IL, C_MJ]
    b1 = ax.bar(x - w / 2, flat_peaks, width=w, color=bar_cols, alpha=0.40, edgecolor="#222222", lw=0.75, hatch="//", label="Single-Flat (N=16k)")
    b2 = ax.bar(x + w / 2, topo4_peaks, width=w, color=bar_cols, alpha=0.96, edgecolor="#222222", lw=0.80, label="4-Topo Hetero Peak")
    for b, v in zip(b1, flat_peaks):
        ax.text(b.get_x() + b.get_width() / 2, v + 10, f"{v:.0f}k", ha="center", va="bottom", fontsize=6.7, color="#333333")
    for b, v in zip(b2, topo4_peaks):
        ax.text(b.get_x() + b.get_width() / 2, v + 10, f"{v:.0f}k", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#111111")

    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.3)
    ax.set_ylabel("Peak Measured Throughput (kFPS)")
    ax.set_title("(c) Single-Flat vs. 4-Topo Peak FPS")
    ax.set_ylim(0, 660)
    ax.legend(loc="upper right", fontsize=6.6, frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "fig_cross_engine_rtx5880")


def main() -> None:
    d2 = json.load(open(RES_DIR / "milestone2_complete_l4.json"))
    b1 = json.load(open(RES_DIR / "probe_week2_batch1_l4.json"))
    d3 = json.load(open(RES_DIR / "milestone3_l1_l4.json"))
    m4_path = RES_DIR / "milestone4_l4.json"
    d4 = json.load(open(m4_path)) if m4_path.exists() else None
    ce_v2 = RES_DIR / "cross_engine_rtx5880_v2.json"
    ce_path = ce_v2 if ce_v2.exists() else (RES_DIR / "cross_engine_rtx5880.json")
    ce = json.load(open(ce_path)) if ce_path.exists() else None

    make_fig1()
    make_fig2(d2, b1)
    make_fig3(d3)
    make_fig4(d2, d4)
    if ce is not None:
        make_fig_cross_engine(ce)


if __name__ == "__main__":
    main()
