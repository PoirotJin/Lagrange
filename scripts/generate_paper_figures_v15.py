#!/usr/bin/env python3
"""Generate publication-grade Lagrange v1.5 figures (vector PDF + 300 DPI PNG preview)
strictly backed by verified dirty=False RTX 5880 Ada JSON artifacts:
  - fig2_e1_franka_factorial_and_tax.pdf  (from E1 + E3)
  - fig3_g1_4topo_long_and_ecosystem.pdf  (from A2 + B2 + B1 + A3)
  - fig4_e2_selection_bias_and_guard.pdf  (from E2 + Gate G1)
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_FIG_DIR = REPO_ROOT / "paper" / "figures"
D1 = Path("./outputs/artifacts/1f2ead7a-b371-49d3-a03a-50c5326db808/lagrange_v14_a100_results")
D2 = Path("./outputs/artifacts/44f4c40b-92ed-4592-a9a2-b0a9fcce199d/paper_p0_results")
PREVIEW_DIR = Path("./outputs/artifacts/44f4c40b-92ed-4592-a9a2-b0a9fcce199d/scratch/fig_previews")
PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif", "Times"],
    "mathtext.fontset": "stix",
    "font.size": 8.6,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.6,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.85,
    "axes.grid": True,
    "grid.alpha": 0.24,
    "grid.linestyle": "--",
    "grid.linewidth": 0.55,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_UNI = "#C85A17"    # Terracotta (Unified K=1)
C_K3 = "#2B6CB0"     # Steel blue (Lagrange AutoCal K*=3)
C_TEAL = "#2E856E"   # Forest teal (Lagrange Fixed / Multi-stream)
C_ROSE = "#C53030"   # Alert rose (Naive / Overflow / OOM)
C_GOLD = "#C78A22"   # Warm amber (Compat / Serial Fixed)
C_PURP = "#6B46C1"   # Muted purple (Serial Oracle / ShadowMimic)
C_GRAY = "#5A6577"   # Slate gray


def save_fig(fig: plt.Figure, name: str) -> None:
    pdf_p = PAPER_FIG_DIR / f"{name}.pdf"
    png_p = PREVIEW_DIR / f"{name}.png"
    fig.savefig(pdf_p, bbox_inches="tight", facecolor="white")
    fig.savefig(png_p, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] {pdf_p} (+ preview {png_p})")


# ==============================================================================
# FIG 2: E1 Same-Version MJWarp 4.1.0 Factorial Ablation + E3 Within-Framework Tax
# ==============================================================================
def make_fig2() -> None:
    e1 = json.load(open(D2 / "e1_mjwarp_strong_baseline_rtx5880.json"))
    e3 = json.load(open(D2 / "e3_bounded_external_ref_rtx5880.json"))
    sd = e1["scale_decomposition"]

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.25), gridspec_kw={"width_ratios": [1.18, 1.05, 1.02]})
    plt.subplots_adjust(wspace=0.31)

    # Panel (a): Dynamic-action scaling sweep N=1k..32k across 6 factorial arms
    ax = axes[0]
    ns = [1024, 2048, 4096, 8192, 16384, 32768]
    x_pos = np.arange(len(ns))
    arms = [
        ("unified_oracle", "Unified Oracle ($K{=}1$)", C_UNI, "--", "s", 1.5),
        ("indep4_serial_oracle", "Indep-4 Serial Oracle", C_GRAY, ":", "v", 1.3),
        ("indep4_serial_fixed", "Indep-4 Serial Fixed", C_GOLD, "-.", "^", 1.5),
        ("indep4_multistream_fixed", "Indep-4 Multi-Stream", C_TEAL, "--", "D", 1.6),
        ("lagrange_fused_fixed", "Lagrange Fused Fixed ($K^*{=}3$)", C_PURP, "-", "p", 1.5),
        ("lagrange_fused_autocal", "Lagrange Fused AutoCal", C_K3, "-", "o", 2.3),
    ]
    for key, lbl, col, ls, mk, lw in arms:
        ys = [sd[f"N{n}"]["arms"][key]["fps"] / 1e3 for n in ns]
        ax.plot(x_pos, ys, label=lbl, color=col, ls=ls, marker=mk, lw=lw, ms=4.6)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(["1k", "2k", "4k", "8k", "16k", "32k"])
    ax.set_xlabel("Parallel Environments ($N$, Franka 4-Topo)")
    ax.set_ylabel("Dynamic Throughput (kFPS)")
    ax.set_title("(a) Same-Version MJWarp 4.1.0 Scaling")
    ax.set_ylim(0, 740)
    ax.annotate("Serial 4-inst slower\nthan Unified ($N\\leq 8$k)", xy=(2, 165), xytext=(0.15, 365),
                fontsize=7.0, color="#8C5A00", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_GOLD, lw=0.9))
    ax.annotate("1.71$\\times$ vs Unified\n1.84$\\times$ PPO vs Serial", xy=(5, 636), xytext=(2.85, 645),
                fontsize=7.0, color=C_K3, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_K3, lw=0.9))
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, borderpad=0.3, handlelength=1.8, fontsize=6.5)

    # Panel (b): Speed-VRAM Pareto Frontier at N=32,768
    ax = axes[1]
    n32 = sd["N32768"]["arms"]
    pts = [
        ("unified_oracle", "Unified\nOracle", C_UNI, "s", (-42, 8)),
        ("indep4_serial_oracle", "Indep-4\nSerial Oracle", C_GRAY, "v", (-32, -26)),
        ("indep4_serial_fixed", "Indep-4\nSerial Fixed", C_GOLD, "^", (8, -22)),
        ("indep4_multistream_fixed", "Indep-4\nMulti-Stream", C_TEAL, "D", (12, -2)),
        ("lagrange_fused_fixed", "Lagrange\nFixed", C_PURP, "p", (10, -18)),
        ("lagrange_fused_autocal", "Lagrange\nAutoCal\n(drop=0)", C_K3, "o", (8, -36)),
    ]
    for key, lbl, col, mk, offset in pts:
        vram = n32[key]["vram_gb"]
        fps = n32[key]["fps"] / 1e3
        ms = 8.5 if key == "lagrange_fused_autocal" else 6.5
        ax.scatter([vram], [fps], color=col, marker=mk, s=ms**2, zorder=5, edgecolors="white", linewidths=0.7)
        fw = "bold" if key == "lagrange_fused_autocal" else "normal"
        ax.annotate(lbl, xy=(vram, fps), xytext=offset, textcoords="offset points",
                    fontsize=6.9, color=col, fontweight=fw,
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.6, alpha=0.65) if key in ("unified_oracle", "lagrange_fused_autocal") else None)

    # Highlight Pareto savings arrow from Multi-Stream Fixed -> Lagrange AutoCal
    ax.annotate("", xy=(9.37, 636), xytext=(16.10, 664),
                arrowprops=dict(arrowstyle="->", color=C_K3, lw=1.3, ls="--"))
    ax.text(10.5, 683, "-41.8% VRAM", fontsize=6.9, color=C_K3, fontweight="bold", ha="center")
    ax.axvline(24.0, color=C_ROSE, ls=":", lw=1.0, alpha=0.75)
    ax.text(24.6, 405, "24 GB GPU Cap", fontsize=6.8, color=C_ROSE, rotation=90, va="bottom")

    ax.set_xlim(3, 49)
    ax.set_ylim(330, 720)
    ax.set_xlabel("NVML Peak VRAM at $N{=}32{,}768$ (GB)")
    ax.set_ylabel("Dynamic Throughput (kFPS)")
    ax.set_title("(b) Speed–VRAM Pareto ($N{=}32$k)")

    # Panel (c): E3 Within-Framework Heterogeneous FPS Retention (N=16,384)
    ax = axes[2]
    tax = e3["within_framework_tax_summary"]
    labels = [
        "Lagrange\nAutoCal\n(4.1.0)",
        "Lagrange\nUnified\n(4.1.0)",
        "mjlab\nUnified\n(3.10.0)",
        "mjlab\nSerial-4\n(3.10.0)",
        "Newton\nUnified\n(1.8.0)",
    ]
    vals = [
        tax["lagrange_franka_N16384_autocal_tax"]["fps_retention_ratio"] * 100.0,
        tax["lagrange_franka_N16384_unified_tax"]["fps_retention_ratio"] * 100.0,
        0.0,  # OOM on 48GB!
        tax["mjlab_g1_N16384_indep4_serial_tax"]["fps_retention_ratio"] * 100.0,
        tax["newton_franka_N16384_unified_tax"]["fps_retention_ratio"] * 100.0,
    ]
    colors = [C_K3, C_UNI, C_ROSE, C_GOLD, C_GRAY]
    xp = np.arange(len(labels))
    bars = ax.bar(xp, vals, width=0.58, color=colors, edgecolor="black", linewidth=0.55)
    for i, (b, v) in enumerate(zip(bars, vals)):
        if i == 2:
            ax.text(b.get_x() + b.get_width() / 2, 4.5, "OOM\n(48 GB)", ha="center", va="bottom",
                    fontsize=7.2, color=C_ROSE, fontweight="bold")
        else:
            ax.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.1f}%", ha="center", va="bottom",
                    fontsize=7.3, fontweight="bold" if i == 0 else "normal")
    # Annotate VRAM tax reduction on Lagrange bars
    ax.text(0, 22, "VRAM\n1.41$\\times$", ha="center", va="center", fontsize=6.7, color="white", fontweight="bold")
    ax.text(1, 13, "VRAM\n6.43$\\times$", ha="center", va="center", fontsize=6.7, color="white", fontweight="bold")
    ax.text(4, 32, "No native\nhetero\nadd_world", ha="center", va="center", fontsize=6.5, color=C_ROSE,
            bbox=dict(boxstyle="round,pad=0.22", fc="#FFF5F5", ec=C_ROSE, lw=0.6))

    ax.set_xticks(xp)
    ax.set_xticklabels(labels, fontsize=6.8)
    ax.set_ylim(0, 58)
    ax.set_ylabel("Within-Framework FPS Retention (%)")
    ax.set_title("(c) E3 Hetero Tax ($N{=}16$k, Same-Engine)")

    save_fig(fig, "fig2_e1_franka_factorial_and_tax")


# ==============================================================================
# FIG 3: A2 G1 4-Topo 5-Seed + B2 2,000-Iter Endurance + B1 ShadowMimic / A3
# ==============================================================================
def make_fig3() -> None:
    a2 = json.load(open(D1 / "a2_g1_4topo_credible_rtx5880.json"))
    b2 = json.load(open(D2 / "b2_ppo_locomotion_long_rtx5880.json"))
    b1 = json.load(open(D2 / "b1_shadowmimic_long_rtx5880.json"))

    fig, axes = plt.subplots(1, 3, figsize=(11.9, 3.20), gridspec_kw={"width_ratios": [1.05, 1.15, 1.05]})
    plt.subplots_adjust(wspace=0.42)

    # Panel (a): A2 5-seed G1 4-Topo weighted return vs wall-clock time
    ax = axes[0]
    for arm, seeds, lbl, col, ls, mk in [
        ("lagrange", [42, 43, 44, 45, 46], "Lagrange ($K^*{=}3$, 5 seeds)", C_K3, "-", "o"),
        ("unified", [42, 43, 44, 45, 46], "Unified ($K{=}1$, 5 seeds)", C_UNI, "--", "s"),
        ("flat_only", [42, 43, 44], "Flat-Only (3 seeds)", C_GRAY, ":", "^"),
    ]:
        walls = np.array([[pt["train_wall_s"] for pt in a2["runs"][f"{arm}_s{s}"]["curve"]] for s in seeds])
        rets = np.array([[pt["weighted_return"] for pt in a2["runs"][f"{arm}_s{s}"]["curve"]] for s in seeds])
        wx = walls.mean(axis=0)
        rm = rets.mean(axis=0)
        rs = rets.std(axis=0, ddof=1)
        ax.plot(wx, rm, label=lbl, color=col, ls=ls, marker=mk, lw=2.0, ms=4.2)
        ax.fill_between(wx, rm - rs, rm + rs, color=col, alpha=0.16)

    ax.axhline(24.0, color="#666666", ls=":", lw=0.8)
    ax.annotate("1.422$\\times$ E2E\n-31.9% VRAM\n36$\\times$ fewer faults", xy=(596, 24.77), xytext=(390, 14.2),
                fontsize=7.0, color=C_K3, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="#EBF8FF", ec=C_K3, lw=0.7),
                arrowprops=dict(arrowstyle="->", color=C_K3, lw=1.0))
    ax.set_xlabel("Wall-Clock Training Time (s)")
    ax.set_ylabel("4-Topo Weighted Return")
    ax.set_title("(a) G1 4-Topo PPO ($N{=}16$k, 5 Seeds)")
    ax.set_ylim(10, 27.5)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.7)

    # Panel (b): B2 2,000-Iter Long-Horizon Endurance (chunk kFPS + flat CPU RSS)
    ax = axes[1]
    for arm, lbl, col, ls in [
        ("lagrange", "Lagrange ($K^*{=}3$, 92.6 kFPS)", C_K3, "-"),
        ("unified", "Unified ($K{=}1$, 67.8 kFPS)", C_UNI, "--"),
    ]:
        iters_ref = [p["iter"] for p in b2["runs"][f"{arm}_N8192_it2000_s42"]["endurance_log"]]
        fps_mat = np.array([[p["chunk_fps"] / 1e3 for p in b2["runs"][f"{arm}_N8192_it2000_s{s}"]["endurance_log"]] for s in (42, 43, 44)])
        fm = fps_mat.mean(axis=0)
        fs = fps_mat.std(axis=0, ddof=1)
        ax.plot(iters_ref, fm, label=lbl, color=col, ls=ls, lw=1.9)
        ax.fill_between(iters_ref, fm - fs, fm + fs, color=col, alpha=0.16)

    ax.set_xlabel("PPO Iteration ($N{=}8{,}192$, 393M Steps/Seed)")
    ax.set_ylabel("Chunk Throughput (kFPS)", color=C_K3)
    ax.set_ylim(50, 112)
    ax.set_title("(b) B2 Long-Horizon Endurance (2,000 Iters)")

    # Secondary axis: flat CPU RSS proving zero memory leak
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    rss_mat = np.array([[p["cpu_rss_mb"] / 1024.0 for p in b2["runs"][f"lagrange_N8192_it2000_s{s}"]["endurance_log"]] for s in (42, 43, 44)])
    ax2.plot(iters_ref, rss_mat.mean(axis=0), color=C_TEAL, ls=":", lw=1.6, label="Lagrange RSS (+3.3 MB)")
    ax2.set_ylabel("Host RSS (GB)", color=C_TEAL)
    ax2.set_ylim(1.8, 3.3)
    ax2.tick_params(axis="y", labelcolor=C_TEAL)
    ax2.grid(False)

    ax.annotate("1.364$\\times$ sustained\n-29.3% VRAM, 0 resizes", xy=(1000, 92.6), xytext=(620, 100.5),
                fontsize=6.9, color=C_K3, fontweight="bold")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="lower right", frameon=True, framealpha=0.92, fontsize=6.4)

    # Panel (c): Zero-Fork Unmodified ShadowMimic (3 seeds x 3,000 iters) held-out 37-clip SR curve
    ax = axes[2]
    b1_its = [1000, 2000, 3000]
    sr_mat = np.array([
        [next(c["eval_8metrics"]["SR"] * 100.0 for c in b1["runs"][f"baseline_6upd_N4096_base3000_s{s}"]["eval_curve"] if c["label"] == f"it{it}") for it in b1_its]
        for s in (42, 43, 44)
    ])
    ret_mat = np.array([
        [next(c["eval_8metrics"]["Mean_Clip_Return"] for c in b1["runs"][f"baseline_6upd_N4096_base3000_s{s}"]["eval_curve"] if c["label"] == f"it{it}") for it in b1_its]
        for s in (42, 43, 44)
    ])
    srm, srs = sr_mat.mean(axis=0), sr_mat.std(axis=0, ddof=1)
    ax.plot(b1_its, srm, color=C_PURP, marker="o", lw=2.1, ms=5.0, label="ShadowMimic SR (%)")
    ax.fill_between(b1_its, srm - srs, srm + srs, color=C_PURP, alpha=0.18)
    for it_x, y_v in zip(b1_its, srm):
        if it_x == 1000:
            ax.text(it_x + 120, y_v - 4.0, f"{y_v:.1f}%", ha="left", fontsize=7.2, color=C_PURP, fontweight="bold")
        else:
            ax.text(it_x, y_v - 9.5, f"{y_v:.1f}%", ha="center", fontsize=7.2, color=C_PURP, fontweight="bold")

    ax.set_xticks(b1_its)
    ax.set_xticklabels(["1k", "2k", "3k"])
    ax.set_ylim(0, 102)
    ax.set_xlabel("ShadowMimic Iteration (G1-21 4-Topo)")
    ax.set_ylabel("37-Clip Held-Out SR (%)", color=C_PURP)
    ax.set_title("(c) Zero-Fork ShadowMimic (3 Seeds)")

    ax3 = ax.twinx()
    ax3.spines["top"].set_visible(False)
    rm2, rs2 = ret_mat.mean(axis=0), ret_mat.std(axis=0, ddof=1)
    ax3.plot(b1_its, rm2, color=C_GOLD, ls="--", marker="s", lw=1.7, ms=4.2, label="Clip Return")
    ax3.set_ylabel("Mean Clip Return", color=C_GOLD)
    ax3.set_ylim(0, 36)
    ax3.tick_params(axis="y", labelcolor=C_GOLD)
    ax3.grid(False)
    ax.text(1050, 86, "MPKPE = 0.063 m\nContact F1 = 0.838\n55 min warm/seed", fontsize=6.7, color="#3B236E",
            bbox=dict(boxstyle="round,pad=0.25", fc="#FAF5FF", ec=C_PURP, lw=0.7))

    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax3.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="lower right", frameon=True, framealpha=0.92, fontsize=6.6)

    save_fig(fig, "fig3_g1_4topo_long_and_ecosystem")


# ==============================================================================
# FIG 4: E2 Selection-Bias Offline Gradient Audit + Stage-2 High-Water Guard
# ==============================================================================
def make_fig4() -> None:
    e2 = json.load(open(D2 / "e2_selection_bias_audit_rtx5880.json"))
    pa = e2["part_a_summary"]
    pb = e2["part_b_summary"]

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.20), gridspec_kw={"width_ratios": [1.12, 1.02, 1.05]})
    plt.subplots_adjust(wspace=0.33)

    # Panel (a): Pile-16 actor gradient cosine across drop rates
    ax = axes[0]
    rates = [0.001, 0.01, 0.05]
    xp = np.arange(len(rates))
    series = [
        ("contact_correlated", "four_state_gae_mask", "4-State GAE (Contact-Corr.)", C_K3, "-", "o", 2.2),
        ("uniform", "four_state_gae_mask", "4-State GAE (Uniform)", C_TEAL, "--", "D", 1.7),
        ("contact_correlated", "compat_timeout", "Compat Timeout (Contact-Corr.)", C_GOLD, "-.", "s", 1.6),
        ("contact_correlated", "naive_false_term", "Naive False-Term (Contact-Corr.)", C_ROSE, "-", "X", 2.1),
    ]
    for mech, hnd, lbl, col, ls, mk, lw in series:
        ys = [pa[f"p{r:.4f}__{mech}__{hnd}"]["pile16_actor_cos"]["iqm"] for r in rates]
        ci_l = [pa[f"p{r:.4f}__{mech}__{hnd}"]["pile16_actor_cos"]["ci_low"] for r in rates]
        ci_h = [pa[f"p{r:.4f}__{mech}__{hnd}"]["pile16_actor_cos"]["ci_high"] for r in rates]
        ax.plot(xp, ys, label=lbl, color=col, ls=ls, marker=mk, lw=lw, ms=5.0)
        ax.fill_between(xp, ci_l, ci_h, color=col, alpha=0.14)

    ax.axhline(0.0, color="#333333", ls=":", lw=0.8)
    ax.annotate("Opposite sign\n(-0.214)!", xy=(2, -0.214), xytext=(1.36, 0.14),
                fontsize=7.0, color=C_ROSE, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.20", fc="#FFF5F5", ec=C_ROSE, lw=0.6),
                arrowprops=dict(arrowstyle="->", color=C_ROSE, lw=0.95))
    ax.annotate("40–45$\\times$ lower\nupstream MAE", xy=(1, 0.979), xytext=(0.1, 0.62),
                fontsize=6.9, color=C_K3, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", fc="#EBF8FF", ec=C_K3, lw=0.6),
                arrowprops=dict(arrowstyle="->", color=C_K3, lw=0.9))

    ax.set_xticks(xp)
    ax.set_xticklabels(["0.1%", "1.0%", "5.0%"])
    ax.set_xlabel("Global Step Drop Rate ($p$)")
    ax.set_ylabel("Pile-16 Actor Grad Cosine $\\cos(g_{\\mathrm{ref}}, g)$")
    ax.set_ylim(-0.35, 1.09)
    ax.set_title("(a) E2 Offline Policy-Gradient Audit")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.3)

    # Panel (b): Selection-Bias Concentration on b2_pile16 (10% population vs % of drops)
    ax = axes[1]
    corr_fracs = [pa[f"p{r:.4f}__contact_correlated__four_state_gae_mask"]["pile16_dropped_frac"]["iqm"] * 100.0 for r in rates]
    unif_fracs = [pa[f"p{r:.4f}__uniform__four_state_gae_mask"]["pile16_dropped_frac"]["iqm"] * 100.0 for r in rates]
    w = 0.34
    b1 = ax.bar(xp - w / 2, corr_fracs, width=w, color=C_ROSE, edgecolor="black", lw=0.55, label="Contact-Correlated Drops")
    b2 = ax.bar(xp + w / 2, unif_fracs, width=w, color=C_TEAL, edgecolor="black", lw=0.55, label="Uniform Random Drops")
    ax.axhline(10.0, color=C_GRAY, ls="--", lw=1.0, label="Pile-16 Population Share (10%)")
    for b, v in zip(b1, corr_fracs):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", fontsize=7.0, color=C_ROSE, fontweight="bold")
    for b, v in zip(b2, unif_fracs):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", fontsize=6.8, color=C_TEAL)

    ax.set_xticks(xp)
    ax.set_xticklabels(["0.1%", "1.0%", "5.0%"])
    ax.set_xlabel("Global Step Drop Rate ($p$)")
    ax.set_ylabel("Share of Drops in Pile-16 (%)")
    ax.set_ylim(0, 114)
    ax.set_title("(b) High-Contact Selection Bias")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.4)

    # Panel (c): E2 Part-B Stage-2 MonotonicHighWaterGuard Stress PPO Recovery
    ax = axes[2]
    arm_keys = ["stress_naive_term", "stress_4state_compat", "oracle_uniform_mask", "lagrange_autocal_guard"]
    arm_lbls = ["Naive\nTerm\n(nj=224)", "4-State\nCompat\n(nj=224)", "Oracle\nUnif.\n(nj=512)", "Lagrange\nGuard\n(224$\\to$640)"]
    fps_vals = [pb[k]["e2e_fps"]["iqm"] / 1e3 for k in arm_keys]
    drop_vals = [pb[k]["b2_drop_rate_pct"]["iqm"] for k in arm_keys]
    cols_c = [C_ROSE, C_GOLD, C_TEAL, C_K3]
    x_c = np.arange(len(arm_keys))
    bars_c = ax.bar(x_c, fps_vals, width=0.56, color=cols_c, edgecolor="black", lw=0.55)
    for b, fv, dv in zip(bars_c, fps_vals, drop_vals):
        ax.text(b.get_x() + b.get_width() / 2, fv + 4.0, f"{fv:.0f}k", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
        d_str = f"{dv:.4f}%" if dv < 0.02 else f"{dv:.2f}%"
        ax.text(b.get_x() + b.get_width() / 2, fv * 0.48, f"drop:\n{d_str}", ha="center", va="center",
                fontsize=6.5, color="white", fontweight="bold")

    ax.annotate("280$\\times$ fewer drops\n2.53$\\times$ faster PPO", xy=(3, 190), xytext=(0.45, 198),
                fontsize=6.9, color=C_K3, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", fc="#EBF8FF", ec=C_K3, lw=0.7),
                arrowprops=dict(arrowstyle="->", color=C_K3, lw=0.95))
    ax.set_xticks(x_c)
    ax.set_xticklabels(arm_lbls, fontsize=6.8)
    ax.set_ylim(0, 232)
    ax.set_ylabel("E2E PPO Throughput (kFPS)")
    ax.set_title("(c) Stage-2 Guard Stress Recovery")

    save_fig(fig, "fig4_e2_selection_bias_and_guard")


if __name__ == "__main__":
    make_fig2()
    make_fig3()
    make_fig4()
    print("\nALL Lagrange v1.5 FIGURES GENERATED!")
