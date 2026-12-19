#!/usr/bin/env python3
"""Generate publication-grade Lagrange v1.6 figures (vector PDF + 300 DPI PNG preview)
strictly backed by verified dirty=False RTX 5880 Ada / L4 / T4 JSON artifacts:
  - fig1_architecture.pdf               (Hero teaser synced to Phase-2 verified numbers)
  - fig2_e1_franka_and_cross_gpu.pdf   (E1 6-arm scaling + 32k Pareto + Cross-GPU T4/L4/5880 cliff)
  - fig3_g1_wallclock_and_endurance.pdf (P0-1 A2 5-seed wall-clock + B2 3-seed wall-clock Clutter + B2 endurance/RSS)
  - fig4_fault_audit_and_multiresize.pdf (E2 offline grad audit + P0-2 G1 5-arm online fault audit + P0-3 multi-resize & VRAM refusal)
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_FIG_DIR = REPO_ROOT / "paper" / "figures"
D1 = Path("./outputs/artifacts/1f2ead7a-b371-49d3-a03a-50c5326db808/lagrange_v14_a100_results")
HERO_RENDERS_DIR = Path("./outputs/artifacts/1f2ead7a-b371-49d3-a03a-50c5326db808/paper_figures/hero_renders")
D2 = Path("./outputs/artifacts/44f4c40b-92ed-4592-a9a2-b0a9fcce199d/paper_p0_results")
DP2 = Path("./outputs/artifacts/bd0df77e-cd0e-426e-b7b4-39ec5f5b62f9/scratch/phase2_p0")
PREVIEW_DIR = Path("./outputs/artifacts/bd0df77e-cd0e-426e-b7b4-39ec5f5b62f9/scratch/fig_previews_v16")
PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif", "Times"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.7,
    "ytick.labelsize": 7.7,
    "legend.fontsize": 7.0,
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
C_K3 = "#2B6CB0"     # Steel blue (Lagrange AutoCal / Guard)
C_TEAL = "#2E856E"   # Forest teal (Oracle / Multi-stream / RSS)
C_ROSE = "#C53030"   # Alert rose (Naive / Overflow / OOM)
C_GOLD = "#C78A22"   # Warm amber (Compat / Serial Fixed)
C_PURP = "#6B46C1"   # Muted purple (4-State GAE / Fixed)
C_GRAY = "#5A6577"   # Slate gray


def save_fig(fig: plt.Figure, name: str) -> None:
    pdf_p = PAPER_FIG_DIR / f"{name}.pdf"
    png_p = PREVIEW_DIR / f"{name}.png"
    fig.savefig(pdf_p, bbox_inches="tight", facecolor="white")
    fig.savefig(png_p, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] {pdf_p} (+ preview {png_p})")


# ==============================================================================
# FIG 2: E1 Same-Version MJWarp 4.1.0 Factorial + 32k Pareto + Cross-GPU Cliff
# ==============================================================================
def make_fig2() -> None:
    e1 = json.load(open(D2 / "e1_mjwarp_strong_baseline_rtx5880.json"))
    sd = e1["scale_decomposition"]

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.25), gridspec_kw={"width_ratios": [1.18, 1.06, 1.04]})
    plt.subplots_adjust(wspace=0.33)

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
        ax.plot(x_pos, ys, label=lbl, color=col, ls=ls, marker=mk, lw=lw, ms=4.5)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(["1k", "2k", "4k", "8k", "16k", "32k"])
    ax.set_xlabel("Parallel Environments ($N$, Franka 4-Topo)")
    ax.set_ylabel("Dynamic Throughput (kFPS)")
    ax.set_title("(a) Same-Version MJWarp 4.1.0 Scaling")
    ax.set_ylim(0, 745)
    ax.annotate("Serial 4-inst slower\nthan Unified ($N\\leq 8$k)", xy=(2, 165), xytext=(0.12, 355),
                fontsize=6.9, color="#8C5A00", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_GOLD, lw=0.9))
    ax.annotate("1.71$\\times$ vs Unified\n1.84$\\times$ PPO vs Serial", xy=(5, 636), xytext=(2.75, 645),
                fontsize=6.9, color=C_K3, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_K3, lw=0.9))
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, borderpad=0.3, handlelength=1.8, fontsize=6.4)

    # Panel (b): Speed-VRAM Pareto Frontier at N=32,768
    ax = axes[1]
    n32 = sd["N32768"]["arms"]
    pts = [
        ("unified_oracle", "Unified\nOracle", C_UNI, "s", (-40, 10)),
        ("indep4_serial_oracle", "Indep-4\nSerial Oracle", C_GRAY, "v", (-32, -26)),
        ("indep4_serial_fixed", "Indep-4\nSerial Fixed", C_GOLD, "^", (8, -22)),
        ("indep4_multistream_fixed", "Indep-4\nMulti-Stream", C_TEAL, "D", (12, -3)),
        ("lagrange_fused_fixed", "Lagrange\nFixed", C_PURP, "p", (11, -18)),
        ("lagrange_fused_autocal", "Lagrange\nAutoCal\n(drop=0)", C_K3, "o", (8, -36)),
    ]
    for key, lbl, col, mk, offset in pts:
        vram = n32[key]["vram_gb"]
        fps = n32[key]["fps"] / 1e3
        ms = 8.4 if key == "lagrange_fused_autocal" else 6.4
        ax.scatter([vram], [fps], color=col, marker=mk, s=ms**2, zorder=5, edgecolors="white", linewidths=0.7)
        fw = "bold" if key == "lagrange_fused_autocal" else "normal"
        ax.annotate(lbl, xy=(vram, fps), xytext=offset, textcoords="offset points",
                    fontsize=6.8, color=col, fontweight=fw,
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.6, alpha=0.65) if key in ("unified_oracle", "lagrange_fused_autocal") else None)

    ax.annotate("", xy=(9.37, 636), xytext=(16.10, 664),
                arrowprops=dict(arrowstyle="->", color=C_K3, lw=1.3, ls="--"))
    ax.text(10.8, 684, "-41.8% VRAM", fontsize=6.9, color=C_K3, fontweight="bold", ha="center")
    ax.axvline(24.0, color=C_ROSE, ls=":", lw=1.0, alpha=0.75)
    ax.text(24.7, 405, "24 GB GPU Cap", fontsize=6.7, color=C_ROSE, rotation=90, va="bottom")

    ax.set_xlim(3, 49)
    ax.set_ylim(330, 725)
    ax.set_xlabel("NVML Peak VRAM at $N{=}32{,}768$ (GB)")
    ax.set_ylabel("Dynamic Throughput (kFPS)")
    ax.set_title("(b) Speed–VRAM Pareto ($N{=}32$k)")

    # Panel (c): Same-Engine Cross-GPU Capacity Cliff (T4 16GB, L4 24GB, RTX 5880 48GB)
    # Verified directly from milestone5_t4.json, milestone2_part3_l4.json, cross_engine_rtx5880_v2.json
    ax = axes[2]
    t4 = json.load(open(D1 / "milestone5_t4.json"))["part5a_cross_gpu"]["scaling_4topo"]
    l4_cliff = json.load(open(D1 / "milestone2_part3_l4.json"))["m2b_oom_cliff"]
    r5880 = json.load(open(D1 / "cross_engine_rtx5880_v2.json"))["runs"]

    t4_uni_max = max(r["N"] for r in t4 if r["arms"]["unified_midair"]["status"] == "OK") / 1e3
    t4_lag_max = max(r["N"] for r in t4 if r["arms"]["bucketed_k3_coalesced"]["status"] == "OK") / 1e3
    l4_uni_max = 49.152  # verified in milestone2_l4.json (OOM at 53,248 in milestone2_part3_l4.json)
    l4_lag_max = max(r["num_envs"] for r in l4_cliff if r["arch"] == "bucketed_k3_coalesced" and r["status"] == "OK") / 1e3
    r5880_uni_max = max(int(k.split("__N")[1]) for k, v in r5880.items() if k.startswith("lagrange__topo4_unified__N") and v.get("ok")) / 1e3
    r5880_lag_max = max(int(k.split("__N")[1]) for k, v in r5880.items() if k.startswith("lagrange__topo4_lagrange_k3__N") and v.get("ok")) / 1e3

    gpus = ["Tesla T4\n(16 GB)", "NVIDIA L4\n(24 GB)", "RTX 5880\n(48 GB)"]
    uni_n = [t4_uni_max, l4_uni_max, r5880_uni_max]
    lag_n = [t4_lag_max, l4_lag_max, r5880_lag_max]
    gains = [l / u for l, u in zip(lag_n, uni_n)]
    peak_fps_str = ["2.47$\\times$\nFPS", "2.69$\\times$ FPS", "2.55$\\times$ FPS"]

    xp = np.arange(len(gpus))
    w = 0.35
    b_u = ax.bar(xp - w / 2, uni_n, width=w, color=C_UNI, edgecolor="black", lw=0.55, label="Unified ($K{=}1$)")
    b_l = ax.bar(xp + w / 2, lag_n, width=w, color=C_K3, edgecolor="black", lw=0.55, label="Lagrange ($K^*{=}3$)")

    for i, (bu, bl, u, l, g, pf) in enumerate(zip(b_u, b_l, uni_n, lag_n, gains, peak_fps_str)):
        ax.text(bu.get_x() + bu.get_width() / 2, u + 2.5, f"{u:.0f}k", ha="center", va="bottom", fontsize=6.9, color=C_UNI, fontweight="bold")
        ax.text(bl.get_x() + bl.get_width() / 2, l + 2.5, f"{l:.0f}k\n({g:.2f}$\\times$)", ha="center", va="bottom", fontsize=6.9, color=C_K3, fontweight="bold")
        ax.text(bl.get_x() + bl.get_width() / 2, l * 0.48, pf, ha="center", va="center", fontsize=6.1, color="white", fontweight="bold", rotation=90 if l > 50 else 0)

    ax.set_xticks(xp)
    ax.set_xticklabels(gpus, fontsize=7.2)
    ax.set_ylim(0, 158)
    ax.set_ylabel("Max Feasible 4-Topo Worlds ($N_{\\max}$, k)")
    ax.set_title("(c) Cross-GPU Capacity Cliff (MJWarp 4.1)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.6)

    save_fig(fig, "fig2_e1_franka_and_cross_gpu")


# ==============================================================================
# FIG 3: A2 & B2 Wall-Clock Learning Curves (P0-1) + B2 2,000-Iter Endurance
# ==============================================================================
def make_fig3() -> None:
    a2 = json.load(open(D1 / "a2_g1_4topo_credible_rtx5880.json"))
    b2 = json.load(open(D2 / "b2_ppo_locomotion_long_rtx5880.json"))
    p1 = json.load(open(DP2 / "p0_1_wallclock_analysis_rtx5880.json"))

    fig, axes = plt.subplots(1, 3, figsize=(11.9, 3.25), gridspec_kw={"width_ratios": [1.08, 1.12, 1.12]})
    plt.subplots_adjust(wspace=0.38)

    # Panel (a): A2 5-Seed Wall-Clock Weighted Return (amortized + cold-start cal marker)
    ax = axes[0]
    cal_s = float(p1["a2_wallclock"]["stage1_cal_s"])
    for arm, seeds, lbl, col, ls, mk in [
        ("lagrange", [42, 43, 44, 45, 46], "Lagrange ($K^*{=}3$, amort.)", C_K3, "-", "o"),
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
        if arm == "lagrange":
            # Also plot cold-start shifted curve (+37.9s Stage-1 cal)
            ax.plot(wx + cal_s, rm, label=f"Lagrange (+{cal_s:.0f}s cold cal)", color=C_K3, ls=":", lw=1.3, alpha=0.8)

    ax.axhline(22.0, color="#666666", ls=":", lw=0.8)
    ax.annotate("", xy=(341, 22.0), xytext=(474, 22.0), arrowprops=dict(arrowstyle="<->", color=C_K3, lw=1.2))
    ax.annotate("1.39$\\times$ faster\n(1.25$\\times$ cold)", xy=(395, 22.1), xytext=(110, 24.1),
                fontsize=6.5, color=C_K3, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_K3, lw=0.85))
    ax.text(875, 20.4, "At $t{=}590$s:\nLag Clut 83.2%\nvs Uni 47.2%", ha="right", va="center", fontsize=6.5, color="#1A365D",
            bbox=dict(boxstyle="round,pad=0.22", fc="#EBF8FF", ec=C_K3, lw=0.65))
    ax.set_xlabel("Wall-Clock Time (s, $N{=}16{,}384$)")
    ax.set_ylabel("4-Topo Weighted Return")
    ax.set_title("(a) A2 Wall-Clock Learning (5 Seeds)")
    ax.set_ylim(10.5, 27.5)
    ax.set_xlim(50, 900)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.2)

    # Panel (b): B2 3-Seed Long-Horizon Clutter Traversal vs Wall-Clock Minutes
    ax = axes[1]
    for arm, lbl, col, ls, mk in [
        ("lagrange", "Lagrange ($K^*{=}3$, 3 seeds)", C_K3, "-", "o"),
        ("unified", "Unified ($K{=}1$, 3 seeds)", C_UNI, "--", "s"),
    ]:
        walls_m = np.array([[pt["train_wall_s"] / 60.0 for pt in b2["runs"][f"{arm}_N8192_it2000_s{s}"]["curve"]] for s in (42, 43, 44)])
        clut = np.array([[pt["clutter_traversal_success_pct"] for pt in b2["runs"][f"{arm}_N8192_it2000_s{s}"]["curve"]] for s in (42, 43, 44)])
        wm = walls_m.mean(axis=0)
        cm = clut.mean(axis=0)
        cs = clut.std(axis=0, ddof=1)
        ax.plot(wm, cm, label=lbl, color=col, ls=ls, marker=mk, lw=2.1, ms=4.5)
        ax.fill_between(wm, np.clip(cm - cs, 0, 100), np.clip(cm + cs, 0, 100), color=col, alpha=0.16)

    ax.axhline(80.0, color="#666666", ls=":", lw=0.85)
    ax.axhline(90.0, color=C_TEAL, ls=":", lw=0.85)
    ax.annotate("", xy=(11.03, 80.0), xytext=(22.17, 80.0), arrowprops=dict(arrowstyle="<->", color=C_K3, lw=1.2))
    ax.annotate("2.01$\\times$ faster\nto 80% Clutter", xy=(22.0, 79.8), xytext=(42.0, 71.0),
                fontsize=6.6, color=C_K3, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_K3, lw=0.85))
    ax.annotate("3/3 seeds $\\geq$90%\nin 16.4 min\n(Uni: 2/3, 31.5m)", xy=(16.4, 90.0), xytext=(44.0, 47.5),
                fontsize=6.5, color="#1A365D", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.24", fc="#EBF8FF", ec=C_K3, lw=0.65),
                arrowprops=dict(arrowstyle="->", color=C_K3, lw=0.95))

    ax.set_xlabel("Wall-Clock Time (min, $N{=}8{,}192$, 2k Iters)")
    ax.set_ylabel("GPU Clutter Traversal Success (%)")
    ax.set_title("(b) B2 Long-Horizon Convergence (3 Seeds)")
    ax.set_ylim(20, 106)
    ax.set_xlim(0, 102)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.5)

    # Panel (c): B2 2,000-Iter Long-Horizon Endurance (chunk kFPS + flat Host RSS)
    ax = axes[2]
    for arm, lbl, col, ls in [
        ("lagrange", "Lagrange (92.6 kFPS)", C_K3, "-"),
        ("unified", "Unified (67.8 kFPS)", C_UNI, "--"),
    ]:
        iters_ref = [p["iter"] for p in b2["runs"][f"{arm}_N8192_it2000_s42"]["endurance_log"]]
        fps_mat = np.array([[p["chunk_fps"] / 1e3 for p in b2["runs"][f"{arm}_N8192_it2000_s{s}"]["endurance_log"]] for s in (42, 43, 44)])
        fm = fps_mat.mean(axis=0)
        fs = fps_mat.std(axis=0, ddof=1)
        ax.plot(iters_ref, fm, label=lbl, color=col, ls=ls, lw=1.9)
        ax.fill_between(iters_ref, fm - fs, fm + fs, color=col, alpha=0.16)

    ax.set_xlabel("PPO Iteration (393M Steps/Seed)")
    ax.set_ylabel("Chunk Throughput (kFPS)", color=C_K3)
    ax.set_ylim(50, 112)
    ax.set_title("(c) B2 Endurance & Zero-Leak RSS")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    rss_mat = np.array([[p["cpu_rss_mb"] / 1024.0 for p in b2["runs"][f"lagrange_N8192_it2000_s{s}"]["endurance_log"]] for s in (42, 43, 44)])
    ax2.plot(iters_ref, rss_mat.mean(axis=0), color=C_TEAL, ls=":", lw=1.7, label="Lagrange RSS (+3.3 MB)")
    ax2.set_ylabel("Host RSS (GB)", color=C_TEAL)
    ax2.set_ylim(1.8, 3.35)
    ax2.tick_params(axis="y", labelcolor=C_TEAL)
    ax2.grid(False)

    ax.text(1000, 102.5, "1.364$\\times$ sustained (+2.0% drift)\n-29.3% VRAM, 0 leaks", ha="center",
            fontsize=6.7, color=C_K3, fontweight="bold")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="lower right", frameon=True, framealpha=0.92, fontsize=6.3)

    save_fig(fig, "fig3_g1_wallclock_and_endurance")


# ==============================================================================
# FIG 4: E2 Offline Grad Audit + P0-2 Online 5-Arm G1 Fault Audit + P0-3 Multi-Resize
# ==============================================================================
def make_fig4() -> None:
    e2 = json.load(open(D2 / "e2_selection_bias_audit_rtx5880.json"))
    p3_post_path = Path("./outputs/artifacts/f37893e8-3657-43ec-ba0c-651635f7ded2/scratch/p0_3_multiresize_stress_post_review.json")
    if not p3_post_path.exists():
        p3_post_path = DP2 / "p0_3_multiresize_stress_post_review.json"
    p3 = json.load(open(p3_post_path))
    p2_path = DP2 / "p0_2_online_4state_gae_g1_rtx5880.json"
    if not p2_path.exists():
        print(f"[SKIP] Fig 4 waiting for {p2_path}")
        return
    p2 = json.load(open(p2_path))
    pa = e2["part_a_summary"]
    p2_sum = p2["summary"]
    p3_a = p3["runs"]["part_a_multiresize_curriculum"]
    p3_b = p3["runs"]["part_b_strict_refusal"]

    fig, axes = plt.subplots(1, 3, figsize=(11.9, 3.30), gridspec_kw={"width_ratios": [1.05, 1.15, 1.15]})
    plt.subplots_adjust(wspace=0.38)

    # Panel (a): E2 Offline Policy-Gradient Audit (Pile-16 actor cosine)
    ax = axes[0]
    rates = [0.001, 0.01, 0.05]
    xp = np.arange(len(rates))
    series = [
        ("contact_correlated", "four_state_gae_mask", "4-State GAE (Contact-Corr.)", C_K3, "-", "o", 2.2),
        ("uniform", "four_state_gae_mask", "4-State GAE (Uniform)", C_TEAL, "--", "D", 1.6),
        ("contact_correlated", "compat_timeout", "Compat Timeout (Corr.)", C_GOLD, "-.", "s", 1.6),
        ("contact_correlated", "naive_false_term", "Naive False-Term (Corr.)", C_ROSE, "-", "X", 2.1),
    ]
    for mech, hnd, lbl, col, ls, mk, lw in series:
        ys = [pa[f"p{r:.4f}__{mech}__{hnd}"]["pile16_actor_cos"]["iqm"] for r in rates]
        ci_l = [pa[f"p{r:.4f}__{mech}__{hnd}"]["pile16_actor_cos"]["ci_low"] for r in rates]
        ci_h = [pa[f"p{r:.4f}__{mech}__{hnd}"]["pile16_actor_cos"]["ci_high"] for r in rates]
        ax.plot(xp, ys, label=lbl, color=col, ls=ls, marker=mk, lw=lw, ms=4.8)
        ax.fill_between(xp, ci_l, ci_h, color=col, alpha=0.14)

    ax.axhline(0.0, color="#333333", ls=":", lw=0.8)
    ax.annotate("Opposite sign\n(-0.214)!", xy=(2, -0.214), xytext=(1.32, 0.14),
                fontsize=6.8, color=C_ROSE, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.20", fc="#FFF5F5", ec=C_ROSE, lw=0.6),
                arrowprops=dict(arrowstyle="->", color=C_ROSE, lw=0.9))
    ax.text(0.05, 0.54, "56.6–99.9% drops\nin 10% Pile-16;\n40–45$\\times$ less MAE",
            fontsize=6.4, color="#1A365D",
            bbox=dict(boxstyle="round,pad=0.22", fc="#EBF8FF", ec=C_K3, lw=0.6))
    ax.set_xticks(xp)
    ax.set_xticklabels(["0.1%", "1.0%", "5.0%"])
    ax.set_xlabel("Global Step Drop Rate ($p$)")
    ax.set_ylabel("Pile-16 Actor Grad Cosine")
    ax.set_ylim(-0.35, 1.09)
    ax.set_title("(a) E2 Offline Gradient Audit")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.0)

    # Panel (b): P0-2 Online 5-Arm Closed-Loop Fault Audit on Unitree G1 (3 Paired Seeds)
    ax = axes[1]
    arm_order = [
        ("stress_naive_term", "Naive\nTerm\n(3.8%)"),
        ("stress_compat_timeout", "Compat\nTimeout\n(5.5%)"),
        ("stress_4state_gae", "4-State\nGAE\n(6.1%)"),
        ("lagrange_guard", "Lagrange\nGuard\n(0.08%)"),
        ("clean_oracle", "Clean\nOracle\n(0.003%)"),
    ]
    xb = np.arange(len(arm_order))
    flat_vals = [p2_sum[k]["cpu_flat_cmd_ratio"]["iqm"] * 100.0 for k, _ in arm_order]
    clut_vals = [p2_sum[k]["gpu_clutter_succ_pct"]["iqm"] for k, _ in arm_order]
    w = 0.36
    b_fl = ax.bar(xb - w / 2, [max(0.0, v) for v in flat_vals], width=w, color=C_K3, edgecolor="black", lw=0.55, label="CPU Flat Cmd Ratio (%)")
    b_cl = ax.bar(xb + w / 2, clut_vals, width=w, color=C_TEAL, edgecolor="black", lw=0.55, label="GPU Clutter Trav. (%)")

    for i, (bf, bc, fv, cv) in enumerate(zip(b_fl, b_cl, flat_vals, clut_vals)):
        ax.text(bf.get_x() + bf.get_width() / 2, max(0.0, fv) + 2.0, f"{fv:.0f}%" if fv >= 0 else "-1%",
                ha="center", va="bottom", fontsize=6.5, color=C_ROSE if i == 0 else C_K3, fontweight="bold")
        ax.text(bc.get_x() + bc.get_width() / 2, cv + 2.0, f"{cv:.0f}%",
                ha="center", va="bottom", fontsize=6.5, color=C_TEAL, fontweight="bold")

    ax.annotate("Collapse!", xy=(0 - w / 2, 10.0), xytext=(0.05, 48.0),
                fontsize=6.6, color=C_ROSE, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc="#FFF5F5", ec=C_ROSE, lw=0.6),
                arrowprops=dict(arrowstyle="->", color=C_ROSE, lw=0.9))
    ax.annotate("72$\\times$ fewer drops\nrecovers traversal", xy=(3 + w / 2, 37.5), xytext=(0.75, 79.0),
                fontsize=6.4, color="#1A365D", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.20", fc="#EBF8FF", ec=C_K3, lw=0.65),
                arrowprops=dict(arrowstyle="->", color=C_K3, lw=0.9))

    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in arm_order], fontsize=6.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Policy Performance (%, 3-Seed IQM)")
    ax.set_title("(b) G1 Online 5-Arm Audit (b1 Drop%)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.1)

    # Panel (c): P0-3 Stage-2 Multi-Resize Curriculum (2->6->12 boxes) & VRAM Refusal
    ax = axes[2]
    tl = p3_a["timeline"]
    its = [t["iter"] for t in tl]
    b2_drop = [t["buckets"]["b2_clutter"]["drop_rate_pct"] for t in tl]
    b2_na = [t["buckets"]["b2_clutter"]["naconmax"] / 1e3 for t in tl]
    b2_steady_last20 = float(np.mean([t["buckets"]["b2_clutter"]["drop_rate_pct"] for t in tl[-20:]]))
    tot_ovf_steps = int(sum(
        bs.get("new_ovf_steps", 0)
        for t in tl
        for bs in t["buckets"].values()
    ))
    n_resizes = int(p3_a["total_resizes"])
    tot_res_ms = float(p3_a["guard_audit"]["total_resize_ms"])
    avg_res_ms = tot_res_ms / max(1, n_resizes)

    # Lightly shade the 3 trigger iterations where overflow steps occurred (iter 1: b1, 26 & 56: b2)
    for t in tl:
        iter_ovf = sum(bs.get("new_ovf_steps", 0) for bs in t["buckets"].values())
        if iter_ovf > 0:
            ax.axvspan(t["iter"] - 0.85, t["iter"] + 0.85, color=C_ROSE, alpha=0.14, lw=0, zorder=1)

    ax.plot(its, b2_drop, color=C_ROSE, lw=1.7, label="b2 Drop (%)", zorder=3)
    ax.fill_between(its, 0, b2_drop, color=C_ROSE, alpha=0.16, zorder=2)
    ax.axvline(26, color="#555555", ls="--", lw=0.8, zorder=2)
    ax.axvline(56, color="#555555", ls="--", lw=0.8, zorder=2)
    ax.text(13, 27.6, "2 Box", ha="center", fontsize=6.6, color="#444444", fontweight="bold")
    ax.text(41, 27.6, "6 Boxes", ha="center", fontsize=6.6, color="#444444", fontweight="bold")
    ax.text(73, 27.6, "12 Boxes", ha="center", fontsize=6.6, color="#444444", fontweight="bold")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.step(its, b2_na, where="post", color=C_K3, lw=1.9, label="b2 naconmax (k)", zorder=4)
    ax2.set_ylabel("b2 Contact Pool Capacity (k)", color=C_K3)
    ax2.set_ylim(0, 72)
    ax2.tick_params(axis="y", labelcolor=C_K3)
    ax2.grid(False)

    # Mark all 3 single-shot resize events cleanly (b2 stars on step curve; b1 triangle at iter 1)
    first_b2_star = True
    first_b1_mk = True
    for ev in p3_a["guard_audit"]["events"]:
        if ev["bucket_name"] == "b2_clutter":
            ax2.scatter([ev["iteration"]], [ev["new_naconmax"] / 1e3], color=C_K3, marker="*", s=62,
                        edgecolor="white", lw=0.35, zorder=6,
                        label="b2 Resize" if first_b2_star else None)
            first_b2_star = False
        else:
            ax.scatter([ev["iteration"]], [2.2], color=C_GOLD, marker="^", s=42,
                       edgecolor="#4A3200", lw=0.5, zorder=6,
                       label="b1 Resize (it 1)" if first_b1_mk else None)
            ax.annotate("b1: 8k→12k\n(24/24 ovf)", xy=(ev["iteration"], 2.6), xytext=(4.5, 6.2),
                        fontsize=5.5, color="#6B4600", fontweight="bold",
                        arrowprops=dict(arrowstyle="->", color=C_GOLD, lw=0.75))
            first_b1_mk = False

    ax.text(57.2, 1.8,
            f"{n_resizes} single-shot resizes\n"
            f"$\\Delta$qpos = $\\Delta$qvel = 0\n"
            f"{tot_res_ms/1000.0:.2f} s total ({avg_res_ms:.0f} ms avg)\n"
            f"{tot_ovf_steps} ovf steps (all 90 iters)\n"
            f"b2 last-20 drop: {b2_steady_last20:.4f}%\n"
            f"Cap: {p3_b['guard_audit']['total_refused']}/12 refused, 0 OOM",
            fontsize=5.0, color="#1A365D", va="bottom",
            bbox=dict(boxstyle="round,pad=0.20", fc="#EBF8FF", ec=C_K3, lw=0.65))

    ax.set_xlabel("PPO Iteration (Progressive Clutter Escalation)")
    ax.set_ylabel("b2 Clutter Drop Rate (%)", color=C_ROSE)
    ax.tick_params(axis="y", labelcolor=C_ROSE)
    ax.set_ylim(-1.0, 31.0)
    ax.set_xlim(0.2, 90)
    ax.set_title("(c) Stage-2 Multi-Resize & Cap Refusal")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper left", bbox_to_anchor=(0.015, 0.865), frameon=True, framealpha=0.94, fontsize=5.55)

    save_fig(fig, "fig4_fault_audit_and_multiresize")


def _load_rounded_image(path: Path, radius: int = 24) -> np.ndarray:
    im = Image.open(path).convert("RGBA")
    w, h = im.size
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle((0, 0, w - 1, h - 1), radius=radius, fill=255)
    im.putalpha(mask)
    return np.asarray(im)


def make_fig1() -> None:
    if not (HERO_RENDERS_DIR / "hero_unified_midair.png").exists():
        print("Skipping fig1_architecture (hero renders not found)")
        return

    img_uni = _load_rounded_image(HERO_RENDERS_DIR / "hero_unified_midair.png", radius=26)
    img_b0 = _load_rounded_image(HERO_RENDERS_DIR / "hero_b0_flat_cart.png", radius=24)
    img_b1 = _load_rounded_image(HERO_RENDERS_DIR / "hero_b1_rough.png", radius=24)
    img_b2 = _load_rounded_image(HERO_RENDERS_DIR / "hero_b2_box12.png", radius=24)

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
    ax.text(lx0 + 4.37, tr_y - 0.11, "72.0% GAE Sign Flips", ha="center", va="center", fontsize=6.7, fontweight="bold", color="#C53030", zorder=5)

    # Bottom VRAM meter (Left: Verified Table IV A2 Unified 13.05 GB on 24 GB scale)
    vy, vh = 0.14, 0.34
    ax.text(lx0, vy + vh + 0.13, r"Unified Superset VRAM (G1 $N{=}16{,}384$, 24 GB Scale)", ha="left", va="center", fontsize=7.3, fontweight="bold", color="#333333")
    rbox(lx0, vy, lw_tot, vh, fc="#FDE8E8", ec="#C53030", lw=1.0, r=0.06, zorder=3)
    uni_w = lw_tot * (13.05 / 24.0)
    rbox(lx0, vy, uni_w, vh, fc="#D64545", ec="#8E1919", lw=1.0, r=0.06, zorder=4)
    ax.text(lx0 + uni_w / 2, vy + vh / 2, "13.05 GB E2E PPO", ha="center", va="center", fontsize=6.5, fontweight="bold", color="#FFFFFF", zorder=5)
    ax.text(lx0 + uni_w + (lw_tot - uni_w) / 2, vy + vh / 2, "OOM 32k T4 / 65k 5880",
            ha="center", va="center", fontsize=6.2, fontweight="bold", color="#8E1919", zorder=5)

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
    ax.text(x_b2 + w_b2 / 2, r_py - 0.16, "True Flat Floor · 2.01x Faster Clutter", ha="center", va="center", fontsize=6.4, fontweight="bold", color="#9C5613")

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
    ax.text(rx0 + 1.12, ex_y + 0.08, "Shuffled Batched", ha="center", va="center", fontsize=6.9, fontweight="bold", color="#15523B")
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

    # Bottom VRAM meter (Right: Verified Table IV A2 Lagrange 8.89 GB on same 24 GB scale)
    ax.text(rx0, vy + vh + 0.13, r"Lagrange Packed VRAM (G1 $N{=}16{,}384$, Same 24 GB Scale)", ha="left", va="center", fontsize=7.3, fontweight="bold", color="#15523B")
    rbox(rx0, vy, rw_tot, vh, fc="#EDF7F1", ec="#58A886", lw=1.0, r=0.06, zorder=3)
    used_w = rw_tot * (8.89 / 24.0)
    rbox(rx0, vy, used_w, vh, fc="#2E856E", ec="#15523B", lw=1.0, r=0.06, zorder=4)
    ax.text(rx0 + used_w / 2, vy + vh / 2, "8.89 GB E2E PPO", ha="center", va="center", fontsize=6.7, fontweight="bold", color="#FFFFFF", zorder=5)
    ax.text(rx0 + used_w + (rw_tot - used_w) / 2, vy + vh / 2,
            r"-31.9% G1 / -79.0% Franka VRAM  ·  1.42x PPO (5/5 Seeds)",
            ha="center", va="center", fontsize=6.5, fontweight="bold", color="#15523B", zorder=5)

    save_fig(fig, "fig1_architecture")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("\nLagrange v1.6 FIGURES SCRIPT FINISHED!")
