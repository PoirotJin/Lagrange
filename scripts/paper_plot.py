"""Generate publication-quality 300-DPI comparison & ablation figures from Tier-1 JSON outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_json(p: Path) -> Dict[str, Any] | None:
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def plot_fig1_scaling(exp_dir: Path, fig_dir: Path) -> None:
    """Plot Physics-only, Env-step, PPO-E2E throughput and PID VRAM cleanly on separate panels (Section 3 fix)."""
    a_dir = exp_dir / "blockA"
    stacks = [
        ("hl41", "Lagrange v1.4 (MJWarp 4.1.0)", "#1f77b4", "o-"),
        ("hl39", "Lagrange v1.4 (MJWarp 3.9.0.1)", "#2ca02c", "s--"),
        ("mjlab39", "mjlab (MJWarp 3.9.0.1)", "#ff7f0e", "^-."),
        ("genesis", "Genesis 1.4.5 (Bare Flat)", "#8c564b", "v-"),
        ("newton", "Newton 1.9.0 (SolverMuJoCo)", "#d62728", "x-"),
    ]
    Ns = [512, 1024, 2048, 4096, 8192]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=220)
    for pref, label, color, fmt in stacks:
        xs_b, ys_b, xs_e, ys_e, xs_v, ys_v = [], [], [], [], [], []
        for n in Ns:
            d = _load_json(a_dir / f"{pref}_g1_N{n}.json")
            if d and d.get("status") == "OK":
                bfps = d.get("bare_ctrl_equiv_fps")
                efps = d.get("e2e_ppo_fps")
                vram = d.get("nvml_pid_peak_vram_mb") or d.get("nvml_peak_vram_mb")
                if bfps:
                    xs_b.append(n)
                    ys_b.append(bfps / 1000.0)
                if efps:
                    xs_e.append(n)
                    ys_e.append(efps / 1000.0)
                if vram:
                    xs_v.append(n)
                    ys_v.append(vram / 1024.0)
        if xs_b:
            axes[0].plot(xs_b, ys_b, fmt, color=color, linewidth=2.2, markersize=7, label=label)
        if xs_e:
            axes[1].plot(xs_e, ys_e, fmt, color=color, linewidth=2.2, markersize=7, label=label)
        if xs_v:
            axes[2].plot(xs_v, ys_v, fmt, color=color, linewidth=2.2, markersize=7, label=label)

    for ax, title, ylabel in [
        (axes[0], "G1 29-DoF Bare Physics Equiv (kFPS)", "Bare Ctrl-Equiv Throughput (kFPS)"),
        (axes[1], "G1 29-DoF End-to-End PPO (kFPS)", "PPO E2E Throughput (kFPS)"),
        (axes[2], "G1 29-DoF Peak VRAM (GB)", "Peak VRAM (GB)"),
    ]:
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Parallel Environments (N)")
        ax.set_ylabel(ylabel)
        ax.set_xscale("log", base=2)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_scaling_fps_vram.png", dpi=220)
    plt.close(fig)


def plot_fig2_multibucket(exp_dir: Path, fig_dir: Path) -> None:
    b4 = _load_json(exp_dir / "blockB" / "blockB_mjw41.json")
    b3 = _load_json(exp_dir / "blockB" / "blockB_mjw39.json")
    if not b4 and not b3:
        return
    cells = [
        ("B1_single_homo_upper", "Homo Upper\n(1024 Rough)"),
        ("B2_padding_superset", "Padding\nSuperset"),
        ("B3_bucketed_single_stream", "Bucketed\n1-Stream"),
        ("B4_bucketed_multi_stream", "Bucketed\nMulti-Stream"),
        ("B5_mps_3proc", "3-Proc\nConcurrent"),
    ]
    x = np.arange(len(cells))
    w = 0.36
    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=220)
    if b4:
        vals4 = [b4.get(k, {}).get("env_ctrl_fps", 0) / 1000.0 for k, _ in cells]
        bars4 = ax.bar(x - w / 2, vals4, w, label="Lagrange v1.4 (MJWarp 4.1.0)", color="#1f77b4")
        for b, v in zip(bars4, vals4):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}k", ha="center", va="bottom", fontsize=8)
    if b3:
        vals3 = [b3.get(k, {}).get("env_ctrl_fps", 0) / 1000.0 for k, _ in cells]
        bars3 = ax.bar(x + w / 2, vals3, w, label="Lagrange v1.4 (MJWarp 3.9.0.1)", color="#2ca02c")
        for b, v in zip(bars3, vals3):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}k", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in cells])
    ax.set_ylabel("Env Control Throughput (kFPS)")
    ax.set_title("5-Cell Heterogeneous Multi-Bucket Attribution (G1 29-DoF, 512:256:256)", fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_multibucket_attribution.png", dpi=220)
    plt.close(fig)


def plot_fig3_meta_curriculum(exp_dir: Path, fig_dir: Path) -> None:
    c3 = _load_json(exp_dir / "blockC" / "c3_meta_vs_curriculum.json")
    if not c3:
        return
    colors = {
        "Uniform": "#7f7f7f",
        "Terrain_Curriculum": "#ff7f0e",
        "Meta_v14_Full": "#1f77b4",
        "Meta_v14_NoAnchor": "#d62728",
        "Meta_v14_LooseKL": "#e377c2",
        "Meta_v14_WithBootstrap": "#9467bd",
        "Meta_v13_Full": "#1f77b4",
        "Meta_v13_NoAnchor": "#d62728",
        "Meta_v13_WithBootstrap": "#9467bd",
    }
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=220)
    for arm, seed_dict in c3.items():
        if not seed_dict:
            continue
        curves = [v["curve"] for v in seed_dict.values() if "curve" in v]
        if not curves:
            continue
        iters = [pt["iter"] for pt in curves[0]]
        for ax_i, key, title in [(0, "flat", "FLAT Return (Forgetting Check)"), (1, "id", "Hold-Out ID Return"), (2, "hard", "Hold-Out HARD Return")]:
            mat = np.array([[pt[key]["mean_return"] for pt in c] for c in curves], dtype=np.float32)
            mean = mat.mean(axis=0)
            std = mat.std(axis=0)
            col = colors.get(arm, "#333333")
            axes[ax_i].plot(iters, mean, "o-", color=col, linewidth=2.0, label=arm)
            axes[ax_i].fill_between(iters, mean - std, mean + std, color=col, alpha=0.15)
            axes[ax_i].set_title(title, fontsize=10, fontweight="bold")
            axes[ax_i].set_xlabel("PPO Iteration")
            axes[ax_i].set_ylabel("Mean Return")
            axes[ax_i].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_meta_forgetting_vs_curriculum.png", dpi=220)
    plt.close(fig)


def plot_fig4_go1_dual_judge(exp_dir: Path, fig_dir: Path) -> None:
    j_cpu = _load_json(exp_dir / "blockC" / "c1_judge_cpu_mj41.json")
    j_gen = _load_json(exp_dir / "blockC" / "c1_judge_genesis.json")
    if not j_cpu:
        return
    # Group by stack prefix (everything before _go1_seed)
    groups: Dict[str, List[str]] = {}
    for k in j_cpu:
        g = k.split("_go1_seed")[0]
        groups.setdefault(g, []).append(k)

    names = list(groups.keys())
    x = np.arange(len(names))
    w = 0.2
    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=220)
    cpu_nom = [np.mean([j_cpu[k]["cpu_mj41_500hz_nominal"]["alive_pct"] for k in groups[g]]) for g in names]
    cpu_ood = [np.mean([j_cpu[k]["cpu_mj41_500hz_ood"]["alive_pct"] for k in groups[g]]) for g in names]
    ax.bar(x - 1.5 * w, cpu_nom, w, label="Judge 1 (CPU MJ4.1 500Hz) Nominal", color="#1f77b4")
    ax.bar(x - 0.5 * w, cpu_ood, w, label="Judge 1 (CPU MJ4.1 500Hz) OOD", color="#aec7e8")
    if j_gen:
        gen_nom = [np.mean([j_gen[k]["nominal"]["alive_pct"] for k in groups[g] if k in j_gen]) for g in names]
        gen_ood = [np.mean([j_gen[k]["ood_delay_push"]["alive_pct"] for k in groups[g] if k in j_gen]) for g in names]
        ax.bar(x + 0.5 * w, gen_nom, w, label="Judge 2 (Genesis 1.4.5) Nominal", color="#2ca02c")
        ax.bar(x + 1.5 * w, gen_ood, w, label="Judge 2 (Genesis 1.4.5) OOD", color="#98df8a")

    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Blind Eval Survival Rate (%)")
    ax.set_title("Cross-Simulator Dual-Judge Blind Sim2Sim Evaluation (Go1 12-DoF, 3 Seeds)", fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_dual_judge_sim2sim.png", dpi=220)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--exp-dir", required=True)
    args = p.parse_args()
    exp_dir = Path(args.exp_dir)
    fig_dir = exp_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_fig1_scaling(exp_dir, fig_dir)
    plot_fig2_multibucket(exp_dir, fig_dir)
    plot_fig3_meta_curriculum(exp_dir, fig_dir)
    plot_fig4_go1_dual_judge(exp_dir, fig_dir)
    print("FIGURES GENERATED IN:", fig_dir)


if __name__ == "__main__":
    main()
