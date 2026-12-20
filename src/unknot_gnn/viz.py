"""Dark-slate publication figures and animated unknotting GIF for unknot-gnn."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from unknot_gnn.knots import KNOT_ZOO, BraidKnot
from unknot_gnn.models import CrossingGNN, collate_braids
from unknot_gnn.search import best_first_unknot

BG = "#0d1117"
PANEL = "#161b22"
GRID_C = "#30363d"
TEXT = "#e6edf3"
MUTED = "#8b949e"
CYAN = "#58a6ff"
TEAL = "#3fb950"
AMBER = "#f0883e"
CORAL = "#f778ba"
PURPLE = "#bc8cff"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL,
            "axes.edgecolor": GRID_C,
            "axes.labelcolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": TEXT,
            "grid.color": GRID_C,
            "grid.alpha": 0.45,
            "legend.facecolor": PANEL,
            "legend.edgecolor": GRID_C,
            "font.size": 10,
            "savefig.facecolor": BG,
            "savefig.dpi": 160,
        }
    )


def _draw_braid(ax: plt.Axes, braid: BraidKnot, title: str = "", subtitle: str = "") -> None:
    """Render a crisp geometric braid diagram with true over/under crossing gaps."""
    ax.set_facecolor(PANEL)
    n = braid.n_strands
    c = braid.n_crossings
    palette = [CYAN, TEAL, AMBER, CORAL, PURPLE, "#79c0ff"]
    ys = np.arange(n, dtype=float)
    x_end = max(c + 1.0, 2.0)

    # Track strand colors through swaps.
    colors = [palette[i % len(palette)] for i in range(n)]
    # Draw initial stub
    for s in range(n):
        ax.plot([0.0, 0.5], [ys[s], ys[s]], color=colors[s], lw=2.8, solid_capstyle="round")

    for k, g in enumerate(braid.word):
        x0 = 0.5 + k
        x1 = x0 + 1.0
        xm = 0.5 * (x0 + x1)
        i = abs(g) - 1
        # Straight pass-through strands
        for s in range(n):
            if s != i and s != i + 1:
                ax.plot([x0, x1], [ys[s], ys[s]], color=colors[s], lw=2.8, solid_capstyle="round")
        c_lo, c_hi = colors[i], colors[i + 1]
        # Draw under-strand with gap at crossing midpoint, then continuous over-strand!
        t1 = np.linspace(0.0, 0.36, 12)
        t2 = np.linspace(0.64, 1.0, 12)
        tf = np.linspace(0.0, 1.0, 24)
        s_lo = 0.5 - 0.5 * np.cos(np.pi * tf)
        s1 = 0.5 - 0.5 * np.cos(np.pi * t1)
        s2 = 0.5 - 0.5 * np.cos(np.pi * t2)
        if g > 0:
            # Over: i -> i+1; Under: i+1 -> i
            ax.plot(x0 + t1, ys[i + 1] - s1, color=c_hi, lw=2.8, solid_capstyle="round", zorder=2)
            ax.plot(x0 + t2, ys[i + 1] - s2, color=c_hi, lw=2.8, solid_capstyle="round", zorder=2)
            ax.plot(x0 + tf, ys[i] + s_lo, color=c_lo, lw=3.2, solid_capstyle="round", zorder=4)
        else:
            # Over: i+1 -> i; Under: i -> i+1
            ax.plot(x0 + t1, ys[i] + s1, color=c_lo, lw=2.8, solid_capstyle="round", zorder=2)
            ax.plot(x0 + t2, ys[i] + s2, color=c_lo, lw=2.8, solid_capstyle="round", zorder=2)
            ax.plot(x0 + tf, ys[i + 1] - s_lo, color=c_hi, lw=3.2, solid_capstyle="round", zorder=4)
        colors[i], colors[i + 1] = c_hi, c_lo
        _ = xm

    for s in range(n):
        ax.plot([0.5 + c, x_end], [ys[s], ys[s]], color=colors[s], lw=2.8, solid_capstyle="round")

    ax.set_xlim(-0.1, x_end + 0.1)
    ax.set_ylim(-0.6, max(n - 0.4, 1.4))
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(GRID_C)
    if title:
        ax.set_title(title, fontsize=10.5, fontweight="bold", color=TEXT)
    if subtitle:
        ax.text(0.5, 0.04, subtitle, transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5, color=TEXT, bbox=dict(boxstyle="round,pad=0.2", facecolor=BG, alpha=0.8, edgecolor="none"))


def plot_classification_and_invariance(report: dict[str, Any], out_path: str | Path) -> None:
    """3-panel hero: ROC-AUC across ID/OOD splits, Reidemeister flip rate, and Unknotting Search."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.7))

    # Panel 1: ROC-AUC across ID, OOD crossings (12-17), OOD unseen knot types
    splits = [("id_test", "ID\n(4-11 cross)"), ("ood_crossings", "OOD Crossings\n(12-17 cross)"), ("ood_knot_types", "OOD Unseen\nKnot Types")]
    x = np.arange(len(splits))
    w = 0.20
    models = [
        ("shortcut_mlp", "Shortcut MLP", MUTED),
        ("vanilla_gnn", "Vanilla GNN", AMBER),
        ("r_gnn", "R-GNN (ours)", TEAL),
        ("alexander_oracle", "Alexander Oracle", CYAN),
    ]
    for m_i, (k, lbl, col) in enumerate(models):
        ys = [report["splits"][sp][k]["roc_auc"] for sp, _ in splits]
        axes[0].bar(x + (m_i - 1.5) * w, ys, w, color=col, label=lbl)
    axes[0].axhline(0.5, color=CORAL, ls="--", lw=1.1, alpha=0.7)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl in splits], fontsize=8.8)
    axes[0].set_ylim(0.35, 1.06)
    axes[0].set_ylabel("ROC-AUC")
    axes[0].set_title("Unknot Detection (Shortcut-Controlled)", fontweight="bold")
    axes[0].legend(fontsize=7.6, loc="lower left")
    axes[0].grid(True, axis="y", alpha=0.35)

    # Panel 2: Reidemeister prediction flip rate (lower = more topologically invariant!)
    flips_v = [report["splits"][sp]["vanilla_gnn"]["stability"]["flip_rate"] * 100.0 for sp, _ in splits]
    flips_r = [report["splits"][sp]["r_gnn"]["stability"]["flip_rate"] * 100.0 for sp, _ in splits]
    axes[1].bar(x - 0.18, flips_v, 0.34, color=AMBER, label="Vanilla GNN (no invariance loss)")
    axes[1].bar(x + 0.18, flips_r, 0.34, color=TEAL, label="R-GNN (contrastive R1/R2/R3)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([lbl for _, lbl in splits], fontsize=8.8)
    axes[1].set_ylim(0, 15.8)
    axes[1].set_ylabel("Label Flip Rate Under Equivalent Moves (%)")
    axes[1].set_title("Topological Stability (Lower Better)", fontweight="bold")
    axes[1].legend(fontsize=7.8, loc="upper left")
    axes[1].grid(True, axis="y", alpha=0.35)

    # Panel 3: Hard unknot search solve rate (30 scrambled hard unknots)
    sr_keys = [
        ("greedy_r1_r2", "Greedy\nR1/R2", MUTED),
        ("random_walk", "Random\nWalk", AMBER),
        ("best_first_crossings", "Best-First\nCrossings", CYAN),
        ("best_first_rgnn", "Best-First\nR-GNN (ours)", TEAL),
    ]
    xs = np.arange(len(sr_keys))
    vals = [report["search"][k]["solve_rate"] * 100.0 for k, _, _ in sr_keys]
    bars = axes[2].bar(xs, vals, width=0.58, color=[c for _, _, c in sr_keys])
    for bar, (k, _, _) in zip(bars, sr_keys, strict=True):
        med = report["search"][k]["median_expanded_solved"]
        txt = f"{bar.get_height():.0f}%"
        if np.isfinite(med):
            txt += f"\n(med {med:.0f})"
        axes[2].text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 2.0, txt, ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    axes[2].set_xticks(xs)
    axes[2].set_xticklabels([lbl for _, lbl, _ in sr_keys], fontsize=8.5)
    axes[2].set_ylim(0, 118)
    axes[2].set_ylabel("Hard Unknot Solve Rate (%)")
    axes[2].set_title("Unknotting Search (30 Hard Unknots)", fontweight="bold")
    axes[2].grid(True, axis="y", alpha=0.35)

    fig.suptitle(
        "unknot-gnn: Topological Generalization, Reidemeister Invariance, and Neural-Guided Unknotting",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_knot_gallery(report: dict[str, Any], out_path: str | Path) -> None:
    """Render classic braid closures (0_1, hard_unknot, 3_1, 4_1, 3_1#3_1, 3_1#-3_1) with scores."""
    _apply_style()
    items = ["0_1", "hard_unknot", "3_1", "4_1", "3_1#3_1", "3_1#-3_1"]
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 6.2))
    for ax, name in zip(axes.ravel(), items, strict=True):
        bk = KNOT_ZOO[name]
        pr = report["zoo_probes"].get(name, {})
        p_u = pr.get("r_gnn_p_unknot", float("nan"))
        ax_triv = pr.get("alex_trivial", False)
        sub = f"c={bk.n_crossings}, n={bk.n_strands} | R-GNN p(0_1)={p_u:.2f} | Alex==1: {ax_triv}"
        _draw_braid(ax, bk, title=name, subtitle=sub)
    fig.suptitle(
        "Canonical Braid Representatives (Granny 3_1#3_1 & Square 3_1#-3_1 Share Alexander Poly; Hard Unknot Traps Greedy R1/R2)",
        fontsize=11.8,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_unknotting_gif(ckpt_path: str | Path, out_path: str | Path) -> None:
    """Animate R-GNN-guided best-first search unraveling the 9-crossing hard_unknot to 1 crossing."""
    _apply_style()
    model = CrossingGNN(in_dim=7, d=96, n_layers=4, emb_dim=64)
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    model.eval()

    @torch.no_grad()
    def score_fn(cands: list[BraidKnot]) -> np.ndarray:
        bg = collate_braids(cands)
        logits, _ = model(bg)
        return torch.sigmoid(logits).numpy()

    res = best_first_unknot(KNOT_ZOO["hard_unknot"], max_expanded=400, score_fn=score_fn, gnn_weight=2.2)
    path = res.path if res.path else [KNOT_ZOO["hard_unknot"]]

    frames = []
    for step_i, bk in enumerate(path):
        p_u = float(score_fn([bk])[0])
        fig, ax = plt.subplots(figsize=(7.6, 3.6))
        _draw_braid(
            ax,
            bk,
            title=f"unknot-gnn | Step {step_i}/{len(path) - 1}: Unraveling Hard Unknot (9 -> 1 crossing)",
            subtitle=f"strands={bk.n_strands} | crossings={bk.n_crossings} | R-GNN p(unknot)={p_u:.3f}",
        )
        plt.tight_layout()
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        frames.append(Image.fromarray(rgba).convert("RGB"))
        plt.close(fig)

    frames.extend([frames[-1]] * 4)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out_path, save_all=True, append_images=frames[1:], duration=650, loop=0, optimize=True)


def generate_all_assets(
    report_json: str | Path = "results/benchmark.json",
    ckpt_path: str | Path = "artifacts/r_gnn.pt",
    assets_dir: str | Path = "assets",
) -> None:
    out = Path(assets_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = json.loads(Path(report_json).read_text())
    plot_classification_and_invariance(report, out / "benchmark_summary.png")
    plot_knot_gallery(report, out / "knot_gallery.png")
    plot_unknotting_gif(ckpt_path, out / "unknotting_demo.gif")
    print(f"[viz] saved all unknot-gnn assets -> {out}")
