#!/usr/bin/env python3
"""
Generate 3 razor-sharp, publication/systems-paper benchmark charts (Dark #0d1117 & Light #ffffff,
300 DPI PNG) for MiniCPM5-15B-A2.5B on NVIDIA Jetson Orin Nano Super (8 GB).

Design language: Zero rounded corners, zero outer cards, zero glow/slop.
Pure canvas, sharp 90-degree geometry, hairline editorial rules, DIN-style sans + monospace numbers.

All values strictly sourced from benchmarks/EXPERIMENT_LOG.md and benchmarks/results/*.json.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


THEMES = {
    "dark": {
        "bg": "#0d1117",
        "title": "#f0f6fc",
        "subtitle": "#8b949e",
        "text": "#c9d1d9",
        "muted": "#7d8590",
        "grid": "#21262d",
        "axis": "#484f58",
        "rule": "#30363d",
        # Disciplined technical palette
        "base_q4": "#484f58",
        "base_q4_edge": "#6e7681",
        "base_q8": "#6e7681",
        "wsp_rev": "#484f58",
        "rlvr": "#d29922",
        "fast_ee": "#39c5cf",
        "hero": "#2f81f7",
        "hero_text": "#58a6ff",
        "kv_bar": "#58a6ff",
        "kv_bar_base": "#484f58",
        "pp_line": "#f0883e",
        "ram_limit": "#f85149",
        "ram_safe": "#d29922",
        "tag_bg": "#161b22",
        "accent_bar": "#2f81f7",
        "gain_text": "#3fb950",
    },
    "light": {
        "bg": "#ffffff",
        "title": "#111827",
        "subtitle": "#4b5563",
        "text": "#1f2937",
        "muted": "#6b7280",
        "grid": "#e5e7eb",
        "axis": "#374151",
        "rule": "#d1d5db",
        # Disciplined technical palette
        "base_q4": "#cbd5e1",
        "base_q4_edge": "#94a3b8",
        "base_q8": "#64748b",
        "wsp_rev": "#9ca3af",
        "rlvr": "#b45309",
        "fast_ee": "#0f766e",
        "hero": "#1d4ed8",
        "hero_text": "#1d4ed8",
        "kv_bar": "#1d4ed8",
        "kv_bar_base": "#cbd5e1",
        "pp_line": "#c2410c",
        "ram_limit": "#dc2626",
        "ram_safe": "#b45309",
        "tag_bg": "#ffffff",
        "accent_bar": "#1d4ed8",
        "gain_text": "#15803d",
    },
}

FONT_SANS = ["Arial", "Segoe UI", "DejaVu Sans"]
FONT_MONO = "monospace"


def setup_rc(t: dict):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": FONT_SANS,
        "axes.unicode_minus": False,
        "figure.facecolor": t["bg"],
        "axes.facecolor": t["bg"],
        "savefig.facecolor": t["bg"],
        "text.color": t["text"],
        "xtick.direction": "out",
        "ytick.direction": "out",
    })


def draw_editorial_header(fig, t: dict, kicker: str, title: str, subtitle: str, footer_left: str):
    # Thin full-width structural top rule + sharp left accent bar (Financial Times / NeurIPS style)
    fig.add_artist(Line2D([0.04, 0.96], [0.955, 0.955], transform=fig.transFigure, color=t["rule"], lw=0.8))
    fig.add_artist(Line2D([0.04, 0.14], [0.955, 0.955], transform=fig.transFigure, color=t["accent_bar"], lw=3.0))

    fig.text(0.04, 0.935, kicker.upper(), fontsize=8.0, fontweight="bold", fontfamily=FONT_MONO,
             color=t["hero_text"], ha="left", va="top")
    fig.text(0.04, 0.903, title, fontsize=15.5, fontweight="bold", color=t["title"], ha="left", va="top")
    fig.text(0.04, 0.854, subtitle, fontsize=9.2, color=t["subtitle"], ha="left", va="top")

    # Crisp bottom divider + minimal technical footer
    fig.add_artist(Line2D([0.04, 0.96], [0.068, 0.068], transform=fig.transFigure, color=t["rule"], lw=0.7))
    fig.text(0.04, 0.032, footer_left, fontsize=7.8, color=t["muted"], ha="left", va="center")
    fig.text(0.96, 0.032, "MINICPM5-15B-A2.5B  |  JETSON ORIN NANO SUPER (8 GB)",
             fontsize=7.6, fontfamily=FONT_MONO, color=t["muted"], ha="right", va="center")


# =============================================================================
# CHART 1: 42-Task Quality Breakdown (Sharp 90-deg Grouped Bars)
# =============================================================================
def render_accuracy(theme_name: str, out_path: Path) -> None:
    t = THEMES[theme_name]
    setup_rc(t)
    fig = plt.figure(figsize=(11.2, 5.7), dpi=300)
    draw_editorial_header(
        fig, t,
        "BENCHMARK 01  /  DETERMINISTIC 42-TASK SUITE (TEMP=0.0, MAX_TOKENS=1024)",
        "42-Task Quality Breakdown: Base 28L Q4_K_M vs. 34L Looped Stack",
        "Exact pass rate (%) across Math, Unit-Tested Python, Repeat Curse, and Grounded Abstention — zero base GGUF mutation.",
        "*All looped runs recorded 0 actual hallucinations (11/12 = 1 timeout on hallu_09) and 0.0% Repeat Curse cycles."
    )

    ax = fig.add_axes([0.075, 0.170, 0.885, 0.560])

    categories = ["Overall\n(n = 42)", "Math\n(n = 12)", "Python Code\n(n = 10)", "Repeat Curse\n(n = 8)", "Hallucination*\n(n = 12)"]
    x = np.arange(len(categories))
    bw = 0.19

    series = [
        ("Stock 4-Bit Q4_K_M (28-Layer)",               [81.0, 83.3, 40.0, 100.0, 100.0], t["base_q4"], t["base_q4_edge"], None, False),
        ("Looped 34-Layer (Apache-2.0, unbudgeted)",    [88.1, 100.0, 60.0, 100.0, 91.7], t["fast_ee"], t["fast_ee"],      None, False),
        ("Looped 34-Layer + FP16 Overlay (unbudgeted)", [85.7, 91.7, 50.0, 100.0, 100.0], t["rlvr"],    t["rlvr"],         None, False),
        ("Looped 34-Layer + FP16 Overlay (700 cap)",    [97.6, 100.0, 100.0, 87.5, 100.0],t["hero"],    t["hero"],         None, True),
    ]

    ax.grid(True, axis="y", linestyle="-", linewidth=0.55, color=t["grid"], zorder=0)
    ax.set_axisbelow(True)

    offsets = [-1.5 * bw, -0.5 * bw, 0.5 * bw, 1.5 * bw]
    handles = []
    for (label, vals, fc, ec, hatch, is_hero), off in zip(series, offsets):
        ax.bar(
            x + off, vals, width=bw * 0.88,
            color=fc, edgecolor=ec, linewidth=0.9 if not is_hero else 1.1,
            hatch=hatch, zorder=4 if is_hero else 3,
        )
        handles.append(Patch(facecolor=fc, edgecolor=ec, linewidth=0.9, label=label))
        for xi, v in zip(x, vals):
            lbl = f"{v:.0f}" if v in (40.0, 50.0, 60.0, 100.0) else f"{v:.1f}"
            ax.text(
                xi + off, v + 1.5, lbl,
                ha="center", va="bottom",
                fontfamily=FONT_MONO,
                fontsize=8.2 if is_hero else 7.4,
                fontweight="bold" if is_hero else "normal",
                color=t["hero_text"] if is_hero else t["muted"],
                zorder=6,
            )

    # Sharp unboxed editorial delta annotations (no bubbly rounded pills!)
    deltas = [
        (0, 97.6, "+16.6 pp", "41/42"),
        (1, 100.0, "+16.7 pp", "12/12"),
        (2, 100.0, "+60.0 pp", "10/10"),
    ]
    for ci, top_v, dtxt, frac in deltas:
        bx = ci + offsets[3]
        ax.text(
            bx, top_v + 8.0, f"{dtxt} ({frac})",
            ha="center", va="bottom",
            fontfamily=FONT_MONO, fontsize=7.9, fontweight="bold",
            color=t["gain_text"],
            bbox=dict(boxstyle="square,pad=0.22", facecolor=t["tag_bg"], edgecolor=t["gain_text"], lw=0.8),
            zorder=7,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=9.4, fontweight="bold", color=t["text"])
    ax.set_ylim(0, 120)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%", "100%"], fontfamily=FONT_MONO, fontsize=8.6, color=t["muted"])
    ax.set_xlim(-0.55, len(categories) - 0.45)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(t["axis"])
    ax.spines["left"].set_linewidth(0.85)
    ax.spines["bottom"].set_color(t["axis"])
    ax.spines["bottom"].set_linewidth(1.0)
    ax.tick_params(axis="x", length=0, pad=8)
    ax.tick_params(axis="y", length=4, width=0.8, colors=t["axis"])
    for lbl in ax.get_yticklabels():
        lbl.set_color(t["muted"])

    # Left-aligned sharp square legend directly under subtitle
    ax.legend(
        handles=handles, loc="lower left", bbox_to_anchor=(-0.038, 1.045),
        ncol=2, frameon=False, fontsize=8.0, handlelength=0.95, handleheight=0.95,
        columnspacing=1.5, labelcolor=t["text"]
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor=t["bg"], edgecolor="none")
    plt.close(fig)
    print(f"Saved {out_path.name} ({out_path.stat().st_size / 1024:.1f} KB)")


# =============================================================================
# CHART 2: Decode Speed vs. Reasoning Accuracy (Sharp Pareto Scatter)
# =============================================================================
def render_pareto(theme_name: str, out_path: Path) -> None:
    t = THEMES[theme_name]
    setup_rc(t)
    fig = plt.figure(figsize=(11.2, 5.7), dpi=300)
    draw_editorial_header(
        fig, t,
        "BENCHMARK 02  /  THROUGHPUT–ACCURACY PARETO FRONTIER (MAXN_SUPER 25W)",
        "Decode Speed vs. Reasoning Accuracy on 8 GB Jetson",
        "42-task deterministic accuracy (%) vs. mean decode throughput (tok/s) — 2.7× to 3.7× faster than 8-bit Q8_0.",
        "†Stock 8-bit Q8_0 (28L): 16-task subset (6.3% loops). Unpatched engine failed on Jetson CUDA prior to zero-copy port."
    )

    ax = fig.add_axes([0.085, 0.175, 0.870, 0.625])
    ax.grid(True, linestyle="-", linewidth=0.55, color=t["grid"], zorder=0)
    ax.set_axisbelow(True)

    # First CUDA port vertical reference line
    ax.axvline(5.97, color=t["muted"], linestyle="--", linewidth=0.9, alpha=0.75, zorder=1)
    ax.text(5.82, 72.1, "INITIAL CUDA PORT\n5.97 tok/s",
            fontfamily=FONT_MONO, fontsize=7.4, color=t["muted"], ha="right", va="bottom")

    # Crisp engine speedup dimension line (engineering blueprint style!)
    ax.annotate(
        "", xy=(13.38, 73.1), xytext=(5.97, 73.1),
        arrowprops=dict(arrowstyle="|-|,widthA=0.35,widthB=0.35", color=t["axis"], lw=1.0), zorder=2
    )
    ax.text(9.67, 73.55, "+76% to +124% engine speedup (Zero-Copy + O_DIRECT + io_uring)",
            fontfamily=FONT_MONO, fontsize=7.5, color=t["text"], ha="center", va="bottom", zorder=3)

    # Sharp dashed Pareto frontier line
    ax.plot([9.78, 10.48, 13.38], [97.6, 88.1, 81.0], linestyle="--", linewidth=1.2, color=t["hero_text"], alpha=0.65, zorder=2)

    # Sharp geometric markers
    pts = [
        # (x, y, fc, ec, marker, sz, text, dx, dy, ha, va, is_muted)
        (3.64,  75.0, t["base_q8"], t["base_q8"], "s", 64,  "Stock 8-Bit Q8_0 (28L)\n3.64 t/s  |  75.0%†  |  6.3% loops",  0.30,  1.2, "left",  "bottom", False),
        (11.67, 78.6, t["bg"],      t["wsp_rev"], "X", 68,  "4-Bit + Outlier Damping (reverted)\n11.67 t/s  |  78.6%  |  2.4% loops", 0.30, -0.6, "left",  "top",    True),
        (13.38, 81.0, t["base_q4"], t["axis"],    "s", 80,  "Stock 4-Bit Q4_K_M (28L)\n13.38 t/s (15.9 pk)  |  81.0%",   0.25,  0.3, "left",  "center", False),
        (10.91, 83.3, t["fast_ee"], t["fast_ee"], "^", 86,  "Looped Dynamic Early-Exit (60% skip)\n10.91 t/s (13.3 pk)  |  83.3%", -0.35, -0.3, "right", "top", False),
        (9.75,  85.7, t["rlvr"],    t["rlvr"],    "D", 72,  "Looped + FP16 Overlay (unbudgeted)\n9.75 t/s  |  85.7% (36/42)", -0.38,  0.1, "right", "center", False),
        (10.48, 88.1, t["fast_ee"], t["axis"],    "o", 84,  "Looped Apache-2.0 (unbudgeted)\n10.48 t/s  |  88.1% (37/42)",  0.32,  0.6, "left",  "bottom", False),
    ]
    for px_v, py_v, fc, ec, mk, sz, lbl, dx, dy, ha, va, muted in pts:
        ax.scatter([px_v], [py_v], facecolor=fc, edgecolor=ec, marker=mk, s=sz, linewidths=1.3, zorder=5)
        ax.text(px_v + dx, py_v + dy, lbl, fontsize=7.6, fontfamily=FONT_MONO,
                color=t["muted"] if muted else t["text"], ha=ha, va=va, zorder=6)

    # Recommended point: Looped 34L + FP16 Overlay + 700-token cap (97.6%, 0% loops, 9.78 tok/s)
    ax.scatter([9.78], [97.6], facecolor=t["hero"], edgecolor=t["title"], marker="s", s=140, linewidths=1.5, zorder=7)
    ax.text(
        9.35, 97.6,
        "Looped 34-Layer + FP16 Overlay (700 cap)\n97.6% (41/42: 12/12 Math, 10/10 Code)  |  9.78 t/s  |  0.0% loops",
        fontsize=7.9, fontweight="bold", fontfamily=FONT_MONO,
        color=t["hero_text"], ha="right", va="center", zorder=8
    )

    # Sharp square callout + crisp thin arrow from Base Q4 -> Hero
    ax.annotate(
        "+16.6 pp accuracy\n(-87.5% errors: 8 -> 1)",
        xy=(10.05, 97.4), xytext=(13.60, 93.8),
        fontsize=7.9, fontweight="bold", fontfamily=FONT_MONO, color=t["gain_text"],
        ha="center", va="center",
        bbox=dict(boxstyle="square,pad=0.30", facecolor=t["tag_bg"], edgecolor=t["gain_text"], lw=0.95),
        arrowprops=dict(arrowstyle="-|>", color=t["gain_text"], lw=1.2, connectionstyle="arc3,rad=0.14"),
        zorder=7,
    )

    # Subtle directional label in top-right (sharp vector arrow)
    ax.text(15.20, 100.3, "FASTER + SMARTER", fontsize=7.6, fontweight="bold", fontfamily=FONT_MONO,
            color=t["muted"], ha="right", va="center")
    ax.annotate("", xy=(15.80, 101.2), xytext=(15.32, 99.8),
                arrowprops=dict(arrowstyle="-|>", color=t["muted"], lw=1.2), zorder=4)

    ax.set_xlim(2.4, 16.2)
    ax.set_ylim(71.2, 102.2)
    ax.set_xlabel("Mean Decode Throughput (tokens / sec)", fontsize=9.4, fontweight="bold", color=t["text"], labelpad=8)
    ax.set_ylabel("42-Task Accuracy (%)", fontsize=9.4, fontweight="bold", color=t["text"], labelpad=8)
    ax.tick_params(labelsize=8.6, length=4, width=0.8, colors=t["axis"])
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontfamily(FONT_MONO)
        lbl.set_color(t["muted"])

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(t["axis"])
    ax.spines["left"].set_linewidth(0.85)
    ax.spines["bottom"].set_color(t["axis"])
    ax.spines["bottom"].set_linewidth(1.0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor=t["bg"], edgecolor="none")
    plt.close(fig)
    print(f"Saved {out_path.name} ({out_path.stat().st_size / 1024:.1f} KB)")


# =============================================================================
# CHART 3: 512K Context Scaling on 8 GB RAM (Clean 2-Row SOSP/MLSys Figure)
# =============================================================================
def render_context_512k(theme_name: str, out_path: Path) -> None:
    t = THEMES[theme_name]
    setup_rc(t)
    fig = plt.figure(figsize=(11.2, 6.4), dpi=300)
    draw_editorial_header(
        fig, t,
        "BENCHMARK 03  /  TWO-TIER KV COMPRESSION (--kvq) + NVME O_DIRECT TIER 2",
        "512K Context Scaling on 8 GB Jetson: Flat RAM, 8.77 GiB NVMe KV",
        "Shared GiB scale shows NVMe KV surpassing total 7.44 GiB board RAM while peak unified RAM stays flat (<= 7.09 GiB, 0 OOM).",
        "NIAH: 3-needle recall (10%/50%/90%). *128K: 3/3 needle cores. 512K snapshot: 310 ms save / 2.81s cold reload."
    )

    ctx_labels = ["4K\n(Base)", "10K", "32K", "128K", "256K", "512K"]
    cx = np.arange(len(ctx_labels))
    ram_gib  = np.array([6.69, 6.66, 6.55, 6.71, 6.88, 7.09])
    nvme_gib = np.array([0.00, 0.18, 0.56, 2.25, 4.50, 8.77])

    # --- TOP SUBPLOT: Memory Footprint (Unified RAM vs NVMe KV on ONE shared GiB axis) ---
    ax_top = fig.add_axes([0.085, 0.435, 0.875, 0.325])
    ax_top.grid(True, axis="y", linestyle="-", linewidth=0.55, color=t["grid"], zorder=0)
    ax_top.set_axisbelow(True)

    # Shaded subtle danger zone above 7.44 GiB hardware RAM limit
    ax_top.axhspan(7.44, 10.2, color=t["ram_limit"], alpha=0.06 if theme_name == "dark" else 0.05, zorder=1)
    ax_top.axhline(7.44, color=t["ram_limit"], linestyle="--", linewidth=1.15, zorder=2)
    ax_top.text(0.02, 7.62, "7.44 GiB JETSON HARDWARE RAM LIMIT  (KV exceeds board RAM past ~430K)",
                fontfamily=FONT_MONO, fontsize=7.4, fontweight="bold", color=t["ram_limit"], ha="left", va="bottom")

    # Series A: NVMe Tier-2 KV (bars rising cleanly past the 7.44 GiB RAM wall!)
    nvme_col = t["fast_ee"]
    ax_top.bar(cx, nvme_gib, width=0.40, color=nvme_col, alpha=0.30 if theme_name == "dark" else 0.25,
               edgecolor=nvme_col, linewidth=1.1, zorder=3, label="NVMe O_DIRECT KV Tier 2 (GiB)")

    # Series B: Peak Unified RAM (crisp horizontal-flat solid line staying strictly under 7.44 GiB)
    ax_top.plot(cx, ram_gib, color=t["hero_text"], marker="s", markersize=6.2, linewidth=2.2,
                markerfacecolor=t["hero"], markeredgecolor=t["title"], markeredgewidth=0.9,
                zorder=5, label="Peak Unified RAM (GiB, 0 OOM / 0 Swap Δ)")

    # Clean direct unboxed monospace labels (zero overlap!)
    for i, (rv, nv) in enumerate(zip(ram_gib, nvme_gib)):
        ax_top.text(i, rv - 0.56, f"{rv:.2f}G",
                    ha="center", va="top", fontfamily=FONT_MONO, fontsize=8.0,
                    fontweight="bold", color=t["hero_text"], zorder=6)
        if nv > 0:
            lbl = f"NVMe {nv:.2f}G" if i == 5 else f"{nv:.2f}G"
            ax_top.text(i, nv + 0.24, lbl,
                        ha="center", va="bottom", fontfamily=FONT_MONO,
                        fontsize=8.0 if i >= 3 else 7.6,
                        fontweight="bold" if i >= 3 else "normal",
                        color=nvme_col, zorder=6)

    ax_top.set_ylim(0, 10.0)
    ax_top.set_yticks([0, 2, 4, 6, 8, 10])
    ax_top.set_yticklabels(["0", "2", "4", "6", "8", "10 GiB"], fontfamily=FONT_MONO, fontsize=8.2, color=t["muted"])
    ax_top.set_ylabel("Memory (GiB)", fontsize=9.0, fontweight="bold", color=t["text"], labelpad=6)
    ax_top.set_xlim(-0.55, 5.55)
    ax_top.set_xticks(cx)
    ax_top.set_xticklabels([])
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_top.spines["left"].set_color(t["axis"])
    ax_top.spines["left"].set_linewidth(0.85)
    ax_top.spines["bottom"].set_color(t["axis"])
    ax_top.spines["bottom"].set_linewidth(0.85)
    ax_top.tick_params(axis="x", length=0)
    ax_top.tick_params(axis="y", length=4, width=0.8, colors=t["axis"])
    for lbl in ax_top.get_yticklabels():
        lbl.set_color(t["muted"])

    ax_top.legend(
        loc="lower left", bbox_to_anchor=(-0.01, 1.03),
        ncol=2, frameon=False, fontsize=8.2, handlelength=1.4, columnspacing=1.8,
        labelcolor=t["text"]
    )

    # --- BOTTOM SUBPLOT: Prefill Throughput (tok/s) + NIAH & Snapshot Reload ---
    ax_bot = fig.add_axes([0.085, 0.140, 0.875, 0.235])
    ax_bot.grid(True, axis="y", linestyle="-", linewidth=0.55, color=t["grid"], zorder=0)
    ax_bot.set_axisbelow(True)

    pp_vals = [0.0, 144.6, 126.6, 82.4, 55.6, 34.2]
    pp_notes = [
        "Base limit\n(no --kvq)",
        "NIAH 6/6\n76ms reload",
        "NIAH 3/3\nexact (34L)",
        "NIAH 3/3*\nmatched 34L",
        "NIAH 1/3\n(late 90%)",
        "2.81s reload\n(5,320×)",
    ]

    for i, (pv, note) in enumerate(zip(pp_vals, pp_notes)):
        if i > 0:
            ax_bot.bar(i, pv, width=0.40, color=t["pp_line"], edgecolor=t["pp_line"], linewidth=0.8, zorder=3)
            ax_bot.text(i, pv + 4.5, f"{pv:.1f} t/s" if i == 2 else f"{pv:.0f} t/s",
                        ha="center", va="bottom", fontfamily=FONT_MONO, fontsize=8.2,
                        fontweight="bold", color=t["pp_line"], zorder=5)
            note_col = t["gain_text"] if i in (1, 2, 5) else t["muted"]
            ax_bot.text(i, pv + 21.0, note,
                        ha="center", va="bottom", fontfamily=FONT_MONO, fontsize=7.2,
                        fontweight="bold" if i == 5 else "normal", color=note_col, zorder=5)
        else:
            ax_bot.text(0, 16.0, note, ha="center", va="bottom", fontfamily=FONT_MONO,
                        fontsize=7.4, color=t["muted"], zorder=5)

    ax_bot.set_xticks(cx)
    ax_bot.set_xticklabels(ctx_labels, fontsize=9.0, fontweight="bold", color=t["text"])
    ax_bot.set_ylim(0, 198)
    ax_bot.set_yticks([0, 50, 100, 150])
    ax_bot.set_yticklabels(["0", "50", "100", "150"], fontfamily=FONT_MONO, fontsize=8.2, color=t["muted"])
    ax_bot.set_ylabel("Prefill (tok/s)", fontsize=9.0, fontweight="bold", color=t["pp_line"], labelpad=6)
    ax_bot.set_xlim(-0.55, 5.55)
    ax_bot.spines["top"].set_visible(False)
    ax_bot.spines["right"].set_visible(False)
    ax_bot.spines["left"].set_color(t["axis"])
    ax_bot.spines["left"].set_linewidth(0.85)
    ax_bot.spines["bottom"].set_color(t["axis"])
    ax_bot.spines["bottom"].set_linewidth(1.0)
    ax_bot.tick_params(axis="x", length=0, pad=6)
    ax_bot.tick_params(axis="y", length=4, width=0.8, colors=t["axis"])
    for lbl in ax_bot.get_yticklabels():
        lbl.set_color(t["muted"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor=t["bg"], edgecolor="none")
    plt.close(fig)
    print(f"Saved {out_path.name} ({out_path.stat().st_size / 1024:.1f} KB)")


# =============================================================================
# CHART 4: Cross-Architecture Edge Fleet Verification (Same Zero-Mutation Stack)
# =============================================================================
def render_fleet(theme_name: str, out_path: Path) -> None:
    t = THEMES[theme_name]
    setup_rc(t)
    fig = plt.figure(figsize=(11.6, 6.4), dpi=300)
    draw_editorial_header(
        fig, t,
        "BENCHMARK 04  /  CROSS-ARCHITECTURE PORTABILITY (ZERO RETRAINING, SAME ADAPTER + FP16 OVERLAY)",
        "Same 4-Bit Looped MiniCPM5-15B Stack Across Seven Hardware Targets",
        "Verified 42-task accuracy (%), single-stream decode speed (tok/s), and zero-loop stability across CUDA, Metal, and Vulkan.",
        "Identical unmodified 4-bit weights + Looped 34L adapter + 16 MiB FP16 overlay across all devices. *T4 reaches ~119 agg tok/s across 6 slots."
    )

    devices = [
        "Jetson Orin Nano Super\n(8 GB Unified CUDA)",
        "Apple iPhone 17 Pro Max\n(12 GB A19 Pro Metal 4)",
        "Apple MacBook Air M1\n(8 GB Unified Metal)",
        "AMD Ryzen 5 3400GE\n(Vega 11 16 GB Vulkan)",
        "NVIDIA RTX 3060 Ti\n(8 GB CUDA + 64 GB RAM)",
        "NVIDIA Tesla T4*\n(16 GB VRAM CUDA)",
        "NVIDIA RTX 3090 Ti\n(24 GB VRAM CUDA)",
    ]
    scores = [97.6, 97.6, 97.6, 100.0, 95.2, 100.0, 100.0]
    fracs  = [
        "41-42/42 | 0% loops",
        "41/42 | 0% loops",
        "41/42 | 0 swap",
        "42/42 | 0% loops",
        "40/42 | 74/100 unseen",
        "42/42 | 74/100 unseen",
        "42/42 | 74/100 unseen",
    ]
    speeds = [9.78, 7.94, 5.26, 9.64, 44.8, 53.6, 155.0]
    peaks  = [
        "9.8 t/s",
        "7.9 t/s (10.6 pk)",
        "5.3 t/s (5.8 pk)",
        "9.6 t/s (10.8 pk)",
        "44.8 t/s",
        "53.6 t/s (119 agg*)",
        "155+ t/s",
    ]
    colors = [t["hero"], t["fast_ee"], t["fast_ee"], t["pp_line"], t["rlvr"], t["hero"], t["hero"]]

    y = np.arange(len(devices))[::-1]

    # Left subplot: Accuracy (%)
    ax_l = fig.add_axes([0.230, 0.135, 0.425, 0.670])
    ax_l.grid(True, axis="x", linestyle="-", linewidth=0.55, color=t["grid"], zorder=0)
    ax_l.set_axisbelow(True)
    ax_l.barh(y, scores, height=0.56, color=colors, edgecolor=t["axis"], linewidth=0.8, zorder=3)
    for yi, sc, fr in zip(y, scores, fracs):
        ax_l.text(sc + 1.5, yi, f"{sc:.1f}% ({fr})", va="center", ha="left",
                  fontfamily=FONT_MONO, fontsize=7.3, fontweight="bold", color=t["text"], zorder=5)
    ax_l.set_yticks(y)
    ax_l.set_yticklabels(devices, fontsize=8.3, fontweight="bold", color=t["text"])
    ax_l.set_xlim(0, 168)
    ax_l.set_xticks([0, 25, 50, 75, 100])
    ax_l.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontfamily=FONT_MONO, fontsize=8.0, color=t["muted"])
    ax_l.set_xlabel("42-Task Pass Rate (%)", fontsize=9.0, fontweight="bold", color=t["text"], labelpad=6)
    ax_l.spines["top"].set_visible(False)
    ax_l.spines["right"].set_visible(False)
    ax_l.spines["left"].set_color(t["axis"])
    ax_l.spines["bottom"].set_color(t["axis"])
    ax_l.tick_params(axis="y", length=0, pad=8)

    # Right subplot: Decode Throughput (tok/s)
    ax_r = fig.add_axes([0.685, 0.135, 0.275, 0.670])
    ax_r.grid(True, axis="x", linestyle="-", linewidth=0.55, color=t["grid"], zorder=0)
    ax_r.set_axisbelow(True)
    ax_r.barh(y, speeds, height=0.56, color=colors, alpha=0.82, edgecolor=t["axis"], linewidth=0.8, zorder=3)
    for yi, sp, pk in zip(y, speeds, peaks):
        ax_r.text(sp + 3.0, yi, pk, va="center", ha="left",
                  fontfamily=FONT_MONO, fontsize=7.3, fontweight="bold", color=t["text"], zorder=5)
    ax_r.set_yticks(y)
    ax_r.set_yticklabels([])
    ax_r.set_xlim(0, 215)
    ax_r.set_xticks([0, 50, 100, 150])
    ax_r.set_xticklabels(["0", "50", "100", "150"], fontfamily=FONT_MONO, fontsize=8.0, color=t["muted"])
    ax_r.set_xlabel("Single-Stream Decode (tok/s)", fontsize=9.0, fontweight="bold", color=t["text"], labelpad=6)
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(False)
    ax_r.spines["left"].set_color(t["axis"])
    ax_r.spines["bottom"].set_color(t["axis"])
    ax_r.tick_params(axis="y", length=0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor=t["bg"], edgecolor="none")
    plt.close(fig)
    print(f"Saved {out_path.name} ({out_path.stat().st_size / 1024:.1f} KB)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate razor-sharp dual-theme Jetson MiniCPM5 benchmark charts")
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent.parent / "assets"))
    args = ap.parse_args()
    out = Path(args.out_dir)

    for theme in ("dark", "light"):
        render_accuracy(theme, out / f"accuracy_comparison_{theme}.png")
        render_pareto(theme, out / f"speed_vs_accuracy_{theme}.png")
        render_context_512k(theme, out / f"context_512k_scaling_{theme}.png")
        render_fleet(theme, out / f"fleet_cross_device_{theme}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
