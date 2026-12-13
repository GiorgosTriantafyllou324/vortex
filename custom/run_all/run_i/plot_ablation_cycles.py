#!/usr/bin/env python3
"""Plot kernel body speedup relative to run_i_1."""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

STATS_DIR = Path(__file__).resolve().parent
RUN_PAIRS = (
    (1, 6, "Vortex\nBaseline"),
    (5, 10, "DSTC-like"),
    (2, 7, "HW steps"),
    (3, 8, "SMEM +\nAsync"),
    (4, 9, "32x32\noutput\ntiles"),
)


def read_cycles(path):
    report = path.read_text()
    match = re.search(r"^Kernel body cycles: ([0-9]+)$", report, re.MULTILINE)
    if "PASS" not in report.splitlines() or match is None or int(match.group(1)) <= 0:
        raise ValueError(f"{path.name} must contain a PASS and a kernel body cycle count")
    return int(match.group(1)), "Kernel body cycles source: manual adjustment" in report.splitlines()


def main():
    dense_stats = [read_cycles(STATS_DIR / f"run_i_{i}.stat") for i, _, _ in RUN_PAIRS]
    sparse_stats = [read_cycles(STATS_DIR / f"run_i_{i}.stat") for _, i, _ in RUN_PAIRS]
    baseline, _ = read_cycles(STATS_DIR / "run_i_1.stat")
    dense = [baseline / cycles for cycles, _ in dense_stats]
    sparse = [baseline / cycles for cycles, _ in sparse_stats]
    positions = range(len(RUN_PAIRS))
    width = 0.37
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"],
                         "font.size": 8, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.5, 2.45), layout="constrained")
    dense_bars = ax.bar([i - width / 2 for i in positions], dense, width,
                        color="#245777", edgecolor="#222222", linewidth=0.6, label="Dense")
    sparse_bars = ax.bar([i + width / 2 for i in positions], sparse, width,
                         color="#b7d2e1", edgecolor="#222222", linewidth=0.6,
                         label="Sparse (50% for A/B)")
    for bars, values in ((dense_bars, dense), (sparse_bars, sparse)):
        ax.bar_label(bars, labels=[f"{value:.2f}" for value in values], padding=2,
                     fontsize=7, rotation=90)
    ax.set_xticks(positions, [label for _, _, label in RUN_PAIRS])
    ax.set_ylabel("Speedup (×)", fontsize=9)
    ax.set_ylim(0, max(dense + sparse) * 1.23)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.025), ncol=2,
              fancybox=False, framealpha=1, edgecolor="#222222", handlelength=1)
    if any(manual for _, manual in dense_stats + sparse_stats):
        ax.set_xlabel("Includes manually set cycle counts")
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#999999", linestyle=":", linewidth=0.5, alpha=0.6)
    ax.spines[:].set_linewidth(0.7)
    ax.tick_params(width=0.7, length=3, pad=2)
    fig.savefig(STATS_DIR / "ablation_total_cycles.png", dpi=300)
    fig.savefig(STATS_DIR / "ablation_total_cycles.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
