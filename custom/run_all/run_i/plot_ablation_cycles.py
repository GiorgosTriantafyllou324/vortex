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
    (1, 6, "Vortex Baseline"),
    (5, 10, "DSTC-like"),
    (2, 7, "HW Step Management"),
    (3, 8, "Direct SMEM accesses"),
    (4, 9, "32x32 output tiles"),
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
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    dense_bars = ax.bar([i - width / 2 for i in positions], dense, width,
                        color="#376b8c", label="Dense")
    sparse_bars = ax.bar([i + width / 2 for i in positions], sparse, width,
                         color="#b96c37", label="Sparse (50% for A/B)")
    for bars, values in ((dense_bars, dense), (sparse_bars, sparse)):
        ax.bar_label(bars, labels=[f"{value:.2f}×" for value in values], padding=5, fontsize=9)
    ax.set_xticks(positions, [label for _, _, label in RUN_PAIRS])
    ax.set_ylabel("Speedup (X)")
    ax.set_ylim(0, max(dense + sparse) * 1.15)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)
    if any(manual for _, manual in dense_stats + sparse_stats):
        ax.set_xlabel("Includes manually set cycle counts")
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}×"))
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(STATS_DIR / "ablation_total_cycles.png", dpi=180)
    fig.savefig(STATS_DIR / "ablation_total_cycles.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
