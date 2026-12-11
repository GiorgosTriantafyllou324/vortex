#!/usr/bin/env python3
import csv
import os
import re
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch


STATS_DIR = Path(__file__).resolve().parent
KERNEL_BODY_RE = re.compile(r"^Kernel body cycles:\s*(\d+)", re.MULTILINE)
STATUS_RE = re.compile(r"^(PASS|FAIL)$", re.MULTILINE)

# run: (sparsity label, configured MUL count)
RUN_CONFIG = {
    1: ("Dense", 16), 2: ("50%", 16), 3: ("90%", 16),
    4: ("Dense", 32), 5: ("50%", 32), 6: ("90%", 32),
    7: ("Dense", 8),  8: ("50%", 8),  9: ("90%", 8),
}
SPARSITY_ORDER = ["Dense", "50%", "90%"]
MUL_ORDER = [8, 16, 32]
COLORS = {8: "#7a5ea8", 16: "#2f6f9f", 32: "#c7533b"}


def load_rows():
    rows = []
    for run, (sparsity, muls) in RUN_CONFIG.items():
        path = STATS_DIR / f"run_m_{run}.stat"
        status = "MISSING"
        cycles = None
        if path.exists():
            text = path.read_text()
            status_match = STATUS_RE.search(text)
            cycles_match = KERNEL_BODY_RE.search(text)
            status = status_match.group(1) if status_match else "UNKNOWN"
            if status == "PASS" and cycles_match and int(cycles_match.group(1)) > 0:
                cycles = int(cycles_match.group(1))
        rows.append({
            "run": run,
            "file": path.name,
            "sparsity": sparsity,
            "mul_count": muls,
            "status": status,
            "kernel_body_cycles": cycles,
        })
    baselines = {
        row["sparsity"]: row["kernel_body_cycles"]
        for row in rows if row["mul_count"] == 8
    }
    for row in rows:
        baseline = baselines[row["sparsity"]]
        cycles = row["kernel_body_cycles"]
        row["normalized_cycles"] = cycles / baseline if cycles is not None and baseline else None
    return rows


def write_csv(rows):
    path = STATS_DIR / "mul_kernel_body_cycles.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return path


def plot(rows):
    by_key = {(row["sparsity"], row["mul_count"]): row for row in rows}
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    group_centers = list(range(len(SPARSITY_ORDER)))
    group_width = 0.8
    bar_width = group_width / len(MUL_ORDER)
    ymax = max(1.0, max(row["normalized_cycles"] or 0 for row in rows))

    for mul_index, muls in enumerate(MUL_ORDER):
        positions = [
            center - group_width / 2 + bar_width * (mul_index + 0.5)
            for center in group_centers
        ]
        for x, sparsity in zip(positions, SPARSITY_ORDER):
            row = by_key[(sparsity, muls)]
            cycles = row["normalized_cycles"]
            if cycles is None:
                ax.bar(
                    x, ymax * 0.035, width=bar_width * 0.88,
                    facecolor="white", edgecolor=COLORS[muls],
                    linewidth=1.2, hatch="///",
                )
                ax.text(x, ymax * 0.047, "N/A", ha="center", va="bottom", fontsize=8)
                continue
            bar = ax.bar(
                x, cycles, width=bar_width * 0.88,
                color=COLORS[muls], edgecolor="#222222", linewidth=0.8,
            )[0]
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                cycles + ymax * 0.018,
                f"{cycles:.3f}", ha="center", va="bottom", fontsize=9,
            )

    ax.set_xlabel("Input Sparsity")
    ax.set_ylabel("Normalized Kernel Body Cycles (8 MULs = 1 per sparsity)")
    ax.axhline(1.0, color="#777777", linewidth=0.9, linestyle="--")
    ax.set_xticks(group_centers)
    ax.set_xticklabels(SPARSITY_ORDER)
    ax.set_ylim(0, ymax * 1.22)
    ax.grid(True, axis="y", linewidth=0.8, alpha=0.35)
    ax.set_axisbelow(True)
    handles = [
        Patch(facecolor=COLORS[muls], edgecolor="#222222", label=f"{muls} MULs")
        for muls in MUL_ORDER
    ]
    if any(row["normalized_cycles"] is None for row in rows):
        handles.append(Patch(facecolor="white", edgecolor="#777777", hatch="///", label="Missing/failed"))
    ax.legend(
        handles=handles, title="Multiplier count", frameon=True,
        facecolor="white", edgecolor="#cccccc", framealpha=0.95,
        loc="upper right",
    )
    for spine in ax.spines.values():
        spine.set_color("#222222")
        spine.set_linewidth(1.0)
    fig.tight_layout()

    png = STATS_DIR / "mul_kernel_body_cycles.png"
    pdf = STATS_DIR / "mul_kernel_body_cycles.pdf"
    fig.savefig(png, dpi=220, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png, pdf


def main():
    rows = load_rows()
    csv_path = write_csv(rows)
    png_path, pdf_path = plot(rows)
    for row in rows:
        if row["normalized_cycles"] is None:
            print(f"warning: {row['file']} or its 8-MUL baseline is unavailable; plotted as N/A")
    print(f"wrote {png_path}")
    print(f"wrote {pdf_path}")
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
