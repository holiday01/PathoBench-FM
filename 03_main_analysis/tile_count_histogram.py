#!/usr/bin/env python3
"""
20260303_tile_histogram.py
===========================
Generate Supp Fig S7: tile count distribution histogram per TCGA cohort.
Uses conch_v15 model data as the representative encoder.

Input
-----
survival_fullbatch_results/tile_count_stats_per_slide.tsv
    Columns: Model, pid, n_tiles, dim, status
survival_fullbatch_results/oof_risk_best_configs.tsv
    Columns: case_id, time, event, risk_oof, fold, Tumor, Model, TOPK

Join key: case_id = '-'.join(pid.split('-')[:3])
    e.g. 'TCGA-A6-6142-01A-01-TS1.xxxx' → 'TCGA-A6-6142'

Output
------
survival_fullbatch_results/figs_pan_cancer/tile_count_hist_conch_v15.png
(in supplementary.tex graphicspath)
"""

import csv
import sys
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# ── Paths ──────────────────────────────────────────────────────────────────────
try:
    BASE_DIR = Path(__file__).parent
except NameError:
    BASE_DIR = Path.cwd()

SURV_DIR  = BASE_DIR / "survival_fullbatch_results"
OUT_DIR   = SURV_DIR / "figs_pan_cancer"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE  = OUT_DIR / "tile_count_hist_conch_v15.png"

TILE_TSV  = SURV_DIR / "tile_count_stats_per_slide.tsv"
OOF_TSV   = SURV_DIR / "oof_risk_best_configs.tsv"

MODEL     = "conch_v15"
OUTPUT_DPI = 200

# ── Tumour colour palette (consistent with manuscript figures) ──────────────────
TUMOR_ORDER = [
    "TCGA-BRCA", "TCGA-COAD", "TCGA-STAD",
    "TCGA-LGG",  "TCGA-HNSC", "TCGA-SKCM",
    "TCGA-CESC", "TCGA-LUAD", "TCGA-PAAD",
]
TUMOR_COLORS = [
    "#e41a1c", "#377eb8", "#4daf4a",
    "#984ea3", "#ff7f00", "#a65628",
    "#f781bf", "#999999", "#17becf",
]

# ── Load data ─────────────────────────────────────────────────────────────────

def load_tiles():
    """Return dict: case_id → n_tiles for MODEL with status==ok."""
    pid2tiles = {}
    with open(TILE_TSV, newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if row["Model"] != MODEL or row["status"] != "ok":
                continue
            pid = row["pid"]
            case_id = "-".join(pid.split("-")[:3])
            pid2tiles[case_id] = float(row["n_tiles"])
    return pid2tiles


def load_tumor_labels():
    """Return dict: case_id → Tumor for MODEL (one entry per unique case_id)."""
    case2tumor = {}
    with open(OOF_TSV, newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if row["Model"] != MODEL:
                continue
            case2tumor[row["case_id"]] = row["Tumor"]
    return case2tumor


# ── Plot ───────────────────────────────────────────────────────────────────────

def build_histogram():
    pid2tiles   = load_tiles()
    case2tumor  = load_tumor_labels()

    # Separate tile counts by tumour
    tumor_tiles = defaultdict(list)
    unmatched   = 0
    for case_id, n in pid2tiles.items():
        tumor = case2tumor.get(case_id)
        if tumor:
            tumor_tiles[tumor].append(n)
        else:
            unmatched += 1

    if unmatched:
        print(f"  [warn] {unmatched} slides could not be matched to a tumour label")

    all_tiles = [n for vals in tumor_tiles.values() for n in vals]
    median_n  = float(np.median(all_tiles))
    print(f"  Total matched slides : {len(all_tiles)}")
    print(f"  Tile count range     : {int(min(all_tiles))} – {int(max(all_tiles))}")
    print(f"  Median               : {median_n:.0f}")

    # Build stacked histogram
    bins     = np.linspace(0, min(max(all_tiles), 5000), 51)   # cap at 5000 for readability
    fig, ax  = plt.subplots(figsize=(8, 4.5), dpi=OUTPUT_DPI)

    bottoms  = np.zeros(len(bins) - 1)
    for tumor, color in zip(TUMOR_ORDER, TUMOR_COLORS):
        vals = tumor_tiles.get(tumor, [])
        if not vals:
            continue
        clipped = [min(v, bins[-1]) for v in vals]   # group outliers into last bin
        counts, _ = np.histogram(clipped, bins=bins)
        ax.bar(
            bins[:-1], counts, width=np.diff(bins),
            bottom=bottoms, color=color, label=tumor.replace("TCGA-", ""),
            align="edge", linewidth=0,
        )
        bottoms += counts

    # Median annotation
    ax.axvline(median_n, color="black", lw=1.5, ls="--", zorder=5)
    ax.text(
        median_n + 30, ax.get_ylim()[1] * 0.95,
        f"Median = {median_n:.0f}",
        va="top", ha="left", fontsize=9, color="black",
    )

    ax.set_xlabel("Number of tiles per slide", fontsize=11)
    ax.set_ylabel("Number of slides", fontsize=11)
    ax.set_title(
        f"Tile count distribution per slide ({MODEL.replace('_', ' ')}, n = {len(all_tiles)} slides)",
        fontsize=11, fontweight="bold",
    )
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.legend(
        title="Cohort", fontsize=8, title_fontsize=9,
        loc="upper right", ncol=2, framealpha=0.9,
    )
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    fig.savefig(OUT_FILE, dpi=OUTPUT_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {OUT_FILE}")
    return OUT_FILE


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    for f in [TILE_TSV, OOF_TSV]:
        if not f.exists():
            print(f"ERROR: required file not found:\n  {f}", file=sys.stderr)
            sys.exit(1)

    print(f"Building Supp S7 tile count histogram ...")
    out = build_histogram()

    print("\n" + "=" * 60)
    print("LATEX SNIPPET  (supplementary.tex, Supp Fig S7)")
    print("=" * 60)
    print(f"  Replace \\fbox block with:")
    print(f"  \\includegraphics[width=0.70\\linewidth]{{{out.name}}}")
    print("=" * 60 + "\n")
    print("Done.")


if __name__ == "__main__":
    main()
