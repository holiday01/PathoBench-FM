#!/usr/bin/env python3
"""
20260303_assemble_gene_expression.py
=====================================
Assemble pre-generated gene expression boxplot PNGs into publication-ready
composite figures for the pan-cancer FM benchmark manuscript.

Outputs
-------
Main figure (Fig 5):
    drug_results/figs_main/gene_expression_composite.png
    Layout : 5 rows (genes) × 4 cols (tumor-model pairs)

Supplementary figures (Supp Fig S5, one file per tumor):
    drug_results/figs_drug_response_supp/gene_expression_supp_S5_{TUMOR}.png
    Layout : 12 rows (genes) × 7 cols (models)

Input directory
---------------
drug_results/gene_expression_by_oof_group/{TUMOR}/{MODEL}/TOPK{K}_quantile/{GENE}.png
"""

import glob
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np
from PIL import Image

# ── Paths ──────────────────────────────────────────────────────────────────────
# Works both as a .py script and inside a Jupyter notebook cell
try:
    BASE_DIR = Path(__file__).parent
except NameError:
    # Jupyter: assume cwd is the analysis directory
    BASE_DIR = Path.cwd()

GENE_DIR     = BASE_DIR / "drug_results" / "gene_expression_by_oof_group"
MAIN_OUT_DIR = BASE_DIR / "drug_results" / "figs_main"
SUPP_OUT_DIR = BASE_DIR / "drug_results" / "figs_drug_response_supp"

MAIN_OUT_DIR.mkdir(parents=True, exist_ok=True)
SUPP_OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Configuration ──────────────────────────────────────────────────────────────

# Main figure: 4 representative tumor-model pairs (matches manuscript caption)
MAIN_PAIRS = [
    ("TCGA-LGG",  "conch_v15"),
    ("TCGA-COAD", "conch_v15"),
    ("TCGA-STAD", "phikon_v2"),
    ("TCGA-PAAD", "midnight12k"),
]

# Genes shown in main figure (5 representative)
MAIN_GENES = ["MKI67", "TOP2A", "CD8A", "GZMB", "PDCD1"]

# 5 key genes for supplementary (same set as main figure; consistent with manuscript discussion)
# MKI67/TOP2A = proliferation; CD8A/GZMB = cytotoxic immunity; PDCD1 = immune checkpoint
SUPP_GENES = ["MKI67", "TOP2A", "CD8A", "GZMB", "PDCD1"]

# Model display order and labels
MODEL_ORDER = [
    "conch_v15", "virchow2", "uni_v2", "phikon_v2",
    "midnight12k", "ctranspath", "resnet50",
]
MODEL_LABELS = {
    "conch_v15":   "CONCH v1.5",
    "virchow2":    "Virchow2",
    "uni_v2":      "UNI v2",
    "phikon_v2":   "Phikon v2",
    "midnight12k": "Midnight-12k",
    "ctranspath":  "CTransPath",
    "resnet50":    "ResNet-50",
}

OUTPUT_DPI = 200   # saved DPI (increase to 300 for final submission)

# ── Helpers ────────────────────────────────────────────────────────────────────

def find_topk_folder(tumor: str, model: str) -> Path | None:
    """Return the single TOPK_quantile folder for a given tumor-model pair.
    If multiple exist (should not happen), the first alphabetically is used."""
    matches = sorted(
        glob.glob(str(GENE_DIR / tumor / model / "TOPK*_quantile"))
    )
    return Path(matches[0]) if matches else None


def load_img(path: Path):
    """Load a PNG as an RGB numpy array. Returns None if the file is missing."""
    if path and path.exists():
        return np.array(Image.open(path).convert("RGB"))
    return None


def _place_panel(ax, img, row_label: str | None = None, col_label: str | None = None):
    """Render a single panel: either an image or a 'missing' notice."""
    ax.axis("off")
    if img is None:
        ax.text(
            0.5, 0.5, "missing",
            ha="center", va="center", transform=ax.transAxes,
            fontsize=8, color="firebrick",
        )
    else:
        ax.imshow(img, aspect="auto")

    if row_label:
        ax.set_ylabel(
            row_label, fontsize=10, fontweight="bold",
            rotation=90, labelpad=4, va="center",
        )
        ax.yaxis.set_visible(True)

    if col_label:
        ax.set_title(col_label, fontsize=10, fontweight="bold", pad=6)


# ── Main Figure (Fig 5) ────────────────────────────────────────────────────────

def build_main_figure() -> Path:
    """
    5 rows × 4 columns grid.
    Rows  = genes  : MKI67, TOP2A, CD8A, GZMB, PDCD1
    Cols  = pairs  : LGG/CONCH, COAD/CONCH, STAD/Phikon, PAAD/Midnight
    """
    n_rows, n_cols = len(MAIN_GENES), len(MAIN_PAIRS)
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(4.2 * n_cols, 3.5 * n_rows),
        dpi=OUTPUT_DPI,
    )

    for col, (tumor, model) in enumerate(MAIN_PAIRS):
        folder    = find_topk_folder(tumor, model)
        col_label = f"{tumor.replace('TCGA-', '')} / {MODEL_LABELS.get(model, model)}"

        for row, gene in enumerate(MAIN_GENES):
            ax  = axes[row, col]
            img = load_img(folder / f"{gene}.png") if folder else None

            row_lbl = gene   if col == 0 else None
            col_lbl = col_label if row == 0 else None
            _place_panel(ax, img, row_label=row_lbl, col_label=col_lbl)

    fig.suptitle(
        "Gene expression: predicted high-risk vs low-risk",
        fontsize=13, fontweight="bold", y=1.002,
    )
    plt.tight_layout()

    out = MAIN_OUT_DIR / "gene_expression_composite.png"
    fig.savefig(out, dpi=OUTPUT_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[Main Fig 5]  -> {out}")
    return out


# ── Supplementary Figure (Supp S5, one PNG per tumor) ─────────────────────────

def build_supp_figure(tumor: str) -> Path:
    """
    12 rows × 7 columns grid for a single tumor cohort.
    Rows  = genes  : all 12 markers
    Cols  = models : all 7 FMs
    """
    n_rows, n_cols = len(SUPP_GENES), len(MODEL_ORDER)
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(3.4 * n_cols, 2.9 * n_rows),
        dpi=OUTPUT_DPI,
    )

    for col, model in enumerate(MODEL_ORDER):
        folder = find_topk_folder(tumor, model)

        for row, gene in enumerate(SUPP_GENES):
            ax  = axes[row, col]
            img = load_img(folder / f"{gene}.png") if folder else None

            row_lbl = gene                           if col == 0 else None
            col_lbl = MODEL_LABELS.get(model, model) if row == 0 else None
            _place_panel(ax, img, row_label=row_lbl, col_label=col_lbl)

    fig.suptitle(
        f"{tumor} — gene expression by predicted risk group",
        fontsize=13, fontweight="bold", y=1.003,
    )
    plt.tight_layout()

    out = SUPP_OUT_DIR / f"gene_expression_supp_S5_{tumor}.png"
    fig.savefig(out, dpi=OUTPUT_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[Supp S5]     -> {out}")
    return out


# ── LaTeX snippet printer ──────────────────────────────────────────────────────

def print_latex_snippets(main_out: Path, supp_outs: list[Path]):
    """Print ready-to-paste LaTeX for manuscript.tex and supplementary.tex."""
    print("\n" + "=" * 70)
    print("LATEX SNIPPETS  (replace the \\fbox placeholders in your .tex files)")
    print("=" * 70)

    print("\n--- manuscript.tex  (replace \\fbox block inside Fig 5 figure env) ---")
    print(f"  \\includegraphics[width=\\linewidth]{{{main_out.name}}}")

    print("\n--- supplementary.tex  (replace \\fbox block inside Supp Fig S5) ---")
    for p in supp_outs:
        tumor = p.stem.replace("gene_expression_supp_S5_", "")
        print(f"  % {tumor}")
        print(f"  \\includegraphics[width=\\linewidth]{{{p.name}}}\\\\[0.5em]")

    print("=" * 70 + "\n")


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    if not GENE_DIR.exists():
        print(f"ERROR: gene expression directory not found:\n  {GENE_DIR}", file=sys.stderr)
        sys.exit(1)

    print(f"Input  : {GENE_DIR}")
    print(f"Main   : {MAIN_OUT_DIR}")
    print(f"Supp   : {SUPP_OUT_DIR}\n")

    # ── Main figure ──
    main_out = build_main_figure()

    # ── Supplementary figures ──
    tumors    = sorted([d.name for d in GENE_DIR.iterdir() if d.is_dir()])
    supp_outs = [build_supp_figure(t) for t in tumors]

    # ── Print LaTeX snippets ──
    print_latex_snippets(main_out, supp_outs)

    print("All done.")


if __name__ == "__main__":
    main()
