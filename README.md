# PathoBench-FM

🔬 **Pan-cancer benchmark of pathology foundation models for survival prediction and drug-resistance classification** — 9 TCGA cohorts × 7 encoders.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/data-TCGA%20%2B%20CPTAC-orange)

Code for the paper *Pan-Cancer Benchmarking of Pathology Foundation Models for
Survival Prediction and Drug Resistance Classification* (Biomedical Signal
Processing and Control). This repository contains **only analysis code** (no
manuscript text, tables, or figures) and covers the full pipeline: data download →
WSI feature extraction → survival / drug-resistance modelling → all analyses
(statistics, aggregation ablation, gene-expression association, attention heatmaps,
CPTAC external validation).

> The scripts use absolute paths to the data on the original machine. Before
> running, edit the path constants near the top of each script (data roots are
> listed per script below). Nothing here will run without first downloading the
> data (Step 1) and extracting features (Step 2).

## Repository layout
```
01_data_download/    download WSIs + build CPTAC URL lists
02_feature_extraction/ TRIDENT commands + h5->npy conversion
03_main_analysis/    survival (DeepSurv), drug resistance, t-SNE/UMAP, tile stats
04_revision_analyses/ CIs + significance, aggregation ablation, gene association,
                     attention (ABMIL) heatmaps
```

## Environment
- Python 3.10–3.11
- `numpy pandas scipy scikit-learn matplotlib torch lifelines h5py`
- WSI feature extraction additionally needs [TRIDENT](https://github.com/mahmoodlab/TRIDENT)
  and `openslide` (a separate conda env is recommended).

---

## Step 1 — Download data

### 1a. TCGA whole-slide images, clinical, RNA-seq (main analysis)
- **WSIs**: diagnostic H&E slides for the nine cohorts (BRCA, COAD, STAD, LGG,
  HNSC, SKCM, CESC, LUAD, PAAD) from the NCI **GDC** (`portal.gdc.cancer.gov`).
  Build a manifest on the portal and download with `gdc-client download -m <manifest>`.
- **Clinical / survival**: GDC clinical export → `TCGA_9cancer_clinical_survival.csv`
  (columns: `submitter_id, OS_time, OS_status, ajcc_pathologic_stage, age_at_index, Project`).
- **Drug response labels**: TCGA drug-response table (`drug_name, measure_of_response`),
  one record per patient–agent; resistant = any "Clinical Progressive Disease".
- **RNA-seq**: TCGA TPM matrix (`TCGA_RNAseq_TPM.csv`; samples × ~59,427 genes,
  plus `barcode, sample_type` columns).

### 1b. CPTAC whole-slide images (external validation)
CPTAC pathology slides are on the **TCIA pathology portal (pathdb)**, *not* on
GDC, and have direct HTTPS links — no Aspera needed.

```bash
cd 01_data_download
python make_cptac_urls.py --all          # downloads the pathdb manifest, writes urls_*.txt
mkdir -p svs/pda svs/luad
wget -c -nv -i urls_pda_one_per_patient.txt  -P svs/pda     # CPTAC-PDA  -> TCGA-PAAD
wget -c -nv -i urls_luad_one_per_patient.txt -P svs/luad    # CPTAC-LUAD -> TCGA-LUAD
```
CPTAC **clinical/OS** for matching comes from GDC project **CPTAC-3** (primary
sites *bronchus and lung*, *pancreas*; `vital_status`, `days_to_death`,
`days_to_last_follow_up`).
`run_cptac_pipeline.sh` chains the download with TRIDENT feature extraction.

---

## Step 2 — Feature extraction
See `02_feature_extraction/TRIDENT_COMMANDS.md` (20×, 256 px, GrandQC, 7 encoders).
Then convert the per-slide `.h5` features to `.npy` with `02_feature_extraction/h5_to_npy.py`.
This produces `cached_tiles_npy/<encoder>/<slide>.npy` used by the analysis scripts.

---

## Step 3 — Main analysis (`03_main_analysis/`)
| Script | Purpose |
|--------|---------|
| `survival_deepsurv.py` | Top-K slide-pooling DeepSurv; 5-fold CV C-index per tumour×encoder; writes `pan_cancer_topk_best_by_tumor_model.csv`, OOF risk scores |
| `drug_resistance.py` | Top-K slide-pooling classifier; AUROC/AUPRC; per-patient OOF predictions |
| `umap_significance.py` | Supervised UMAP + silhouette + permutation test of feature separability |
| `tile_count_histogram.py` | Per-slide tile-count distribution |
| `assemble_gene_figures.py` | (legacy) assemble per-gene boxplot panels |

Inputs: `cached_tiles_npy/`, the clinical/drug/TPM files from Step 1.

---

## Step 4 — Revision analyses (`04_revision_analyses/`)
Each reads the Step-3 outputs (`survival_fullbatch_results/`, `drug_results/`) and
the cached features; outputs CSV/PNG into its own folder.

| Script | Purpose |
|--------|---------|
| `stats_confidence_intervals.py` | 95% CIs (t on folds) + fold-level paired tests vs ResNet-50 |
| `stats_bootstrap_tests.py` | Patient-level paired bootstrap of C-index / AUROC differences |
| `stats_make_tables.py` | Sign test + assemble the CI/significance tables |
| `aggregation_ablation.py` | Aggregation ablation: top-K vs mean/max/ABMIL/TransMIL (survival, Virchow2) |
| `gene_quartile.py` | Gene expression vs risk **quartiles** (Welch t-test + BH) |
| `gene_continuous_signature.py` | **Main gene analysis**: continuous Spearman risk↔expression + signature scores + cross-cohort Stouffer meta |
| `gene_make_fig_table.py` | Build the gene signature/meta figure + table from the above |
| `attention_heatmap_abmil.py` | Train gated-attention MIL (ABMIL) and map per-tile attention to slide coordinates (needs `patches/<slide>_patches.h5` coords) |

### Suggested run order
```
03_main_analysis/survival_deepsurv.py
03_main_analysis/drug_resistance.py
04_revision_analyses/stats_confidence_intervals.py
04_revision_analyses/stats_bootstrap_tests.py   # ~3 min
04_revision_analyses/stats_make_tables.py
04_revision_analyses/aggregation_ablation.py    # GPU recommended
04_revision_analyses/gene_continuous_signature.py
04_revision_analyses/gene_make_fig_table.py
04_revision_analyses/attention_heatmap_abmil.py
```

## Key data-path constants to edit
- `cached_tiles_npy/<encoder>/`  — tile features (Step 2 output)
- `TCGA_9cancer_clinical_survival.csv`, drug-response CSV, `TCGA_RNAseq_TPM.csv` (Step 1)
- `…/20x_256px_0px_overlap/patches/` — tile coordinates (for attention heatmaps)

## Data availability
All data are public: TCGA (WSIs, clinical, RNA-seq) via the NCI GDC
(`portal.gdc.cancer.gov`); CPTAC pathology slides via the TCIA pathology portal
(`pathdb.cancerimagingarchive.net`). No data are redistributed in this repository.

## Citation
If you use this code, please cite:
```bibtex
@article{Chiu_PathoBenchFM,
  author  = {Chiu, Yen-Jung},
  title   = {Pan-Cancer Benchmarking of Pathology Foundation Models for
             Survival Prediction and Drug Resistance Classification},
  journal = {Biomedical Signal Processing and Control},
  year    = {2026},
  note    = {Code: https://github.com/holiday01/PathoBench-FM}
}
```

## License
Released under the MIT License — add a `LICENSE` file to the repository root.

