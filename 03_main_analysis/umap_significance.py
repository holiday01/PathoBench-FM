#!/usr/bin/env python3
"""
20260304_umap_significance.py

For each (tumor, label_type, model) combination, compute:
  - Silhouette score (SC) on raw aggregated slide-level features
  - Permutation p-value: shuffle labels 1000 times, p = proportion(SC_perm >= SC_true)

Output:
  ./embedding_plots_multi_clinical/umap_significance_table.csv
  columns: tumor, label, model, n_samples, silhouette_score, p_value, significant

Then regenerate supervised UMAP panels ONLY for (tumor, label) combos where
at least one FM achieves p < 0.05.

Usage (run from the analysis directory on server):
  python 20260304_umap_significance.py
"""

import os
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings("ignore")

# =============================================================================
# CONFIG  (paths from Umap.ipynb)
# =============================================================================
SAMPLE_SHEET  = "/home/holiday01/foundation/trident/gdc_sample_sheet_merged.tsv"
CLINICAL_CSV  = "/home/holiday01/foundation/trident/TCGA_9cancer_clinical_survival.csv"
DRUG_CSV      = "/home/holiday01/drug_tcga/tcga_paire.csv"
CACHE_DIR     = "./cached_slide_features_npy"
OUTDIR        = "./embedding_plots_multi_clinical"
SIG_TABLE_OUT = os.path.join(OUTDIR, "umap_significance_table.csv")

N_PERMS      = 1000
P_THRESH     = 0.05
MIN_SAMPLES  = 40
RANDOM_STATE = 42

TUMORS = [
    "TCGA-BRCA", "TCGA-COAD", "TCGA-STAD", "TCGA-LGG",  "TCGA-HNSC",
    "TCGA-SKCM", "TCGA-CESC", "TCGA-LUAD", "TCGA-PAAD",
]

MODELS = ["Conch_v15", "Virchow2", "CTransPath", "Phikon_v2",
          "ResNet50",  "UNI_v2",   "Midnight12k"]

POSITIVE_RESPONSES = {"complete response", "partial response", "stable disease"}

# =============================================================================
# LABEL HELPERS  (identical logic to Umap.ipynb)
# =============================================================================
def preprocess_stage_binary(s):
    if pd.isna(s): return None
    s = str(s).strip().upper()
    if "STAGE I" in s and "STAGE III" not in s and "STAGE IV" not in s: return "Early"
    if "STAGE II" in s and "STAGE III" not in s: return "Early"
    if "STAGE III" in s or "STAGE IV" in s: return "Late"
    return None

def make_survival_event(v):
    if pd.isna(v): return None
    return 1 if "dead" in str(v).lower() else (0 if "alive" in str(v).lower() else None)

def load_drug_map(path):
    """Returns dict: TCGA-XX-XXXX -> 0/1 (0=responder, 1=resistant).
    Mirrors aggregate_drug_response_by_patient() in Umap.ipynb."""
    if not os.path.exists(path):
        print(f"⚠️  Drug CSV not found: {path}")
        return {}
    df = pd.read_csv(path)
    resp = df["measure_of_response"].astype(str).str.strip().str.lower()
    df = df.copy()
    df["is_responder"] = resp.isin({x.lower() for x in POSITIVE_RESPONSES}).astype(int)
    g = df.groupby("bcr_patient_barcode")["is_responder"].max().reset_index()
    g.columns = ["case_id", "drug_response_label"]
    return dict(zip(g["case_id"], g["drug_response_label"]))

# =============================================================================
# BUILD pid → tumor MAP  (from sample sheet, same as Umap.ipynb)
# =============================================================================
def build_pid_tumor_map(sample_sheet_path):
    """Returns dict: pid (no .svs) -> Project ID (e.g. 'TCGA-LGG')."""
    df = pd.read_table(sample_sheet_path)[["File Name", "Project ID"]].copy()
    df["pid"] = df["File Name"].astype(str).apply(lambda x: re.sub(r"\.svs$", "", x))
    return dict(zip(df["pid"], df["Project ID"]))

# =============================================================================
# FEATURE LOADER
# =============================================================================
def load_features_for_tumor_model(tumor, model, label_map, pid_tumor_map, cache_dir):
    """
    Returns X (n_slides × D) and y (n_slides,) for valid labeled slides in tumor.
    Uses pid_tumor_map to correctly filter pids belonging to this tumor.
    """
    model_dir = os.path.join(cache_dir, model)
    if not os.path.isdir(model_dir):
        return None, None

    X_list, y_list = [], []
    for fname in os.listdir(model_dir):
        if not fname.endswith(".npy"):
            continue
        pid = fname[:-4]
        if pid_tumor_map.get(pid) != tumor:
            continue
        case_id = "-".join(pid.split("-")[:3])
        label = label_map.get(case_id, None)
        if label is None:
            continue
        try:
            feat = np.load(os.path.join(model_dir, fname))
            if np.any(np.isnan(feat)) or np.any(np.isinf(feat)):
                continue
            X_list.append(feat)
            y_list.append(label)
        except Exception:
            continue

    if len(X_list) < MIN_SAMPLES:
        return None, None
    return np.vstack(X_list), np.array(y_list)

# =============================================================================
# SILHOUETTE PERMUTATION TEST
# =============================================================================
def silhouette_permtest(X_scaled, y, n_perms=1000, random_state=42):
    """
    Returns (sc_true, p_value).
    p_value = proportion of permutations where shuffled SC >= SC_true.
    """
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2 or np.any(counts < 2):
        return np.nan, np.nan

    sample_size = min(2000, len(y))
    try:
        sc_true = silhouette_score(X_scaled, y, metric="euclidean", sample_size=sample_size,
                                   random_state=random_state)
    except Exception:
        return np.nan, np.nan

    rng = np.random.default_rng(random_state)
    sc_perms = []
    for _ in range(n_perms):
        y_perm = rng.permutation(y)
        try:
            sc_p = silhouette_score(X_scaled, y_perm, metric="euclidean",
                                    sample_size=sample_size, random_state=random_state)
            sc_perms.append(sc_p)
        except Exception:
            pass

    if not sc_perms:
        return sc_true, np.nan

    sc_perms = np.array(sc_perms)
    p_val = float(np.mean(sc_perms >= sc_true))
    return sc_true, p_val

# =============================================================================
# SUPERVISED UMAP PLOT — significant models only, SC + p annotated
# =============================================================================
def plot_supervised_umap(tumor, label_name, label_map, label_to_text,
                         sig_models, pid_tumor_map, cache_dir, outdir):
    import umap as umap_lib

    n_models = len(sig_models)
    ncols = min(4, n_models)
    nrows = int(np.ceil(n_models / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.5 * nrows), squeeze=False)
    axes = axes.reshape(nrows, ncols)

    for idx, model_name in enumerate(sig_models):
        ax = axes[idx // ncols, idx % ncols]
        X, y = load_features_for_tumor_model(tumor, model_name, label_map, pid_tumor_map, cache_dir)

        if X is None:
            ax.axis("off")
            continue

        X_scaled = StandardScaler().fit_transform(X)
        sc, pv = silhouette_permtest(X_scaled, y, n_perms=200)  # fewer perms for speed

        try:
            reducer = umap_lib.UMAP(n_neighbors=15, min_dist=0.1, n_components=2,
                                    metric="euclidean", n_jobs=8, random_state=None)
            Z = reducer.fit_transform(X_scaled, y=y)
        except Exception as e:
            ax.set_title(f"{model_name}\nFailed: {e}")
            ax.axis("off")
            continue

        for cls in sorted(np.unique(y)):
            mask = y == cls
            ax.scatter(Z[mask, 0], Z[mask, 1], s=16, alpha=0.8,
                       label=f"{label_to_text.get(cls, str(cls))} (n={mask.sum()})")

        sc_str = f"SC={sc:.3f}" if not np.isnan(sc) else ""
        pv_str = f"p={pv:.3f}" if not np.isnan(pv) else ""
        ax.set_title(f"{model_name}\n{sc_str}  {pv_str}", fontsize=9, fontweight="bold")
        ax.set_xlabel("UMAP-1", fontsize=8)
        ax.set_ylabel("UMAP-2", fontsize=8)
        ax.legend(fontsize=7, frameon=True)
        ax.grid(alpha=0.2)

    for j in range(n_models, nrows * ncols):
        axes[j // ncols, j % ncols].axis("off")

    fig.suptitle(f"{tumor}  |  {label_name}  (p<{P_THRESH} models only)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    safe = lambda s: re.sub(r"[^\w\.-]+", "_", str(s))
    outpath = os.path.join(outdir, f"{safe(tumor)}_{safe(label_name)}__supervised_umap.png")
    plt.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✅ {os.path.basename(outpath)}")

# =============================================================================
# MAIN
# =============================================================================
def main():
    # --- load sample sheet (pid → tumor mapping) ---
    print("Loading sample sheet...")
    pid_tumor_map = build_pid_tumor_map(SAMPLE_SHEET)
    print(f"  {len(pid_tumor_map)} pids loaded")

    # --- load clinical ---
    print("Loading clinical data...")
    clinical = pd.read_csv(CLINICAL_CSV)
    clinical["submitter_id"] = clinical["submitter_id"].astype(str).str.strip()
    clinical["stage_binary"]         = clinical["ajcc_pathologic_stage"].apply(preprocess_stage_binary)
    clinical["OS_event_from_status"] = clinical["vital_status"].apply(make_survival_event)

    stage_map = dict(zip(clinical["submitter_id"], clinical["stage_binary"]))
    surv_map  = dict(zip(clinical["submitter_id"], clinical["OS_event_from_status"]))
    drug_map  = load_drug_map(DRUG_CSV)
    print(f"  Drug map: {len(drug_map)} patients")

    label_specs = [
        ("SurvivalEvent_0_1", surv_map,  {0: "Alive",         1: "Deceased"}),
        ("DrugResponse_0_1",  drug_map,  {0: "Non-responder", 1: "Responder"}),
        ("Stage_Early_Late",  stage_map, {"Early": "Early (I–II)", "Late": "Late (III–IV)"}),
    ]

    # --- permutation tests ---
    records = []
    print(f"\nRunning silhouette permutation tests ({N_PERMS} shuffles)...")
    for tumor in TUMORS:
        for label_name, label_map, label_to_text in label_specs:
            print(f"\n  {tumor} / {label_name}")
            for model in MODELS:
                X, y = load_features_for_tumor_model(
                    tumor, model, label_map, pid_tumor_map, CACHE_DIR)
                if X is None:
                    records.append(dict(tumor=tumor, label=label_name, model=model,
                                        n_samples=0, silhouette_score=np.nan,
                                        p_value=np.nan, significant=False))
                    continue

                X_scaled = StandardScaler().fit_transform(X)
                sc, pv = silhouette_permtest(X_scaled, y, n_perms=N_PERMS)
                sig = not np.isnan(pv) and pv < P_THRESH
                records.append(dict(
                    tumor=tumor, label=label_name, model=model,
                    n_samples=len(y),
                    silhouette_score=round(float(sc), 4) if not np.isnan(sc) else np.nan,
                    p_value=round(float(pv), 4) if not np.isnan(pv) else np.nan,
                    significant=sig,
                ))
                flag = "✓" if sig else "✗"
                msg = f"SC={sc:.3f}, p={pv:.4f} {flag}" if not np.isnan(sc) else "insufficient"
                print(f"    {model:15s}  n={len(y):4d}  {msg}")

    df = pd.DataFrame(records)
    os.makedirs(OUTDIR, exist_ok=True)
    df.to_csv(SIG_TABLE_OUT, index=False)
    print(f"\nSignificance table → {SIG_TABLE_OUT}")

    # summary
    sig_df = df[df["significant"]]
    print(f"\nSignificant panels: {len(sig_df)} / {len(df)}")
    for (tumor, label), grp in sig_df.groupby(["tumor", "label"]):
        print(f"  {tumor} / {label}: {', '.join(grp['model'].tolist())}")

    # --- regenerate UMAP panels for significant combos ---
    print("\nRegenerating supervised UMAP panels...")
    for label_name, label_map, label_to_text in label_specs:
        label_outdir = os.path.join(OUTDIR, label_name)
        os.makedirs(label_outdir, exist_ok=True)
        for tumor in TUMORS:
            mask = (df["tumor"] == tumor) & (df["label"] == label_name) & df["significant"]
            sig_models = df[mask]["model"].tolist()
            if not sig_models:
                print(f"  SKIP {tumor} / {label_name}: no significant models")
                continue
            print(f"  Plotting {tumor} / {label_name} ({len(sig_models)} sig. models)...")
            plot_supervised_umap(tumor, label_name, label_map, label_to_text,
                                 sig_models, pid_tumor_map, CACHE_DIR, label_outdir)

    print("\n✅ Done.")
    print(f"Significance table: {SIG_TABLE_OUT}")
    print(f"Updated figures:    {OUTDIR}")

if __name__ == "__main__":
    main()
