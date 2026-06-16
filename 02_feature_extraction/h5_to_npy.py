#!/usr/bin/env python
# coding: utf-8

# In[3]:


import os
import h5py
import numpy as np
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from queue import Queue
import threading

# =========================
# CONFIG
# =========================
BASE_FEAT_ROOT = "/mnt/10t/benchmark_foundation/feature"
OUT_ROOT = "/mnt/10t/cached_tiles_npy"

FEATURE_MODELS = {
    "conch_v15":    "features_conch_v15",
    "virchow2":     "features_virchow2",
    "ctranspath":   "features_ctranspath",
    "phikon_v2":    "features_phikon_v2",
    "resnet50":     "features_resnet50",
    "uni_v2":       "features_uni_v2",
    "midnight12k":  "features_midnight12k",
}

# 重要：HDD 讀取並行度不要高，4-8 是極限
READ_WORKERS = 4 
# 寫入與處理可以使用較多進程
WRITE_WORKERS = 16 
H5_KEY_CANDIDATES = ["features", "feat", "embeddings"]

def save_npy_task(out_path, data):
    """ 負責寫入硬碟的子進程 """
    try:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        np.save(out_path, data)
        return "saved"
    except Exception as e:
        return f"fail: {str(e)}"

def convert_model_tiles(model_name, feat_subdir):
    print(f"\n🚀 Processing: {model_name}")
    in_dir = os.path.join(BASE_FEAT_ROOT, feat_subdir)
    out_dir = os.path.join(OUT_ROOT, model_name)
    os.makedirs(out_dir, exist_ok=True)

    h5_files = sorted([f for f in os.listdir(in_dir) if f.endswith(".h5")])
    tasks = []
    for fn in h5_files:
        slide_id = fn.replace(".h5", "")
        h5_path = os.path.join(in_dir, fn)
        out_npy = os.path.join(out_dir, f"{slide_id}.npy")
        if not os.path.exists(out_npy):
            tasks.append((h5_path, out_npy, slide_id))

    if not tasks:
        print("✅ Already up to date.")
        return

    records = []
    # 使用 Manager Queue 來溝通讀取與寫入
    results_lock = threading.Lock()

    def load_and_process(task_info):
        h5_path, out_npy, sid = task_info
        try:
            # 1. 讀取階段 (HDD 瓶頸區)
            # 使用 driver='core' 將檔案整個載入 RAM 後再關閉 H5 檔案
            with h5py.File(h5_path, "r", driver='core') as f:
                key = None
                for k in H5_KEY_CANDIDATES:
                    if k in f:
                        key = k
                        break
                if key is None: key = list(f.keys())[0]
                feats = f[key][()] # 載入到 numpy 陣列

            # 2. 丟給寫入進程池處理 (或是直接在這裡寫入)
            # 因為寫入通常比讀取快（特別是寫到 SSD），直接寫入即可
            os.makedirs(os.path.dirname(out_npy), exist_ok=True)
            np.save(out_npy, feats)

            with results_lock:
                records.append({"slide_id": sid, "status": "saved", "info": str(feats.shape)})
        except Exception as e:
            with results_lock:
                records.append({"slide_id": sid, "status": "fail", "info": str(e)})

    # 使用 ThreadPoolExecutor 控制 HDD 讀取速率
    # 這樣磁頭不會亂跳，反而會變快
    with ThreadPoolExecutor(max_workers=READ_WORKERS) as executor:
        list(tqdm(executor.map(load_and_process, tasks), total=len(tasks), desc="Converting"))

    # 存檔 manifest
    df = pd.DataFrame(records)
    manifest_path = os.path.join(out_dir, "_manifest.tsv")
    df.to_csv(manifest_path, sep="\t", index=False)
    print(df["status"].value_counts())

if __name__ == "__main__":
    os.makedirs(OUT_ROOT, exist_ok=True)
    for model_name, feat_subdir in FEATURE_MODELS.items():
        convert_model_tiles(model_name, feat_subdir)


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




