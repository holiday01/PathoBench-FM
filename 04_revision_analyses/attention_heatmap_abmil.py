#!/usr/bin/env python3
"""
R1.4 / R2.4 — Interpretability: attention-based MIL (ABMIL) heatmaps.
The deployed model uses top-K slide pooling (attention-free); to visualise which
morphological regions associate with predicted risk, we train a gated-attention
MIL survival model (ABMIL, performance comparable per the aggregation ablation)
and map its per-tile attention back to slide coordinates for representative
high- and low-risk cases. CPU only (CPTAC feature extraction holds the GPU).
"""
import os, glob, numpy as np, pandas as pd, h5py, torch, torch.nn as nn
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats

HERE=os.path.dirname(os.path.abspath(__file__)); A=os.path.dirname(HERE)
COHORT="TCGA-STAD"; MODELDIR="uni_v2"          # coords align with UNI v2 tiling (256px)
FEAT=f"/mnt/10t/cached_tiles_npy/uni_v2"
PATCH=f"{A}/../trident/trident_processed/20x_256px_0px_overlap/patches"
CLIN="/home/holiday01/foundation/trident/TCGA_9cancer_clinical_survival.csv"
DEVICE="cpu"; torch.manual_seed(42); rng=np.random.default_rng(42)
NTILES=256; EPOCHS=120; LR=2e-4; WD=1e-4

def caseid(s): return "-".join(s.split("-")[:3])
# slide -> path maps
feat_files={os.path.basename(p).replace('.npy',''):p for p in glob.glob(f"{FEAT}/*.npy")}
patch_files={}
for p in glob.glob(f"{PATCH}/*_patches.h5"):
    sid=os.path.basename(p).replace('_patches.h5',''); patch_files[sid]=p
clin=pd.read_csv(CLIN); clin=clin[clin.Project==COHORT].dropna(subset=['OS_time','OS_status'])
case2surv={r.submitter_id:(float(r.OS_time),int(r.OS_status)) for r in clin.itertuples()}

# patient -> slides (with features) for this cohort
from collections import defaultdict
case2slides=defaultdict(list)
for sid in feat_files:
    if caseid(sid) in case2surv: case2slides[caseid(sid)].append(sid)

def patient_bag(case,cap=None):
    mms=[]; sizes=[]
    for sid in case2slides[case]:
        try:
            mm=np.load(feat_files[sid],mmap_mode='r')
            if mm.ndim==2: mms.append(mm); sizes.append(mm.shape[0])
        except: pass
    if not mms: return None
    total=sum(sizes)
    if not cap or total<=cap:
        return np.concatenate([np.asarray(m) for m in mms],0).astype(np.float32)
    pick=np.sort(rng.choice(total,cap,replace=False)); offs=np.cumsum([0]+sizes); parts=[]
    for i,mm in enumerate(mms):
        rows=pick[(pick>=offs[i])&(pick<offs[i+1])]-offs[i]
        if len(rows): parts.append(np.asarray(mm[rows]))
    return np.concatenate(parts,0).astype(np.float32)

cases=[c for c in case2slides if c in case2surv]
bags=[]; T=[]; E=[]
for c in cases:
    X=patient_bag(c,cap=NTILES)
    if X is None: continue
    bags.append(X); T.append(case2surv[c][0]); E.append(case2surv[c][1])
print(f"{COHORT}: {len(bags)} patients for ABMIL training")
d=bags[0].shape[1]

# pad
def pad(bags):
    N=len(bags); X=np.zeros((N,NTILES,d),np.float32); M=np.zeros((N,NTILES),np.float32)
    for i,b in enumerate(bags):
        n=min(b.shape[0],NTILES); X[i,:n]=b[:n]; M[i,:n]=1
    return X,M
X,Msk=pad(bags); T=np.array(T,float); E=np.array(E,float)
# standardize (fit all here, just for visualisation model)
mu=X[Msk.astype(bool)].mean(0); sd=X[Msk.astype(bool)].std(0)+1e-6
Xn=((X-mu)/sd)*Msk[...,None]

class ABMIL(nn.Module):
    def __init__(s,d,h=256):
        super().__init__()
        s.V=nn.Linear(d,h); s.U=nn.Linear(d,h); s.w=nn.Linear(h,1)
        s.head=nn.Sequential(nn.Linear(d,128),nn.ReLU(),nn.Dropout(0.2),nn.Linear(128,1))
    def attn(s,X):                       # raw per-tile attention score
        return s.w(torch.tanh(s.V(X))*torch.sigmoid(s.U(X))).squeeze(-1)
    def forward(s,X,M):
        a=s.attn(X).masked_fill(M==0,float('-inf')); a=torch.softmax(a,1)
        z=(a.unsqueeze(-1)*X).sum(1); return s.head(z).squeeze(-1)

def cox(risk,T,E):
    o=torch.argsort(T,descending=True); risk=risk[o]; E=E[o]
    return -((E*(risk-torch.logcumsumexp(risk,0))).sum())/(E.sum()+1e-9)

model=ABMIL(d).to(DEVICE); opt=torch.optim.Adam(model.parameters(),lr=LR,weight_decay=WD)
Xt=torch.tensor(Xn); Mt=torch.tensor(Msk); Tt=torch.tensor(T,dtype=torch.float32); Et=torch.tensor(E,dtype=torch.float32)
for ep in range(EPOCHS):
    model.train(); opt.zero_grad()
    r=model(Xt,Mt); r=(r-r.mean())/(r.std()+1e-6)
    loss=cox(r,Tt,Et)+1e-4*(r**2).mean(); loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
print(f"trained ABMIL ({EPOCHS} epochs)")

# pick representative high/low risk patients by OOF survival risk
oof=pd.read_csv(f"{A}/survival_fullbatch_results/oof_risk_best_configs.tsv",sep='\t')
oof=oof[(oof.Tumor==COHORT)&(oof.Model=='uni_v2')].drop_duplicates('case_id')
oof=oof[oof.case_id.isin(case2slides)].sort_values('risk_oof')
low_cands=oof.head(12)['case_id'].tolist(); high_cands=oof.tail(12)['case_id'].tolist()[::-1]

def slide_attention(sid):
    try:
        feat=np.load(feat_files[sid])
        with h5py.File(patch_files[sid]) as f: coords=f['coords'][:]
    except Exception:
        return None
    if feat.ndim!=2 or feat.shape[0]!=coords.shape[0]: return None
    Xs=torch.tensor((((feat-mu)/sd)).astype(np.float32))
    model.eval()
    with torch.no_grad(): a=model.attn(Xs.unsqueeze(0)).squeeze(0).numpy()
    return coords,a

def pick_valid(cands,grp,n=2):
    out=[]
    for case in cands:
        for sid in case2slides[case]:
            if sid in patch_files:
                res=slide_attention(sid)
                if res is not None: out.append((case,grp,res)); break
        if len(out)>=n: break
    return out
sel=pick_valid(high_cands,"High-risk")+pick_valid(low_cands,"Low-risk")
print(f"selected {len(sel)} valid panels")
fig,axes=plt.subplots(2,2,figsize=(11,9),dpi=200)
sc=None
for ax,(case,grp,res) in zip(axes.ravel(),sel):
    coords,a=res
    aw=(a-a.min())/(a.max()-a.min()+1e-9)
    sc=ax.scatter(coords[:,0],-coords[:,1],c=aw,cmap='inferno',s=7)
    ax.set_title(f"{grp}: {case}  ({len(a)} tiles)",fontsize=10,fontweight='bold')
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect('equal')
for ax in axes.ravel()[len(sel):]: ax.axis('off')
if sc is not None: fig.colorbar(sc,ax=axes,fraction=0.025,label="ABMIL attention (normalised)")
fig.suptitle("ABMIL attention over tiles — STAD (UNI v2 features)",fontsize=13,fontweight='bold')
out=f"{A}/drug_results/figs_main/fig_attention_heatmap.png"
fig.savefig(out,bbox_inches='tight'); print("wrote",out)
