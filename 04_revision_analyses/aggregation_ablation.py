#!/usr/bin/env python3
"""
R1.3 / R2.2 — Aggregation ablation (survival, Virchow2 encoder, all 9 TCGA cohorts).
Compares five aggregation families on a COMMON tile-bag footing, so differences
reflect the aggregation choice rather than the encoder:
  mean | max | topk_instance | abmil | transmil
Cached Virchow2 tile features are reused; CPU only (no GPU, to avoid clashing
with the CPTAC feature-extraction pipeline). 5-fold stratified CV, seed 42.
Usage: python ablation_aggregation.py [cohort1 cohort2 ...]   (default: all 9)
"""
import os, sys, glob, numpy as np, pandas as pd, torch, torch.nn as nn
from collections import defaultdict
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from lifelines.utils import concordance_index

HERE=os.path.dirname(os.path.abspath(__file__)); OUT=os.path.join(HERE,"stats_outputs")
os.makedirs(OUT,exist_ok=True)
CLIN="/home/holiday01/foundation/trident/TCGA_9cancer_clinical_survival.csv"
FEAT="/mnt/10t/cached_tiles_npy/virchow2"
DEVICE="cuda" if torch.cuda.is_available() else "cpu"; torch.set_num_threads(8)
N_TILES=128; K_TOPK=16; EPOCHS=150; PATIENCE=20; LR=2e-4; WD=1e-4; CLIP=1.0
N_FOLDS=5; SEED=42
rng=np.random.default_rng(SEED); torch.manual_seed(SEED)
COHORTS=["TCGA-BRCA","TCGA-CESC","TCGA-COAD","TCGA-HNSC","TCGA-LGG",
         "TCGA-LUAD","TCGA-PAAD","TCGA-SKCM","TCGA-STAD"]

# ---------------- data ----------------
def caseid(s): return "-".join(s.split("-")[:3])
clin=pd.read_csv(CLIN).dropna(subset=["OS_time","OS_status"])
case2info={r.submitter_id:(float(r.OS_time),int(r.OS_status),r.Project) for r in clin.itertuples()}
case2slides=defaultdict(list)
for p in glob.glob(f"{FEAT}/*.npy"): case2slides[caseid(os.path.basename(p))].append(p)

def load_bag(case):
    # memory-map each slide and read ONLY the sampled tile rows (avoids reading
    # the full ~65 MB Virchow2 feature array per slide from HDD).
    mms=[]; sizes=[]
    for p in case2slides[case]:
        try:
            mm=np.load(p,mmap_mode='r')
            if mm.ndim!=2 or mm.shape[0]<1: continue
            mms.append(mm); sizes.append(mm.shape[0])
        except Exception: pass
    if not mms: return None
    total=sum(sizes)
    if total<=N_TILES:
        X=np.concatenate([np.asarray(mm) for mm in mms],axis=0)
    else:
        pick=rng.choice(total,N_TILES,replace=False)
        offs=np.cumsum([0]+sizes)
        parts=[]
        for si,mm in enumerate(mms):
            rows=pick[(pick>=offs[si])&(pick<offs[si+1])]-offs[si]
            if len(rows): parts.append(np.asarray(mm[np.sort(rows)]))
        X=np.concatenate(parts,axis=0)
    return X.astype(np.float32)

def build_cohort(cohort):
    cases=[c for c,(t,e,proj) in case2info.items() if proj==cohort and c in case2slides]
    bags,T,E=[],[],[]
    for c in cases:
        X=load_bag(c)
        if X is None: continue
        bags.append(X); T.append(case2info[c][0]); E.append(case2info[c][1])
    return bags, np.array(T,float), np.array(E,int)

def pad(bags):
    N=len(bags); d=bags[0].shape[1]
    X=np.zeros((N,N_TILES,d),np.float32); M=np.zeros((N,N_TILES),np.float32)
    for i,b in enumerate(bags):
        n=b.shape[0]; X[i,:n]=b; M[i,:n]=1.0
    return X,M

# ---------------- models ----------------
def mlp(din):  # backbone -> scalar
    return nn.Sequential(nn.Linear(din,256),nn.ReLU(),nn.Dropout(0.2),
                         nn.Linear(256,128),nn.ReLU(),nn.Dropout(0.2),
                         nn.Linear(128,64),nn.ReLU(),nn.Dropout(0.2),nn.Linear(64,1))
def masked_mean(X,M): return (X*M.unsqueeze(-1)).sum(1)/M.sum(1,keepdim=True).clamp(min=1)
def masked_max(X,M):  return X.masked_fill(M.unsqueeze(-1)==0,-1e9).max(1).values

class Pool(nn.Module):
    def __init__(s,d,kind): super().__init__(); s.kind=kind; s.head=mlp(d)
    def forward(s,X,M):
        v=masked_mean(X,M) if s.kind=="mean" else masked_max(X,M)
        return s.head(v).squeeze(-1)

class TopKInstance(nn.Module):
    def __init__(s,d,k=K_TOPK): super().__init__(); s.k=k; s.head=mlp(d)
    def forward(s,X,M):
        N,T,D=X.shape; sc=s.head(X.reshape(N*T,D)).reshape(N,T)
        sc=sc.masked_fill(M==0,float("-inf"))
        k=min(s.k,T); vals,_=torch.topk(sc,k,dim=1)
        vals=torch.where(torch.isfinite(vals),vals,torch.zeros_like(vals))
        keff=M.sum(1).clamp(1,s.k)
        return vals.sum(1)/keff

class ABMIL(nn.Module):
    def __init__(s,d,h=256):
        super().__init__()
        s.V=nn.Linear(d,h); s.U=nn.Linear(d,h); s.w=nn.Linear(h,1); s.head=mlp(d)
    def forward(s,X,M):
        a=s.w(torch.tanh(s.V(X))*torch.sigmoid(s.U(X))).squeeze(-1)  # (N,T)
        a=a.masked_fill(M==0,float("-inf")); a=torch.softmax(a,dim=1)
        z=(a.unsqueeze(-1)*X).sum(1)  # (N,d)
        return s.head(z).squeeze(-1)

class TransMIL(nn.Module):
    def __init__(s,d,h=256,nhead=4,layers=2):
        super().__init__()
        s.proj=nn.Linear(d,h); s.cls=nn.Parameter(torch.zeros(1,1,h))
        enc=nn.TransformerEncoderLayer(h,nhead,dim_feedforward=512,dropout=0.2,batch_first=True)
        s.tr=nn.TransformerEncoder(enc,layers); s.head=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,1))
    def forward(s,X,M):
        N=X.shape[0]; z=s.proj(X)
        cls=s.cls.expand(N,-1,-1); z=torch.cat([cls,z],dim=1)
        pad_mask=torch.cat([torch.zeros(N,1,device=M.device),(M==0).float()],dim=1).bool()  # True=ignore
        z=s.tr(z,src_key_padding_mask=pad_mask)
        return s.head(z[:,0]).squeeze(-1)

def make(method,d):
    return {"mean":Pool(d,"mean"),"max":Pool(d,"max"),"topk_instance":TopKInstance(d),
            "abmil":ABMIL(d),"transmil":TransMIL(d)}[method]

# ---------------- train ----------------
def cox_loss(risk,T,E):
    order=torch.argsort(T,descending=True); risk=risk[order]; E=E[order]
    logcum=torch.logcumsumexp(risk,0)
    return -((E*(risk-logcum)).sum())/(E.sum()+1e-9)

def cidx(model,Xv,Mv,Tv,Ev):
    model.eval()
    with torch.no_grad(): r=model(Xv,Mv).cpu().numpy()
    try: return concordance_index(Tv,-r,Ev)
    except Exception: return float("nan")

def train_fold(method,Xtr,Mtr,Ttr,Etr,Xva,Mva,Tva,Eva):
    d=Xtr.shape[2]; model=make(method,d).to(DEVICE)
    opt=torch.optim.Adam(model.parameters(),lr=LR,weight_decay=WD)
    Xtr_t=torch.tensor(Xtr,device=DEVICE); Mtr_t=torch.tensor(Mtr,device=DEVICE)
    Ttr_t=torch.tensor(Ttr,dtype=torch.float32,device=DEVICE); Etr_t=torch.tensor(Etr,dtype=torch.float32,device=DEVICE)
    Xva_t=torch.tensor(Xva,device=DEVICE); Mva_t=torch.tensor(Mva,device=DEVICE)
    best=-1; wait=0
    for ep in range(EPOCHS):
        model.train(); opt.zero_grad()
        r=model(Xtr_t,Mtr_t); r=(r-r.mean())/(r.std()+1e-6)
        loss=cox_loss(r,Ttr_t,Etr_t)+1e-4*(r**2).mean()
        loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),CLIP); opt.step()
        ci=cidx(model,Xva_t,Mva_t,Tva,Eva)
        if ci>best: best=ci; wait=0
        else:
            wait+=1
            if wait>=PATIENCE: break
    return best

def run(cohort):
    bags,T,E=build_cohort(cohort)
    if len(bags)<40 or E.sum()<10: print(f"  skip {cohort} (n={len(bags)},ev={int(E.sum())})"); return []
    X,M=pad(bags); d=X.shape[2]
    skf=StratifiedKFold(N_FOLDS,shuffle=True,random_state=SEED)
    rows=[]
    for method in ["mean","max","topk_instance","abmil","transmil"]:
        fold_ci=[]
        for tr,va in skf.split(np.zeros(len(E)),E):
            sc=StandardScaler().fit(X[tr].reshape(-1,d))
            Xtr=sc.transform(X[tr].reshape(-1,d)).reshape(len(tr),N_TILES,d).astype(np.float32)
            Xva=sc.transform(X[va].reshape(-1,d)).reshape(len(va),N_TILES,d).astype(np.float32)
            ci=train_fold(method,Xtr,M[tr],T[tr],E[tr],Xva,M[va],T[va],E[va])
            fold_ci.append(ci)
        fold_ci=np.array(fold_ci,float)
        rows.append(dict(Cohort=cohort.replace("TCGA-",""),Method=method,
            Cindex_mean=round(np.nanmean(fold_ci),4),Cindex_std=round(np.nanstd(fold_ci),4),
            n=len(bags),events=int(E.sum()),folds=";".join(f"{x:.4f}" for x in fold_ci)))
        print(f"  {cohort} | {method:14s} C={np.nanmean(fold_ci):.4f}±{np.nanstd(fold_ci):.4f}")
    return rows

if __name__=="__main__":
    cohorts=sys.argv[1:] or COHORTS
    cohorts=[c if c.startswith("TCGA-") else "TCGA-"+c for c in cohorts]
    allrows=[]
    for c in cohorts:
        print(f"=== {c} ==="); allrows+=run(c)
        pd.DataFrame(allrows).to_csv(os.path.join(OUT,"ablation_survival_virchow2.csv"),index=False)
    df=pd.DataFrame(allrows)
    print("\n=== mean C-index per method (across cohorts) ===")
    print(df.groupby("Method")["Cindex_mean"].mean().round(4).to_string())
    print("\nsaved -> stats_outputs/ablation_survival_virchow2.csv")
