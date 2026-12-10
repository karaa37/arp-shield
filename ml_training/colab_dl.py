# Colab: upload dedup_dataset_for_colab.npz, then run:  !python colab_dl.py   (GPU optional)
import numpy as np, pandas as pd, time, torch, torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
d = np.load("dedup_dataset_for_colab.npz", allow_pickle=True)
X, y, fold = d["X"], d["y"].astype(int), d["foldC"]
btr, bte = d["B_train_idx"], d["B_test_idx"]
dev = "cuda" if torch.cuda.is_available() else "cpu"

class CNN(nn.Module):
    def __init__(s, n):
        super().__init__()
        s.c = nn.Sequential(nn.Conv1d(1,32,3,padding=1), nn.ReLU(), nn.Conv1d(32,64,3,padding=1), nn.ReLU(), nn.AdaptiveMaxPool1d(8))
        s.f = nn.Sequential(nn.Flatten(), nn.Linear(512,64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64,1))
    def forward(s, x): return s.f(s.c(x.unsqueeze(1))).squeeze(1)

class CNNLSTM(nn.Module):
    def __init__(s, n):
        super().__init__()
        s.c = nn.Sequential(nn.Conv1d(1,32,3,padding=1), nn.ReLU(), nn.MaxPool1d(2))
        s.l = nn.LSTM(32, 64, batch_first=True)
        s.f = nn.Sequential(nn.Dropout(0.3), nn.Linear(64,1))
    def forward(s, x):
        h = s.c(x.unsqueeze(1)).transpose(1,2)
        return s.f(s.l(h)[0][:,-1]).squeeze(1)

def prep(Xtr, Xte):
    med = np.nanmedian(Xtr, axis=0); med = np.where(np.isnan(med), 0, med)
    f = lambda A: np.where(np.isnan(A), med, A)
    sc = StandardScaler().fit(f(Xtr))
    return sc.transform(f(Xtr)).astype("float32"), sc.transform(f(Xte)).astype("float32")

def run(M, Xtr, ytr, Xte, epochs=25, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    Xtr, Xte = prep(Xtr, Xte)
    # hold out 10% of train for early stopping
    n = len(Xtr); p = np.random.permutation(n); v = p[:n//10]; t = p[n//10:]
    m = M(Xtr.shape[1]).to(dev); opt = torch.optim.Adam(m.parameters(), 1e-3)
    pw = torch.tensor((ytr==0).sum()/max((ytr==1).sum(),1), dtype=torch.float32, device=dev)
    lf = nn.BCEWithLogitsLoss(pos_weight=pw)
    T = lambda a: torch.tensor(a, device=dev)
    xt, yt, xv, yv = T(Xtr[t]), T(ytr[t].astype("float32")), T(Xtr[v]), ytr[v]
    best, bs, curve = 1e9, None, []
    t0 = time.time()
    for ep in range(epochs):
        m.train(); q = torch.randperm(len(xt), device=dev); tl = 0
        for i in range(0, len(q), 256):
            b = q[i:i+256]; opt.zero_grad(); l = lf(m(xt[b]), yt[b]); l.backward(); opt.step(); tl += l.item()*len(b)
        m.eval()
        with torch.no_grad(): vl = lf(m(xv), T(yv.astype("float32"))).item()
        curve.append((tl/len(xt), vl))
        if vl < best: best, bs = vl, {k: x.clone() for k,x in m.state_dict().items()}
    fit = time.time()-t0; m.load_state_dict(bs); m.eval()
    t0 = time.time()
    with torch.no_grad(): s = torch.sigmoid(m(T(Xte))).cpu().numpy()
    return s, fit, (time.time()-t0)*1000/len(Xte)*1000, curve

def met(yt, s):
    p = (s >= 0.5).astype(int); tn, fp, fn, tp = confusion_matrix(yt, p).ravel()
    return dict(accuracy=accuracy_score(yt,p), precision=precision_score(yt,p,zero_division=0), recall=recall_score(yt,p),
                f1=f1_score(yt,p), roc_auc=roc_auc_score(yt,s), tn=tn, fp=fp, fn=fn, tp=tp)

rows, curves = [], {}
for name, M in [("CNN", CNN), ("CNN-LSTM", CNNLSTM)]:
    for seed in range(3):  # scenario B, 3 seeds on the fixed split
        s, fit, inf, cv = run(M, X[btr], y[btr], X[bte], seed=seed)
        rows.append(dict(scenario="B", model=name, seed=seed, fit_s=fit, infer_ms_per_1000=inf, **met(y[bte], s)))
        curves[f"{name}_B_{seed}"] = cv
    S = np.zeros(len(y))   # scenario C: out-of-fold over device groups
    for k in np.unique(fold):
        te = fold == k; s, *_ = run(M, X[~te], y[~te], X[te]); S[te] = s
    rows.append(dict(scenario="C_pooled", model=name, seed=-1, fit_s=np.nan, infer_ms_per_1000=np.nan, **met(y, S)))
    print(name, "done")
df = pd.DataFrame(rows); df.to_csv("dl_results.csv", index=False)
pd.DataFrame({k: pd.Series([f"{a:.5f}/{b:.5f}" for a,b in v]) for k,v in curves.items()}).to_csv("dl_curves.csv", index=False)
print(df.groupby(["scenario","model"])[["accuracy","precision","recall","f1","roc_auc"]].mean().round(3))
