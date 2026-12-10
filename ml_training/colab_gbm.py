# Colab: !pip -q install xgboost lightgbm ; upload dedup_dataset_for_colab.npz ; !python colab_gbm.py
import numpy as np, pandas as pd, time
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
d = np.load("dedup_dataset_for_colab.npz", allow_pickle=True)
X, y, fold = d["X"], d["y"].astype(int), d["foldC"]; btr, bte = d["B_train_idx"], d["B_test_idx"]
spw = lambda yy: (yy == 0).sum() / max((yy == 1).sum(), 1)
MODELS = {
 "XGBoost":  lambda yy, s: XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw(yy), eval_metric="logloss", n_jobs=-1, random_state=s),
 "LightGBM": lambda yy, s: LGBMClassifier(n_estimators=300, learning_rate=0.1, num_leaves=31, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw(yy), n_jobs=-1, random_state=s, verbose=-1),
}  # both handle NaN natively (no imputation), same as keeping NaN in the npz
def met(yt, s):
    p = (s >= 0.5).astype(int); tn, fp, fn, tp = confusion_matrix(yt, p).ravel()
    return dict(accuracy=accuracy_score(yt,p), precision=precision_score(yt,p,zero_division=0), recall=recall_score(yt,p), f1=f1_score(yt,p), roc_auc=roc_auc_score(yt,s), tn=tn, fp=fp, fn=fn, tp=tp)
rows, imps = [], {}
for name, mk in MODELS.items():
    for seed in range(5):
        m = mk(y[btr], seed); t0 = time.time(); m.fit(X[btr], y[btr]); fit = time.time() - t0
        t0 = time.time(); s = m.predict_proba(X[bte])[:, 1]; inf = (time.time() - t0) * 1e6 / len(bte)
        rows.append(dict(scenario="B", model=name, seed=seed, fit_s=fit, infer_ms_per_1000=inf, **met(y[bte], s)))
        if seed == 0: imps[name] = m.feature_importances_
    S = np.zeros(len(y))
    for k in np.unique(fold):
        te = fold == k; m = mk(y[~te], 0); m.fit(X[~te], y[~te]); S[te] = m.predict_proba(X[te])[:, 1]
    rows.append(dict(scenario="C_pooled", model=name, seed=-1, fit_s=np.nan, infer_ms_per_1000=np.nan, **met(y, S)))
df = pd.DataFrame(rows); df.to_csv("gbm_results.csv", index=False)
pd.DataFrame(imps, index=d["feature_names"]).sort_values("XGBoost", ascending=False).to_csv("gbm_importance.csv")
print(df.groupby(["scenario", "model"])[["accuracy", "precision", "recall", "f1", "roc_auc"]].mean().round(3))
