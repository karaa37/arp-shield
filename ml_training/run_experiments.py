"""ARP-Shield: Normal vs MITM-ARP-Spoofing on IoTID20 (CICFlowMeter flow features).

Scenarios
  A  raw data incl. exact duplicates, stratified random 70/30 (paper-style, 5 repeats)
  B  de-duplicated, conflicting duplicates removed, stratified random 70/30 (5 repeats)
  C  de-duplicated, grouped by Src_IP (test devices never seen in training), 5-fold

Models: statistical threshold rule (no ML), Random Forest, HistGradientBoosting, MLP.
Usage: python3 -I run_experiments.py <csv> <out_dir> [quick]
"""
import sys, time, json, pickle, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, roc_curve)
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")
DATA, OUT = sys.argv[1], sys.argv[2]
QUICK = len(sys.argv) > 3 and sys.argv[3] == "quick"
N_REP = 2 if QUICK else 5
SEED = 42
POS = "MITM ARP Spoofing"


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ load + clean
df = pd.read_csv(DATA, low_memory=False)
sub = df[df.Cat.isin(["Normal", POS])].copy().reset_index(drop=True)
sub["y"] = (sub.Cat == POS).astype(int)
ID_COLS = ["Flow_ID", "Src_IP", "Src_Port", "Dst_IP", "Dst_Port", "Timestamp",
           "Label", "Cat", "Sub_Cat", "y"]
feat_cols = [c for c in sub.columns if c not in ID_COLS]
X = sub[feat_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
const = [c for c in X.columns if X[c].nunique(dropna=True) <= 1]
X = X.drop(columns=const)
feat_cols = list(X.columns)
# stateless signed-log transform (no leakage): tames heavy-tailed flow features
Xv = X.values.astype(np.float64)
Xv = np.sign(Xv) * np.log1p(np.abs(Xv))
X = pd.DataFrame(Xv, columns=feat_cols)
y_all = sub["y"].values
groups_all = sub["Src_IP"].values
log(f"subset rows={len(sub)}  features={len(feat_cols)}  dropped constant={len(const)}")

# hashes for duplicate handling
h = pd.util.hash_pandas_object(X.fillna(-9e9), index=False).values
key = pd.DataFrame({"h": h, "y": y_all})
dup_rows = key.duplicated(keep="first").values          # exact duplicate of an earlier row
conflict = key.groupby("h")["y"].transform("nunique").values > 1
keep_dedup = (~dup_rows) & (~conflict)
stats = {
    "raw_rows": int(len(sub)),
    "raw_normal": int((y_all == 0).sum()), "raw_arp": int((y_all == 1).sum()),
    "dup_rows_removed": int(dup_rows.sum()),
    "conflicting_rows_removed": int((conflict & ~dup_rows).sum()),
    "dedup_rows": int(keep_dedup.sum()),
    "dedup_normal": int(((y_all == 0) & keep_dedup).sum()),
    "dedup_arp": int(((y_all == 1) & keep_dedup).sum()),
    "n_features": len(feat_cols), "feature_names": feat_cols,
    "src_ip_groups_dedup": int(pd.Series(groups_all[keep_dedup]).nunique()),
}
_ts = pd.to_datetime(sub["Timestamp"], format="%d/%m/%Y %I:%M:%S %p", errors="coerce")
for cname, cy in (("normal", 0), ("arp", 1)):
    stats[f"time_window_{cname}"] = [str(_ts[y_all == cy].min()), str(_ts[y_all == cy].max())]
for cname, cy in (("normal", 0), ("arp", 1)):
    vc = pd.Series(groups_all[y_all == cy]).value_counts()
    stats[f"top_src_ip_{cname}"] = {k: round(float(v) / vc.sum(), 3) for k, v in vc.head(3).items()}
log({k: v for k, v in stats.items() if k != "feature_names"})


# ------------------------------------------------------------------ models
def make_models():
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=30 if QUICK else 100, n_jobs=2,
            class_weight="balanced_subsample", random_state=0),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=100 if QUICK else 200, early_stopping=True, random_state=0),
        "MLP (neural net)": MLPClassifier(
            hidden_layer_sizes=(128, 64), early_stopping=True,
            max_iter=60 if QUICK else 150, n_iter_no_change=10, random_state=0),
    }


def fit_threshold_rule(Xtr, ytr, nq=64):
    """Best single-feature threshold (statistical rule, no learning beyond one cut)."""
    best = (-1.0, 0, 0.0, 1)
    qs = np.linspace(0.02, 0.98, nq)
    P = ytr.sum()
    for j in range(Xtr.shape[1]):
        col = Xtr[:, j]
        for t in np.unique(np.quantile(col, qs)):
            for s in (1, -1):
                pred = s * (col - t) > 0
                tp = np.sum(pred & (ytr == 1)); fp = np.sum(pred & (ytr == 0))
                fn = P - tp
                f1 = 2 * tp / max(2 * tp + fp + fn, 1)
                if f1 > best[0]:
                    best = (f1, j, t, s)
    return best  # f1, feature idx, threshold, sign


def metrics(y, pred, score):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(accuracy=accuracy_score(y, pred),
                precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0),
                f1=f1_score(y, pred, zero_division=0),
                roc_auc=roc_auc_score(y, score) if len(np.unique(y)) > 1 else np.nan,
                fpr=fp / max(fp + tn, 1), fnr=fn / max(fn + tp, 1),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


# ------------------------------------------------------------------ splits
def splits():
    idx_all = np.arange(len(sub))
    # A: raw incl. duplicates
    sss = StratifiedShuffleSplit(n_splits=N_REP, test_size=0.30, random_state=SEED)
    for r, (tr, te) in enumerate(sss.split(idx_all, y_all)):
        yield "A: raw (with duplicates)", r, tr, te
    idx_d = idx_all[keep_dedup]
    sss = StratifiedShuffleSplit(n_splits=N_REP, test_size=0.30, random_state=SEED)
    for r, (tr, te) in enumerate(sss.split(idx_d, y_all[idx_d])):
        yield "B: de-duplicated, random split", r, idx_d[tr], idx_d[te]
    sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for r, (tr, te) in enumerate(sgk.split(idx_d, y_all[idx_d], groups_all[idx_d])):
        if QUICK and r >= 2:
            break
        yield "C: de-duplicated, unseen devices", r, idx_d[tr], idx_d[te]


def ip_lookup_score(tr, te):
    """Shortcut check: predict from Src_IP identity only (target encoding of the train set)."""
    d = pd.DataFrame({"g": groups_all[tr], "y": y_all[tr]}).groupby("g")["y"].mean()
    return pd.Series(groups_all[te]).map(d).fillna(y_all[tr].mean()).values


SCEN_C = "C: de-duplicated, unseen devices"
rows, roc_store, curves, kept_models, arrays = [], {}, {}, {}, {}
oof = {}            # scenario C: out-of-fold predictions per model, pooled afterwards
foldC = np.full(len(sub), -1, dtype=np.int8)
for scen, r, tr, te in splits():
    if scen == SCEN_C:
        foldC[te] = r
    ytr, yte = y_all[tr], y_all[te]
    imp = SimpleImputer(strategy="median").fit(X.values[tr])
    sc = StandardScaler().fit(imp.transform(X.values[tr]))
    Xtr = sc.transform(imp.transform(X.values[tr]))
    Xte = sc.transform(imp.transform(X.values[te]))
    extra = {}
    if scen.startswith("A"):
        trh = set(h[tr].tolist())
        extra["test_rows_seen_in_train_pct"] = 100 * float(np.mean([v in trh for v in h[te]]))
    if scen.startswith("C"):
        extra["test_devices"] = int(pd.Series(groups_all[te]).nunique())
    log(f"\n[{scen}] run {r}: train={len(tr)} test={len(te)} "
        f"test_arp={int(yte.sum())} test_normal={int((yte == 0).sum())} {extra}")

    # --- baseline (no ML)
    t0 = time.time(); f1b, j, thr, sgn = fit_threshold_rule(Xtr, ytr); fit_t = time.time() - t0
    t0 = time.time(); score = sgn * (Xte[:, j] - thr); pred = (score > 0).astype(int)
    inf_ms = (time.time() - t0) / len(te) * 1000 * 1000
    m = metrics(yte, pred, score)
    m.update(scenario=scen, run=r, model="Statistical threshold (no ML)", fit_s=fit_t,
             infer_ms_per_1000=inf_ms, rule_feature=feat_cols[j], **extra)
    rows.append(m); log("  baseline", {k: round(v, 4) for k, v in m.items() if k in ("accuracy", "f1", "roc_auc")}, feat_cols[j])
    if r == 0:
        roc_store[(scen, "Statistical threshold (no ML)")] = (yte, score)
    if scen == SCEN_C:
        oof.setdefault("Statistical threshold (no ML)", []).append((yte, score, pred))

    # --- shortcut check: Src_IP identity only (not a real detector)
    sc_ip = ip_lookup_score(tr, te); pred_ip = (sc_ip >= 0.5).astype(int)
    m = metrics(yte, pred_ip, sc_ip)
    m.update(scenario=scen, run=r, model="Src_IP lookup (shortcut check)", fit_s=0.0,
             infer_ms_per_1000=0.0, **extra)
    rows.append(m); log("  Src_IP lookup     ", {k: round(v, 4) for k, v in m.items() if k in ("accuracy", "f1", "roc_auc")})
    if scen == SCEN_C:
        oof.setdefault("Src_IP lookup (shortcut check)", []).append((yte, sc_ip, pred_ip))

    # --- ML models
    for name, mdl in make_models().items():
        t0 = time.time(); mdl.fit(Xtr, ytr); fit_t = time.time() - t0
        t0 = time.time(); proba = mdl.predict_proba(Xte)[:, 1]
        inf_ms = (time.time() - t0) / len(te) * 1000 * 1000
        pred = (proba >= 0.5).astype(int)
        m = metrics(yte, pred, proba)
        m.update(scenario=scen, run=r, model=name, fit_s=fit_t, infer_ms_per_1000=inf_ms, **extra)
        rows.append(m)
        log(f"  {name:18s}", {k: round(v, 4) for k, v in m.items() if k in ("accuracy", "f1", "roc_auc")}, f"fit {fit_t:.1f}s")
        if scen == SCEN_C:
            oof.setdefault(name, []).append((yte, proba, pred))
        if r == 0:
            roc_store[(scen, name)] = (yte, proba)
            kept_models[(scen, name)] = (mdl, Xte, yte)
            if name.startswith("MLP"):
                curves[scen] = dict(loss=list(mdl.loss_curve_), val=list(mdl.validation_scores_))
    if r == 0 and (scen.startswith("B") or scen.startswith("C")):
        arrays[scen[0]] = dict(Xtr=Xtr.astype(np.float32), ytr=ytr, Xte=Xte.astype(np.float32), yte=yte)
    pd.DataFrame(rows).to_csv(f"{OUT}/results_runs.csv", index=False)

# pooled out-of-fold evaluation for scenario C (each row scored by a model that never saw its Src_IP)
SCEN_CP = "C*: unseen devices, pooled over folds"
for name, parts in oof.items():
    yt = np.concatenate([p[0] for p in parts]); sc_ = np.concatenate([p[1] for p in parts])
    pr = np.concatenate([p[2] for p in parts])
    m = metrics(yt, pr, sc_)
    m.update(scenario=SCEN_CP, run="pooled", model=name, fit_s=np.nan, infer_ms_per_1000=np.nan)
    rows.append(m)
    roc_store[(SCEN_CP, name)] = (yt, sc_)
    log(f"  pooled C  {name:30s}", {k: round(m[k], 4) for k in ("accuracy", "f1", "roc_auc")})

res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/results_runs.csv", index=False)

# ------------------------------------------------------------------ permutation importance (best ML model, scenario B run 0: 10k test rows)
scenB = "B: de-duplicated, random split"
cands = {k[1]: v for k, v in kept_models.items() if k[0] == scenB}
best_name = res[(res.scenario == scenB) & (res.run == 0) & res.model.isin(cands)].sort_values("f1").iloc[-1].model
mdl, Xte, yte = cands[best_name]
rng = np.random.RandomState(0)
sel = rng.choice(len(yte), size=min(4000, len(yte)), replace=False)
pi = permutation_importance(mdl, Xte[sel], yte[sel], scoring="f1", n_repeats=3, random_state=0, n_jobs=2)
imp_df = pd.DataFrame({"feature": feat_cols, "importance": pi.importances_mean, "std": pi.importances_std})
imp_df = imp_df.sort_values("importance", ascending=False)
imp_df.to_csv(f"{OUT}/permutation_importance.csv", index=False)
log("\nbest ML model (scenario B, run 0):", best_name)
log(imp_df.head(10).to_string(index=False))

# ------------------------------------------------------------------ save
summ = (res.groupby(["scenario", "model"])
        [["accuracy", "precision", "recall", "f1", "roc_auc", "fpr", "fnr", "fit_s", "infer_ms_per_1000"]]
        .agg(["mean", "std"]))
summ.columns = [f"{a}_{b}" for a, b in summ.columns]
summ.reset_index().to_csv(f"{OUT}/results_summary.csv", index=False)
stats["best_ml_model_B"] = best_name
stats["n_repeats"] = N_REP
leak = res[res.scenario.str.startswith("A")]["test_rows_seen_in_train_pct"].mean()
stats["scenarioA_test_rows_seen_in_train_pct_mean"] = float(leak)
fold_f1 = res[res.scenario == SCEN_C].groupby("model")["f1"].agg(["min", "max"])
stats["scenarioC_per_fold_f1_min_max"] = {k: [float(a), float(b)] for k, (a, b) in fold_f1.iterrows()}
json.dump(stats, open(f"{OUT}/stats.json", "w"), indent=2)
pickle.dump(dict(roc=roc_store, curves=curves), open(f"{OUT}/aux.pkl", "wb"))
# portable split file so the Colab CNN/LSTM script reproduces exactly the same splits
idx_d = np.arange(len(sub))[keep_dedup]
b_tr, b_te = next(StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED).split(idx_d, y_all[idx_d]))
g_codes = pd.factorize(groups_all)[0]
np.savez_compressed(f"{OUT}/dedup_dataset_for_colab.npz",
                    X=X.values[keep_dedup].astype(np.float32), y=y_all[keep_dedup],
                    groups=g_codes[keep_dedup], foldC=foldC[keep_dedup],
                    B_train_idx=b_tr, B_test_idx=b_te, feature_names=np.array(feat_cols))
log("\nDONE. Summary:")
log(summ[["accuracy_mean", "precision_mean", "recall_mean", "f1_mean", "roc_auc_mean"]].round(4).to_string())
