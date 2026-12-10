"""Figures, tables and diagrams from the experiment outputs. Usage: python3 -I make_figures.py <out_dir>"""
import os, sys, json, pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.metrics import roc_curve

OUT = sys.argv[1]
FIG = f"{OUT}/figs"; TAB = f"{OUT}/tables"
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#ffffff"
# validated categorical slots 1-4 (blue, orange, aqua, yellow), assigned per entity, fixed order
COL = {"No-ML baseline": "#2a78d6", "Random Forest": "#eb6834",
       "Gradient Boosting": "#1baf7a", "MLP (neural net)": "#eda100"}
LS = {"No-ML baseline": "-", "Random Forest": "--", "Gradient Boosting": "-.", "MLP (neural net)": ":"}
MODELS = list(COL)
RENAME = {"Statistical threshold (no ML)": "No-ML baseline"}
SA = "A: raw (with duplicates)"
SB = "B: de-duplicated, random split"
SC = "C*: unseen devices, pooled over folds"
SCEN_LABEL = {SA: "A  Raw data\n(with duplicates)", SB: "B  De-duplicated\nrandom split",
              SC: "C  De-duplicated, unseen\ndevices (pooled folds)"}

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
})

stats = json.load(open(f"{OUT}/stats.json"))
res = pd.read_csv(f"{OUT}/results_runs.csv")
res["model"] = res["model"].replace(RENAME)
aux = pickle.load(open(f"{OUT}/aux.pkl", "rb"))
roc = {(s, RENAME.get(m, m)): v for (s, m), v in aux["roc"].items()}


def grid_y(ax):
    ax.yaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(f"{FIG}/{name}", dpi=200, bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------- summary numbers
def agg(scen, model, col):
    v = res[(res.scenario == scen) & (res.model == model)][col].astype(float)
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else np.nan)


# ================================================================ fig1 data cleaning
fig, ax = plt.subplots(figsize=(7.2, 4.3))
x = np.arange(2); w = 0.36
normal = [stats["raw_normal"], stats["dedup_normal"]]
arp = [stats["raw_arp"], stats["dedup_arp"]]
b1 = ax.bar(x - w / 2, normal, w - 0.03, color=COL["No-ML baseline"], label="Normal")
b2 = ax.bar(x + w / 2, arp, w - 0.03, color=COL["Random Forest"], label="MITM ARP spoofing")
for bars in (b1, b2):
    for r in bars:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 600, f"{int(r.get_height()):,}",
                ha="center", va="bottom", fontsize=9, color=INK)
ax.set_xticks(x); ax.set_xticklabels(["Raw subset (as in published studies)", "After removing duplicates\nand conflicting rows"])
ax.set_ylabel("Flows"); grid_y(ax)
drop = 100 * (1 - stats["dedup_arp"] / stats["raw_arp"])
ax.set_title(f"{drop:.0f}% of ARP-spoofing flows are duplicates or conflicting rows", loc="left", fontsize=11, color=INK)
ax.legend(frameon=False, loc="upper right")
save(fig, "fig1_data_cleaning.png")

# ================================================================ fig2 F1 by scenario
fig, ax = plt.subplots(figsize=(9.2, 4.8))
scens = [SA, SB, SC]
bw = 0.19
for i, m in enumerate(MODELS):
    xs, ys, es = [], [], []
    for j, s in enumerate(scens):
        mu, sd = agg(s, m, "f1")
        xs.append(j + (i - 1.5) * (bw + 0.02)); ys.append(mu); es.append(0 if np.isnan(sd) else sd)
    ax.bar(xs, ys, bw, color=COL[m], label=m, yerr=es, error_kw=dict(ecolor=INK2, lw=0.8, capsize=2))
    for xx, yy, ee in zip(xs, ys, es):
        ax.text(xx, yy + ee + 0.012, f"{yy:.2f}", ha="center", va="bottom", fontsize=8, color=INK)
ax.set_xticks(range(3)); ax.set_xticklabels([SCEN_LABEL[s] for s in scens])
ax.set_ylim(0, 1.12); ax.set_ylabel("F1-score (MITM ARP spoofing class)"); grid_y(ax)
ax.set_title("ML F1 drops on unseen devices; the simple rule does not", loc="left", fontsize=11)
ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.17))
save(fig, "fig2_f1_by_scenario.png")

# ================================================================ fig3 ROC
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
for ax, s, ttl in zip(axes, [SB, SC], ["B  De-duplicated, random split", "C  Unseen devices (pooled folds)"]):
    ax.plot([0, 1], [0, 1], color=GRID, lw=1.2)
    for m in MODELS:
        if (s, m) not in roc:
            continue
        yt, sc = roc[(s, m)]
        fpr, tpr, _ = roc_curve(yt, sc)
        auc = res[(res.scenario == s) & (res.model == m)].roc_auc.astype(float).mean()
        ax.plot(fpr, tpr, color=COL[m], ls=LS[m], lw=2, label=f"{m}  (AUC {auc:.3f})")
    ax.set_title(ttl, loc="left", fontsize=10.5); ax.set_xlabel("False-positive rate")
    ax.legend(frameon=False, loc="lower right", fontsize=8.5); grid_y(ax)
axes[0].set_ylabel("True-positive rate (recall)")
save(fig, "fig3_roc_curves.png")

# ================================================================ fig4 confusion matrices
def best_ml(s):
    d = res[(res.scenario == s) & res.model.isin(MODELS[1:])].groupby("model").f1.mean()
    return d.idxmax()


def cm_of(s, m):
    d = res[(res.scenario == s) & (res.model == m)]
    return np.array([[d.tn.sum(), d.fp.sum()], [d.fn.sum(), d.tp.sum()]], dtype=float)


panels = [(SB, best_ml(SB)), (SC, best_ml(SC)), (SC, "No-ML baseline")]
fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9))
for ax, (s, m) in zip(axes, panels):
    cm = cm_of(s, m); pct = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{int(cm[i, j]):,}\n({100 * pct[i, j]:.1f}%)", ha="center", va="center",
                    fontsize=9.5, color="white" if pct[i, j] > 0.55 else INK)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Normal", "ARP spoof"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["Normal", "ARP spoof"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"{'B' if s == SB else 'C'}  {m}", loc="left", fontsize=10)
    for sp in ax.spines.values():
        sp.set_visible(False)
fig.tight_layout()
save(fig, "fig4_confusion_matrices.png")

# ================================================================ fig5 MLP training curves
fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
for s, c, lab in [(SA, COL["No-ML baseline"], "A  with duplicates"), (SB, COL["Random Forest"], "B  de-duplicated")]:
    if s in aux["curves"]:
        cv = aux["curves"][s]
        axes[0].plot(range(1, len(cv["loss"]) + 1), cv["loss"], color=c, lw=2, label=lab)
        axes[1].plot(range(1, len(cv["val"]) + 1), cv["val"], color=c, lw=2, label=lab)
axes[0].set_title("Training loss (MLP)", loc="left", fontsize=10.5); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
axes[1].set_title("Validation accuracy (MLP)", loc="left", fontsize=10.5); axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy")
for ax in axes:
    ax.legend(frameon=False); grid_y(ax)
save(fig, "fig5_mlp_training_curves.png")

# ================================================================ fig6 permutation importance
imp = pd.read_csv(f"{OUT}/permutation_importance.csv").head(12).iloc[::-1]
fig, ax = plt.subplots(figsize=(7.4, 4.6))
ax.barh(imp.feature, imp.importance, xerr=imp["std"], color=COL["No-ML baseline"], height=0.62,
        error_kw=dict(ecolor=INK2, lw=0.8, capsize=2))
for yy, v in enumerate(imp.importance):
    ax.text(v + imp["std"].iloc[yy] + 0.002, yy, f"{v:.3f}", va="center", fontsize=8.5, color=INK)
ax.set_xlabel("Drop in F1 when the feature is shuffled"); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.set_title(f"What the best model relies on ({stats['best_ml_model_B']}, scenario B)", loc="left", fontsize=11)
save(fig, "fig6_feature_importance.png")


# ================================================================ diagrams
def box(ax, x, y, w, h, text, fc="#f4f3ef", ec=INK2, fs=9, dashed=False, bold=False):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec=ec,
                       lw=1.4, ls="--" if dashed else "-")
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(ax, p1, p2):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=14, lw=1.5, color=INK2))


# --- fig8: experiment pipeline
fig, ax = plt.subplots(figsize=(13, 3.6)); ax.set_xlim(0, 13); ax.set_ylim(0, 3.6); ax.axis("off")
steps = [
    ("IoTID20\n(CICFlowMeter flows)\n625,783 flows", "#eaf1fb"),
    (f"Select classes\nNormal + MITM ARP\n{stats['raw_rows']:,} flows", "#eaf1fb"),
    (f"Clean\n- drop IDs, ports, constants\n- inf to NaN, signed log\n- remove duplicates/conflicts\n{stats['dedup_rows']:,} flows", "#eaf1fb"),
    ("Split\nB random 70/30 (x5)\nC unseen devices\n(5-fold by Src_IP)", "#eaf1fb"),
    ("Models\nNo-ML threshold rule\nRandom Forest\nGradient Boosting\nMLP  |  CNN-LSTM (Colab)", "#fdeee6"),
    ("Evaluate\nAcc, Prec, Recall, F1, AUC\nconfusion matrix, ROC\npermutation importance", "#e6f6ef"),
]
bw_, gap = 1.9, 0.30
for i, (t, fc) in enumerate(steps):
    xx = 0.15 + i * (bw_ + gap)
    box(ax, xx, 0.6, bw_, 2.4, t, fc=fc, fs=8.6)
    if i < len(steps) - 1:
        arrow(ax, (xx + bw_ + 0.02, 1.8), (xx + bw_ + gap - 0.02, 1.8))
ax.text(0.15, 3.35, "Experimental pipeline", fontsize=11.5, fontweight="bold", color=INK)
save(fig, "fig8_pipeline.png")

# --- fig9: proposed hybrid ARP-Shield architecture
fig, ax = plt.subplots(figsize=(12.5, 5.2)); ax.set_xlim(0, 12.5); ax.set_ylim(0, 5.2); ax.axis("off")
ax.text(0.15, 4.9, "Proposed hybrid ARP-Shield architecture", fontsize=11.5, fontweight="bold", color=INK)
box(ax, 0.2, 1.9, 2.1, 1.4, "Packet capture\n(Scapy, NIC)\nARP frames + flow stats", fc="#eaf1fb")
box(ax, 3.1, 3.0, 3.0, 1.3, "Layer 1 - rules (ARP-Shield)\nIP-MAC binding check\nARP reply-rate surge window", fc="#eaf1fb")
box(ax, 3.1, 0.5, 3.0, 1.5, "Layer 2 - ML detector\nflow features to classifier\n(RF / GB / MLP / CNN-LSTM)\nevaluated offline on IoTID20", fc="#fdeee6")
box(ax, 6.9, 1.9, 2.3, 1.4, "Decision fusion\nalert if rule fires\nOR ML score >= threshold", fc="#f4f3ef", dashed=True)
box(ax, 10.0, 3.0, 2.3, 1.3, "Secure alerting\nsigned / append-only log\nrate-limited alerts", fc="#e6f6ef", dashed=True)
box(ax, 10.0, 0.9, 2.3, 1.3, "Hardening\ngateway-MAC watch\nstatic ARP for critical hosts", fc="#e6f6ef", dashed=True)
arrow(ax, (2.32, 2.9), (3.08, 3.6)); arrow(ax, (2.32, 2.3), (3.08, 1.4))
arrow(ax, (6.12, 3.6), (6.88, 2.9)); arrow(ax, (6.12, 1.4), (6.88, 2.3))
arrow(ax, (9.22, 2.9), (9.98, 3.5)); arrow(ax, (9.22, 2.3), (9.98, 1.6))
ax.text(0.2, 0.35, "Solid border: built or evaluated.   Dashed border: planned.", fontsize=8.5, color=INK2)
save(fig, "fig9_hybrid_architecture.png")

# ================================================================ tables
def fmt(mu, sd, d=3):
    return f"{mu:.{d}f}" if np.isnan(sd) else f"{mu:.{d}f} ± {sd:.{d}f}"


rows = []
order = MODELS + ["Src_IP lookup (shortcut check)"]
for s in [SA, SB, SC]:
    for m in order:
        d = res[(res.scenario == s) & (res.model == m)]
        if d.empty:
            continue
        r = {"Scenario": s, "Model": m}
        for col, nm in [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("roc_auc", "ROC-AUC")]:
            mu, sd = agg(s, m, col); r[nm] = fmt(mu, sd)
        rows.append(r)
main = pd.DataFrame(rows); main.to_csv(f"{TAB}/table_main_results.csv", index=False)

eff = []
for m in MODELS:
    d = res[(res.scenario == SB) & (res.model == m)]
    eff.append({"Model": m, "Train time (s)": f"{d.fit_s.astype(float).mean():.2f}",
                "Inference (ms per 1,000 flows)": f"{d.infer_ms_per_1000.astype(float).mean():.2f}"})
pd.DataFrame(eff).to_csv(f"{TAB}/table_efficiency.csv", index=False)

clean = pd.DataFrame([
    {"Item": "Normal flows", "Raw": stats["raw_normal"], "After cleaning": stats["dedup_normal"]},
    {"Item": "MITM ARP spoofing flows", "Raw": stats["raw_arp"], "After cleaning": stats["dedup_arp"]},
    {"Item": "Total", "Raw": stats["raw_rows"], "After cleaning": stats["dedup_rows"]},
])
clean.to_csv(f"{TAB}/table_data_cleaning.csv", index=False)


def md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


with open(f"{TAB}/tables.md", "w") as f:
    f.write("## Data cleaning\n\n" + md(clean) + "\n\n## Main results (mean ± std over repeats; C is pooled over folds)\n\n" + md(main) +
            "\n\n## Efficiency (scenario B)\n\n" + md(pd.DataFrame(eff)) + "\n")
print("figures:", sorted(os.listdir(FIG))); print("tables:", sorted(os.listdir(TAB)))
