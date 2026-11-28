"""
08_train_evaluate.py
====================
Train and evaluate landslide susceptibility models.

Pipeline
--------
1.  Load training_table.parquet; split into X, y, groups (block_id).
2.  VIF-based iterative feature selection (drop VIF > 10).
3.  5-fold GroupKFold (spatial CV) + 5-fold StratifiedKFold (naive CV)
    benchmark for RandomForest, XGBoost, LightGBM.
4.  Select best model (highest spatial-CV ROC-AUC), retrain on full data.
5.  Save model + preprocess_params.json (kept features, VIF table).
6.  Generate publication-quality figures:
      a. Out-of-fold ROC & PR curves (all three models)
      b. Feature correlation heatmap
      c. SHAP beeswarm summary
      d. Top-3 SHAP dependence plots
"""

import json
import warnings
import joblib
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    f1_score, cohen_kappa_score,
    roc_curve, precision_recall_curve,
)
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor
import shap
warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT   = Path(__file__).resolve().parent.parent
DATA   = ROOT / "data" / "processed" / "training_table.parquet"
PARAMS = ROOT / "outputs" / "models" / "preprocess_params.json"
MODEL_OUT = ROOT / "outputs" / "models" / "best_landslide_model.joblib"
FIG_DIR   = ROOT / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)

SEED = 42
VIF_THRESH = 10.0
N_FOLDS = 5

PALETTE = {
    "RandomForest": "#2196F3",
    "XGBoost":      "#FF5722",
    "LightGBM":     "#4CAF50",
}

# ══════════════════════════════════════════════════════════════════════════════
# 1  — Load data
# ══════════════════════════════════════════════════════════════════════════════

def load_data():
    print("[1/8] Loading training table …")
    df = pd.read_parquet(DATA)
    meta_cols = {"x", "y", "label", "block_id"}
    feat_cols  = [c for c in df.columns if c not in meta_cols]
    X = df[feat_cols].astype("float32")
    y = df["label"].values
    groups = df["block_id"].values
    print(f"   {len(df):,} samples  ×  {len(feat_cols)} features")
    print(f"   Classes: {np.bincount(y.astype(int))}")
    return X, y, groups, feat_cols


# ══════════════════════════════════════════════════════════════════════════════
# 2  — Iterative VIF elimination
# ══════════════════════════════════════════════════════════════════════════════

def compute_vif(X: pd.DataFrame) -> pd.Series:
    arr = X.values.astype(float)
    vif_vals = [variance_inflation_factor(arr, i) for i in range(arr.shape[1])]
    return pd.Series(vif_vals, index=X.columns)


def vif_filter(X: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n[2/8] Iterative VIF filtering (threshold = 10) …")
    X_work = X.copy()
    history = []
    iteration = 0
    while True:
        vif = compute_vif(X_work)
        max_vif = vif.max()
        history.append({"iter": iteration, "features": list(X_work.columns),
                         "vif": vif.to_dict(), "max_vif": max_vif})
        if max_vif <= VIF_THRESH:
            print(f"   ✓ All VIFs ≤ {VIF_THRESH} after {iteration} removals")
            break
        worst = vif.idxmax()
        print(f"   iter {iteration+1}: drop '{worst}' (VIF={max_vif:.2f})")
        X_work = X_work.drop(columns=[worst])
        iteration += 1
    final_vif = compute_vif(X_work)
    vif_table = final_vif.reset_index().rename(columns={"index": "feature", 0: "VIF"})
    print("\n   Final VIF table:")
    for _, row in vif_table.iterrows():
        print(f"     {row['feature']:<22} VIF = {row['VIF']:.3f}")
    return X_work, vif_table


# ══════════════════════════════════════════════════════════════════════════════
# 3  — Build model zoo
# ══════════════════════════════════════════════════════════════════════════════

def get_models():
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=400, max_features="sqrt", min_samples_leaf=5,
            class_weight="balanced", n_jobs=-1, random_state=SEED,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=400, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, use_label_encoder=False,
            eval_metric="logloss", n_jobs=-1, random_state=SEED, verbosity=0,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=63,
            subsample=0.8, colsample_bytree=0.8,
            class_weight="balanced", n_jobs=-1, random_state=SEED, verbose=-1,
        ),
    }


# ══════════════════════════════════════════════════════════════════════════════
# 4  — Cross-validation helpers
# ══════════════════════════════════════════════════════════════════════════════

def _eval_fold(model, X_tr, y_tr, X_val, y_val):
    model.fit(X_tr, y_tr)
    prob = model.predict_proba(X_val)[:, 1]
    pred = (prob >= 0.5).astype(int)
    return {
        "roc_auc": roc_auc_score(y_val, prob),
        "pr_auc":  average_precision_score(y_val, prob),
        "f1":      f1_score(y_val, pred, zero_division=0),
        "kappa":   cohen_kappa_score(y_val, pred),
        "prob":    prob,
        "y_val":   y_val,
    }


def cross_validate_model(name, model_cls, X, y, groups):
    """Run both GroupKFold and StratifiedKFold, return metric dicts + oof probs."""
    from sklearn.base import clone

    gkf = GroupKFold(n_splits=N_FOLDS)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    results = {"spatial": [], "naive": []}
    oof_spatial = {"prob": np.zeros(len(y)), "done": np.zeros(len(y), dtype=bool)}

    for cv_name, splitter, split_args in [
        ("spatial", gkf, (X.values, y, groups)),
        ("naive",   skf, (X.values, y)),
    ]:
        print(f"   {name:<14} {cv_name} CV: ", end="", flush=True)
        for fold_i, (tr_idx, val_idx) in enumerate(splitter.split(*split_args)):
            m = clone(model_cls)
            fold_res = _eval_fold(
                m,
                X.values[tr_idx], y[tr_idx],
                X.values[val_idx], y[val_idx],
            )
            results[cv_name].append(fold_res)
            if cv_name == "spatial":
                oof_spatial["prob"][val_idx]  = fold_res["prob"]
                oof_spatial["done"][val_idx]  = True
            print(f"[{fold_i+1}]", end="", flush=True)
        print()

    return results, oof_spatial["prob"]


# ══════════════════════════════════════════════════════════════════════════════
# 5  — Benchmark all models
# ══════════════════════════════════════════════════════════════════════════════

def benchmark(X, y, groups):
    print("\n[3/8] Benchmarking models (GroupKFold + StratifiedKFold) …")
    models = get_models()
    all_results   = {}
    oof_probs_all = {}

    for name, mdl in models.items():
        results, oof_prob = cross_validate_model(name, mdl, X, y, groups)
        all_results[name]   = results
        oof_probs_all[name] = oof_prob

    # Summarise
    print("\n" + "=" * 90)
    header = f"{'Model':<14} {'CV':<8} {'ROC-AUC':>12} {'PR-AUC':>12} {'F1':>10} {'Kappa':>10}"
    print(header)
    print("=" * 90)
    summary = {}
    for name, res in all_results.items():
        for cv_type, folds in res.items():
            roc  = [f["roc_auc"] for f in folds]
            pr   = [f["pr_auc"]  for f in folds]
            f1   = [f["f1"]      for f in folds]
            kap  = [f["kappa"]   for f in folds]
            line = (f"{name:<14} {cv_type:<8} "
                    f"{np.mean(roc):>7.4f}±{np.std(roc):.4f}  "
                    f"{np.mean(pr):>7.4f}±{np.std(pr):.4f}  "
                    f"{np.mean(f1):>5.4f}±{np.std(f1):.4f}  "
                    f"{np.mean(kap):>5.4f}±{np.std(kap):.4f}")
            print(line)
            summary[(name, cv_type)] = {
                "roc_auc_mean": float(np.mean(roc)), "roc_auc_std": float(np.std(roc)),
                "pr_auc_mean":  float(np.mean(pr)),  "pr_auc_std":  float(np.std(pr)),
                "f1_mean":      float(np.mean(f1)),  "f1_std":      float(np.std(f1)),
                "kappa_mean":   float(np.mean(kap)), "kappa_std":   float(np.std(kap)),
            }
        # Autocorrelation inflation
        sp  = summary[(name, "spatial")]["roc_auc_mean"]
        nav = summary[(name, "naive")]["roc_auc_mean"]
        print(f"   → Spatial autocorrelation AUC inflation for {name}: "
              f"{nav - sp:+.4f}")
    print("=" * 90)

    # Pick best by spatial ROC-AUC
    best_name = max(
        [n for n in all_results],
        key=lambda n: summary[(n, "spatial")]["roc_auc_mean"],
    )
    print(f"\n   ★ Best model: {best_name}  "
          f"(spatial ROC-AUC = {summary[(best_name, 'spatial')]['roc_auc_mean']:.4f})")
    return all_results, oof_probs_all, summary, best_name


# ══════════════════════════════════════════════════════════════════════════════
# 6  — Train final model on full data
# ══════════════════════════════════════════════════════════════════════════════

def train_final(best_name, X, y):
    print(f"\n[4/8] Training final {best_name} on full dataset …")
    models = get_models()
    final_model = models[best_name]
    final_model.fit(X.values, y)
    joblib.dump(final_model, MODEL_OUT)
    print(f"   ✓ Model saved → {MODEL_OUT}")
    return final_model


# ══════════════════════════════════════════════════════════════════════════════
# 7  — Figures
# ══════════════════════════════════════════════════════════════════════════════

# ── 7a. ROC & PR curves ───────────────────────────────────────────────────────

def plot_roc_pr(all_results, oof_probs, y):
    print("[5/8] Plotting ROC & PR curves …")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Out-of-Fold ROC and Precision-Recall Curves\n(5-fold Spatial GroupKFold)",
                 fontsize=13, fontweight="bold")

    ax_roc, ax_pr = axes

    for name, oof_prob in oof_probs.items():
        color = PALETTE[name]
        auc_val = roc_auc_score(y, oof_prob)
        fpr, tpr, _ = roc_curve(y, oof_prob)
        ax_roc.plot(fpr, tpr, color=color, lw=2,
                    label=f"{name} (AUC={auc_val:.3f})")

        pr_val = average_precision_score(y, oof_prob)
        prec, rec, _ = precision_recall_curve(y, oof_prob)
        ax_pr.plot(rec, prec, color=color, lw=2,
                   label=f"{name} (AP={pr_val:.3f})")

    ax_roc.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random (AUC=0.5)")
    ax_roc.set_xlabel("False Positive Rate"); ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("ROC Curve"); ax_roc.legend(loc="lower right", fontsize=9)
    ax_roc.set_xlim([0, 1]); ax_roc.set_ylim([0, 1.01])
    ax_roc.grid(True, alpha=0.3)

    baseline = y.mean()
    ax_pr.axhline(baseline, color="k", ls="--", lw=1, alpha=0.5,
                  label=f"Random (AP={baseline:.3f})")
    ax_pr.set_xlabel("Recall"); ax_pr.set_ylabel("Precision")
    ax_pr.set_title("Precision-Recall Curve"); ax_pr.legend(loc="upper right", fontsize=9)
    ax_pr.set_xlim([0, 1]); ax_pr.set_ylim([0, 1.01])
    ax_pr.grid(True, alpha=0.3)

    plt.tight_layout()
    out = FIG_DIR / "01_roc_pr_curves.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"   → {out.name}")


# ── 7b. Feature correlation heatmap ──────────────────────────────────────────

def plot_corr_heatmap(X: pd.DataFrame):
    print("[6/8] Plotting feature correlation heatmap …")
    corr = X.corr(method="spearman")
    n = len(corr)
    fig, ax = plt.subplots(figsize=(max(8, n * 0.7), max(6, n * 0.65)))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
        vmin=-1, vmax=1, linewidths=0.5, ax=ax,
        annot_kws={"size": 7}, cbar_kws={"shrink": 0.7},
    )
    ax.set_title("Spearman Correlation — Retained Features", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out = FIG_DIR / "02_feature_correlation_heatmap.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"   → {out.name}")


# ── 7c & 7d. SHAP beeswarm + top-3 dependence plots ─────────────────────────

def plot_shap(model, X: pd.DataFrame, best_name: str):
    print("[7/8] Computing SHAP values …")

    # Use TreeExplainer (works for RF, XGB, LGBM)
    explainer = shap.TreeExplainer(model)

    # For large datasets sample to keep it fast
    n_shap = min(len(X), 1000)
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X), n_shap, replace=False)
    X_sample = X.iloc[idx].reset_index(drop=True)

    shap_values = explainer.shap_values(X_sample)

    # Normalise to 2D (n_samples, n_features) for class-1 / positive class:
    #   • Older SHAP  → list [class0_arr, class1_arr], each (n_samples, n_features)
    #   • Newer SHAP  → 3D ndarray (n_samples, n_features, n_classes)
    #   • Single-output → 2D ndarray (n_samples, n_features)
    if isinstance(shap_values, list):
        sv = np.array(shap_values[1])          # (n_samples, n_features)
    elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        sv = shap_values[:, :, 1]              # (n_samples, n_features)
    else:
        sv = np.array(shap_values)             # already 2D

    assert sv.ndim == 2 and sv.shape[1] == X_sample.shape[1], (
        f"Unexpected SHAP shape {sv.shape} vs features {X_sample.shape}"
    )

    # ── Beeswarm ─────────────────────────────────────────────────────────────
    print("   Plotting SHAP beeswarm …")
    shap.summary_plot(
        sv, X_sample, plot_type="dot",
        show=False, max_display=13,
    )
    fig = plt.gcf()
    fig.suptitle(f"SHAP Beeswarm — {best_name}", fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = FIG_DIR / "03_shap_beeswarm.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close("all")
    print(f"   → {out.name}")

    # ── Top-3 dependence plots ────────────────────────────────────────────────
    mean_abs  = np.abs(sv).mean(axis=0)                    # shape (n_features,)
    top3_idx  = np.argsort(mean_abs)[::-1][:3]             # 3 integer indices
    top3_feat = [str(X_sample.columns[int(i)]) for i in top3_idx]  # 3 strings
    print(f"   Top-3 features by mean|SHAP|: {top3_feat}")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(f"SHAP Dependence Plots — {best_name}  (top-3 features)",
                 fontsize=12, fontweight="bold")
    for ax, feat in zip(axes, top3_feat):
        feat_col_idx = list(X_sample.columns).index(feat)
        ax.scatter(
            X_sample[feat].values,
            sv[:, feat_col_idx],
            c=sv[:, feat_col_idx],
            cmap="coolwarm", alpha=0.5, s=18,
        )
        ax.axhline(0, color="k", lw=0.8, ls="--")
        ax.set_xlabel(feat, fontsize=10)
        ax.set_ylabel("SHAP value", fontsize=10)
        ax.set_title(feat, fontsize=10, fontweight="bold")
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = FIG_DIR / "04_shap_dependence_top3.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close("all")
    print(f"   → {out.name}")

    return top3_feat, mean_abs, X_sample.columns.tolist()


# ══════════════════════════════════════════════════════════════════════════════
# 8  — Save everything to preprocess_params.json
# ══════════════════════════════════════════════════════════════════════════════

def update_params(kept_features, vif_table, summary, best_name, top3_feat,
                  mean_abs_shap, feat_names):
    with open(PARAMS) as fh:
        params = json.load(fh)

    params["kept_features_after_vif"] = kept_features
    params["vif_table"] = vif_table.to_dict(orient="records")
    params["best_model"] = best_name
    params["cv_benchmark"] = {
        f"{n}_{cv}": v
        for (n, cv), v in summary.items()
    }
    params["shap_top3_features"] = top3_feat
    params["shap_mean_abs"] = dict(zip(feat_names, [float(v) for v in mean_abs_shap]))

    with open(PARAMS, "w") as fh:
        json.dump(params, fh, indent=2)
    print(f"\n[8/8] preprocess_params.json updated → {PARAMS}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  08_train_evaluate.py")
    print("=" * 60)

    # 1. Load
    X, y, groups, feat_cols = load_data()

    # 2. VIF filter
    X_vif, vif_table = vif_filter(X)
    kept = list(X_vif.columns)

    # 3. Benchmark
    all_results, oof_probs, summary, best_name = benchmark(X_vif, y, groups)

    # 4. Final model
    final_model = train_final(best_name, X_vif, y)

    # 5. ROC / PR curves
    plot_roc_pr(all_results, oof_probs, y)

    # 6. Correlation heatmap
    plot_corr_heatmap(X_vif)

    # 7. SHAP
    top3_feat, mean_abs_shap, feat_names = plot_shap(final_model, X_vif, best_name)

    # 8. Update params
    update_params(kept, vif_table, summary, best_name, top3_feat,
                  mean_abs_shap, feat_names)

    print("\n" + "=" * 60)
    print("  ✓ src/08_train_evaluate.py COMPLETE")
    print(f"  Model : {MODEL_OUT}")
    print(f"  Figs  : {FIG_DIR}")
    print(f"  Params: {PARAMS}")
    print("=" * 60)


if __name__ == "__main__":
    main()
