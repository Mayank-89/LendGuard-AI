"""
train.py  —  LendGuard AI v2 Full Training Pipeline
Trains all models, evaluates, and injects live data into the website.

Run from project root:
    python src/train.py
"""
import os, sys, json, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier,
                              GradientBoostingClassifier,
                              VotingClassifier)
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve,
                             confusion_matrix)

from pipeline import prepare, prepare_single, build_feature_list

# ─── Config ────────────────────────────────────────────────────────────────────
DATA_PATH    = "data/Loan_default.csv"
MODEL_DIR    = "models"
WEBSITE_DIR  = "website"
THRESHOLD    = 0.35
RANDOM_STATE = 42

os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(WEBSITE_DIR, exist_ok=True)

print("\n" + "═"*60)
print("   LENDGUARD AI v2  —  TRAINING PIPELINE")
print("═"*60)

# ─── 1. Load data ──────────────────────────────────────────────────────────────
if not os.path.exists(DATA_PATH):
    print("[1] Dataset not found — generating synthetic data …")
    exec(open("data/generate_data.py").read())

df = pd.read_csv(DATA_PATH)
print(f"\n[1] Loaded {len(df):,} rows × {df.shape[1]} cols")
print(f"    Default rate: {df['Default'].mean():.1%}")
dist_before = df["Default"].value_counts().to_dict()
print(f"    Class dist : {dist_before}")

# ─── 2. Feature engineering + preprocessing ───────────────────────────────────
print("\n[2] Feature engineering & preprocessing …")
X_all, y_all, scaler, feat_names = prepare(df)
print(f"    Feature vector: {len(feat_names)} features")

# ─── 3. Train / test split ────────────────────────────────────────────────────
X_tr, X_te, y_tr, y_te = train_test_split(
    X_all, y_all, test_size=0.20, stratify=y_all, random_state=RANDOM_STATE)
print(f"\n[3] Split  Train={len(X_tr):,}  Test={len(X_te):,}")

# ─── 4. SMOTE (with graceful fallback) ────────────────────────────────────────
print("\n[4] Class imbalance handling …")
print(f"    Before SMOTE: {dict(zip(*np.unique(y_tr, return_counts=True)))}")
try:
    from imblearn.over_sampling import SMOTE
    sm = SMOTE(random_state=RANDOM_STATE)
    X_res, y_res = sm.fit_resample(X_tr, y_tr)
    print(f"    After  SMOTE: {dict(zip(*np.unique(y_res, return_counts=True)))}")
    smote_used = True
except ImportError:
    print("    imblearn not installed → using class_weight='balanced'")
    X_res, y_res = X_tr, y_tr
    smote_used = False
dist_after = dict(zip(*np.unique(y_res, return_counts=True)))

# ─── 5. Build + train models ──────────────────────────────────────────────────
cw = None if smote_used else "balanced"

base_models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000, C=0.5, class_weight=cw, random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=8, min_samples_leaf=8, class_weight=cw, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, max_depth=10, min_samples_leaf=4,
        class_weight=cw, n_jobs=-1, random_state=RANDOM_STATE),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=250, learning_rate=0.07, max_depth=5,
        subsample=0.85, random_state=RANDOM_STATE),
}

print("\n[5] Training models …")
for name, m in base_models.items():
    print(f"    {name} …", end=" ", flush=True)
    m.fit(X_res, y_res)
    print("✓")

# ─── 6. Ensemble ──────────────────────────────────────────────────────────────
print("\n[6] Training Ensemble (soft VotingClassifier) …")
ensemble = VotingClassifier(
    estimators=[(k.lower().replace(" ","_"), v) for k, v in base_models.items()],
    voting="soft", n_jobs=-1)
ensemble.fit(X_res, y_res)
print("    ✓")

# ─── 7. Evaluate all ──────────────────────────────────────────────────────────
print("\n[7] Evaluating …")
all_models = {**base_models, "Ensemble": ensemble}
metrics_rows = []
roc_data = {}
cm_data  = {}

for name, m in all_models.items():
    y_prob = m.predict_proba(X_te)[:, 1]
    y_pred = (y_prob >= THRESHOLD).astype(int)

    row = {
        "model":     name,
        "accuracy":  round(accuracy_score(y_te, y_pred), 4),
        "precision": round(precision_score(y_te, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_te, y_pred, zero_division=0), 4),
        "f1":        round(f1_score(y_te, y_pred, zero_division=0), 4),
        "roc_auc":   round(roc_auc_score(y_te, y_prob), 4),
    }
    metrics_rows.append(row)

    fpr, tpr, _ = roc_curve(y_te, y_prob)
    step = max(1, len(fpr) // 60)
    roc_data[name] = {"fpr": fpr[::step].tolist(), "tpr": tpr[::step].tolist()}

    cm = confusion_matrix(y_te, y_pred)
    cm_data[name] = cm.tolist()

    print(f"    {name:22s}  acc={row['accuracy']:.4f}  auc={row['roc_auc']:.4f}")

results_df = pd.DataFrame(metrics_rows)
best_idx   = results_df["roc_auc"].idxmax()
best_model_name = results_df.loc[best_idx, "model"]
print(f"\n    Best model → {best_model_name}  (ROC-AUC={results_df.loc[best_idx,'roc_auc']:.4f})")

# ─── 8. Feature importance ────────────────────────────────────────────────────
rf_model = base_models["Random Forest"]
importances = rf_model.feature_importances_
feat_imp_sorted = sorted(
    zip(feat_names, importances), key=lambda x: x[1], reverse=True)[:20]
feat_imp_data = [{"feature": f, "importance": round(float(v), 5)}
                 for f, v in feat_imp_sorted]

# ─── 9. LR model export for JS live demo ──────────────────────────────────────
lr = base_models["Logistic Regression"]
lr_export = {
    "coefficients":  lr.coef_[0].tolist(),
    "intercept":     float(lr.intercept_[0]),
    "scaler_mean":   scaler.mean_.tolist(),
    "scaler_scale":  scaler.scale_.tolist(),
    "feature_names": feat_names,
    "threshold":     THRESHOLD,
}

# ─── 10. Save artefacts ───────────────────────────────────────────────────────
print("\n[8] Saving artefacts …")
best_clf = all_models[best_model_name]
joblib.dump({"model": best_clf, "scaler": scaler,
             "feat_names": feat_names, "threshold": THRESHOLD},
            os.path.join(MODEL_DIR, "lendguard_v2.pkl"))
print(f"    Model saved → {MODEL_DIR}/lendguard_v2.pkl")

# ─── 11. Build JSON payload for website ───────────────────────────────────────
payload = {
    "dataset_info": {
        "total_rows":     len(df),
        "train_rows":     len(X_tr),
        "test_rows":      len(X_te),
        "default_rate":   round(float(df["Default"].mean()), 4),
        "num_features":   len(feat_names),
        "smote_used":     smote_used,
        "dist_before":    dist_before,
        "dist_after":     {str(k): int(v) for k, v in dist_after.items()},
    },
    "metrics":          metrics_rows,
    "best_model":       best_model_name,
    "roc_data":         roc_data,
    "confusion_matrix": cm_data,
    "feature_importance": feat_imp_data,
    "lr_model":         lr_export,
    "threshold":        THRESHOLD,
}

json_path = os.path.join(MODEL_DIR, "model_metrics.json")
with open(json_path, "w") as f:
    json.dump(payload, f, indent=2)
print(f"    Metrics JSON → {json_path}")

# ─── 12. Inject data into website ─────────────────────────────────────────────
print("\n[9] Injecting model data into website …")
html_path = os.path.join(WEBSITE_DIR, "index.html")

if os.path.exists(html_path):
    with open(html_path, "r", encoding="utf-8") as f:
        html = f.read()

    inject_block = (
        "/* ── AUTO-GENERATED BY train.py — DO NOT EDIT ── */\n"
        f"      window.MODEL_DATA = {json.dumps(payload, indent=6)};"
    )

    start = html.find("/* __MODEL_DATA_START__ */")
    end   = html.find("/* __MODEL_DATA_END__ */")
    if start != -1 and end != -1:
        html = (html[:start] +
                "/* __MODEL_DATA_START__ */\n      " +
                inject_block + "\n      " +
                html[end:])
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(html)
        print(f"    Website updated → {html_path}")
    else:
        print("    WARNING: placeholder tags not found in index.html")
else:
    print(f"    {html_path} not found — save JSON separately")

print("\n" + "═"*60)
print("   TRAINING COMPLETE ✓")
print(f"   Best Model  : {best_model_name}")
print(f"   Best ROC-AUC: {results_df.loc[best_idx,'roc_auc']:.4f}")
print(f"   Best Acc    : {results_df.loc[best_idx,'accuracy']:.4f}")
print(f"\n   Open  website/index.html  to view the dashboard.")
print("═"*60 + "\n")
