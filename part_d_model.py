import os
import json
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, cross_val_predict
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, accuracy_score, recall_score, precision_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from imblearn.over_sampling import SMOTE

os.makedirs("outputs", exist_ok=True)

df = pd.read_csv("outputs/subscriber_features.csv")

# Handle missing values in target & counts beforehand
df["tickets_90d"] = df["tickets_90d"].fillna(0)
df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)

target = "churned"
candidates = [
    "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
    "tickets_90d", "avg_resolution_hours", "high_priority_tickets",
    "usage_change_pct", "usage_3m_avg_gb"
]
categorical = ["line", "contract"]

X_raw = df[candidates + categorical].copy()
X_raw["autopay"] = X_raw["autopay"].map({"Yes": 1, "No": 0}).fillna(0)

X = pd.get_dummies(X_raw, columns=categorical, drop_first=True).astype(float)
y = df[target].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Baseline
lazy_acc = (y_test == 0).mean()
lazy_rec = 0.0

baseline_dict = {
    "train_rows": len(X_train),
    "test_rows": len(X_test),
    "train_churners": int(y_train.sum()),
    "test_churners": int(y_test.sum()),
    "lazy_accuracy": round(lazy_acc, 4),
    "lazy_recall": int(lazy_rec)
}

# Leakage scanning
leak_features = candidates + ["retention_offer_declined", "cancellation_reason"]
leak_df = df[leak_features].copy()
leak_df["autopay"] = leak_df["autopay"].map({"Yes": 1, "No": 0}).fillna(0)
leak_df["cancellation_reason"] = (leak_df["cancellation_reason"].fillna("").str.strip() != "").astype(int)
leak_df["avg_resolution_hours"] = leak_df["avg_resolution_hours"].fillna(leak_df["avg_resolution_hours"].median())

leak_rows = []
for feat in leak_features:
    x_feat = leak_df[feat].values
    try:
        auc = roc_auc_score(y, x_feat)
    except:
        auc = 0.5
    single_auc = max(auc, 1.0 - auc)
    flagged = "true" if single_auc >= 0.90 else "false"
    leak_rows.append({"feature": feat, "single_feature_auc": round(single_auc, 3), "flagged": flagged})

leak_scan_df = pd.DataFrame(leak_rows)
leak_scan_df.to_csv("outputs/leakage_scan.csv", index=False)

# Leak model variants
lr_clean = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
lr_clean.fit(X_train, y_train)
test_auc_clean = roc_auc_score(y_test, lr_clean.predict_proba(X_test)[:, 1])
clean_coefs = lr_clean.named_steps["logisticregression"].coef_[0]
largest_abs_coef_clean = np.max(np.abs(clean_coefs))
median_abs_coef_clean = np.median(np.abs(clean_coefs))

X_leaks = X.copy()
X_leaks["retention_offer_declined"] = leak_df["retention_offer_declined"]
X_leaks["cancellation_reason"] = leak_df["cancellation_reason"]
X_train_l, X_test_l, y_train_l, y_test_l = train_test_split(X_leaks, y, test_size=0.2, random_state=42, stratify=y)

lr_leaks = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
lr_leaks.fit(X_train_l, y_train_l)
test_auc_leaks = roc_auc_score(y_test_l, lr_leaks.predict_proba(X_test_l)[:, 1])
leaks_coefs = lr_leaks.named_steps["logisticregression"].coef_[0]
largest_abs_coef_leaks = np.max(np.abs(leaks_coefs))
idx_max = np.argmax(np.abs(leaks_coefs))
other_coefs = np.delete(leaks_coefs, idx_max)
median_abs_other_leaks = np.median(np.abs(other_coefs))

leak_comp_df = pd.DataFrame([
    {
        "variant": "clean",
        "test_auc": round(test_auc_clean, 3),
        "largest_abs_coefficient": round(largest_abs_coef_clean, 3),
        "median_abs_other_coefficients": round(median_abs_coef_clean, 3)
    },
    {
        "variant": "with_leaks",
        "test_auc": round(test_auc_leaks, 3),
        "largest_abs_coefficient": round(largest_abs_coef_leaks, 3),
        "median_abs_other_coefficients": round(median_abs_other_leaks, 3)
    }
])
leak_comp_df.to_csv("outputs/leakage_model_comparison.csv", index=False)

# Model benchmarks
models = {
    "lr": LogisticRegression(max_iter=1000, random_state=42),
    "knn_k3": KNeighborsClassifier(n_neighbors=3, metric="euclidean"),
    "knn_k5": KNeighborsClassifier(n_neighbors=5, metric="euclidean"),
    "knn_k7": KNeighborsClassifier(n_neighbors=7, metric="euclidean"),
    "knn_k9": KNeighborsClassifier(n_neighbors=9, metric="euclidean"),
    "knn_k11": KNeighborsClassifier(n_neighbors=11, metric="euclidean"),
    "knn_k7_manhattan": KNeighborsClassifier(n_neighbors=7, metric="manhattan"),
    "dt_entropy": DecisionTreeClassifier(criterion="entropy", random_state=42),
    "dt_gini": DecisionTreeClassifier(criterion="gini", random_state=42),
    "dt_entropy_d4": DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=42),
    "rf_10": RandomForestClassifier(n_estimators=10, random_state=42),
    "rf_20": RandomForestClassifier(n_estimators=20, random_state=42),
    "rf_50": RandomForestClassifier(n_estimators=50, random_state=42),
    "rf_100": RandomForestClassifier(n_estimators=100, random_state=42),
    "gb_lr0.1": GradientBoostingClassifier(learning_rate=0.1, max_depth=3, n_estimators=100, random_state=42),
    "gb_lr0.5": GradientBoostingClassifier(learning_rate=0.5, max_depth=3, n_estimators=100, random_state=42)
}

comparison_rows = []
cv_strat = StratifiedKFold(5, shuffle=True, random_state=42)

for m_name, m_obj in models.items():
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), m_obj)
    t0 = time.time()
    scores = cross_validate(
        pipe, X_train, y_train, cv=cv_strat,
        scoring=["f1", "roc_auc", "accuracy"], return_train_score=True
    )
    elapsed = (time.time() - t0) / 5.0
    
    f1_m, f1_s = np.mean(scores["test_f1"]), np.std(scores["test_f1"], ddof=1)
    auc_m, auc_s = np.mean(scores["test_roc_auc"]), np.std(scores["test_roc_auc"], ddof=1)
    acc_m = np.mean(scores["test_accuracy"])
    train_acc_m = np.mean(scores["train_accuracy"])
    
    comparison_rows.append({
        "model": m_name,
        "cv_f1_mean": round(f1_m, 3),
        "cv_f1_std": round(f1_s, 3),
        "cv_auc_mean": round(auc_m, 3),
        "cv_auc_std": round(auc_s, 3),
        "cv_auc_low": round(auc_m - 2 * auc_s, 3),
        "cv_auc_high": round(auc_m + 2 * auc_s, 3),
        "cv_accuracy_mean": round(acc_m, 3),
        "train_accuracy_mean": round(train_acc_m, 3),
        "fit_seconds_mean": round(elapsed, 4)
    })

pd.DataFrame(comparison_rows).to_csv("outputs/model_comparison.csv", index=False)

# Imbalance variants
lr_none = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
lr_none.fit(X_train, y_train)
y_pred_n = lr_none.predict(X_test)
y_prob_n = lr_none.predict_proba(X_test)[:, 1]

row_none = {
    "strategy": "none",
    "accuracy": round(accuracy_score(y_test, y_pred_n), 3),
    "precision": round(precision_score(y_test, y_pred_n), 3),
    "recall": round(recall_score(y_test, y_pred_n), 3),
    "f1": round(f1_score(y_test, y_pred_n), 3),
    "roc_auc": round(roc_auc_score(y_test, y_prob_n), 3)
}

lr_bal = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
lr_bal.fit(X_train, y_train)
y_pred_b = lr_bal.predict(X_test)
y_prob_b = lr_bal.predict_proba(X_test)[:, 1]

row_bal = {
    "strategy": "class_weight_balanced",
    "accuracy": round(accuracy_score(y_test, y_pred_b), 3),
    "precision": round(precision_score(y_test, y_pred_b), 3),
    "recall": round(recall_score(y_test, y_pred_b), 3),
    "f1": round(f1_score(y_test, y_pred_b), 3),
    "roc_auc": round(roc_auc_score(y_test, y_prob_b), 3)
}

imp = SimpleImputer(strategy="median")
scl = StandardScaler()
X_train_imp_scl = scl.fit_transform(imp.fit_transform(X_train))
sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train_imp_scl, y_train)

baseline_dict["smote_train_rows"] = len(X_train_res)
baseline_dict["smote_train_churners"] = int(y_train_res.sum())
with open("outputs/split_and_baseline.json", "w") as f:
    json.dump(baseline_dict, f, indent=2)

lr_sm = LogisticRegression(max_iter=1000, random_state=42)
lr_sm.fit(X_train_res, y_train_res)
X_test_imp_scl = scl.transform(imp.transform(X_test))
y_pred_sm = lr_sm.predict(X_test_imp_scl)
y_prob_sm = lr_sm.predict_proba(X_test_imp_scl)[:, 1]

row_sm = {
    "strategy": "smote",
    "accuracy": round(accuracy_score(y_test, y_pred_sm), 3),
    "precision": round(precision_score(y_test, y_pred_sm), 3),
    "recall": round(recall_score(y_test, y_pred_sm), 3),
    "f1": round(f1_score(y_test, y_pred_sm), 3),
    "roc_auc": round(roc_auc_score(y_test, y_prob_sm), 3)
}
pd.DataFrame([row_none, row_bal, row_sm]).to_csv("outputs/imbalance_comparison.csv", index=False)

# Threshold Analysis
thresholds = np.arange(0.10, 0.75, 0.05)
th_rows = []
for th in thresholds:
    th_round = round(th, 2)
    y_pred_th = (y_prob_n >= th_round).astype(int)
    tp = np.sum((y_test == 1) & (y_pred_th == 1))
    fp = np.sum((y_test == 0) & (y_pred_th == 1))
    fn = np.sum((y_test == 1) & (y_pred_th == 0))
    prec = precision_score(y_test, y_pred_th, zero_division=0)
    rec = recall_score(y_test, y_pred_th, zero_division=0)
    f1 = f1_score(y_test, y_pred_th, zero_division=0)
    net_val = tp * 0.35 * 4800 - (tp + fp) * 500
    th_rows.append({
        "threshold": th_round,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": round(prec, 3),
        "recall": round(rec, 3),
        "f1": round(f1, 3),
        "net_value_inr": int(net_val)
    })

th_table = pd.DataFrame(th_rows)
th_table.to_csv("outputs/threshold_table.csv", index=False)

best_idx_val = th_table["net_value_inr"].idxmax()
opt_th = th_table.loc[best_idx_val, "threshold"]
opt_net_val = th_table.loc[best_idx_val, "net_value_inr"]

best_f1 = th_table["f1"].max()
f1_candidates = th_table[th_table["f1"] == best_f1]
opt_f1_th = f1_candidates["threshold"].min()
net_val_at_f1 = f1_candidates[f1_candidates["threshold"] == opt_f1_th]["net_value_inr"].values[0]

chosen_th_dict = {
    "threshold": float(opt_th),
    "net_value_inr": int(opt_net_val),
    "f1_optimal_threshold": float(opt_f1_th),
    "net_value_at_f1_optimal_inr": int(net_val_at_f1)
}
with open("outputs/chosen_threshold.json", "w") as f:
    json.dump(chosen_th_dict, f, indent=2)

# Coefficients
clean_lr_model = lr_clean.named_steps["logisticregression"]
coef_rows = []
for col_name, coef in zip(X.columns, clean_lr_model.coef_[0]):
    coef_rows.append({"feature": col_name, "coefficient": round(coef, 4)})
pd.DataFrame(coef_rows).to_csv("outputs/lr_coefficients.csv", index=False)

# OOF Probabilities
oof_probs = cross_val_predict(lr_clean, X, y, cv=cv_strat, method="predict_proba")[:, 1]

T = opt_th
def get_band(prob):
    if prob >= T:
        return "High"
    elif prob >= T / 2.0:
        return "Medium"
    else:
        return "Low"

scores_df = pd.DataFrame({
    "subscriber_id": df["subscriber_id"],
    "churn_probability": np.round(oof_probs, 4),
    "risk_band": [get_band(p) for p in oof_probs]
})
scores_df.to_csv("outputs/churn_scores.csv", index=False)

oof_auc = roc_auc_score(y, oof_probs)
scores_df["churned"] = y
band_counts = scores_df["risk_band"].value_counts().to_dict()
band_churn_rates = scores_df.groupby("risk_band")["churned"].mean().to_dict()

summary_oof = {
    "oof_roc_auc": round(oof_auc, 4),
    "threshold": float(T),
    "rows_per_band": {band: int(band_counts.get(band, 0)) for band in ["High", "Medium", "Low"]},
    "churn_rate_per_band": {band: round(float(band_churn_rates.get(band, 0.0)), 4) for band in ["High", "Medium", "Low"]}
}

with open("outputs/churn_scores_summary.json", "w") as f:
    json.dump(summary_oof, f, indent=2)

print("Part D Run Complete!")
