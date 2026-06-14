"""Ablation: start from v1 features, add ONE change at a time. Keep only what helps.
Judged on shared-fold stratified CV (paired, low-noise) + temporal 2026 holdout.
Uses 700 iters for triage speed; winners reconfirmed at full 900 later.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import pipeline as P, feat2, cv

TRIAGE = dict(iterations=700)
train = pd.read_csv(f"{P.D}/train.csv"); test = pd.read_csv(f"{P.D}/test.csv")
y = train.credit_decision

# --- base v1 features + the v2 superset columns, so we can pick subsets ---
V2 = feat2.base_v2(train); V2t = feat2.base_v2(test)
# surrogate columns
import feat2 as F
Xs, Xst = V2.copy(), V2t.copy()
F.add_pd_surrogate(Xs, Xst, train)
V2["pd_surrogate"] = Xs["pd_surrogate"]

V1_COLS = list(P.clean(train).columns)          # original v1 feature set
V1_CATS = ["op_cat", "job_category", "status"]
DATE = ["app_year", "app_month"]

def run(cols, cats, label):
    X = V2[cols].copy()
    for c in cats:
        X[c] = X[c].astype(str)
    acc, _ = cv.stratified_cv(X, y, cats, params=TRIAGE, label=label)
    tmp = cv.temporal_holdout(X, y, V2.app_year, cats, params=TRIAGE, label=label)
    return acc, tmp

results = {}
# 0) baseline v1
results["v1_base"] = run(V1_COLS, V1_CATS, "v1_base")
# 1) drop date features
results["drop_date"] = run([c for c in V1_COLS if c not in DATE], V1_CATS, "drop_date")
# 2) v1 + prev_default 3-state (replace float prev_default + op_sentiment kept)
cols2 = [c for c in V1_COLS if c != "prev_default"] + ["prev_default_cat", "prev_default_missing"]
results["prevdef3"] = run(cols2, V1_CATS + ["prev_default_cat"], "prevdef3")
# 3) v1 + n_credit_bureaus
results["nbureaus"] = run(V1_COLS + ["n_credit_bureaus"], V1_CATS, "nbureaus")
# 4) v1 + risk flags/interactions
results["riskfeats"] = run(V1_COLS + ["ri_missing", "ri3_minus_ri", "ri_mean"], V1_CATS, "riskfeats")
# 5) v1 + surrogate
results["surrogate"] = run(V1_COLS + ["pd_surrogate"], V1_CATS, "surrogate")

print("\n" + "="*60)
print(f"{'config':14s} {'CV':>8s} {'dCV':>8s} {'temporal':>9s} {'dTemp':>8s}")
b_cv, b_tmp = results["v1_base"]
for k, (a, t) in results.items():
    print(f"{k:14s} {a:8.4f} {a-b_cv:+8.4f} {t:9.4f} {t-b_tmp:+8.4f}")
