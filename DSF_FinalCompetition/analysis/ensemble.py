"""Ensemble on v1 features: CatBoost + LightGBM + XGBoost.
Shared 5-fold OOF -> per-model CV, OOF correlation (diversity), and blends
(simple mean + accuracy-optimised weights). Temporal holdout for the chosen blend.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
from catboost import CatBoostClassifier
import lightgbm as lgb
import xgboost as xgb
import pipeline as P

SEED = P.SEED
CATS = ["op_cat", "job_category", "status"]

train = pd.read_csv(f"{P.D}/train.csv"); test = pd.read_csv(f"{P.D}/test.csv")
y = train.credit_decision
Xtr = P.clean(train); Xte = P.clean(test)
for c in Xtr.select_dtypes("category").columns:
    cc = Xtr[c].cat.categories.union(Xte[c].cat.categories)
    Xtr[c] = Xtr[c].cat.set_categories(cc); Xte[c] = Xte[c].cat.set_categories(cc)
app_year = Xtr.app_year.values

# encodings per library
def as_catboost(X):
    Z = X.copy()
    for c in CATS: Z[c] = Z[c].astype(str)
    return Z
def as_lgb(X):
    return X.copy()  # category dtype handled natively
def as_xgb(X):
    Z = X.copy()
    for c in CATS: Z[c] = Z[c].astype("category")
    return Z

cb_cats = [Xtr.columns.get_loc(c) for c in CATS]

def cb(): return CatBoostClassifier(iterations=900, learning_rate=0.04, depth=7,
                                    l2_leaf_reg=5, random_seed=SEED, verbose=0, thread_count=8)
def lg(): return lgb.LGBMClassifier(objective="binary", n_estimators=1200, learning_rate=0.02,
                                    num_leaves=63, min_child_samples=40, colsample_bytree=0.7,
                                    subsample=0.7, subsample_freq=1, reg_lambda=3.0,
                                    random_state=SEED, verbose=-1)
def xg(): return xgb.XGBClassifier(n_estimators=600, learning_rate=0.03, max_depth=6,
                                   subsample=0.8, colsample_bytree=0.7, reg_lambda=3.0,
                                   enable_categorical=True, tree_method="hist",
                                   random_state=SEED, verbosity=0)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
oof = {k: np.zeros(len(y)) for k in ["cb", "lg", "xg"]}
for tr_i, va_i in skf.split(Xtr, y):
    yt = y.iloc[tr_i]
    # CatBoost
    m = cb(); m.fit(as_catboost(Xtr).iloc[tr_i], yt, cat_features=cb_cats)
    oof["cb"][va_i] = m.predict_proba(as_catboost(Xtr).iloc[va_i])[:, 1]
    # LightGBM
    m = lg(); m.fit(as_lgb(Xtr).iloc[tr_i], yt, categorical_feature=CATS)
    oof["lg"][va_i] = m.predict_proba(as_lgb(Xtr).iloc[va_i])[:, 1]
    # XGBoost
    m = xg(); m.fit(as_xgb(Xtr).iloc[tr_i], yt)
    oof["xg"][va_i] = m.predict_proba(as_xgb(Xtr).iloc[va_i])[:, 1]

def acc(p): return accuracy_score(y, (p > 0.5).astype(int))
print("=== single-model OOF CV accuracy ===")
for k in ["cb", "lg", "xg"]:
    print(f"  {k}: {acc(oof[k]):.4f}")

P_ = np.vstack([oof["cb"], oof["lg"], oof["xg"]]).T
print("\n=== OOF prediction correlation (diversity) ===")
print(pd.DataFrame(P_, columns=["cb","lg","xg"]).corr().round(3).to_string())

print("\n=== blends ===")
mean_blend = P_.mean(axis=1)
print(f"  simple mean (cb+lg+xg): {acc(mean_blend):.4f}")
print(f"  cb+lg mean: {acc((oof['cb']+oof['lg'])/2):.4f}")
print(f"  cb+xg mean: {acc((oof['cb']+oof['xg'])/2):.4f}")

# grid-search convex weights for accuracy
best = (acc(oof["cb"]), (1,0,0))
for wc in np.linspace(0,1,21):
    for wl in np.linspace(0,1-wc,int((1-wc)*20)+1):
        wx = 1-wc-wl
        a = acc(wc*oof["cb"]+wl*oof["lg"]+wx*oof["xg"])
        if a > best[0]: best = (a, (round(wc,2),round(wl,2),round(wx,2)))
print(f"  best weighted blend: {best[0]:.4f}  weights(cb,lg,xg)={best[1]}")

# temporal holdout for simple mean blend
val = app_year == 2026
def fit_predict_all(tr_mask, pred_X):
    ps = []
    m = cb(); m.fit(as_catboost(Xtr)[tr_mask], y[tr_mask], cat_features=cb_cats)
    ps.append(m.predict_proba(as_catboost(pred_X))[:, 1])
    m = lg(); m.fit(as_lgb(Xtr)[tr_mask], y[tr_mask], categorical_feature=CATS)
    ps.append(m.predict_proba(as_lgb(pred_X))[:, 1])
    m = xg(); m.fit(as_xgb(Xtr)[tr_mask], y[tr_mask])
    ps.append(m.predict_proba(as_xgb(pred_X))[:, 1])
    return np.vstack(ps).T
PT = fit_predict_all(~val, Xtr[val])
print("\n=== temporal holdout (fit<=2025 -> 2026) ===")
print(f"  cb: {accuracy_score(y[val],(PT[:,0]>.5).astype(int)):.4f}")
print(f"  blend mean: {accuracy_score(y[val],(PT.mean(1)>.5).astype(int)):.4f}")
import os; os.makedirs("outputs", exist_ok=True)
np.save("outputs/oof.npy", P_)  # save for later threshold/weight reuse
