"""Trustworthy evaluation harness: stratified 5-fold CV + temporal holdout (LB proxy).
Reports CatBoost by default. Returns OOF preds for threshold tuning.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
from catboost import CatBoostClassifier
import pipeline as P

CB_PARAMS = dict(iterations=900, learning_rate=0.04, depth=7, l2_leaf_reg=5,
                 random_seed=P.SEED, verbose=0, thread_count=8)


def cat_idx(X, cat_features):
    return [X.columns.get_loc(c) for c in cat_features if c in X.columns]


def stratified_cv(X, y, cat_features, params=None, n_splits=5, seed=P.SEED, label=""):
    params = {**CB_PARAMS, **(params or {})}
    cats = cat_idx(X, cat_features)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y)); accs = []
    for tr_i, va_i in skf.split(X, y):
        m = CatBoostClassifier(**params)
        m.fit(X.iloc[tr_i], y.iloc[tr_i], cat_features=cats)
        p = m.predict_proba(X.iloc[va_i])[:, 1]
        oof[va_i] = p
        accs.append(accuracy_score(y.iloc[va_i], (p > 0.5).astype(int)))
    print(f"[{label}] Stratified 5-fold CV acc = {np.mean(accs):.4f} +/- {np.std(accs):.4f}  "
          f"folds={[round(a,4) for a in accs]}")
    return np.mean(accs), oof


def temporal_holdout(X, y, app_year, cat_features, params=None, label=""):
    params = {**CB_PARAMS, **(params or {})}
    cats = cat_idx(X, cat_features)
    val = (app_year == 2026).values
    m = CatBoostClassifier(**params)
    m.fit(X[~val], y[~val], cat_features=cats)
    acc = accuracy_score(y[val], (m.predict_proba(X[val])[:, 1] > 0.5).astype(int))
    print(f"[{label}] Temporal holdout (fit<=2025, val=2026 n={val.sum()}) acc = {acc:.4f}")
    return acc


def best_threshold(y, oof):
    ts = np.linspace(0.30, 0.70, 81)
    accs = [(accuracy_score(y, (oof > t).astype(int)), t) for t in ts]
    acc, t = max(accs)
    base = accuracy_score(y, (oof > 0.5).astype(int))
    print(f"  threshold: best={acc:.4f}@{t:.3f}  vs 0.5={base:.4f}  (+{acc-base:.4f})")
    return t, acc


if __name__ == "__main__":
    import feat2
    train = pd.read_csv(f"{P.D}/train.csv"); test = pd.read_csv(f"{P.D}/test.csv")
    Xtr, Xte, y, app_year = feat2.build(train, test, surrogate=True)
    print("features:", list(Xtr.columns))
    print("n features:", Xtr.shape[1])
    acc, oof = stratified_cv(Xtr, y, feat2.CAT_FEATURES, label="v2+surrogate")
    temporal_holdout(Xtr, y, app_year, feat2.CAT_FEATURES, label="v2+surrogate")
    best_threshold(y, oof)
