"""AFML: non-stationarity. Honest forward-chaining temporal CV + recency weighting.
Tests whether weighting/selecting recent data improves FUTURE prediction (test=May 2026).
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score
from catboost import CatBoostClassifier
import pipeline as P

SEED = P.SEED; CATS = ["op_cat", "job_category", "status"]
train = pd.read_csv(f"{P.D}/train.csv"); test = pd.read_csv(f"{P.D}/test.csv")
y = train.credit_decision.values
X = P.clean(train)
for c in CATS: X[c] = X[c].astype(str)
cb_cats = [X.columns.get_loc(c) for c in CATS]
# continuous time index for ordering / decay
t = (X.app_year + (X.app_month - 1) / 12.0).values
order = np.argsort(t, kind="stable")

def model(): return CatBoostClassifier(iterations=900, learning_rate=0.04, depth=7,
                                       l2_leaf_reg=5, random_seed=SEED, verbose=0, thread_count=8)

def forward_chain_folds(t, n_bins=6, min_train_frac=0.4):
    """Expanding-window folds: train on past time-bins, validate on the next bin."""
    qs = np.quantile(t, np.linspace(0, 1, n_bins + 1))
    qs[-1] += 1e-6
    bins = np.digitize(t, qs[1:-1])  # 0..n_bins-1
    folds = []
    for k in range(1, n_bins):
        tr = np.where(bins < k)[0]; va = np.where(bins == k)[0]
        if len(tr) / len(t) >= min_train_frac - 1e-9 and len(va) > 0:
            folds.append((tr, va))
    return folds

def weights_for(t_tr, scheme):
    """Sample weights computed from TRAIN times only (no leakage)."""
    tmax = t_tr.max()
    age = tmax - t_tr  # years before latest train date
    if scheme == "none":      return np.ones_like(t_tr)
    if scheme == "lin2":      return np.clip(1 - age / 2.0, 0.1, 1.0)      # linear to 0.1 over 2y
    if scheme == "exp_hl1":   return 0.5 ** (age / 1.0)                    # half-life 1y
    if scheme == "exp_hl2":   return 0.5 ** (age / 2.0)                    # half-life 2y
    if scheme == "exp_hl0.5": return 0.5 ** (age / 0.5)                    # half-life 6mo
    raise ValueError(scheme)

def eval_scheme(scheme, window_years=None):
    folds = forward_chain_folds(t)
    accs = []
    for tr, va in folds:
        if window_years is not None:  # hard recency window
            tmax = t[tr].max()
            tr = tr[t[tr] >= tmax - window_years]
        w = weights_for(t[tr], scheme)
        m = model(); m.fit(X.iloc[tr], y[tr], sample_weight=w, cat_features=cb_cats)
        accs.append(accuracy_score(y[va], (m.predict_proba(X.iloc[va])[:, 1] > 0.5).astype(int)))
    return np.mean(accs), np.std(accs), accs

if __name__ == "__main__":
    print("forward-chaining temporal folds (expanding window, predict-next-period):")
    print(f"{'scheme':16s} {'mean':>7s} {'std':>7s}  per-fold")
    for sc in ["none", "lin2", "exp_hl2", "exp_hl1", "exp_hl0.5"]:
        m, s, a = eval_scheme(sc)
        print(f"{sc:16s} {m:7.4f} {s:7.4f}  {[round(x,4) for x in a]}")
    print("\nhard recency windows (weights=none, train only last N years):")
    for wy in [3, 2, 1.5, 1]:
        m, s, a = eval_scheme("none", window_years=wy)
        print(f"window_{wy}y       {m:7.4f} {s:7.4f}  {[round(x,4) for x in a]}")
