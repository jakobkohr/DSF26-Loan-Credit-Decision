"""AFML Ch.3 meta-labeling: secondary model predicts where the primary is WRONG,
then we flip the least-trustworthy predictions. Tests if primary errors are structured
(=> meta helps) or irreducible label noise (=> no change)."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score
from catboost import CatBoostClassifier
import pipeline as P

SEED = P.SEED; CATS = ["op_cat", "job_category", "status"]
train = pd.read_csv(f"{P.D}/train.csv")
y = train.credit_decision.values
X = P.clean(train)
for c in CATS: X[c] = X[c].astype(str)
cb_cats = [X.columns.get_loc(c) for c in CATS]
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

def cb(**kw): return CatBoostClassifier(iterations=900, learning_rate=0.04, depth=7,
                                        l2_leaf_reg=5, random_seed=SEED, verbose=0,
                                        thread_count=8, **kw)

# ---- 1) primary OOF probabilities (reuse saved if present) ----
try:
    p1 = np.load("outputs/oof.npy")[:, 0]; print("loaded primary OOF (catboost) from oof.npy")
except Exception:
    p1 = np.zeros(len(y))
    for tr, va in skf.split(X, y):
        m = cb(); m.fit(X.iloc[tr], y[tr], cat_features=cb_cats)
        p1[va] = m.predict_proba(X.iloc[va])[:, 1]
yhat1 = (p1 > 0.5).astype(int)
base_acc = accuracy_score(y, yhat1)
print(f"primary OOF accuracy: {base_acc:.4f}")

# ---- 2) meta target = was primary correct? Train meta on [features + p1] ----
correct = (yhat1 == y).astype(int)
print(f"primary correct rate: {correct.mean():.4f}  (meta-target base rate)")
Xm = X.copy(); Xm["p1"] = p1; Xm["p1_margin"] = np.abs(p1 - 0.5)
meta_cats = cb_cats[:]  # same categorical positions (p1 cols appended at end)

q = np.zeros(len(y))  # OOF P(primary correct)
for tr, va in skf.split(Xm, correct):
    m = cb(); m.fit(Xm.iloc[tr], correct[tr], cat_features=meta_cats)
    q[va] = m.predict_proba(Xm.iloc[va])[:, 1]
print(f"meta model AUC for predicting primary correctness: {roc_auc_score(correct, q):.4f}")
print("  (AUC ~0.5 => errors are unpredictable noise; >0.6 => structured, flippable)")

# ---- 3) flip the least-trustworthy predictions; tune flip threshold on OOF ----
print("\nflip rule: where q < thr, invert primary prediction")
best = (base_acc, None)
for thr in np.linspace(0.05, 0.45, 41):
    flip = q < thr
    yhat2 = yhat1.copy(); yhat2[flip] = 1 - yhat2[flip]
    a = accuracy_score(y, yhat2)
    if a > best[0]: best = (a, round(thr, 3))
print(f"best meta-corrected OOF accuracy: {best[0]:.4f} at flip_thr={best[1]}  "
      f"(vs primary {base_acc:.4f}, delta {best[0]-base_acc:+.4f})")
n_flip = (q < (best[1] or 0)).sum()
print(f"rows flipped: {n_flip} ({n_flip/len(y)*100:.1f}%)")
