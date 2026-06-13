"""Finale Submission: CatBoost depth=7, ueber 3 Seeds gemittelt. Kein Leakage."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from catboost import CatBoostClassifier
import pipeline as P

train = pd.read_csv(f"{P.D}/train.csv")
test = pd.read_csv(f"{P.D}/test.csv")
y = train.credit_decision
cat_cols = ["op_cat", "job_category", "status"]

Xtr = P.clean(train)
Xte = P.clean(test)
for c in cat_cols:
    Xtr[c] = Xtr[c].astype(str)
    Xte[c] = Xte[c].astype(str)

# best_iteration aus CV war ~ early stopping; nutze festen iters knapp darunter
preds = np.zeros(len(test))
for s in [42, 7, 2026]:
    m = CatBoostClassifier(iterations=900, learning_rate=0.04, depth=7, l2_leaf_reg=5,
                           random_seed=s, verbose=0, cat_features=cat_cols, thread_count=8)
    m.fit(Xtr, y)
    preds += m.predict_proba(Xte)[:, 1] / 3

sub = pd.DataFrame({"id": test.id, "credit_decision": (preds > 0.5).astype(int)})
sub.to_csv("/sessions/relaxed-inspiring-pascal/mnt/outputs/submission.csv", index=False)
print("approval rate:", sub.credit_decision.mean().round(3))
print(sub.head().to_string(index=False))
