"""Last-pass diagnostics: (1) ambiguity-ceiling evidence, (2) train/test duplicate
leakage, (3) deterministic-template exploitation, (4) per-segment threshold."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score
import pipeline as P

train = pd.read_csv(f"{P.D}/train.csv"); test = pd.read_csv(f"{P.D}/test.csv")
y = train.credit_decision.values
X = P.clean(train)
p1 = np.load("outputs/oof.npy")[:, 0]
yhat = (p1 > 0.5).astype(int)

print("="*64); print("(1) AMBIGUITY CEILING: accuracy by model confidence"); print("="*64)
margin = np.abs(p1 - 0.5)
for lo, hi in [(0.0,0.05),(0.05,0.1),(0.1,0.2),(0.2,0.3),(0.3,0.5)]:
    m = (margin>=lo)&(margin<hi)
    print(f"  |p-0.5| in [{lo:.2f},{hi:.2f}): n={m.sum():5d}  acc={accuracy_score(y[m],yhat[m]):.4f}")
print(f"  -> share of rows with margin<0.1 (ambiguous): {(margin<0.1).mean():.3f}")

print("\n"+"="*64); print("(2) TRAIN/TEST DUPLICATE LEAKAGE"); print("="*64)
key_cols = [c for c in train.columns if c not in ("id","credit_decision")]
tr_keys = train[key_cols].astype(str).agg("|".join, axis=1)
te_keys = test[key_cols].astype(str).agg("|".join, axis=1)
overlap = te_keys.isin(set(tr_keys))
print(f"  exact full-row matches test-in-train: {overlap.sum()} of {len(test)}")
dup_in_train = tr_keys.duplicated().sum()
print(f"  duplicate rows within train: {dup_in_train}")
# softer: match on a few stable identity-ish fields
soft = ["birth_year","ann_income","amount","job_category","analyst_opinion","internal_code"]
soft = [c for c in soft if c in train.columns]
trs = train[soft].astype(str).agg("|".join, axis=1); tes = test[soft].astype(str).agg("|".join, axis=1)
print(f"  soft-key ({len(soft)} fields) test matches in train: {tes.isin(set(trs)).sum()}")

print("\n"+"="*64); print("(3) DETERMINISTIC TEMPLATES: does model exploit them?"); print("="*64)
ao = train.groupby("analyst_opinion").credit_decision.agg(["mean","size"])
det = ao[(ao["mean"]>0.97)|(ao["mean"]<0.03)]
print(f"  near-deterministic templates (>97% or <3%): {len(det)} covering {det['size'].sum()} train rows")
det_mask = train.analyst_opinion.isin(det.index).values
print(f"  model accuracy on those rows: {accuracy_score(y[det_mask], yhat[det_mask]):.4f}")
print(f"  model accuracy on ambiguous templates: {accuracy_score(y[~det_mask], yhat[~det_mask]):.4f}")

print("\n"+"="*64); print("(4) PER-SEGMENT THRESHOLD (job_category)"); print("="*64)
glob = accuracy_score(y,(p1>0.5).astype(int))
seg_pred = yhat.copy()
for seg in train.job_category.dropna().unique():
    m = (train.job_category==seg).values
    best=(0.5,accuracy_score(y[m],(p1[m]>0.5).astype(int)))
    for thr in np.linspace(0.3,0.7,41):
        a=accuracy_score(y[m],(p1[m]>thr).astype(int))
        if a>best[1]: best=(thr,a)
    seg_pred[m]=(p1[m]>best[0]).astype(int)
print(f"  global thr acc: {glob:.4f}   per-segment thr acc (OOF, optimistic): {accuracy_score(y,seg_pred):.4f}")
