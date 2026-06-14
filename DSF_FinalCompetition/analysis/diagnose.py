"""Diagnostics to guide iteration: internal_code, temporal shift, risk indicators, test constancy."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import pipeline as P

train = pd.read_csv(f"{P.D}/train.csv")
test = pd.read_csv(f"{P.D}/test.csv")
y = train.credit_decision

print("="*70)
print("INTERNAL_CODE — the leakage question")
print("="*70)
ic = train.internal_code
print("train internal_code: dtype", ic.dtype, "| missing", ic.isna().mean().round(3),
      "| n_unique", ic.nunique())
print("test  internal_code: missing", test.internal_code.isna().mean().round(3),
      "| n_unique", test.internal_code.nunique())
print("train describe:", ic.describe()[["min","25%","50%","75%","max"]].round(2).to_dict())
print("test  describe:", test.internal_code.describe()[["min","25%","50%","75%","max"]].round(2).to_dict())
# solo predictive power: simple threshold
from sklearn.metrics import accuracy_score
m = train.dropna(subset=["internal_code"])
print("\ncorr(internal_code, target):", m[["internal_code","credit_decision"]].corr().iloc[0,1].round(4))
# best single-threshold accuracy
vals = np.quantile(m.internal_code, np.linspace(0,1,201))
best = max((max(accuracy_score(m.credit_decision,(m.internal_code>t).astype(int)),
                accuracy_score(m.credit_decision,(m.internal_code<=t).astype(int))), t) for t in vals)
print("best single-threshold solo accuracy on train:", round(best[0],4), "at thr", round(best[1],2))
# overlap of internal_code value ranges train vs test
print("\ntest internal_code values within train range?",
      ((test.internal_code>=ic.min())&(test.internal_code<=ic.max())).mean().round(3))

print("\n" + "="*70)
print("TEMPORAL SHIFT — test is ALL May 2026")
print("="*70)
Xtr = P.clean(train); Xte = P.clean(test)
print("train app_year dist:", Xtr.app_year.value_counts().sort_index().to_dict())
print("train app_month dist:", Xtr.app_month.value_counts().sort_index().to_dict())
print("TEST  app_year dist:", Xte.app_year.value_counts().sort_index().to_dict())
print("TEST  app_month dist:", Xte.app_month.value_counts().sort_index().to_dict())
print("=> app_month/app_year ~constant in test:", Xte.app_month.nunique(), Xte.app_year.nunique())
print("approval rate by train year:")
print(train.assign(yr=Xtr.app_year).groupby("yr").credit_decision.agg(["mean","size"]).round(3).to_string())

print("\n" + "="*70)
print("RISK INDICATORS — 'check consistency between variables'")
print("="*70)
ri = train[["risk_indicator_1","risk_indicator_2","risk_indicator_3"]]
print("missing rates:", ri.isna().mean().round(3).to_dict())
print("test missing:", test[["risk_indicator_1","risk_indicator_2","risk_indicator_3"]].isna().mean().round(3).to_dict())
both = train.dropna(subset=["risk_indicator_1","risk_indicator_2"])
print("rows with both ri1&ri2:", len(both),
      "| ri1==ri2 exactly:", (both.risk_indicator_1==both.risk_indicator_2).mean().round(3))
print("corr ri1~ri2:", both.risk_indicator_1.corr(both.risk_indicator_2).round(3))
print("ri describe:\n", ri.describe().T[["min","50%","max"]].round(2).to_string())
for c in ["risk_indicator_1","risk_indicator_2","risk_indicator_3"]:
    print(f"  corr({c}, target):", train[[c,"credit_decision"]].corr().iloc[0,1].round(3))

print("\n" + "="*70)
print("ANALYST OPINION — free text, 'useful underwriting information'")
print("="*70)
print("n_unique train:", train.analyst_opinion.nunique(), "| test:", test.analyst_opinion.nunique())
print("test set subset of train templates?",
      set(test.analyst_opinion.dropna().unique()) <= set(train.analyst_opinion.dropna().unique()))
print("avg char length:", train.analyst_opinion.dropna().str.len().mean().round(1))
print("sample opinions (extremes by approval rate):")
ao = train.groupby("analyst_opinion").credit_decision.agg(["mean","size"]).sort_values("mean")
print("  LOWEST approval:", ao.index[0][:90], "->", round(ao.iloc[0,0],3))
print("  HIGHEST approval:", ao.index[-1][:90], "->", round(ao.iloc[-1,0],3))

print("\n" + "="*70)
print("CREDIT SCORES — coverage & disagreement")
print("="*70)
sc = train[["cr_scores_fico","cr_scores_vantage","cr_scores_schufa"]]
print("n scores available per row dist:", sc.notna().sum(axis=1).value_counts().sort_index().to_dict())
print("test n scores per row:", test[["cr_scores_fico","cr_scores_vantage","cr_scores_schufa"]].notna().sum(axis=1).value_counts().sort_index().to_dict())
