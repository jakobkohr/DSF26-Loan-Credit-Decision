"""ESADE DSF26 Personal Loan Credit Decision - clean pipeline (no leakage).

Excluded by design:
- internal_code      : near-perfect correlation with target -> post-decision artifact (leakage)
- external_pd_score  : 100% missing in test set
- religion, race     : protected attributes (legal/regulatory); impact tested separately
- id                 : identifier
"""
import os
import re
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
import lightgbm as lgb

SEED = 42
# data directory: set DSF_DATA, or place the competition CSVs in ./data
D = os.environ.get("DSF_DATA", "data")

NEG_RE = re.compile(
    r"weak|concern|unfavourable|warning|insufficient|elevated|negative|caution|"
    r"disproportionate|uncertain|does not provide|high relative", re.I)
POS_RE = re.compile(
    r"strong|favourable|supports|support the request|solid|robust|stable|"
    r"low risk|low affordability concerns|manageable|proportionate|good capacity|"
    r"no material credit concerns|positive", re.I)


def opinion_sentiment(s: str) -> int:
    # negative phrasing dominates: check explicit negative cues first
    if NEG_RE.search(s) and not re.search(r"no major concerns|no exceptional concerns", s, re.I):
        return -1
    if POS_RE.search(s):
        return 1
    return 0


def clean(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # ---- date: two legacy formats ----
    iso = pd.to_datetime(df.date, format="%Y-%m-%d", errors="coerce")
    mon = pd.to_datetime(df.date, format="%b-%Y", errors="coerce")
    dt = iso.fillna(mon)
    is_mon_fmt = iso.isna()
    out["app_year"] = dt.dt.year
    out["app_month"] = dt.dt.month

    # ---- income: Mon-YYYY legacy source stores thousands ----
    out["ann_income"] = np.where(is_mon_fmt, df.ann_income * 1000, df.ann_income)
    out["other_income"] = np.where(is_mon_fmt, df.other_income * 1000, df.other_income)
    out["total_income"] = out.ann_income + out.other_income

    # ---- prev_default: unify legacy encodings ----
    out["prev_default"] = df.prev_default.map(
        {"0": 0, "No": 0, 0: 0, "1": 1, "Yes": 1, 1: 1}).astype(float)

    # ---- age: fill from birth_year ----
    age = df.age.fillna(out.app_year - df.birth_year)
    out["age"] = age

    # ---- credit scores: harmonize to [0,1] then take whichever is available ----
    fico = (df.cr_scores_fico - 300) / (850 - 300)
    vant = (df.cr_scores_vantage - 300) / (850 - 300)
    schu = (df.cr_scores_schufa - 100) / (1000 - 100)
    out["credit_score"] = fico.fillna(vant).fillna(schu)
    out["has_credit_score"] = out.credit_score.notna().astype(int)

    # ---- risk indicators: ri1 == ri2 (duplicated aggregator feed) ----
    out["risk_indicator"] = df.risk_indicator_1.fillna(df.risk_indicator_2)
    out["risk_indicator_3"] = df.risk_indicator_3

    # ---- analyst opinion: sentiment + per-template category ----
    out["op_sentiment"] = df.analyst_opinion.map(opinion_sentiment)
    out["op_cat"] = df.analyst_opinion.astype("category")

    # ---- plain features ----
    out["highest_ed"] = df.highest_ed
    out["kids"] = df.kids
    out["amount"] = df.amount
    out["vip"] = df.vip.astype(int)
    out["job_category"] = df.job_category.astype("category")
    out["status"] = df.status.astype("category")

    # ---- ratios ----
    out["loan_to_income"] = df_safe_div(out.amount, out.total_income)
    out["income_per_head"] = df_safe_div(out.total_income, 1 + out.kids)
    return out


def df_safe_div(a, b):
    return a / b.replace(0, np.nan)


BEST_PARAMS = dict(
    objective="binary", n_estimators=2000, learning_rate=0.02,
    num_leaves=63, min_child_samples=40, colsample_bytree=0.7,
    subsample=0.7, subsample_freq=1, reg_lambda=3.0,
    random_state=SEED, verbose=-1)


def run_cv(X, y, label, params=None):
    params = params or BEST_PARAMS
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    accs, models = [], []
    oof = np.zeros(len(y))
    for tr_i, va_i in skf.split(X, y):
        m = lgb.LGBMClassifier(**params)
        m.fit(X.iloc[tr_i], y.iloc[tr_i],
              eval_set=[(X.iloc[va_i], y.iloc[va_i])],
              callbacks=[lgb.early_stopping(100, verbose=False)])
        p = m.predict_proba(X.iloc[va_i])[:, 1]
        oof[va_i] = p
        accs.append(accuracy_score(y.iloc[va_i], (p > 0.5).astype(int)))
        models.append(m)
    print(f"{label}: CV acc = {np.mean(accs):.4f} +/- {np.std(accs):.4f}  folds={[round(a,4) for a in accs]}")
    return np.mean(accs), models, oof


if __name__ == "__main__":
    train = pd.read_csv(f"{D}/train.csv")
    test = pd.read_csv(f"{D}/test.csv")
    y = train.credit_decision

    Xtr = clean(train)
    Xte = clean(test)
    # align categories train/test
    for c in Xtr.select_dtypes("category").columns:
        cats = Xtr[c].cat.categories.union(Xte[c].cat.categories)
        Xtr[c] = Xtr[c].cat.set_categories(cats)
        Xte[c] = Xte[c].cat.set_categories(cats)

    print("features:", list(Xtr.columns))

    # ---- main clean model ----
    acc, models, oof = run_cv(Xtr, y, "CLEAN (no internal_code, no religion/race)")

    # ---- sensitivity: + religion/race ----
    Xtr2 = Xtr.copy()
    Xtr2["religion"] = train.religion.astype("category")
    Xtr2["race"] = train.race.astype("category")
    run_cv(Xtr2, y, "+ religion/race (sensitivity check only)")

    # ---- temporal validation: train <=2025 -> validate 2026 ----
    m26 = Xtr.app_year == 2026
    mt = lgb.LGBMClassifier(objective="binary", n_estimators=400, learning_rate=0.05,
                            num_leaves=63, min_child_samples=40, random_state=SEED, verbose=-1)
    mt.fit(Xtr[~m26], y[~m26])
    pa = accuracy_score(y[m26], mt.predict(Xtr[m26]))
    print(f"TEMPORAL (fit<=2025, val=2026, n={m26.sum()}): acc = {pa:.4f}")

    # ---- feature importance ----
    imp = pd.Series(models[0].feature_importances_, index=Xtr.columns)
    for m in models[1:]:
        imp += m.feature_importances_
    print("\nFeature importance (gain-split counts, 5-fold sum):")
    print(imp.sort_values(ascending=False).to_string())

    # ---- fit on full data, predict test ----
    best_iter = int(np.mean([m.best_iteration_ or 2000 for m in models]))
    final_params = {**BEST_PARAMS, "n_estimators": best_iter}
    final = lgb.LGBMClassifier(**final_params)
    final.fit(Xtr, y)
    pred = (final.predict_proba(Xte)[:, 1] > 0.5).astype(int)
    sub = pd.DataFrame({"id": test.id, "credit_decision": pred})
    os.makedirs("outputs", exist_ok=True)
    sub.to_csv("outputs/submission.csv", index=False)
    print(f"\nsubmission written. approval rate pred: {pred.mean():.3f} (train base rate {y.mean():.3f})")
