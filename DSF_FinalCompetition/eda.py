import pandas as pd
import numpy as np

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)

D = "/sessions/relaxed-inspiring-pascal/mnt/DSF_FinalCompetition/esade-dsf-26-personal-loan-credit-decision"
train = pd.read_csv(f"{D}/train.csv")
test = pd.read_csv(f"{D}/test.csv")

print("=== SHAPES ===")
print("train", train.shape, "test", test.shape)
print("\n=== TARGET ===")
print(train.credit_decision.value_counts(normalize=True))

print("\n=== DTYPES & MISSINGS (train) ===")
info = pd.DataFrame({
    "dtype": train.dtypes.astype(str),
    "n_miss_tr": train.isna().sum(),
    "pct_miss_tr": (train.isna().mean() * 100).round(1),
    "n_unique": train.nunique(),
})
info["pct_miss_te"] = (test.isna().mean() * 100).reindex(info.index).round(1)
print(info)

print("\n=== DATE FORMATS ===")
print(train.date.astype(str).str.replace(r"\d", "#", regex=True).value_counts().head(10))
print("test:")
print(test.date.astype(str).str.replace(r"\d", "#", regex=True).value_counts().head(10))

print("\n=== CATEGORICALS ===")
for c in ["prev_default", "religion", "race", "job_category", "status", "vip", "highest_ed"]:
    print(f"\n-- {c} (train) --")
    print(train[c].value_counts(dropna=False).head(12))

print("\n=== NUMERICS DESCRIBE (train) ===")
num_cols = ["age", "birth_year", "external_pd_score", "cr_scores_fico", "cr_scores_vantage",
            "cr_scores_schufa", "ann_income", "other_income", "kids", "amount",
            "risk_indicator_1", "risk_indicator_2", "risk_indicator_3", "internal_code"]
for c in num_cols:
    if train[c].dtype == object:
        print(f"{c}: OBJECT dtype! examples:", train[c].dropna().unique()[:8])
print(train[[c for c in num_cols if train[c].dtype != object]].describe().T.round(2))

print("\n=== ANALYST OPINION ===")
print("n unique:", train.analyst_opinion.nunique())
print(train.analyst_opinion.value_counts().head(15))

print("\n=== APPROVAL RATE BY KEY CATS ===")
for c in ["prev_default", "vip", "job_category", "religion", "race"]:
    print(f"\n-- {c} --")
    print(train.groupby(c, dropna=False).credit_decision.agg(["mean", "size"]).round(3))
