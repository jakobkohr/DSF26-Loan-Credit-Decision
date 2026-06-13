import pandas as pd
import numpy as np

pd.set_option("display.width", 250)
D = "/sessions/relaxed-inspiring-pascal/mnt/DSF_FinalCompetition/esade-dsf-26-personal-loan-credit-decision"
train = pd.read_csv(f"{D}/train.csv")
test = pd.read_csv(f"{D}/test.csv")

print("=== INCOME SCALE ===")
for df, name in [(train, "train"), (test, "test")]:
    inc = df.ann_income
    print(name, "ann_income <1000:", (inc < 1000).mean().round(3), "| >=1000:", (inc >= 1000).mean().round(3))
    print("  small-scale describe:", inc[inc < 1000].describe()[["min","mean","max"]].round(1).to_dict())
    print("  large-scale describe:", inc[inc >= 1000].describe()[["min","mean","max"]].round(1).to_dict())
print("other_income <1000 frac (nonzero):", (train.other_income[train.other_income>0] < 1000).mean().round(3))
# is small-scale income correlated with ISO vs Mon-YYYY date format?
train["fmt"] = train.date.astype(str).str.match(r"\d{4}-\d{2}-\d{2}").map({True: "iso", False: "mon"})
print(train.groupby("fmt").ann_income.apply(lambda s: (s < 1000).mean().round(3)))

print("\n=== RISK INDICATORS ===")
sub = train[["risk_indicator_1","risk_indicator_2","risk_indicator_3"]]
print(sub.corr().round(3))
both = train.dropna(subset=["risk_indicator_1","risk_indicator_2"])
print("rows with both ri1&ri2:", len(both))
print("ri1/ri2 missing overlap:", (train.risk_indicator_1.isna() & train.risk_indicator_2.isna()).sum())
print("corr ri with target:")
for c in ["risk_indicator_1","risk_indicator_2","risk_indicator_3","internal_code","external_pd_score"]:
    print(" ", c, train[[c,"credit_decision"]].corr().iloc[0,1].round(3))

print("\n=== CREDIT SCORES OVERLAP ===")
sc = train[["cr_scores_fico","cr_scores_vantage","cr_scores_schufa"]]
print("any score available:", sc.notna().any(axis=1).mean().round(3))
print(">=2 scores:", (sc.notna().sum(axis=1) >= 2).sum())
print("test any score:", test[["cr_scores_fico","cr_scores_vantage","cr_scores_schufa"]].notna().any(axis=1).mean().round(3))
for c in sc.columns:
    print(" ", c, "corr w target:", train[[c,"credit_decision"]].corr().iloc[0,1].round(3))

print("\n=== AGE vs BIRTH_YEAR ===")
train["year"] = pd.to_datetime(train.date, format="mixed", errors="coerce").dt.year
iso_year = pd.to_datetime(train.date, errors="coerce", format="%Y-%m-%d").dt.year
mon_year = train.date.str.extract(r"-(\d{4})$")[0].astype(float)
train["app_year"] = iso_year.fillna(mon_year)
print("app_year dist:", train.app_year.value_counts().sort_index().to_dict())
chk = train.dropna(subset=["age","birth_year"])
diff = chk.app_year - chk.birth_year - chk.age
print("age + birth_year vs date consistency (diff):", diff.value_counts().head(5).to_dict())
print("age vs target corr:", train[["age","credit_decision"]].corr().iloc[0,1].round(3))

print("\n=== ANALYST OPINION: all 60 + approval rate ===")
ao = train.groupby("analyst_opinion").credit_decision.agg(["mean","size"]).sort_values("mean")
print(ao.to_string())
print("\ntest has same set?", set(test.analyst_opinion.unique()) <= set(train.analyst_opinion.unique()), test.analyst_opinion.nunique())

print("\n=== TEST date/app_year ===")
test_iso = pd.to_datetime(test.date, errors="coerce", format="%Y-%m-%d")
print("test iso dates range:", test_iso.min(), test_iso.max())
print("test mon values:", test.date[~test.date.str.match(r"\d{4}")].unique()[:5])
