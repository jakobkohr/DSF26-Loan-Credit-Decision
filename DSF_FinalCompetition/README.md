# DSF26 — Personal Loan Credit Decision

Solution for the ESADE DSF2026 final Kaggle competition: predict the bank's historical
credit decision (`1 = approved`, `0 = rejected`) for personal-loan applications.

## Result
- **5-fold stratified CV accuracy: 0.8576** (CatBoost, depth 7), confirmed by temporal validation (~0.848).
- No data leakage, no protected attributes — fully compliant with the competition rules.

## Approach
Full write-up in [`FINDINGS.md`](FINDINGS.md). Highlights:
- Two legacy data sources detected via date format; income harmonized (Mon-YYYY source stored thousands).
- Legacy encodings unified (`prev_default`), duplicate risk feed merged, credit scores normalized & combined.
- 60 analyst-opinion templates used as a categorical feature (strongly predictive).
- **Deliberately excluded:** `internal_code` (leakage, 0.92 corr with target), `religion`/`race`
  (protected attributes — fair-lending), `external_pd_score` (100% missing in test).

## Files
| File | Purpose |
|---|---|
| `final_submit.py` | Trains the final CatBoost model (3 seeds) and writes `submission.csv` |
| `pipeline.py` | Reproducible LightGBM pipeline + CV + cleaning logic (`clean()`) |
| `eda.py`, `eda2.py` | Exploratory data analysis |
| `FINDINGS.md` | Detailed methodology, model comparison, rule-compliance notes |
| `submission.csv` | Final predictions for the test set |

## Reproduce
```bash
pip install pandas scikit-learn lightgbm catboost xgboost
# place competition data in ./esade-dsf-26-personal-loan-credit-decision/
python final_submit.py
```

> Competition data is not included in this repo (Kaggle terms). Download it from the
> competition page and place it in `esade-dsf-26-personal-loan-credit-decision/`.
