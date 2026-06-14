# Analysis bundle — iteration over the v1 model

Reproducible scripts behind [`../REPORT.md`](../REPORT.md). Each script is standalone and
prints its results to stdout.

## Setup
```bash
pip install -r ../requirements.txt
export DSF_DATA=/path/to/esade-dsf-26-personal-loan-credit-decision   # folder with train.csv/test.csv
# (or place the CSVs in ./data)
```

## Scripts (run order)
| Script | Report § | What it does |
|---|---|---|
| `pipeline.py` | 2, 4 | Verified v1 data cleaning + feature builder (`clean()`), excludes leakage/regulatory/unavailable features. Importable by the rest. |
| `diagnose.py` | 1, 4, 7 | Diagnostics: `internal_code` leakage (99% solo accuracy), temporal shift, risk-indicator consistency, opinion templates, score coverage. |
| `cv.py` | 3 | Honest validation harness: stratified 5-fold CV + temporal holdout + threshold search (CatBoost). |
| `feat2.py` | 6 | v2 feature builder (3-state `prev_default`, missingness flags, bureau count, risk interactions, date neutralization, PD surrogate). |
| `ablate.py` | 6 | Ablation: adds each v2 change to v1 one at a time — **all neutral-to-harmful**. |
| `ensemble.py` | 5 | CatBoost vs LightGBM vs XGBoost, OOF correlation, blends. Writes `outputs/oof.npy` (needed below). |
| `afml_recency.py` | 6 | AFML Ch.4/7: forward-chaining temporal CV + recency weighting / windows — **rejected** (stationary policy). |
| `afml_meta.py` | 6 | AFML Ch.3 meta-labeling — error-prediction AUC 0.81 but **0 profitable flips** (irreducible). Needs `outputs/oof.npy`. |
| `afml_final_diag.py` | 7 | Ceiling evidence: accuracy-by-confidence, train/test leakage check, deterministic-template exploitation, per-segment thresholds. Needs `outputs/oof.npy`. |

```bash
cd analysis
python diagnose.py
python ensemble.py          # writes outputs/oof.npy
python afml_recency.py
python afml_meta.py
python afml_final_diag.py
```

## Key numbers
- CatBoost: 0.8568 stratified CV / **0.8595 ± 0.0018 forward-chaining temporal CV**
- Best LightGBM 0.8511, XGBoost 0.8479; ensembling does not beat CatBoost (OOF corr 0.98+)
- Confidence analysis: **0.942** accuracy on confident rows, ~chance on the ~9% ambiguous → ceiling ≈ 0.857
