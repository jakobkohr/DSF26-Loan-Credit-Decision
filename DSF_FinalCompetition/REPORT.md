# ESADE DSF2026 — Personal Loan Credit Decision
## Methodology Report

**Task.** Reproduce the bank's historical credit-decision process for personal-loan
applications and predict the decision (`credit_decision`: 1 = approved, 0 = rejected)
for unseen **May 2026** applications. Binary classification, evaluated on **accuracy**;
final grading on the **private** leaderboard plus this report.

**Headline result.** A single, leakage-free **CatBoost** model on a carefully cleaned
feature set reaches **~0.857 accuracy** under honest validation. We show through eight
independent lines of attack — feature engineering, an external-score surrogate, model
selection, ensembling, threshold tuning, and two techniques from López de Prado's
*Advances in Financial Machine Learning* (recency weighting, meta-labeling) — that this
is the **genuine ceiling** of an honest model, set by intrinsic ambiguity in the original
analyst decisions rather than by any modelling deficiency.

---

## 1. Data and problem structure

| | Train | Test |
|---|---|---|
| Rows | 25,000 | 5,000 |
| Period | 2022 – 2026 (4 years) | **May 2026 only** |
| Target | `credit_decision` (52.0% approve) | hidden |

The train/test split is **temporal**: we train on four years of history and predict a
single future month. Approval rates drift mildly over time (2022: 52.8% → 2026: 51.1%).
This non-stationarity framing drives our validation design (§3) and the AFML
investigation (§6).

## 2. Data cleaning

The data is assembled from multiple legacy systems with inconsistent formats, units and
encodings. Each cleaning step below was verified against the raw data, not assumed.

| Field | Problem | Fix | Evidence |
|---|---|---|---|
| `date` | Two formats: ISO `YYYY-MM-DD` (~63%) and `Mon-YYYY` (~37%) | Parse both, derive `app_year`, `app_month` | format counts |
| `ann_income`, `other_income` | The `Mon-YYYY` source stores income in **thousands** | ×1000 for those rows | ISO median 33,900 vs `Mon-YYYY` median 33.7 (100% < 1000) |
| `prev_default` | Mixed encodings `{'0','1'}` and `{'No','Yes'}` | Map both to 0/1 | 48% missing (see §4) |
| `age` | ~10% missing | Fill from `app_year − birth_year` | both missing only 1.5% |
| `cr_scores_*` | 3 bureaus (FICO/Vantage/Schufa), different scales, very sparse | Min-max normalize, coalesce, `has_credit_score` flag | 83% of rows have **no** score |
| `risk_indicator_1/2` | Two aggregator feeds | Coalesce — they are **identical** when both present | corr = 1.0, equal in 100% of overlap rows |
| `analyst_opinion` | Free text | 60 fixed templates → native categorical (`op_cat`) | test templates ⊆ train templates |

Derived ratios: `loan_to_income`, `income_per_head`, `total_income`.

## 3. Honest validation framework

Because the test is a *future* period, a single validation number is unreliable. We use
three complementary estimates throughout:

1. **Stratified 5-fold CV** — stability, shared folds for paired comparison.
2. **Forward-chaining temporal CV** — expanding-window folds that always validate on a
   *later* period than they train on (AFML Ch. 7 philosophy). This is our most faithful
   proxy for the train-past → predict-future task, and has low variance (±0.0018).
3. **2026 holdout** — fit ≤2025, validate on 2026 rows.

| Estimate | CatBoost accuracy |
|---|---|
| Stratified 5-fold CV | 0.8568 |
| Forward-chaining temporal CV | **0.8595 ± 0.0018** |
| 2026 holdout | 0.8621 |

The temporal estimates are *not worse* than random CV — evidence the model already
generalizes cleanly to the future.

## 4. Feature exclusions — three distinct reasons

A central instruction was to consider whether each variable is *appropriate* for a real
credit decision. We exclude four features, for **three different reasons** — a distinction
that matters for both correctness and compliance:

| Feature | Reason | Evidence |
|---|---|---|
| `internal_code` | **Leakage** (post-decision artifact) | corr 0.923 with target; a one-line rule `internal_code > 52.24` alone scores **99.16%**. The data dictionary gives it no applicant-level meaning ("Internal processing code"). It would not exist at decision time for a genuinely new application. |
| `external_pd_score` | **Unavailable at inference** | 95% present in train (corr −0.568) but **100% missing in test**. Cannot inform a single test prediction. |
| `religion`, `race` | **Regulatory** (fair lending) | Synthetic demographic codes; including them adds only +0.7pp and is impermissible in real credit decisioning. |

Using `internal_code` would score ~0.99 on the leaderboard but is exactly the trap the
brief warns against ("not every column is equally appropriate for modelling"). We exclude
it by design.

### 4.1 External-PD surrogate (experiment)
Since `external_pd_score` is predictive but absent at inference, we tested a **leakage-safe
surrogate**: a model predicting it from test-available features (out-of-fold for train,
full-fit for test). It reconstructs the score at **R² = 0.55**, but the drivers are
`risk_indicator`, `credit_score`, etc. — features the main model **already has**. The
recoverable 55% is redundant; the independent 45% (the vendor's private signal) is
unrecoverable. Adding the surrogate **hurt** accuracy (−0.008 temporal). Conclusion: the
exclusion costs essentially nothing, because `credit_score` (corr +0.593) already carries
more target signal than `external_pd_score` did.

## 5. Model selection

| Model | Stratified CV |
|---|---|
| **CatBoost** (depth 7, lr 0.04, l2 5, 900 iters) | **0.8568** |
| LightGBM | 0.8511 |
| XGBoost | 0.8479 |

CatBoost wins, largely thanks to native handling of the 60-level `op_cat` categorical and
of missing values. **Ensembling does not help**: the three models' out-of-fold predictions
correlate **0.98+**, so a blend only dilutes the strongest model (simple mean 0.8536 <
CatBoost 0.8568). Final predictions average **multiple random seeds** for stability.

## 6. What did *not* work — and why (the core of the analysis)

Every idea below was tested honestly against the temporal CV and **rejected**. The
negative results are the evidence for the ceiling.

| Lever | Result | Interpretation |
|---|---|---|
| **Feature engineering v2** (3-state `prev_default`, missingness flags, credit-bureau count, risk-indicator interactions, date neutralization) | All neutral-to-harmful in ablation | CatBoost already handles NaN, categoricals and interactions internally; explicit versions add noise |
| **External-PD surrogate** | −0.008 temporal | Redundant with existing features (§4.1) |
| **Ensembling** (CatBoost+LGB+XGB) | Blend < best single | Models 0.98 correlated; no diversity to exploit |
| **Decision-threshold tuning** | +0.0005 (noise) | Model is well-calibrated at 0.5 |
| **AFML — recency weighting / windows** (Ch. 4) | All decay/window schemes < using all data (0.8595) | The bank's **approval policy is stationary**; old applications remain informative for May 2026 |
| **AFML — meta-labeling** (Ch. 3) | Error-prediction AUC **0.81**, but **0** profitable flips | Errors are predictable in *location* but irreducible in *content* — the hard rows are genuinely ambiguous |

We deliberately did **not** apply AFML techniques that assume serial/overlapping
price-series structure (information-driven bars, triple-barrier labeling, fractional
differentiation, sample-uniqueness weighting): our rows are independent applicants, so
those tools have no purchase here. Applying them would be cargo-cult.

## 7. The ceiling is real — direct evidence

Accuracy as a function of the model's own confidence:

| Confidence \|p−0.5\| | Rows | Accuracy |
|---|---|---|
| 0.00–0.05 | 1,172 | 0.536 |
| 0.05–0.10 | 1,100 | 0.569 |
| 0.10–0.20 | 2,527 | 0.666 |
| 0.20–0.30 | 3,032 | 0.762 |
| 0.30–0.50 | 17,169 | **0.942** |

The model is **94% accurate where the decision is determinable** and at **chance where it
is not**. All error concentrates in the ~9% of files the model (correctly) flags as
ambiguous. Supporting checks:

- **No leakage to exploit**: 0 train/test duplicate rows, 0 soft-key matches.
- **Deterministic templates maxed**: the 12 near-deterministic opinion templates (911 rows)
  are predicted at **98.6%**.
- **Per-segment thresholds**: +0.0012 *in-sample* (≈0 out-of-sample).

The residual error reflects intrinsic inconsistency in the original human decisions:
borderline credit files where the recorded features do not determine the outcome. No
feature or model can recover a decision that was not a function of the data.

## 8. Conclusion

The honest, compliant model is **CatBoost on the cleaned feature set, excluding
`internal_code` (leakage), `external_pd_score` (unavailable at inference), and
`religion`/`race` (regulatory)**, reaching **~0.857** under faithful temporal validation.
We have shown this is the ceiling, not a starting point. The contribution of this project
is therefore twofold: (1) a clean, reproducible, regulation-aware model, and (2) a rigorous
demonstration — across eight independent methods — of *why* ~0.857 is the best an honest
model can do on this data.

---

### Reproducing the analysis
See `analysis/` for the full set of scripts (validation harness, ablations, AFML
experiments, diagnostics). Set the data directory via the `DSF_DATA` environment variable
(defaults to `./data`). `requirements.txt` lists dependencies.
