"""v2 feature builder for the CLEAN model (no internal_code / religion / race).
Builds on v1 cleaning (pipeline.clean) and adds:
  - prev_default as 3-state categorical {'0','1','missing'} + keeps signal of missingness
  - n_credit_bureaus (coverage is the real credit-score signal; 83% have none)
  - risk-indicator missingness flag + ri3-vs-ri divergence
  - drops app_year/app_month from the model (constant in test -> non-transferable)
  - external_pd_score SURROGATE (model-based, leakage-safe): predicts PD from
    test-available features; OOF preds for train, full-fit preds for test.
External_pd_score itself is NOT used as a feature (100% missing in test).
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
import lightgbm as lgb
import pipeline as P

CAT_FEATURES = ["op_cat", "job_category", "status", "prev_default_cat"]
# date cols are built for splitting/validation but excluded from the model
DROP_FROM_MODEL = ["app_year", "app_month", "prev_default", "op_sentiment"]


def base_v2(df: pd.DataFrame) -> pd.DataFrame:
    """v1 clean + v2 single-row feature additions (no surrogate yet)."""
    out = P.clean(df)  # reuse verified v1 cleaning

    # --- prev_default: 3-state categorical (missing is informative: 54.5% vs 49.6%) ---
    pd3 = out.prev_default.map({0.0: "0", 1.0: "1"}).fillna("missing")
    out["prev_default_cat"] = pd3.astype(str)
    out["prev_default_missing"] = out.prev_default.isna().astype(int)

    # --- credit score: coverage is the only real signal (value isn't informative) ---
    sc = df[["cr_scores_fico", "cr_scores_vantage", "cr_scores_schufa"]]
    out["n_credit_bureaus"] = sc.notna().sum(axis=1)

    # --- risk indicators: missingness flag + divergence of ri3 from coalesced ri ---
    out["ri_missing"] = df.risk_indicator_1.isna() & df.risk_indicator_2.isna()
    out["ri_missing"] = out.ri_missing.astype(int)
    out["ri3_minus_ri"] = out.risk_indicator_3 - out.risk_indicator
    out["ri_mean"] = out[["risk_indicator", "risk_indicator_3"]].mean(axis=1)

    return out


def add_pd_surrogate(Xtr: pd.DataFrame, Xte: pd.DataFrame,
                     train_raw: pd.DataFrame) -> None:
    """Add 'pd_surrogate' to Xtr/Xte in place. Predicts external_pd_score from
    test-available features. Leakage-safe: surrogate never sees the TARGET;
    train gets out-of-fold predictions, test gets full-fit predictions."""
    y = train_raw.external_pd_score
    mask = y.notna().values

    # numeric design matrix (encode cats as codes for the surrogate regressor)
    def design(X):
        Z = X.drop(columns=[c for c in DROP_FROM_MODEL if c in X], errors="ignore").copy()
        for c in CAT_FEATURES:
            if c in Z:
                Z[c] = Z[c].astype("category").cat.codes
        return Z

    Ztr, Zte = design(Xtr), design(Xte)
    Zte = Zte.reindex(columns=Ztr.columns, fill_value=0)

    params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, verbose=-1)
    # OOF predictions for train (only rows where pd is known are used to fit)
    oof = np.full(len(Xtr), np.nan)
    kf = KFold(n_splits=5, shuffle=True, random_state=P.SEED)
    idx_known = np.where(mask)[0]
    for tr_i, va_i in kf.split(idx_known):
        ti, vi = idx_known[tr_i], idx_known[va_i]
        m = lgb.LGBMRegressor(**params)
        m.fit(Ztr.iloc[ti], y.iloc[ti])
        oof[vi] = m.predict(Ztr.iloc[vi])
    # rows where pd was missing in train: fill via full-fit model too
    full = lgb.LGBMRegressor(**params).fit(Ztr.iloc[idx_known], y.iloc[idx_known])
    miss_i = np.where(~mask)[0]
    oof[miss_i] = full.predict(Ztr.iloc[miss_i])
    Xtr["pd_surrogate"] = oof
    Xte["pd_surrogate"] = full.predict(Zte)


def build(train_raw, test_raw, surrogate=True):
    """Return (Xtr, Xte, y, app_year) ready for modelling."""
    Xtr, Xte = base_v2(train_raw), base_v2(test_raw)
    app_year = Xtr.app_year.copy()  # keep for temporal split
    if surrogate:
        add_pd_surrogate(Xtr, Xte, train_raw)
    # align categoricals
    for c in CAT_FEATURES:
        Xtr[c] = Xtr[c].astype(str)
        Xte[c] = Xte[c].astype(str)
    # drop non-model columns
    Xtr = Xtr.drop(columns=[c for c in DROP_FROM_MODEL if c in Xtr], errors="ignore")
    Xte = Xte.drop(columns=[c for c in DROP_FROM_MODEL if c in Xte], errors="ignore")
    Xte = Xte.reindex(columns=Xtr.columns)
    return Xtr, Xte, train_raw.credit_decision, app_year
