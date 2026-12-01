"""Splits, fitting, cross-validation and test scoring. Every split and join is by engine id."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

from data import N_ENGINES, RUL_CAP
from metrics import nasa_score, rmse

VAL_ENGINES = 20
LOW_RUL = 50  # cycles
TARGET = "RUL_capped"


def split_engines(units, seed=42):
    """The baseline's split: 20 engine ids drawn without replacement, the other 80 for fitting."""
    units = np.unique(units)
    val = np.random.RandomState(seed).choice(units, size=VAL_ENGINES, replace=False)
    return np.setdiff1d(units, val), np.sort(val)


def fit(model, X, y):
    """Fit in parallel, then predict on one thread.

    A forest adds up its trees in whatever order the threads finish, which changes the last digits of the
    predictions from run to run. One thread at prediction time makes reruns identical.
    """
    parallel = "n_jobs" in model.get_params() and hasattr(model, "n_estimators")
    if parallel:
        model.set_params(n_jobs=-1)
    model.fit(X, y)
    if parallel:
        model.set_params(n_jobs=1)
    return model


def predict(model, X):
    """Predicted RUL, never below zero."""
    return np.clip(model.predict(X), 0, None)


def fit_baseline(model, train, features, seed=42):
    """Experiment 1 protocol. Returns the fitted scaler, the fitted model and the validation rows.

    The scaler is fit on all 100 training engines before the split, as the baseline does. This is the only
    place where a transform sees validation engines. Test engines are never involved.
    """
    scaler = MinMaxScaler().set_output(transform="pandas").fit(train[features])
    train_units, val_units = split_engines(train["unit"], seed)
    fit_rows = train[train["unit"].isin(train_units)]
    val_rows = train[train["unit"].isin(val_units)]
    fit(model, scaler.transform(fit_rows[features]), fit_rows[TARGET])
    return scaler, model, val_rows


def grouped_cv_folds(train, n_splits=5):
    """GroupKFold by engine, as a list of (fit positions, held-out positions)."""
    return list(GroupKFold(n_splits=n_splits).split(train, groups=train["unit"]))


def _fold_rmse(model, train, features, fit_idx, val_idx):
    pipeline = make_pipeline(MinMaxScaler(), model)  # scaler refit on the fold's fitting engines only
    pipeline.fit(train[features].iloc[fit_idx], train[TARGET].iloc[fit_idx])
    pred = predict(pipeline, train[features].iloc[val_idx])
    return rmse(y_true=train[TARGET].iloc[val_idx], y_pred=pred)


def grouped_cv_rmse(make, train, features, n_splits=5, n_jobs=-1):
    """RMSE of each fold, over every cycle of the held-out engines, against the capped target.

    `make` builds a fresh model, so no fold can inherit a fitted one.
    """
    folds = grouped_cv_folds(train, n_splits)
    return np.array(Parallel(n_jobs=n_jobs)(
        delayed(_fold_rmse)(make(), train, features, fit_idx, val_idx) for fit_idx, val_idx in folds))


def join_truth(predictions, truth):
    """Match predictions to truth by engine id. Position plays no role.

    Both arguments are Series indexed by engine id. Missing, extra or repeated engines raise an error.
    """
    if not (predictions.index.is_unique and truth.index.is_unique):
        raise ValueError("an engine id appears more than once")
    if set(predictions.index) != set(truth.index):
        raise ValueError("predictions and truth cover different engines")
    return pd.DataFrame({"RUL": truth, "pred": predictions.reindex(truth.index)})


def score_test(joined):
    """Every test metric from one table with columns RUL and pred, one row per engine."""
    true, pred = joined["RUL"], joined["pred"]
    if joined.index.nunique() != N_ENGINES or len(joined) != N_ENGINES:
        raise ValueError(f"expected {N_ENGINES} engines, one row each")
    low = true < LOW_RUL
    return {
        "test_rmse": rmse(y_true=true, y_pred=pred),
        "nasa_score": nasa_score(y_true=true, y_pred=pred),
        "low_rul_rmse": rmse(y_true=true[low], y_pred=pred[low]),
        "test_rmse_capped": rmse(y_true=true.clip(upper=RUL_CAP), y_pred=pred),
    }


def error_by_zone(joined):
    """Where the test error comes from: bias, late share and NASA score per range of true RUL."""
    true = joined["RUL"]
    zones = {
        f"RUL < {LOW_RUL}": true < LOW_RUL,
        f"{LOW_RUL} <= RUL <= {RUL_CAP}": (true >= LOW_RUL) & (true <= RUL_CAP),
        f"RUL > {RUL_CAP}": true > RUL_CAP,
        "all": true >= 0,
    }
    rows = []
    for zone, mask in zones.items():
        d = joined.loc[mask, "pred"] - true[mask]
        rows.append({
            "zone": zone,
            "engines": int(mask.sum()),
            "rmse": rmse(y_true=true[mask], y_pred=joined.loc[mask, "pred"]),
            "mean_error": float(d.mean()),
            "late_engines": int((d > 0).sum()),
            "nasa_score": nasa_score(y_true=true[mask], y_pred=joined.loc[mask, "pred"]),
        })
    return pd.DataFrame(rows)


def importance_table(model, X_val, y_val, seed=42, repeats=10):
    """Impurity importance (from fitting) beside permutation importance (on held-out engines).

    Permutation importance is the increase in validation RMSE, in cycles, when one column is shuffled.
    """
    result = permutation_importance(
        model, X_val, y_val, n_repeats=repeats, random_state=seed, n_jobs=1,
        scoring=lambda m, X, y: -rmse(y_true=y, y_pred=predict(m, X)))
    return pd.DataFrame({
        "feature": list(X_val.columns),
        "impurity": model.feature_importances_,
        "permutation_mean": result.importances_mean,
        "permutation_sd": result.importances_std,
    })
