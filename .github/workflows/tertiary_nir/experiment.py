"""Парное сравнение прогноза по двум стадиям кофе на общем отложенном тесте."""
from importlib.metadata import version
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from threadpoolctl import threadpool_limits

from coffee_ftir.data import snv
from .data import load_data, STAGES

SEED = 4392
MODEL_NAMES = {
    "median": "Медиана", "pls6": "PLS (6 компонент)", "snv_pls6": "SNV + PLS (6 компонент)",
    "snv_pca_ridge": "SNV + PCA + Ridge",
}
STAGE_NAMES = {"green": "Зелёный кофе", "roasted": "Обжаренный кофе"}


def models():
    return {
        "median": DummyRegressor(strategy="median"),
        "pls6": PLSRegression(n_components=6, scale=False),
        "snv_pls6": make_pipeline(FunctionTransformer(snv, validate=True),
                                  PLSRegression(n_components=6, scale=False)),
        "snv_pca_ridge": make_pipeline(FunctionTransformer(snv, validate=True),
                                      PCA(n_components=8, svd_solver="full"), Ridge(alpha=1)),
    }


def predict(model, x):
    return np.asarray(model.predict(x), dtype=float).ravel()


def measure(actual, predicted):
    return {"mae_points": float(mean_absolute_error(actual, predicted)),
            "rmse_points": float(root_mean_squared_error(actual, predicted)),
            "r2": float(r2_score(actual, predicted)), "n": int(len(actual))}


def paired_interval(deltas):
    rng = np.random.default_rng(SEED + 2)
    draws = rng.choice(deltas, size=(5000, len(deltas)), replace=True)
    return np.quantile(draws.mean(axis=1), [0.025, 0.975]).tolist()


def run(data_path: Path, output: Path) -> dict:
    with threadpool_limits(limits=1):
        return _run(data_path, output)


def _run(data_path, output):
    data = load_data(data_path)
    output.mkdir(parents=True, exist_ok=True)
    train, test = train_test_split(np.arange(len(data.sample_ids)), test_size=0.25, random_state=SEED)
    train, test = np.sort(train), np.sort(test)
    estimators = models()
    folds = tuple(KFold(n_splits=4, shuffle=True, random_state=SEED).split(train))
    split = pd.DataFrame({"sample_id": data.sample_ids, "split": "holdout", "cv_validation_fold": 0})
    split.loc[train, "split"] = "development"
    cv_rows = []
    for n, (fit_relative, validate_relative) in enumerate(folds, 1):
        fit, validate = train[fit_relative], train[validate_relative]
        split.loc[validate, "cv_validation_fold"] = n
        for stage, values in data.spectra.items():
            for key, estimator in estimators.items():
                model = clone(estimator).fit(values[fit], data.scores[fit])
                cv_rows.append({"stage": stage, "model": key, "fold": n,
                                **measure(data.scores[validate], predict(model, values[validate]))})
    cv = pd.DataFrame(cv_rows)
    cv_by_model = cv.groupby("model").mae_points.mean()
    cv_by_stage = cv.groupby(["stage", "model"]).mae_points.mean()
    selected = min((key for key in estimators if key != "median"), key=cv_by_model.__getitem__)

    rows = pd.DataFrame({"sample_id": data.sample_ids[test], "actual_points": data.scores[test]})
    report = []
    saved_models = {}
    for stage, values in data.spectra.items():
        for key, estimator in estimators.items():
            model = clone(estimator).fit(values[train], data.scores[train])
            scores = predict(model, values[test])
            rows[f"{stage}_{key}_points"] = scores
            report.append({"stage": stage, "model": key,
                           "cv_mae_points": float(cv_by_stage.loc[stage, key]),
                           **measure(data.scores[test], scores)})
            if key == selected:
                saved_models[stage] = model
    for stage in STAGES:
        rows[f"{stage}_absolute_error"] = (rows[f"{stage}_{selected}_points"] - rows.actual_points).abs()
    delta = (rows.green_absolute_error - rows.roasted_absolute_error).to_numpy()
    summary = {
        "source": "https://doi.org/10.17632/nz2fr76trm.3", "seed": SEED,
        "samples": len(data.sample_ids), "wavenumbers": len(data.axis),
        "wavenumber_range_cm1": [float(data.axis[0]), float(data.axis[-1])],
        "target_range_points": [float(data.scores.min()), float(data.scores.max())],
        "replicates_per_sample_and_stage": 3, "development_samples": len(train), "holdout_samples": len(test),
        "holdout_ids": data.sample_ids[test].tolist(), "selected_spectral_model": selected,
        "model_names": MODEL_NAMES, "stage_names": STAGE_NAMES, "holdout": report,
        "cv_mae_pooled_by_model": cv_by_model.to_dict(), "green_minus_roasted_mae_points": float(delta.mean()),
        "green_minus_roasted_95_ci_points": paired_interval(delta),
        "versions": {name: version(name) for name in ("numpy", "pandas", "scikit-learn", "joblib", "openpyxl")},
    }
    split.to_csv(output / "sample_split.csv", index=False)
    cv.to_csv(output / "cv_metrics.csv", index=False)
    rows.to_csv(output / "holdout_predictions.csv", index=False)
    (output / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    joblib.dump({"stage_models": saved_models, "algorithm": selected, "axis_cm1": data.axis,
                 "target": "cup quality points"}, output / "coffee_nir_quality.joblib", compress=3)
    from .figures import save_figures
    save_figures(data, train, rows, summary, output)
    return summary
