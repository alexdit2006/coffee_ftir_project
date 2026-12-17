"""Оценка на независимых партиях и проверка переноса между стадиями обработки."""
from pathlib import Path
import json
import platform
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from .data import STAGES, Spectra, read_spectrum, read_workbook, snv, write_examples
from .figures import save_figures

SEED = 4392
TRANSFER_MODEL = "snv_logistic"
DISPLAY_NAMES = {
    "majority": "Частый класс", "raw_logistic": "PCA + логистическая",
    "snv_logistic": "SNV + PCA + логистическая", "snv_svm": "SNV + PCA + SVM",
}


def estimators() -> dict:
    return {
        "majority": DummyClassifier(strategy="most_frequent"),
        "raw_logistic": make_pipeline(PCA(n_components=8, svd_solver="full"), LogisticRegression()),
        "snv_logistic": make_pipeline(
            FunctionTransformer(snv, validate=True), PCA(n_components=8, svd_solver="full"),
            LogisticRegression(),
        ),
        "snv_svm": make_pipeline(
            FunctionTransformer(snv, validate=True), PCA(n_components=8, svd_solver="full"),
            SVC(kernel="rbf", C=1, gamma="scale"),
        ),
    }


def prediction_score(model, values):
    if hasattr(model, "decision_function"):
        return model.decision_function(values)
    return model.predict_proba(values)[:, 1]


def score(truth, predicted, rank) -> dict:
    tn, fp, fn, tp = confusion_matrix(truth, predicted, labels=[0, 1]).ravel()
    return {
        "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
        "precision": float(precision_score(truth, predicted, zero_division=0)),
        "recall": float(recall_score(truth, predicted, zero_division=0)),
        "f1": float(f1_score(truth, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(truth, rank)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "spectra": int(len(truth)),
    }


def group_split(observations: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    lots = observations[["lot", "category", "target"]].drop_duplicates().sort_values("lot")
    development, holdout = train_test_split(
        lots, test_size=0.4, random_state=SEED, stratify=lots["category"],
    )
    development = development.sort_values("lot").copy()
    holdout = holdout.sort_values("lot").copy()
    development["set"] = "development"
    development["cv_fold"] = 0
    holdout["set"] = "holdout"
    holdout["cv_fold"] = 0
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    folds = []
    for number, (train, validation) in enumerate(cv.split(development, development["category"]), 1):
        train_lots = development.iloc[train]["lot"]
        validation_lots = development.iloc[validation]["lot"]
        development.loc[development.index[validation], "cv_fold"] = number
        fit = observations["lot"].isin(train_lots).to_numpy()
        check = observations["lot"].isin(validation_lots).to_numpy()
        folds.append((fit, check))
    return pd.concat([development, holdout]).sort_values("lot"), folds


def test_interval(results: pd.DataFrame) -> list[float]:
    """Интервал для фиксированной модели, повторная выборка целых партий внутри класса."""
    by_lot = results.assign(hit=results.target == results.prediction).groupby(["target", "lot"]).hit.mean()
    rng = np.random.default_rng(SEED + 1)
    mean_by_class = [rng.choice(by_lot.loc[label].to_numpy(), size=(4000, len(by_lot.loc[label])),
                                replace=True).mean(axis=1) for label in (0, 1)]
    return np.quantile(np.mean(mean_by_class, axis=0), [0.025, 0.975]).tolist()


def stage_transfer(data: Spectra, development, holdout, estimator) -> list[dict]:
    results = []
    truth = data.observations["target"].to_numpy()
    stage = data.observations["stage"].to_numpy()
    for fit_stage in STAGES:
        fit = development & (stage == fit_stage)
        model = clone(estimator).fit(data.values[fit], truth[fit])
        for test_stage in STAGES:
            test = holdout & (stage == test_stage)
            metrics = score(truth[test], model.predict(data.values[test]), prediction_score(model, data.values[test]))
            results.append({"fit_stage": fit_stage, "test_stage": test_stage, **metrics})
    return results


def predict_file(model_file: Path, spectrum_file: Path) -> dict:
    bundle = joblib.load(model_file)
    values = read_spectrum(spectrum_file, bundle["axis"])
    result = int(bundle["pipeline"].predict(values)[0])
    return {
        "model": bundle["name"],
        "prediction": "defect" if result else "defect_free",
        "decision_score": float(prediction_score(bundle["pipeline"], values)[0]),
    }


def run(data_path: Path, output: Path, examples_path: Path) -> dict:
    with threadpool_limits(limits=1):
        return _run(data_path, output, examples_path)


def _run(data_path: Path, output: Path, examples_path: Path) -> dict:
    data = read_workbook(data_path)
    output.mkdir(parents=True, exist_ok=True)
    lots, folds = group_split(data.observations)
    development = data.observations["lot"].isin(lots.loc[lots["set"] == "development", "lot"]).to_numpy()
    holdout = ~development
    truth = data.observations["target"].to_numpy()
    models = estimators()

    cv_rows = []
    for key, estimator in models.items():
        for number, (fit, validation) in enumerate(folds, 1):
            model = clone(estimator).fit(data.values[fit], truth[fit])
            metrics = score(truth[validation], model.predict(data.values[validation]),
                            prediction_score(model, data.values[validation]))
            cv_rows.append({"model": key, "fold": number, **metrics})
    cv = pd.DataFrame(cv_rows)
    cv_scores = cv.groupby("model")["balanced_accuracy"].mean()
    selected = max((key for key in models if key != "majority"), key=cv_scores.__getitem__)

    test_rows = []
    for key, estimator in models.items():
        model = clone(estimator).fit(data.values[development], truth[development])
        predicted = model.predict(data.values[holdout])
        rank = prediction_score(model, data.values[holdout])
        metrics = score(truth[holdout], predicted, rank)
        test_rows.append({"model": key, "cv_balanced_accuracy": float(cv_scores[key]), **metrics})
        if key == selected:
            selected_model = model
            rows = data.observations.loc[holdout].assign(prediction=predicted, decision_score=rank)
    transfer = stage_transfer(data, development, holdout, models[TRANSFER_MODEL])

    bundle = {"name": selected, "axis": data.axis, "pipeline": selected_model}
    model_file = output / "coffee_ftir.joblib"
    joblib.dump(bundle, model_file, compress=3)
    good, bad, position = write_examples(data, rows, examples_path)
    demonstration = predict_file(model_file, good)
    demonstration.update({"lot": int(rows.loc[position, "lot"]),
                          "stage": rows.loc[position, "stage"],
                          "truth": "defect" if rows.loc[position, "target"] else "defect_free"})
    try:
        predict_file(model_file, bad)
    except ValueError as error:
        demonstration["invalid_input_error"] = str(error)
    else:
        raise RuntimeError("Проверка пропустила вход без столбца intensity.")

    by_category = rows.assign(correct=rows.target == rows.prediction).groupby(["category", "stage"]).agg(
        spectra=("lot", "size"), correct=("correct", "sum")
    ).reset_index()
    summary = {
        "seed": SEED, "audit": data.audit,
        "development_lots": int((lots["set"] == "development").sum()),
        "holdout_lots": int((lots["set"] == "holdout").sum()),
        "selected_model": selected, "transfer_model": TRANSFER_MODEL,
        "model_names": DISPLAY_NAMES, "holdout": test_rows, "stage_transfer": transfer,
        "selected_bootstrap_ci": test_interval(rows),
        "selected_errors": rows.loc[rows.target != rows.prediction].to_dict(orient="records"),
        "by_category": by_category.to_dict(orient="records"), "demo": demonstration,
        "versions": {"python": platform.python_version(), **{
            name: version(name) for name in ("numpy", "pandas", "scikit-learn", "scipy", "joblib", "openpyxl", "matplotlib")
        }},
    }
    cv.to_csv(output / "cv_metrics.csv", index=False)
    lots.to_csv(output / "lot_split.csv", index=False)
    rows.to_csv(output / "holdout_predictions.csv", index=False)
    pd.DataFrame(test_rows).to_csv(output / "holdout_metrics.csv", index=False)
    pd.DataFrame(transfer).to_csv(output / "stage_transfer.csv", index=False)
    pd.DataFrame(by_category).to_csv(output / "category_errors.csv", index=False)
    (output / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    save_figures(data, development, rows, summary, output / "figures")
    return summary
