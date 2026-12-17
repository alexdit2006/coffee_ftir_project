"""Регрессия доли дефектов с проверкой на ранее не встречавшихся смесях."""
from collections import Counter
from dataclasses import dataclass
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from threadpoolctl import threadpool_limits
import xlrd

from coffee_ftir.data import snv

SEED = 4392
EXPECTED_SHA = "83b41868061a56a48eeae22976f31722490f64ffa7453bb476e3b981c6c06a65"
CONTROL_ALIASES = {"A100": "Basis A100", "AR20": "Basis AR20", "AR50": "Basis AR50", "R100": "R100"}
NAMES = {"median": "Медиана", "pls6": "PLS (6 компонент)", "snv_pls6": "SNV + PLS (6 компонент)"}


@dataclass(frozen=True)
class PasData:
    axis: np.ndarray
    spectra: np.ndarray
    metadata: pd.DataFrame
    audit: dict


def restore_axis(values: np.ndarray) -> tuple[np.ndarray, float]:
    """Восстанавливает десятичный разделитель по равномерной сетке оригинала."""
    expected = np.linspace(3997.99942, 599.79634, len(values))
    candidates = values[:, None] / 10.0 ** np.arange(17)
    best = abs(candidates - expected[:, None]).argmin(axis=1)
    restored = candidates[np.arange(len(values)), best]
    error = float(abs(restored - expected).max())
    if len(restored) != 1763 or not (np.diff(restored) < 0).all() or error > 0.0001:
        raise ValueError("Не подтверждается восстановление сетки исходного XLS.")
    return restored, error


def load_data(data: Path) -> PasData:
    workbook_path = data / "mmc1.xls"
    digest = hashlib.sha256(workbook_path.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA:
        raise ValueError("Контрольная сумма XLS отличается от оригинального приложения.")
    with xlrd.open_workbook(str(workbook_path), on_demand=True) as workbook:
        sheet = workbook.sheet_by_index(0)
        names = [str(x).strip() for x in sheet.row_values(0, 1)]
        axis, axis_error = restore_axis(np.asarray(sheet.col_values(0, 1), dtype=float))
        spectra = np.asarray([sheet.row_values(i, 1) for i in range(1, sheet.nrows)], dtype=float).T

    table1 = pd.read_csv(data / "table1_selections.csv").set_index("selection")
    table2 = pd.read_csv(data / "table2_blends.csv").set_index("sample")
    if not table1.index.is_unique or not table2.index.is_unique or len(table1) != 25:
        raise ValueError("Нарушена структура таблиц состава.")
    duplicated = {key for key, count in Counter(names).items() if count > 1}
    keep = [i for i, key in enumerate(names) if key not in duplicated]
    metadata = pd.DataFrame({"sample": [names[i] for i in keep]})
    canonical = metadata["sample"].map(lambda name: CONTROL_ALIASES.get(name, name))
    if not canonical.isin(table2.index).all():
        raise ValueError("Часть идентификаторов XLS отсутствует в таблице 2.")
    metadata["is_control"] = metadata["sample"].isin(CONTROL_ALIASES)
    parsed = metadata["sample"].str.extract(r"^(20|40)(A|AR20|AR50)_(\d+)$")
    if parsed.loc[~metadata.is_control].isna().any().any():
        raise ValueError("Некорректный идентификатор смеси.")
    metadata["recipe_pct"] = parsed[0].fillna(0).astype(int)
    metadata["base"] = parsed[1].fillna(metadata["sample"])
    metadata["selection"] = parsed[2].fillna(0).astype(int)
    healthy = metadata["selection"].map(table1["healthy_pct"])
    if healthy[~metadata.is_control].isna().any():
        raise ValueError("В таблице 1 отсутствует рецепт смеси.")
    metadata["defects_pct"] = metadata["recipe_pct"] * (100 - healthy.fillna(100)) / 100
    fraction_columns = ["broken_pct", "sour_pct", "black_pct", "skin_pct", "woods_pct"]
    metadata["table2_defects_pct"] = table2.loc[canonical, fraction_columns].sum(axis=1).to_numpy()
    delta = (metadata["table2_defects_pct"] - metadata["defects_pct"]).abs()
    spectra = spectra[keep]
    if not np.isfinite(spectra).all() or len(np.unique(spectra, axis=0)) != len(spectra):
        raise ValueError("В спектрах есть пропуски или точные дубликаты измерений.")
    audit = {
        "original_spectra": len(names), "kept_spectra": len(keep), "channels": len(axis),
        "controls": int(metadata.is_control.sum()), "mixtures": int((~metadata.is_control).sum()),
        "selection_groups": int(metadata.loc[~metadata.is_control, "selection"].nunique()),
        "excluded_duplicate_labels": sorted(duplicated),
        "excluded_xls_columns_1based": [index + 2 for index, key in enumerate(names) if key in duplicated],
        "missing_table2_after_exclusion": sorted(set(table2.index) - set(canonical)),
        "max_axis_recovery_error_cm1": axis_error,
        "axis_min_cm1": float(axis[-1]), "axis_max_cm1": float(axis[0]),
        "largest_table2_label_difference_pp": float(delta.max()),
        "table2_disagreements_gt_0_15_pp": int((delta > 0.15).sum()),
        "file_sha256": digest,
    }
    return PasData(axis, spectra, metadata, audit)


def predictions(model, values):
    return np.asarray(model.predict(values), dtype=float).ravel()


def metrics(truth, predicted) -> dict:
    return {
        "mae_pp": float(mean_absolute_error(truth, predicted)),
        "rmse_pp": float(root_mean_squared_error(truth, predicted)),
        "r2": float(r2_score(truth, predicted)),
        "n": int(len(truth)),
    }


def grouped_interval(rows: pd.DataFrame) -> list[float]:
    by_group = rows.groupby("selection").absolute_error.agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(SEED + 1)
    draws = by_group[rng.integers(len(by_group), size=(4000, len(by_group)))]
    aggregate = draws.sum(axis=1)
    return np.quantile(aggregate[:, 0] / aggregate[:, 1], [0.025, 0.975]).tolist()


def run(data_path: Path, output: Path) -> dict:
    with threadpool_limits(limits=1):
        return _run(data_path, output)


def _run(data_path: Path, output: Path) -> dict:
    data = load_data(data_path)
    output.mkdir(parents=True, exist_ok=True)
    valid = ~data.metadata.is_control.to_numpy()
    blend = data.metadata.loc[valid].reset_index(drop=True)
    values = data.spectra[valid]
    target = blend.defects_pct.to_numpy()
    groups = blend.selection.to_numpy()
    dev, test = next(GroupShuffleSplit(n_splits=1, test_size=5, random_state=SEED).split(values, target, groups))
    dev_groups, test_groups = np.unique(groups[dev]), np.unique(groups[test])
    models = {
        "median": DummyRegressor(strategy="median"),
        "pls6": PLSRegression(n_components=6, scale=False),
        "snv_pls6": make_pipeline(FunctionTransformer(snv, validate=True),
                                  PLSRegression(n_components=6, scale=False)),
    }
    cv_rows = []
    cv = tuple(GroupKFold(n_splits=5).split(values[dev], target[dev], groups[dev]))
    split = blend[["sample", "selection"]].assign(set="holdout", cv_validation_fold=0)
    split.loc[dev, "set"] = "development"
    for number, (fit, check) in enumerate(cv, 1):
        split.loc[dev[check], "cv_validation_fold"] = number
        for key, estimator in models.items():
            model = clone(estimator).fit(values[dev[fit]], target[dev[fit]])
            guess = predictions(model, values[dev[check]])
            cv_rows.append({"model": key, "fold": number, **metrics(target[dev[check]], guess)})
    cv_table = pd.DataFrame(cv_rows)
    mean_mae = cv_table.groupby("model").mae_pp.mean()
    winner = min(models, key=mean_mae.__getitem__)
    rows = blend.iloc[test].copy()
    holdout = []
    for key, estimator in models.items():
        model = clone(estimator).fit(values[dev], target[dev])
        guess = predictions(model, values[test])
        holdout.append({"model": key, "cv_mae_pp": float(mean_mae[key]), **metrics(target[test], guess)})
        rows[f"predict_{key}"] = guess
        if key == winner:
            fitted = model
    rows["predicted_pct"] = rows[f"predict_{winner}"]
    rows["absolute_error"] = (rows.defects_pct - rows.predicted_pct).abs()
    labeled_error = (rows.table2_defects_pct - rows.predicted_pct).abs().mean()
    control = data.metadata.loc[~valid, ["sample", "defects_pct"]].copy()
    control["predicted_pct"] = predictions(fitted, data.spectra[~valid])
    recipe_comparison = []
    for level, group in rows.groupby("recipe_pct"):
        nominal = blend.iloc[dev].groupby("recipe_pct").defects_pct.median().loc[level]
        recipe_comparison.append({
            "recipe_pct": int(level), "n": int(len(group)), "model_mae_pp": float(group.absolute_error.mean()),
            "recipe_only_mae_pp": float((group.defects_pct - nominal).abs().mean()),
        })
    summary = {
        "source": "https://doi.org/10.1016/j.dib.2018.08.013", "audit": data.audit,
        "seed": SEED, "training_groups": dev_groups.tolist(), "test_groups": test_groups.tolist(),
        "training_spectra": len(dev), "test_spectra": len(test), "model_names": NAMES,
        "selected_model": winner, "holdout": holdout, "mae_cluster_bootstrap_interval": grouped_interval(rows),
        "recipe_check": recipe_comparison, "alternative_table2_mae_pp": float(labeled_error),
        "minimum_target_pct": float(target.min()), "maximum_target_pct": float(target.max()),
        "control_predictions": control.to_dict(orient="records"),
        "versions": {name: version(name) for name in ("numpy", "pandas", "scikit-learn", "xlrd", "joblib", "matplotlib")},
    }
    joblib.dump({"model": fitted, "model_name": winner, "axis_cm1": data.axis,
                 "target": "recipe defects percent by mass"}, output / "coffee_pas_regression.joblib", compress=3)
    split.to_csv(output / "blend_split.csv", index=False)
    cv_table.to_csv(output / "cv_metrics.csv", index=False)
    rows.to_csv(output / "holdout_predictions.csv", index=False)
    control.to_csv(output / "controls_exploratory.csv", index=False)
    (output / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    from .figures import save_figures
    save_figures(data, rows, summary, output)
    return summary
