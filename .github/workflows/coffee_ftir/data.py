"""Чтение оригинальной таблицы и формата одиночного измерения."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

STAGES = ("Green", "Roasted")
CATEGORIES = ("Defect-free", "Bitten", "Vinegar", "Drill bit", "Discolored", "Black")
CSV_COLUMNS = ("wavenumber_cm1", "intensity")
META_COLUMNS = [
    "V1", "Process", "Defect status", "Processing stage", "Defect category",
    "Within category ID", "Coffee Lot ID",
]
STAGE_RU = {"Green": "Зелёный", "Roasted": "Обжаренный"}
CATEGORY_RU = {
    "Defect-free": "Без дефекта", "Bitten": "Повреждённые", "Vinegar": "Закисшие",
    "Drill bit": "Следы насекомых", "Discolored": "Обесцвеченные", "Black": "Чёрные",
}


@dataclass(frozen=True)
class Spectra:
    axis: np.ndarray
    values: np.ndarray
    observations: pd.DataFrame
    audit: dict


def read_workbook(path: Path) -> Spectra:
    frame = pd.read_excel(path, sheet_name="Raw", engine="openpyxl")
    if list(frame.columns[:len(META_COLUMNS)]) != META_COLUMNS:
        raise ValueError("Изменилась схема метаданных исходного листа Raw.")
    axis = np.asarray(frame.columns[len(META_COLUMNS):], dtype=float)
    if axis.size != 900 or not np.isfinite(axis).all() or not (np.diff(axis) > 0).all():
        raise ValueError("Ожидается исходная возрастающая сетка из 900 волновых чисел.")

    metadata = frame[META_COLUMNS]
    values = frame.iloc[:, len(META_COLUMNS):].to_numpy(dtype=float)
    if metadata.isna().any().any() or not np.isfinite(values).all():
        raise ValueError("В таблице есть пропуски или бесконечные значения.")
    labels = metadata["Defect category"]
    stage = metadata["Processing stage"]
    truth = (labels != "Defect-free").astype(int)
    if not labels.isin(CATEGORIES).all() or not stage.isin(STAGES).all():
        raise ValueError("В таблице есть неизвестная категория дефекта или стадия обработки.")
    if not np.array_equal(metadata["V1"], truth) or not np.array_equal(
        metadata["Defect status"], np.where(truth, "Defective", "Defect-free")
    ) or not np.array_equal(metadata["Process"], (stage == "Roasted").astype(int)):
        raise ValueError("Текстовые и числовые метки таблицы расходятся.")
    observations = pd.DataFrame({
        "lot": metadata["Coffee Lot ID"].astype(int),
        "stage": stage,
        "category": labels,
        "target": truth,
    })
    pair_counts = observations.groupby("lot", sort=True).agg(
        rows=("stage", "size"), stages=("stage", "nunique"), categories=("category", "nunique")
    )
    if not ((pair_counts["rows"] == 2) & (pair_counts["stages"] == 2)
            & (pair_counts["categories"] == 1)).all():
        raise ValueError("Для каждой партии нужны два спектра разных стадий с общей меткой.")
    if (values.std(axis=1) < 1e-12).any():
        raise ValueError("В таблице есть постоянный спектр.")
    audit = {
        "spectra": len(frame),
        "independent_lots": len(pair_counts),
        "channels": axis.size,
        "wavenumber_min": float(axis[0]),
        "wavenumber_max": float(axis[-1]),
        "axis_step": float(np.median(np.diff(axis))),
        "missing_cells": int(frame.isna().sum().sum()),
        "duplicate_rows": int(frame.duplicated().sum()),
        "duplicate_spectra": int(pd.DataFrame(values).duplicated().sum()),
        "intensity_min": float(values.min()),
        "intensity_max": float(values.max()),
    }
    if audit["duplicate_spectra"]:
        raise ValueError("Обнаружены дубликаты спектров. Проверьте происхождение измерений.")
    return Spectra(axis, values, observations, audit)


def snv(values: np.ndarray) -> np.ndarray:
    """Стандартизация каждого спектра по его среднему и стандартному отклонению."""
    scale = values.std(axis=1, keepdims=True)
    if (scale < 1e-12).any():
        raise ValueError("Нельзя нормировать постоянный спектр.")
    return (values - values.mean(axis=1, keepdims=True)) / scale


def read_spectrum(path: Path, expected_axis: np.ndarray) -> np.ndarray:
    try:
        frame = pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, UnicodeError, pd.errors.EmptyDataError, pd.errors.ParserError) as error:
        raise ValueError(f"Не удалось прочитать CSV {path.name}.") from error
    missing = set(CSV_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError("В CSV отсутствуют столбцы: " + ", ".join(sorted(missing)) + ".")
    try:
        values = frame[list(CSV_COLUMNS)].to_numpy(dtype=float)
    except (ValueError, TypeError) as error:
        raise ValueError("Волновые числа и интенсивности должны быть числами.") from error
    if not np.isfinite(values).all():
        raise ValueError("В спектре есть пропуск или бесконечное значение.")
    if len(values) != len(expected_axis):
        raise ValueError(f"Ожидалось {len(expected_axis)} точек спектра, получено {len(values)}.")
    if (np.diff(values[:, 0]) < 0).all():
        values = values[::-1]
    if not np.allclose(values[:, 0], expected_axis, rtol=0, atol=1e-4):
        raise ValueError("Сетка волновых чисел отличается от сетки модели или имеет дубли.")
    if values[:, 1].std() < 1e-12:
        raise ValueError("Все интенсивности одинаковы, спектр неинформативен.")
    return values[:, 1].reshape(1, -1)


def write_examples(data: Spectra, rows: pd.DataFrame, destination: Path) -> tuple[Path, Path, int]:
    destination.mkdir(parents=True, exist_ok=True)
    correct_defects = rows[(rows["target"] == 1) & (rows["prediction"] == 1)]
    selected = (correct_defects if not correct_defects.empty else rows).iloc[0]
    position = int(selected.name)
    frame = pd.DataFrame({CSV_COLUMNS[0]: data.axis, CSV_COLUMNS[1]: data.values[position]})
    good = destination / "heldout_spectrum.csv"
    bad = destination / "missing_intensity.csv"
    frame.to_csv(good, index=False)
    frame.drop(columns=CSV_COLUMNS[1]).to_csv(bad, index=False)
    return good, bad, position
