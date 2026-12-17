"""Чтение оригинальных таблиц спектров и дегустационных баллов."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import openpyxl

STAGES = {
    "green": "RawSpectra_GreenCoffee.xlsx",
    "roasted": "RawSpectra_RoastedCoffee.xlsx",
}
REPEATS = (1, 2, 3)


@dataclass(frozen=True)
class NirData:
    axis: np.ndarray
    sample_ids: np.ndarray
    spectra: dict[str, np.ndarray]
    scores: np.ndarray


def average_by_sample(records, path):
    groups = {}
    for sample, repeat, value in records:
        group = groups.setdefault(sample, {})
        if repeat in group:
            raise ValueError(f"{path.name}: дублируется повтор {repeat} образца {sample}.")
        group[repeat] = value
    if not groups or any(set(group) != set(REPEATS) for group in groups.values()):
        raise ValueError(f"{path.name}: для каждого образца нужны три повтора.")
    averaged = {sample: np.mean([group[repeat] for repeat in REPEATS], axis=0)
                for sample, group in groups.items()}
    if not np.isfinite(np.asarray(list(averaged.values()), dtype=float)).all():
        raise ValueError(f"{path.name}: недопустимое числовое значение.")
    return averaged


def read_spectra(path: Path) -> tuple[np.ndarray, dict]:
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        rows = book.worksheets[0].values
        labels = next(rows)
        replicates = next(rows)
        axis_label = next(rows)
        if labels[0] != "Sample/replicates" or axis_label[0] != "Wavenumber (cm^-^1)":
            raise ValueError(f"{path.name}: структура заголовков отличается от оригинальной.")
        pairs = []
        current = None
        for label, repeat in zip(labels[1:], replicates[1:], strict=True):
            if label is not None:
                current = int(label)
            if current is None or repeat not in REPEATS:
                raise ValueError(f"{path.name}: некорректный образец или номер повтора.")
            pairs.append((current, int(repeat)))
        array = np.asarray(list(rows), dtype=float)
    finally:
        book.close()
    if (np.diff(array[:, 0]) < 0).all():
        array = array[::-1]
    axis = array[:, 0]
    if not np.isfinite(array).all() or len(axis) != 2001 or not (np.diff(axis) > 0).all():
        raise ValueError(f"{path.name}: некорректная сетка или пропуски в спектрах.")
    averaged = average_by_sample(((sample, repeat, values) for (sample, repeat), values
                                  in zip(pairs, array[:, 1:].T, strict=True)), path)
    return axis, averaged


def read_scores(path: Path) -> dict:
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        rows = book.worksheets[0].values
        if next(rows) != ("Sample", "Replicates", "Cup quality (points)"):
            raise ValueError(f"{path.name}: неизвестная структура оценок.")
        current = None
        records = []
        for sample, repeat, score in rows:
            if sample is not None:
                current = int(sample)
            if current is None or repeat not in REPEATS:
                raise ValueError(f"{path.name}: некорректный идентификатор или номер оценки.")
            records.append((current, int(repeat), float(score)))
    finally:
        book.close()
    return average_by_sample(records, path)


def load_data(path: Path) -> NirData:
    stages = {name: read_spectra(path / file) for name, file in STAGES.items()}
    scores = read_scores(path / "SensoryQuality_RoastedCoffee.xlsx")
    samples = np.asarray(sorted(scores), dtype=int)
    axis = stages["green"][0]
    if len(samples) != 64:
        raise ValueError("Ожидается исходная таблица на 64 образца.")
    spectra = {}
    for stage, (wavenumbers, values) in stages.items():
        if set(values) != set(samples) or not np.array_equal(wavenumbers, axis):
            raise ValueError(f"Не совпадают образцы или спектральная сетка для стадии {stage}.")
        spectra[stage] = np.stack([values[sample] for sample in samples])
    return NirData(axis, samples, spectra, np.asarray([scores[sample] for sample in samples]))
