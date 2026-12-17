"""Графики для отчёта, сгенерированные из того же запуска, что и таблицы."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import CATEGORIES, CATEGORY_RU, STAGES, STAGE_RU, Spectra

INK = "#28231e"
PAPER = "#fffdf8"
TEAL = "#14665d"
RUST = "#b44b35"
MUTED = "#876d57"
DARK_RUST = "#92371d"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
    "axes.labelcolor": INK, "axes.edgecolor": "#b8a99a", "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": INK, "ytick.color": INK,
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "axes.axisbelow": True,
    "grid.color": "#dfd4c8", "grid.alpha": 0.75, "savefig.facecolor": PAPER,
})


def _save(fig, folder: Path, name: str) -> None:
    fig.savefig(folder / f"{name}.png", dpi=200)
    plt.close(fig)


def _mean_spectra(data, development, folder):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, stage in zip(axes, STAGES):
        for target, label, color in [(0, "Без дефекта", TEAL), (1, "С дефектом", RUST)]:
            mask = development & (data.observations.stage == stage) & (data.observations.target == target)
            sample = data.values[mask]
            lo, hi = np.quantile(sample, [0.25, 0.75], axis=0)
            ax.plot(data.axis, sample.mean(axis=0), color=color, lw=2, label=label)
            ax.fill_between(data.axis, lo, hi, color=color, alpha=0.15)
        ax.set_title(STAGE_RU[stage], loc="left", fontweight="bold")
        ax.set_xlabel("Волновое число, см⁻¹")
        ax.invert_xaxis()
        ax.grid(axis="y")
    axes[0].set_ylabel("Интенсивность, отн. ед.")
    axes[0].legend(frameon=False, loc="upper left", fontsize=9)
    _save(fig, folder, "mean_spectra")


def _class_counts(data, development, folder):
    lots = data.observations.loc[development, ["lot", "category"]].drop_duplicates()
    amounts = lots.category.value_counts().reindex(list(CATEGORIES)).to_numpy()
    labels = [CATEGORY_RU[key] for key in CATEGORIES]
    fig, ax = plt.subplots(figsize=(6.3, 3.9), layout="constrained")
    bars = ax.barh(labels, amounts, color=[TEAL] + [RUST] * 5, height=0.58)
    ax.bar_label(bars, padding=6)
    ax.set_xlim(0, max(amounts) + 2)
    ax.set_xlabel("Партии в части разработки, шт.")
    ax.grid(axis="x")
    ax.invert_yaxis()
    _save(fig, folder, "class_counts")


def _matrix(ax, matrix, row_labels, column_labels, maximum, cmap, format_value):
    ax.imshow(matrix, vmin=0, vmax=maximum, cmap=cmap)
    ax.set_xticks(range(len(column_labels)), labels=column_labels)
    ax.set_yticks(range(len(row_labels)), labels=row_labels)
    for (row, column), value in np.ndenumerate(matrix):
        ax.text(column, row, format_value(value), ha="center", va="center", fontsize=22,
                color="white" if value > 0.64 * maximum else INK, fontweight="bold")
    ax.tick_params(length=0, pad=8)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _holdout_figures(rows, summary, folder):
    met = next(row for row in summary["holdout"] if row["model"] == summary["selected_model"])
    labels = ["Без дефекта", "Дефект"]
    matrix = np.array([[met["tn"], met["fp"]], [met["fn"], met["tp"]]])
    fig, ax = plt.subplots(figsize=(5.4, 4.1), layout="constrained")
    _matrix(ax, matrix, labels, labels, 20, "YlGn", lambda value: str(value))
    ax.set_xlabel("Прогноз модели")
    ax.set_ylabel("Фактический класс")
    _save(fig, folder, "confusion")

    fig, ax = plt.subplots(figsize=(6.7, 3.8), layout="constrained")
    for y, model in enumerate(summary["holdout"]):
        color = TEAL if model["model"] == summary["selected_model"] else MUTED
        ax.hlines(y, 50, 100 * model["balanced_accuracy"], color=color, lw=2.2)
        ax.scatter(100 * model["balanced_accuracy"], y, color=color, s=90, zorder=3)
        ax.text(100 * model["balanced_accuracy"] + 2, y, f'{100 * model["balanced_accuracy"]:.1f}%', va="center")
    ax.set_yticks(range(len(summary["holdout"])), [summary["model_names"][m["model"]] for m in summary["holdout"]])
    ax.invert_yaxis()
    ax.set_xlim(43, 107)
    ax.set_xticks([50, 60, 70, 80, 90, 100])
    ax.set_xlabel("Сбалансированная точность на тесте, %")
    ax.grid(axis="x")
    _save(fig, folder, "test_models")

    fig, ax = plt.subplots(figsize=(5.4, 4.1), layout="constrained")
    transfer = np.array([item["balanced_accuracy"] for item in summary["stage_transfer"]]).reshape(2, 2)
    stages = [STAGE_RU[key] for key in STAGES]
    _matrix(ax, transfer, stages, stages, 1, "YlGn", lambda value: f"{100 * value:.0f}%")
    ax.set_xlabel("Стадия на новых партиях")
    ax.set_ylabel("Стадия при обучении")
    _save(fig, folder, "stage_transfer")


def _demo(data, rows, summary, folder):
    demo = summary["demo"]
    pos = rows.index[(rows.lot == demo["lot"]) & (rows.stage == demo["stage"])][0]
    fig, ax = plt.subplots(figsize=(7.1, 3.45), layout="constrained")
    ax.plot(data.axis, data.values[pos], color=DARK_RUST, linewidth=1.8)
    ax.invert_xaxis()
    ax.grid(axis="y")
    ax.set_xlabel("Волновое число, см⁻¹")
    ax.set_ylabel("Интенсивность, отн. ед.")
    _save(fig, folder, "demo_spectrum")


def save_figures(data: Spectra, development, rows, summary, folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    _mean_spectra(data, development, folder)
    _class_counts(data, development, folder)
    _holdout_figures(rows, summary, folder)
    _demo(data, rows, summary, folder)
