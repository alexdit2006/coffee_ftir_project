"""Графики прогноза по спектрам и сравнение стадий обработки кофе."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from coffee_ftir.figures import TEAL, RUST


def save_figures(data, train, rows, summary, output):
    selected = summary["selected_spectral_model"]
    fig, panels = plt.subplots(1, 2, figsize=(10, 4.5), sharex=True, sharey=True, layout="constrained")
    columns = ["actual_points", f"green_{selected}_points", f"roasted_{selected}_points"]
    low = np.floor(rows[columns].min().min()) - 0.75
    high = np.ceil(rows[columns].max().max()) + 0.75
    for ax, stage, color in zip(panels, ("green", "roasted"), (TEAL, RUST), strict=True):
        metric = next(item for item in summary["holdout"] if item["stage"] == stage and item["model"] == selected)
        ax.plot([low, high], [low, high], linestyle="--", color="#a1907f", linewidth=1)
        ax.axhline(rows[f"{stage}_median_points"].iloc[0], color="#6e7270", linewidth=1,
                   linestyle=":", label="Прогноз по медиане")
        ax.scatter(rows.actual_points, rows[f"{stage}_{selected}_points"], color=color, s=52, alpha=0.8)
        mae = f'{metric["mae_points"]:.2f}'.replace(".", ",")
        ax.set_title(f'{summary["stage_names"][stage]} · MAE {mae}', loc="left", fontweight="bold")
        ax.set(xlim=(low, high), ylim=(low, high), xlabel="Фактическая оценка, баллы")
        ax.grid(alpha=0.55)
    panels[0].set_ylabel("Прогноз, баллы")
    panels[1].legend(frameon=False, loc="lower right", fontsize=9)
    fig.savefig(output / "quality_holdout.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    for (stage, values), color in zip(data.spectra.items(), (TEAL, RUST), strict=True):
        sample = values[train]
        lo, hi = np.quantile(sample, [0.25, 0.75], axis=0)
        ax.plot(data.axis, sample.mean(axis=0), color=color, label=summary["stage_names"][stage])
        ax.fill_between(data.axis, lo, hi, color=color, alpha=0.18)
    ax.invert_xaxis()
    ax.grid(axis="y", alpha=0.55)
    ax.legend(frameon=False)
    ax.set(xlabel="Волновое число, см⁻¹", ylabel="Интенсивность в единицах источника")
    fig.savefig(output / "quality_spectra.png", dpi=200)
    plt.close(fig)
