"""Графики независимого эксперимента на фотоакустических ИК-спектрах."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from coffee_ftir.figures import INK, PAPER, RUST, TEAL


def save_figures(data, rows, summary, output):
    fit = next(item for item in summary["holdout"] if item["model"] == summary["selected_model"])
    plt.rcParams.update({"font.size": 11, "figure.facecolor": PAPER, "axes.facecolor": PAPER})
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.7), layout="constrained")
    ax = axes[0]
    for recipe, color in [(20, TEAL), (40, RUST)]:
        part = rows[rows.recipe_pct == recipe]
        ax.scatter(part.defects_pct, part.predicted_pct, color=color, alpha=0.78, s=49,
                   label=f"{recipe}% селекции в рецепте")
    lo = min(5, rows[["defects_pct", "predicted_pct"]].min().min() - 1.25)
    hi = max(44, rows[["defects_pct", "predicted_pct"]].max().max() + 1.25)
    ax.plot([lo, hi], [lo, hi], linestyle="--", color="#9e8d7e", linewidth=1)
    ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="Доля дефектов по рецептуре, % массы",
           ylabel="Прогноз, % массы")
    ax.set_title("Прогнозы на пяти новых селекциях", loc="left", fontweight="bold")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.grid(alpha=0.42)

    ax = axes[1]
    experiments = summary["holdout"]
    y_axis = np.arange(len(experiments))
    labels = [summary["model_names"][model["model"]] for model in experiments]
    vals = [item["mae_pp"] for item in experiments]
    colors = [TEAL if model["model"] == fit["model"] else "#ae9784" for model in experiments]
    bars = ax.barh(y_axis, vals, height=0.48, color=colors)
    ax.bar_label(bars, labels=[f"{v:.2f}".replace(".", ",") for v in vals], padding=5, color=INK)
    ax.set_yticks(y_axis, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.18)
    ax.set_xlabel("Средняя абсолютная ошибка, п.п.")
    ax.set_title("Ошибки моделей на тесте", loc="left", fontweight="bold")
    ax.grid(axis="x", alpha=0.42)
    fig.savefig(output / "pas_holdout.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    for recipe, color in [(0, "#967e67"), (20, TEAL), (40, RUST)]:
        spectra = data.spectra[data.metadata.recipe_pct.to_numpy() == recipe]
        label = "Чистые контрольные образцы" if recipe == 0 else f"Смеси с {recipe}% селекции"
        ax.plot(data.axis, spectra.mean(axis=0), lw=1.6, color=color, label=label)
    ax.invert_xaxis()
    ax.grid(axis="y", alpha=0.42)
    ax.set(xlabel="Волновое число, см⁻¹", ylabel="Относительная амплитуда PAS")
    ax.set_title("Средние фотоакустические спектры", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=9)
    fig.savefig(output / "pas_spectra.png", dpi=200)
    plt.close(fig)
