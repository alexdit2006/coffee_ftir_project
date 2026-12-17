"""Запуск сравнения стадий из корня проекта."""
import argparse
import json
from pathlib import Path

from .experiment import run


def main():
    parser = argparse.ArgumentParser(description="Оценка балла дегустации по спектру FT-NIR")
    parser.add_argument("--data", type=Path, default=Path("tertiary_nir/data"))
    parser.add_argument("--output", type=Path, default=Path("tertiary_nir/results"))
    args = parser.parse_args()
    metrics = run(args.data, args.output)
    selected = metrics["selected_spectral_model"]
    print(json.dumps({"selected_model": selected, "holdout": [row for row in metrics["holdout"]
                         if row["model"] in ("median", selected)], "holdout_samples": metrics["holdout_samples"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
