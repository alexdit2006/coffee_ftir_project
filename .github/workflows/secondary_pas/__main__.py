"""Запуск дополнения из корня проекта."""
import argparse
import json
from pathlib import Path

from .experiment import run


def main():
    parser = argparse.ArgumentParser(description="Оценка доли дефектов по спектрам FTIR-PAS")
    parser.add_argument("--data", type=Path, default=Path("secondary_pas/data"))
    parser.add_argument("--output", type=Path, default=Path("secondary_pas/results"))
    args = parser.parse_args()
    summary = run(args.data, args.output)
    model = next(row for row in summary["holdout"] if row["model"] == summary["selected_model"])
    print(json.dumps(model, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
