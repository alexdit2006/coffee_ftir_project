"""Команды обучения и применения сохранённой модели."""
import argparse
import json
from pathlib import Path
import sys

from .experiment import predict_file, run


def main(argv=None):
    parser = argparse.ArgumentParser(description="Анализ спектров ATR-FTIR кофе")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Выполнить эксперимент и сохранить артефакты")
    train.add_argument("--data", type=Path, default=Path("data/Dataset_Raw.xlsx"))
    train.add_argument("--output", type=Path, default=Path("results"))
    train.add_argument("--examples", type=Path, default=Path("examples"))
    predict = commands.add_parser("predict", help="Определить класс спектра из CSV")
    predict.add_argument("spectrum", type=Path)
    predict.add_argument("--model", type=Path, default=Path("results/coffee_ftir.joblib"))
    args = parser.parse_args(argv)

    try:
        if args.command == "predict":
            details = predict_file(args.model, args.spectrum)
        else:
            summary = run(args.data, args.output, args.examples)
            key = summary["selected_model"]
            result = next(row for row in summary["holdout"] if row["model"] == key)
            details = {
                "model": key, "test_balanced_accuracy": result["balanced_accuracy"],
                "test_lots": summary["holdout_lots"], "results": str(args.output),
            }
    except (ValueError, KeyError, OSError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 2
    print(json.dumps(details, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
