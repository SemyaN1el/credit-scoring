"""Командная строка для пакетного инференса snapshot-модели."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import pandas as pd

from credit_scoring import SnapshotPredictor


SUPPORTED_FORMATS = {".csv", ".parquet"}


def configure_output_encoding() -> None:
    """Использовать UTF-8 для корректного вывода в Windows-терминале."""
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


def read_table(path: Path) -> pd.DataFrame:
    """Прочитать CSV или Parquet."""
    if not path.is_file():
        raise FileNotFoundError(f"Не найден входной файл: {path}")
    if path.suffix.lower() not in SUPPORTED_FORMATS:
        raise ValueError("Поддерживаются только входные файлы .csv и .parquet.")
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    return pd.read_parquet(path)


def write_table(data: pd.DataFrame, path: Path) -> None:
    """Сохранить DataFrame в CSV или Parquet."""
    if path.suffix.lower() not in SUPPORTED_FORMATS:
        raise ValueError("Поддерживаются только выходные файлы .csv и .parquet.")

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".csv":
        data.to_csv(path, index=False)
    else:
        data.to_parquet(path, index=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="credit-scoring",
        description="Пакетный инференс модели кредитного рейтинга.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    predict_parser = subparsers.add_parser(
        "predict",
        help="Рассчитать прогнозы для очищенного набора данных.",
    )
    predict_parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Путь к очищенному CSV или Parquet.",
    )
    predict_parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Путь для сохранения CSV или Parquet с прогнозами.",
    )
    predict_parser.add_argument(
        "--artifacts",
        type=Path,
        default=Path("artifacts/snapshot_v1"),
        help="Директория артефактов snapshot_v1.",
    )

    return parser


def run_predict(args: argparse.Namespace) -> None:
    data = read_table(args.input)
    predictor = SnapshotPredictor.load(args.artifacts)
    predictions = predictor.predict(data)
    write_table(predictions, args.output)

    print(f"Модель: {predictor.model_version}")
    print(f"Обработано строк: {len(predictions):,}")
    print(f"Результат: {args.output.resolve()}")


def main(argv: Sequence[str] | None = None) -> int:
    configure_output_encoding()
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "predict":
            run_predict(args)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(status=1, message=f"Ошибка: {error}\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
