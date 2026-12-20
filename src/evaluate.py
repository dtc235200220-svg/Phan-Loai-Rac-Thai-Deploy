"""Đánh giá một model trên Test split với cùng cấu hình benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

from project_config import CONFIG, configure_console
from src.evaluation import evaluate_model


def evaluate(device: str, imgsz: int, output: Path | None = None,
             model_id: str | None = None, batch: int = 1, workers: int = 0) -> dict:
    return evaluate_model(model_id, device=device, imgsz=imgsz, output=output,
                          batch=batch, workers=workers)


def main() -> None:
    configure_console()
    parser = argparse.ArgumentParser(description="Đánh giá model trên toàn bộ Test split")
    parser.add_argument("--model", dest="model_id", choices=list(CONFIG["models"]))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=int(CONFIG["training"]["imgsz"]))
    parser.add_argument("--batch", type=int, default=int(CONFIG["benchmark"]["batch"]))
    parser.add_argument("--workers", type=int, default=int(CONFIG["benchmark"]["workers"]))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    evaluate(**vars(args))


if __name__ == "__main__":
    main()
