"""Đọc kết quả thực nghiệm mà không cần nạp PyTorch hoặc model."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from project_config import CONFIG, model_config, model_weights, project_path
from src.evaluation import file_sha256


def read_test_metrics(model_id: str, artifact_dir: str | None = None) -> dict | None:
    selected = model_config(model_id)
    paths = ((Path(artifact_dir) / "test_metrics.json",) if artifact_dir else
             (project_path(selected["test_dir"]) / "test_metrics.json",
              project_path(selected["artifact_dir"]) / "test_metrics.json"))
    for path in paths:
        if path.is_file():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                return None
    return None


def training_history(model_id: str) -> list[dict]:
    path = project_path(model_config(model_id)["artifact_dir"]) / "results.csv"
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = [{key.strip(): value for key, value in row.items()} for row in csv.DictReader(stream)]
    keys = {"precision": "metrics/precision(B)", "recall": "metrics/recall(B)",
            "map50": "metrics/mAP50(B)", "map50_95": "metrics/mAP50-95(B)",
            "box_loss": "train/box_loss", "cls_loss": "train/cls_loss", "dfl_loss": "train/dfl_loss"}
    return [{"epoch": int(float(row["epoch"])),
             **{key: float(row[column]) if row.get(column) else None for key, column in keys.items()}}
            for row in rows]


def model_summaries() -> dict:
    summaries = []
    for model_id in CONFIG["models"]:
        selected = model_config(model_id)
        weights = model_weights(model_id)
        history = training_history(model_id)
        test = read_test_metrics(model_id)
        current = bool(weights.is_file() and test and test.get("checkpoint_sha256")
                       == file_sha256(weights))
        summaries.append({
            "id": model_id, "name": selected["name"],
            "default": model_id == CONFIG["project"]["default_model"],
            "available": weights.is_file(),
            "weights_mb": weights.stat().st_size / (1024 * 1024) if weights.is_file() else None,
            "epochs": len(history), "history": history,
            "best_validation": max(history, key=lambda r: r["map50_95"] if r["map50_95"] is not None else -1)
                               if history else None,
            "test": test, "test_matches_checkpoint": current,
        })
    tests = [item["test"] for item in summaries]
    comparable = all(item["test_matches_checkpoint"] for item in summaries)
    if comparable:
        reference = tests[0]
        comparable = bool(reference.get("benchmark_id")) and all(
            item.get("benchmark_id") == reference["benchmark_id"]
            and item.get("dataset") == reference.get("dataset")
            and item.get("settings") == reference.get("settings")
            and item.get("hardware") == reference.get("hardware")
            for item in tests
        )
    return {"default_model": CONFIG["project"]["default_model"],
            "models": summaries, "test_comparable": bool(comparable),
            "benchmark_id": tests[0].get("benchmark_id") if comparable else None}
