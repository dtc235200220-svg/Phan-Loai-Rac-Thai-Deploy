"""Đánh giá tuần tự các model trên cùng Test split; xuất JSON và CSV."""

from __future__ import annotations

import argparse
import csv
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from project_config import CONFIG, configure_console, model_config, model_weights, project_path
from src.evaluation import dataset_manifest, evaluate_model


def benchmark(model_ids: list[str], device: str, imgsz: int, batch: int, workers: int) -> Path:
    model_ids = list(dict.fromkeys(model_ids))
    if not model_ids:
        raise ValueError("Cần ít nhất một model")
    for model_id in model_ids:
        if not model_weights(model_id).is_file():
            raise FileNotFoundError(f"Thiếu checkpoint của {model_id}: {model_weights(model_id)}")
    benchmark_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    output_dir = project_path(CONFIG["benchmark"]["output_dir"])
    run_dir = output_dir / benchmark_id
    manifest = dataset_manifest()
    results = []
    for model_id in model_ids:
        results.append(evaluate_model(
            model_id, device=device, imgsz=imgsz, batch=batch, workers=workers,
            output=run_dir / model_id / "test_metrics.json",
            benchmark_id=benchmark_id, dataset=manifest,
        ))
    if dataset_manifest() != manifest:
        raise RuntimeError("Dataset thay đổi trong lúc benchmark. Không công bố kết quả.")
    report = {"benchmark_id": benchmark_id, "dataset": manifest, "results": results}
    report_text = json.dumps(report, ensure_ascii=False, indent=2)
    (run_dir / "comparison.json").write_text(report_text, encoding="utf-8")
    csv_path = run_dir / "comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        fields = ["model", "precision", "recall", "map50", "map50_95",
                  "inference_ms", "parameters", "weights_mb"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for result in results:
            writer.writerow(dict(model=result["model_name"], **result["overall"],
                                  inference_ms=result["speed_ms_per_image"]["inference"],
                                  parameters=result["parameters"], weights_mb=result["weights_mb"]))
    # Chỉ công bố khi toàn bộ model đã chạy thành công.
    for result in results:
        destination = project_path(model_config(result["model_id"])["test_dir"]) / "test_metrics.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary = output_dir / f".{benchmark_id}.tmp"
    temporary.write_text(report_text, encoding="utf-8")
    temporary.replace(output_dir / "latest.json")
    print(f"Bảng so sánh: {csv_path}")
    return run_dir


def main() -> None:
    configure_console()
    parser = argparse.ArgumentParser(description="So sánh YOLO11n / YOLOv5nu / YOLOv8n trên Test")
    parser.add_argument("--models", nargs="+", choices=list(CONFIG["models"]), default=list(CONFIG["models"]))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=int(CONFIG["training"]["imgsz"]))
    parser.add_argument("--batch", type=int, default=int(CONFIG["benchmark"]["batch"]))
    parser.add_argument("--workers", type=int, default=int(CONFIG["benchmark"]["workers"]))
    args = parser.parse_args()
    benchmark(args.models, args.device, args.imgsz, args.batch, args.workers)


if __name__ == "__main__":
    main()
