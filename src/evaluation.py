"""Đánh giá thống nhất cho các checkpoint YOLO trong registry."""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import yaml

from project_config import CONFIG, model_config, model_weights, project_path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_manifest() -> dict:
    """Hash nội dung ảnh và nhãn Test, không phụ thuộc đường dẫn máy."""
    yaml_path = project_path(CONFIG["dataset"]["yaml"])
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    root = Path(data.get("path", yaml_path.parent))
    if not root.is_absolute():
        root = yaml_path.parent / root
    images_dir = (root / data["test"]).resolve()
    images = sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise FileNotFoundError(f"Không có ảnh Test: {images_dir}")
    digest = hashlib.sha256(json.dumps(data["names"], sort_keys=True).encode())
    for image in images:
        relative = image.relative_to(images_dir)
        label = images_dir.parent / "labels" / relative.with_suffix(".txt")
        if not label.is_file():
            raise FileNotFoundError(f"Thiếu nhãn Test: {label}")
        digest.update(relative.as_posix().encode())
        digest.update(bytes.fromhex(file_sha256(image)))
        digest.update(bytes.fromhex(file_sha256(label)))
    return {"name": CONFIG["dataset"]["name"], "version": CONFIG["dataset"]["version"],
            "split": "test", "images": len(images), "sha256": digest.hexdigest()}


def evaluate_model(
    model_id: str | None = None, *, device: str = "cpu", imgsz: int = 640,
    batch: int = 1, workers: int = 0, output: Path | None = None,
    benchmark_id: str | None = None, dataset: dict | None = None,
) -> dict:
    import torch
    import ultralytics
    from ultralytics import YOLO

    selected = model_config(model_id)
    weights = model_weights(selected["id"])
    if not weights.is_file():
        raise FileNotFoundError(f"Không tìm thấy trọng số: {weights}")
    if imgsz <= 0 or batch <= 0 or workers < 0:
        raise ValueError("imgsz và batch phải > 0; workers phải >= 0")
    dataset = dataset or dataset_manifest()
    output = output or project_path(selected["test_dir"]) / "test_metrics.json"
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    # Path tuyệt đối tránh phụ thuộc thư mục chạy và settings Ultralytics.
    yaml_path = project_path(CONFIG["dataset"]["yaml"])
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    data_root = Path(data.get("path", yaml_path.parent))
    if not data_root.is_absolute():
        data_root = yaml_path.parent / data_root
    data["path"] = str(data_root.resolve())
    runtime_yaml = output.parent / "dataset.yaml"
    runtime_yaml.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    model = YOLO(str(weights))
    parameters = sum(p.numel() for p in model.model.parameters())
    validators = []
    model.add_callback("on_val_end", lambda validator: validators.append(validator))
    names = [model.names[i] for i in range(len(model.names))]
    if names != CONFIG["dataset"]["classes"]:
        raise ValueError(f"Classes của {selected['name']} không khớp dataset: {names}")
    cfg = CONFIG["benchmark"]
    settings = dict(imgsz=imgsz, batch=batch, workers=workers, device=device,
                    conf=float(cfg["conf"]), iou=float(cfg["iou"]),
                    max_det=int(cfg["max_det"]), seed=int(cfg["seed"]),
                    half=False, augment=False, rect=False, agnostic_nms=False)
    metrics = model.val(
        data=str(runtime_yaml), split="test", **settings,
        project=str(output.parent), name="predictions", exist_ok=True,
        plots=False, verbose=False,
    )
    # p/r/AP chỉ chứa các class đã đánh giá; không index trực tiếp bằng class_id.
    ap_indices = {int(class_id): index for index, class_id in enumerate(metrics.box.ap_class_index)}
    per_class = []
    for class_id, name in enumerate(names):
        index = ap_indices.get(class_id)
        values = [float(v) for v in metrics.box.class_result(index)] if index is not None else [None] * 4
        per_class.append(dict(name=name, instances=int(metrics.nt_per_class[class_id]),
                              **dict(zip(("precision", "recall", "map50", "map50_95"), values))))
    validator = validators[-1]
    actual_device = validator.device
    hardware = {"device": str(actual_device), "platform": platform.platform(),
                "processor": platform.processor(), "torch": torch.__version__}
    hardware["name"] = (torch.cuda.get_device_name(actual_device) if actual_device.type == "cuda"
                        else platform.processor() or "CPU")
    result = {
        "model_id": selected["id"], "model_name": selected["name"],
        "model": weights.relative_to(project_path(".")).as_posix(),
        "checkpoint_sha256": file_sha256(weights), "benchmark_id": benchmark_id,
        "split": "Test", "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset, "images": int(validator.seen),
        "instances": int(sum(metrics.nt_per_class)),
        "parameters": parameters,
        "weights_mb": weights.stat().st_size / (1024 * 1024),
        "settings": {**settings, "ultralytics": ultralytics.__version__,
                     "threads": torch.get_num_threads(), "engine": "PyTorch"},
        "hardware": hardware,
        "speed_ms_per_image": {key: float(metrics.speed.get(key, 0))
                               for key in ("preprocess", "inference", "postprocess")},
        "overall": {"precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
                    "map50": float(metrics.box.map50), "map50_95": float(metrics.box.map)},
        "per_class": per_class,
    }
    if result["images"] != dataset["images"]:
        raise ValueError("Số ảnh đã đánh giá không khớp manifest Test")
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Đã lưu {selected['name']}: {output}")
    return result
