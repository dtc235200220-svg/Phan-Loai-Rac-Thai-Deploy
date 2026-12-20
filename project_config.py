"""Đọc cấu hình dùng chung của toàn bộ dự án Phân Loại Rác Thải."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import yaml


ROOT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = ROOT_DIR / "project.yaml"


def _load_config() -> dict[str, Any]:
    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(f"Không tìm thấy cấu hình dự án: {CONFIG_PATH}")

    with CONFIG_PATH.open(encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    for section in ("project", "dataset", "training", "inference"):
        if section not in config:
            raise ValueError(f"project.yaml thiếu mục bắt buộc: {section}")
    registry_path = project_path(config["project"]["model_registry"])
    with registry_path.open(encoding="utf-8") as file:
        config["models"] = yaml.safe_load(file)["models"]
    default_id = config["project"]["default_model"]
    if default_id not in config["models"]:
        raise ValueError(f"Model mặc định không nằm trong registry: {default_id}")
    # Giữ API cấu hình training cho các công cụ và deployment hiện có.
    selected = config["models"][default_id]
    config["training"].update(
        model=selected["pretrained"], run_name=selected["run_name"],
        artifact_dir=selected["artifact_dir"],
    )
    return config


def project_path(relative_path: str) -> Path:
    """Chuyển đường dẫn tương đối trong project.yaml thành đường dẫn tuyệt đối."""
    return (ROOT_DIR / relative_path).resolve()


CONFIG = _load_config()


def model_config(model_id: str | None = None) -> dict[str, Any]:
    model_id = model_id or CONFIG["project"]["default_model"]
    if model_id not in CONFIG["models"]:
        raise ValueError(f"Model không hợp lệ: {model_id}. Chọn: {', '.join(CONFIG['models'])}")
    return {"id": model_id, **CONFIG["models"][model_id]}


def model_weights(model_id: str | None = None) -> Path:
    return project_path(model_config(model_id)["artifact_dir"]) / "weights" / "best.pt"


def configure_console() -> None:
    """Cho phép CLI in tiếng Việt ổn định trên Windows và Linux."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure:
            reconfigure(encoding="utf-8", errors="replace")
