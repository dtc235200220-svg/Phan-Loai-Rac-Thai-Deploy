"""Phát hiện rồi phân đoạn theo hộp: YOLO cho hộp và nhãn, GrabCut tinh chỉnh thành mặt nạ.

Bộ dữ liệu chỉ có nhãn hộp giới hạn nên không huấn luyện được mô hình phân đoạn có
giám sát. Module này bổ sung bước phân đoạn bán tự động: mỗi hộp YOLO được dùng làm
vùng khởi tạo cho GrabCut để tách vật thể khỏi nền. Mặt nạ tạo ra chưa có nhãn chuẩn
để đo IoU, nên kết quả chỉ dùng để minh họa và ước lượng diện tích vật thể.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from project_config import CONFIG, configure_console, model_weights, project_path

INFERENCE_CFG = CONFIG["inference"]
OUTPUT_DIR = project_path("results/segmentation")
TEST_IMAGES_DIR = project_path("data/dataset/test/images")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MARGIN = 0.10      # mở rộng vùng cắt quanh hộp để GrabCut có thêm nền tham chiếu
GRABCUT_ITERS = 5
MIN_BOX_SIDE = 12  # bỏ qua hộp quá nhỏ


def grabcut_in_box(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """Trả về mặt nạ nhị phân (H, W) của vật thể nằm trong hộp (x1, y1, x2, y2)."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = box
    mask_full = np.zeros((height, width), dtype=bool)
    if x2 - x1 < MIN_BOX_SIDE or y2 - y1 < MIN_BOX_SIDE:
        return mask_full

    pad_x, pad_y = int((x2 - x1) * MARGIN), int((y2 - y1) * MARGIN)
    cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    cx2, cy2 = min(width, x2 + pad_x), min(height, y2 + pad_y)
    crop = image[cy1:cy2, cx1:cx2]
    rect = (x1 - cx1, y1 - cy1, x2 - x1, y2 - y1)

    mask = np.zeros(crop.shape[:2], dtype=np.uint8)
    background = np.zeros((1, 65), dtype=np.float64)
    foreground = np.zeros((1, 65), dtype=np.float64)
    try:
        cv2.grabCut(crop, mask, rect, background, foreground, GRABCUT_ITERS, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return mask_full
    object_mask = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    # Chỉ giữ phần nằm trong hộp dự đoán, loại vùng nền thừa ở phần đệm.
    inside = np.zeros_like(object_mask)
    inside[rect[1]:rect[1] + rect[3], rect[0]:rect[0] + rect[2]] = True
    object_mask &= inside
    mask_full[cy1:cy2, cx1:cx2] = object_mask
    return mask_full


def segment_image(model: YOLO, image: np.ndarray, conf: float, iou: float, imgsz: int) -> list[dict]:
    """Phát hiện bằng YOLO rồi phân đoạn từng hộp; trả về danh sách đối tượng."""
    result = model.predict(image, conf=conf, iou=iou, imgsz=imgsz, agnostic_nms=True, verbose=False)[0]
    objects: list[dict] = []
    for box in result.boxes:
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
        started = time.perf_counter()
        mask = grabcut_in_box(image, (x1, y1, x2, y2))
        elapsed_ms = (time.perf_counter() - started) * 1000
        box_area = max(1, (x2 - x1) * (y2 - y1))
        objects.append({
            "label": model.names[int(box.cls[0].item())],
            "conf": float(box.conf[0].item()),
            "box": (x1, y1, x2, y2),
            "mask": mask,
            "fill_ratio": float(mask.sum()) / box_area,
            "grabcut_ms": elapsed_ms,
        })
    return objects


def draw_overlay(image: np.ndarray, objects: list[dict]) -> np.ndarray:
    """Tô mặt nạ bán trong suốt, vẽ đường viền, hộp và nhãn lên ảnh."""
    canvas = image.copy()
    palette = [(76, 175, 80), (255, 152, 0), (33, 150, 243), (156, 39, 176), (244, 67, 54)]
    for index, item in enumerate(objects):
        color = palette[index % len(palette)]
        mask = item["mask"].astype(np.uint8)
        tint = np.zeros_like(canvas)
        tint[mask > 0] = color
        canvas = np.where(mask[..., None] > 0, cv2.addWeighted(canvas, 0.5, tint, 0.5, 0), canvas)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, color, 2)
        x1, y1, x2, y2 = item["box"]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1)
        cv2.putText(canvas, f"{item['label']} {item['conf']:.2f}", (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return canvas


def run(sources: list[Path], model_id: str | None = None) -> None:
    weights = model_weights(model_id)
    if not weights.is_file():
        raise FileNotFoundError(f"Không tìm thấy trọng số: {weights}")
    model = YOLO(str(weights))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in sources:
        image = cv2.imread(str(path))
        if image is None:
            print(f"[bỏ qua] không đọc được {path.name}")
            continue
        objects = segment_image(
            model, image,
            conf=float(INFERENCE_CFG["candidate_confidence"]),
            iou=float(INFERENCE_CFG["iou"]),
            imgsz=int(INFERENCE_CFG["imgsz"]),
        )
        out_path = OUTPUT_DIR / f"{path.stem}_seg.jpg"
        cv2.imwrite(str(out_path), draw_overlay(image, objects))
        print(f"[{path.name}] {len(objects)} đối tượng -> {out_path.name}")
        for item in objects:
            print(f"  {item['label']:<14} conf={item['conf']:.2f} "
                  f"fill={item['fill_ratio']:.2f} grabcut={item['grabcut_ms']:.0f} ms")


def main() -> None:
    configure_console()
    parser = argparse.ArgumentParser(description="Phát hiện và phân đoạn rác thải theo hộp (YOLO + GrabCut)")
    parser.add_argument("--source", type=Path, help="Ảnh hoặc thư mục ảnh; bỏ qua để lấy mẫu từ tập Test")
    parser.add_argument("--samples", type=int, default=5, help="Số ảnh lấy từ tập Test khi không có --source")
    parser.add_argument("--model", default=None, help="yolo11n, yolov5nu hoặc yolov8n")
    args = parser.parse_args()

    if args.source:
        source = args.source.expanduser().resolve()
        sources = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES) if source.is_dir() else [source]
    else:
        sources = sorted(p for p in TEST_IMAGES_DIR.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)[: args.samples]
    run(sources, args.model)


if __name__ == "__main__":
    main()
