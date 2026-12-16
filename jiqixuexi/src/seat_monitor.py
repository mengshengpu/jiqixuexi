from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

PERSON_ID = 0
OBJECT_IDS = {24, 25, 26, 28, 39, 40, 41, 63, 64, 66, 67, 73}

STATE_EMPTY = 0
STATE_PERSON = 1
STATE_OBJECT = 2
STATE_NAMES = {
    STATE_EMPTY: "EMPTY",
    STATE_PERSON: "PERSON",
    STATE_OBJECT: "OBJECT",
}
COLORS = {
    STATE_EMPTY: (0, 200, 0),
    STATE_PERSON: (0, 0, 220),
    STATE_OBJECT: (0, 165, 255),
}


@dataclass
class Detection:
    cls_id: int
    name: str
    conf: float
    box: Tuple[int, int, int, int]
    center: Tuple[float, float]


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _polygon_from_points(points: Sequence[Sequence[float]], width: int, height: int) -> np.ndarray:
    arr = np.array(
        [[[float(p[0]) * width, float(p[1]) * height]] for p in points],
        dtype=np.int32,
    )
    return arr


def build_seat_polygons(
    cfg: Dict[str, Any], width: int, height: int
) -> List[Tuple[str, np.ndarray]]:
    seats_cfg = cfg.get("seats", {})
    mode = seats_cfg.get("mode", "grid")
    polygons: List[Tuple[str, np.ndarray]] = []

    if mode == "polygon":
        for item in seats_cfg.get("polygon", []):
            points = item.get("points", [])
            if len(points) < 3:
                continue
            name = str(item.get("id", len(polygons) + 1))
            polygons.append((name, _polygon_from_points(points, width, height)))
        if not polygons:
            raise ValueError("seats.mode=polygon 但未提供有效 polygon 顶点")
        return polygons

    grid = seats_cfg.get("grid", {})
    rows = max(1, int(grid.get("rows", 2)))
    cols = max(1, int(grid.get("cols", 3)))
    margin_x = float(grid.get("margin_x", 0.05))
    margin_y = float(grid.get("margin_y", 0.10))
    gap_x = float(grid.get("gap_x", 0.02))
    gap_y = float(grid.get("gap_y", 0.06))

    usable_w = max(0.05, 1.0 - 2 * margin_x - (cols - 1) * gap_x)
    usable_h = max(0.05, 1.0 - 2 * margin_y - (rows - 1) * gap_y)
    cell_w = usable_w / cols
    cell_h = usable_h / rows

    for r in range(rows):
        for c in range(cols):
            x0 = margin_x + c * (cell_w + gap_x)
            y0 = margin_y + r * (cell_h + gap_y)
            rect = [
                (x0, y0),
                (x0 + cell_w, y0),
                (x0 + cell_w, y0 + cell_h),
                (x0, y0 + cell_h),
            ]
            polygons.append((f"R{r + 1}C{c + 1}", _polygon_from_points(rect, width, height)))
    return polygons


def detect_objects(model: YOLO, frame: np.ndarray, cfg: Dict[str, Any]) -> List[Detection]:
    model_cfg = cfg.get("model", {})
    results = model.predict(
        source=frame,
        conf=float(model_cfg.get("conf", 0.25)),
        iou=float(model_cfg.get("iou", 0.45)),
        imgsz=int(model_cfg.get("image_size", 640)),
        verbose=False,
    )
    detections: List[Detection] = []
    if not results:
        return detections
    boxes = results[0].boxes
    if boxes is None:
        return detections
    names = getattr(model, "names", None) or getattr(results[0], "names", {})
    for box in boxes:
        cls_id = int(box.cls.item())
        conf = float(box.conf.item())
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
        detections.append(
            Detection(
                cls_id=cls_id,
                name=str(names.get(cls_id, cls_id)),
                conf=conf,
                box=(int(x1), int(y1), int(x2), int(y2)),
                center=((x1 + x2) / 2.0, (y1 + y2) / 2.0),
            )
        )
    return detections


def classify_seats(
    detections: Sequence[Detection],
    seats: Sequence[Tuple[str, np.ndarray]],
) -> Tuple[List[int], Dict[str, int]]:
    states = [STATE_EMPTY] * len(seats)
    for det in detections:
        for idx, (_, polygon) in enumerate(seats):
            if cv2.pointPolygonTest(polygon, det.center, False) < 0:
                continue
            if det.cls_id == PERSON_ID:
                states[idx] = STATE_PERSON
            elif det.cls_id in OBJECT_IDS and states[idx] == STATE_EMPTY:
                states[idx] = STATE_OBJECT
            break
    counts = {name: states.count(value) for name, value in STATE_NAMES.items()}
    return states, counts


def draw_overlay(
    frame: np.ndarray,
    seats: Sequence[Tuple[str, np.ndarray]],
    states: Sequence[int],
    detections: Sequence[Detection],
    counts: Dict[str, int],
) -> np.ndarray:
    canvas = frame.copy()
    for (name, polygon), state in zip(seats, states):
        color = COLORS[state]
        cv2.polylines(canvas, [polygon], True, color, 2)
        moments = cv2.moments(polygon)
        if moments["m00"] != 0:
            cx = int(moments["m10"] / moments["m00"])
            cy = int(moments["m01"] / moments["m00"])
        else:
            cx = int(polygon[0][0][0])
            cy = int(polygon[0][0][1])
        label = f"{name}:{STATE_NAMES[state]}"
        cv2.putText(
            canvas,
            label,
            (max(0, cx - 55), cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )

    for det in detections:
        x1, y1, x2, y2 = det.box
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 255, 255), 1)
        cv2.putText(
            canvas,
            f"{det.name} {det.conf:.2f}",
            (x1, max(14, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    summary = (
        f"TOTAL:{len(seats)}  EMPTY:{counts['EMPTY']}  "
        f"PERSON:{counts['PERSON']}  OBJECT:{counts['OBJECT']}"
    )
    panel_w = min(canvas.shape[1], 640)
    cv2.rectangle(canvas, (0, 0), (panel_w, 32), (30, 30, 30), -1)
    cv2.putText(
        canvas,
        summary,
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


class SeatMonitor:
    def __init__(
        self,
        config_path: str = "config/seats.yaml",
        weights: Optional[str] = None,
        conf: Optional[float] = None,
    ):
        self.cfg = load_config(config_path)
        model_cfg = self.cfg.setdefault("model", {})
        if weights:
            model_cfg["weights"] = weights
        if conf is not None:
            model_cfg["conf"] = float(conf)
        self.model = YOLO(model_cfg.get("weights", "yolov8n.pt"))

    def process(self, frame: np.ndarray):
        height, width = frame.shape[:2]
        seats = build_seat_polygons(self.cfg, width, height)
        detections = detect_objects(self.model, frame, self.cfg)
        states, counts = classify_seats(detections, seats)
        annotated = draw_overlay(frame, seats, states, detections, counts)
        return annotated, states, counts
