from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
from ultralytics import YOLO


@dataclass
class Detection:
    class_id: int
    class_name: str
    track_id: Optional[int]
    bbox: Tuple[float, float, float, float]
    confidence: float
    centroid: Tuple[float, float]


@dataclass
class EventWindow:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


class VideoEventAnalyzer:
    def __init__(
        self,
        video_path: str,
        model_path: str = "yolov8n.pt",
        confidence: float = 0.25,
        iou: float = 0.45,
        vicinity_padding_ratio: float = 1.2,
        min_event_seconds: float = 3.0,
        merge_gap_seconds: float = 2.0,
        sample_rate: int = 1,
        output_dir: str = "output",
    ) -> None:
        self.video_path = Path(video_path)
        self.model_path = model_path
        self.confidence = confidence
        self.iou = iou
        self.vicinity_padding_ratio = vicinity_padding_ratio
        self.min_event_seconds = min_event_seconds
        self.merge_gap_seconds = merge_gap_seconds
        self.sample_rate = sample_rate
        self.output_dir = Path(output_dir)
        self.model = YOLO(self.model_path)

    def _parse_detections(self, result) -> List[Detection]:
        if result is None or result.boxes is None:
            return []

        boxes = result.boxes
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        cls_ids = boxes.cls.cpu().numpy().astype(int)
        track_ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [None] * len(xyxy)

        detections: List[Detection] = []
        names = self.model.names

        for i, box in enumerate(xyxy):
            x1, y1, x2, y2 = [float(v) for v in box]
            cls_idx = int(cls_ids[i])
            track_id = int(track_ids[i]) if track_ids[i] is not None else None
            name = names.get(cls_idx, str(cls_idx))
            centroid = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            detections.append(
                Detection(
                    class_id=cls_idx,
                    class_name=name,
                    track_id=track_id,
                    bbox=(x1, y1, x2, y2),
                    confidence=float(confs[i]),
                    centroid=centroid,
                )
            )
        return detections

    def _select_target_car(self, detections: Sequence[Detection]) -> Optional[Detection]:
        cars = [d for d in detections if d.class_name.lower() in {"car", "truck", "bus", "motorcycle"}]
        if not cars:
            return None

        def score(det: Detection) -> float:
            x1, y1, x2, y2 = det.bbox
            area = max((x2 - x1) * (y2 - y1), 1.0)
            return area

        return max(cars, key=score)

    def _make_vicinity(self, car_bbox: Tuple[float, float, float, float], frame_w: int, frame_h: int) -> Tuple[float, float, float, float]:
        x1, y1, x2, y2 = car_bbox
        width = max(x2 - x1, 1.0)
        height = max(y2 - y1, 1.0)
        pad_x = width * self.vicinity_padding_ratio
        pad_y = height * self.vicinity_padding_ratio

        left = max(0.0, x1 - pad_x)
        top = max(0.0, y1 - pad_y)
        right = min(float(frame_w), x2 + pad_x)
        bottom = min(float(frame_h), y2 + pad_y)
        return (left, top, right, bottom)

    @staticmethod
    def _in_rect(point: Tuple[float, float], rect: Tuple[float, float, float, float]) -> bool:
        x, y = point
        left, top, right, bottom = rect
        return left <= x <= right and top <= y <= bottom

    def _detect_events(self) -> List[EventWindow]:
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video: {self.video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        target_car: Optional[Detection] = None
        current_event_start: Optional[float] = None
        events: List[EventWindow] = []
        frame_index = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_index % self.sample_rate != 0:
                frame_index += 1
                continue

            frame_time = frame_index / fps
            height, width = frame.shape[:2]
            results = self.model.track(
                frame,
                persist=True,
                conf=self.confidence,
                iou=self.iou,
                tracker="bytetrack.yaml",
                verbose=False,
            )
            detections = self._parse_detections(results[0]) if results else []

            if target_car is None:
                target_car = self._select_target_car(detections)

            if target_car is not None:
                current_car = None
                for det in detections:
                    if det.track_id == target_car.track_id and det.class_name.lower() in {"car", "truck", "bus", "motorcycle"}:
                        current_car = det
                        break
                if current_car is None:
                    current_car = target_car
                vicinity = self._make_vicinity(current_car.bbox, width, height)

                nearby_people = [
                    det
                    for det in detections
                    if det.class_name.lower() == "person"
                    and self._in_rect(det.centroid, vicinity)
                ]
                if nearby_people:
                    if current_event_start is None:
                        current_event_start = frame_time
                elif current_event_start is not None:
                    events.append(EventWindow(current_event_start, frame_time))
                    current_event_start = None

            frame_index += 1

        if current_event_start is not None:
            events.append(EventWindow(current_event_start, max(frame_count / fps, current_event_start)))

        cap.release()
        return self._merge_events(events)

    def _merge_events(self, windows: Iterable[EventWindow]) -> List[EventWindow]:
        sorted_windows = sorted(windows, key=lambda w: w.start)
        merged: List[EventWindow] = []

        for window in sorted_windows:
            if not merged:
                merged.append(window)
                continue

            last = merged[-1]
            if window.start - last.end <= self.merge_gap_seconds:
                last.end = max(last.end, window.end)
            else:
                merged.append(window)

        filtered = [w for w in merged if w.duration >= self.min_event_seconds]
        return filtered

    def analyze(self) -> List[EventWindow]:
        return self._detect_events()

    def export_event_clips(self, events: Sequence[EventWindow], prefix: str = "event") -> List[Path]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        exported: List[Path] = []
        total_duration = self._video_duration_seconds()

        for index, event in enumerate(events, start=1):
            start = max(event.start - 1.5, 0.0)
            end = min(event.end + 1.5, total_duration)
            output_path = self.output_dir / f"{prefix}_{index:02d}.mp4"
            cmd = [
                "ffmpeg",
                "-y",
                "-ss",
                str(start),
                "-to",
                str(end),
                "-i",
                str(self.video_path),
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                str(output_path),
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            exported.append(output_path)
        return exported

    def _video_duration_seconds(self) -> float:
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            return 0.0
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        return frame_count / fps if fps > 0 else 0.0


def format_timestamp(seconds: float) -> str:
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"
