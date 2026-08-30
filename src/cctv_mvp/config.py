from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass
class AppConfig:
    model_path: str = "yolov8n.pt"
    video_path: str = ""
    output_dir: str = "output"
    confidence: float = 0.25
    iou: float = 0.45
    vicinity_padding_ratio: float = 1.2
    min_event_seconds: float = 3.0
    merge_gap_seconds: float = 2.0
    sample_rate: int = 1


def load_config() -> AppConfig:
    load_dotenv()

    model_path = os.getenv("MODEL_PATH", "yolov8n.pt")
    video_path = os.getenv("VIDEO_PATH", "")
    output_dir = os.getenv("OUTPUT_DIR", "output")

    return AppConfig(
        model_path=model_path,
        video_path=video_path,
        output_dir=output_dir,
        confidence=float(os.getenv("CONFIDENCE", "0.25")),
        iou=float(os.getenv("IOU", "0.45")),
        vicinity_padding_ratio=float(os.getenv("VICINITY_PADDING_RATIO", "1.2")),
        min_event_seconds=float(os.getenv("MIN_EVENT_SECONDS", "3.0")),
        merge_gap_seconds=float(os.getenv("MERGE_GAP_SECONDS", "2.0")),
        sample_rate=int(os.getenv("SAMPLE_RATE", "1")),
    )


def ensure_paths(config: AppConfig) -> None:
    if not config.video_path:
        raise ValueError("VIDEO_PATH is missing. Set it in the .env file or pass --video.")

    video_file = Path(config.video_path)
    if not video_file.exists():
        raise FileNotFoundError(f"Video file not found: {video_file}")
