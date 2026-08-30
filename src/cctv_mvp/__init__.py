"""CCTV footage event detection MVP."""

from .config import AppConfig, load_config
from .pipeline import VideoEventAnalyzer, format_timestamp

__all__ = ["AppConfig", "load_config", "VideoEventAnalyzer", "format_timestamp"]
