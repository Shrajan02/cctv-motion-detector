import argparse

from src.cctv_mvp.config import ensure_paths, load_config
from src.cctv_mvp.pipeline import VideoEventAnalyzer, format_timestamp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect nearby person activity around a target car in CCTV footage.")
    parser.add_argument("--video", type=str, default=None, help="Path to the local MP4 file.")
    parser.add_argument("--model", type=str, default=None, help="YOLO model path or model name (e.g. yolov8n.pt).")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory for extracted event clips.")
    parser.add_argument("--export-clips", action="store_true", help="Export short clips around each detected event with FFmpeg.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config()

    if args.video:
        config.video_path = args.video
    if args.model:
        config.model_path = args.model
    if args.output_dir:
        config.output_dir = args.output_dir

    ensure_paths(config)

    analyzer = VideoEventAnalyzer(
        video_path=config.video_path,
        model_path=config.model_path,
        confidence=config.confidence,
        iou=config.iou,
        vicinity_padding_ratio=config.vicinity_padding_ratio,
        min_event_seconds=config.min_event_seconds,
        merge_gap_seconds=config.merge_gap_seconds,
        sample_rate=config.sample_rate,
        output_dir=config.output_dir,
    )

    events = analyzer.analyze()

    if not events:
        print("No significant events were detected around the target vehicle.")
        return

    print("Detected vehicle vicinity events:")
    for index, event in enumerate(events, start=1):
        print(f"Event {index}: {format_timestamp(event.start)} - {format_timestamp(event.end)}")

    if args.export_clips:
        clips = analyzer.export_event_clips(events)
        print(f"\nExported {len(clips)} event clips to: {config.output_dir}")


if __name__ == "__main__":
    main()
