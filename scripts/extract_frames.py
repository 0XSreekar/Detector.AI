"""Extract sharp, visually distinct frames from recorded box videos.

Usage:
    python scripts/extract_frames.py data/raw/box --output data/frames --total 60
    python scripts/extract_frames.py data/raw/box --output data/frames --exclude box_03_count5.mp4
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm"}
ANALYSIS_WIDTH = 640
THUMB_SIZE = (64, 36)


def collect_videos(inputs: Sequence[Path], exclude: Sequence[str] = ()) -> List[Path]:
    """Collect video files from file or directory paths, applying exclusions."""
    exclude_set = set(exclude)
    exclude_resolved: set[Path] = set()
    for item in exclude:
        p = Path(item)
        if p.exists():
            exclude_resolved.add(p.resolve())

    found: List[Path] = []
    seen: set[Path] = set()
    for raw in inputs:
        path = Path(raw)
        if not path.exists():
            raise FileNotFoundError(f"Input path not found: {path}")
        candidates: Iterable[Path]
        if path.is_dir():
            candidates = sorted(p for p in path.iterdir() if p.is_file())
        else:
            candidates = [path]

        for candidate in candidates:
            if candidate.name.startswith("."):
                continue
            if candidate.suffix.lower() not in VIDEO_EXTENSIONS:
                continue
            resolved = candidate.resolve()
            if (
                candidate.name in exclude_set
                or candidate.stem in exclude_set
                or resolved in exclude_resolved
            ):
                continue
            if resolved not in seen:
                seen.add(resolved)
                found.append(candidate)

    return found


def _analyze_frame(frame: np.ndarray) -> Tuple[float, np.ndarray]:
    """Return (laplacian_sharpness, downsampled_grayscale_thumb)."""
    h, w = frame.shape[:2]
    if w > ANALYSIS_WIDTH:
        scale = ANALYSIS_WIDTH / float(w)
        small_h = max(1, int(round(h * scale)))
        small = cv2.resize(frame, (ANALYSIS_WIDTH, small_h), interpolation=cv2.INTER_AREA)
    else:
        small = frame
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    thumb = cv2.resize(gray, THUMB_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)
    return sharpness, thumb


def _select_candidates(
    candidates: List[Tuple[int, float, np.ndarray]],
    max_count: int,
    diff_threshold: float,
) -> List[Tuple[int, float]]:
    """Pick sharpest frames that differ from already chosen frames."""
    if max_count <= 0 or not candidates:
        return []

    ranked = sorted(candidates, key=lambda item: item[1], reverse=True)
    chosen_thumbs: List[np.ndarray] = []
    chosen: List[Tuple[int, float]] = []

    for frame_idx, sharpness, thumb in ranked:
        if len(chosen) >= max_count:
            break
        if chosen_thumbs:
            min_diff = min(float(np.mean(np.abs(thumb - prev))) for prev in chosen_thumbs)
            if min_diff < diff_threshold:
                continue
        chosen_thumbs.append(thumb)
        chosen.append((frame_idx, sharpness))

    chosen.sort(key=lambda item: item[0])
    return chosen


def _per_video_targets(
    num_videos: int,
    total: Optional[int],
    max_per_video: Optional[int],
) -> List[int]:
    if num_videos <= 0:
        return []
    if max_per_video is not None:
        return [max_per_video] * num_videos
    budget = 60 if total is None else total
    base, remainder = divmod(budget, num_videos)
    return [base + (1 if i < remainder else 0) for i in range(num_videos)]


def extract_from_video(
    video_path: Path,
    output_dir: Path,
    target_count: int,
    stride: int,
    min_sharpness: float,
    diff_threshold: float,
    image_format: str,
    jpeg_quality: int,
) -> List[dict]:
    """Scan a single video, pick sharp distinct frames, and save full-res originals."""
    if target_count <= 0:
        return []

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    candidates: List[Tuple[int, float, np.ndarray]] = []
    try:
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if frame_idx % stride == 0:
                sharpness, thumb = _analyze_frame(frame)
                if sharpness >= min_sharpness:
                    candidates.append((frame_idx, sharpness, thumb))
            frame_idx += 1
    finally:
        cap.release()

    selected = _select_candidates(candidates, target_count, diff_threshold)
    if not selected:
        return []

    wanted = {idx: sharpness for idx, sharpness in selected}
    max_wanted_idx = max(wanted)

    encode_params: List[int] = []
    if image_format == "jpg":
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]

    saved: List[dict] = []
    # Re-read sequentially so H.265/HEVC seeking inaccuracies cannot shift frame indices.
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot reopen video for extraction: {video_path}")
    try:
        frame_idx = 0
        while frame_idx <= max_wanted_idx:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if frame_idx in wanted:
                filename = f"{video_path.stem}_f{frame_idx:06d}.{image_format}"
                out_path = output_dir / filename
                written = cv2.imwrite(str(out_path), frame, encode_params)
                if not written:
                    raise RuntimeError(f"Failed to write frame: {out_path}")
                saved.append(
                    {
                        "filename": filename,
                        "video": video_path.stem,
                        "frame_index": frame_idx,
                        "sharpness": f"{wanted[frame_idx]:.2f}",
                    }
                )
            frame_idx += 1
    finally:
        cap.release()

    return saved


def run(args: argparse.Namespace) -> List[dict]:
    """Run frame extraction with validated arguments and overwrite protection."""
    if args.stride <= 0:
        raise ValueError("--stride must be positive")
    if args.min_sharpness < 0:
        raise ValueError("--min-sharpness must be non-negative")
    if args.diff_threshold < 0:
        raise ValueError("--diff-threshold must be non-negative")
    if args.max_per_video is not None and args.max_per_video <= 0:
        raise ValueError("--max-per-video must be positive")
    if args.total is not None and args.total <= 0:
        raise ValueError("--total must be positive")
    if not 1 <= args.jpeg_quality <= 100:
        raise ValueError("--jpeg-quality must be between 1 and 100")

    videos = collect_videos([Path(p) for p in args.inputs], exclude=args.exclude)
    if not videos:
        raise RuntimeError("No videos found to extract frames from.")

    output_dir = Path(args.output)
    manifest_path = output_dir / "manifest.csv"
    if output_dir.exists() and not args.overwrite:
        existing_frames = list(output_dir.glob(f"*.{args.format}"))
        if existing_frames or manifest_path.exists():
            raise FileExistsError(
                f"Output directory already contains extracted data: {output_dir}. "
                "Pass --overwrite to replace it."
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    if args.overwrite:
        for old_file in output_dir.glob(f"*.{args.format}"):
            old_file.unlink()
        if manifest_path.exists():
            manifest_path.unlink()

    targets = _per_video_targets(len(videos), args.total, args.max_per_video)
    all_rows: List[dict] = []
    for video, target in zip(videos, targets):
        rows = extract_from_video(
            video_path=video,
            output_dir=output_dir,
            target_count=target,
            stride=args.stride,
            min_sharpness=args.min_sharpness,
            diff_threshold=args.diff_threshold,
            image_format=args.format,
            jpeg_quality=args.jpeg_quality,
        )
        print(f"{video.name}: saved {len(rows)} frame(s) (target {target})")
        all_rows.extend(rows)

    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["filename", "video", "frame_index", "sharpness"],
        )
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"Total saved: {len(all_rows)} frame(s) -> {output_dir}")
    return all_rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract sharp, visually distinct full-resolution frames from videos.",
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="One or more video files or directories containing videos.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="data/frames",
        help="Output directory for extracted frames (default: data/frames).",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--total",
        type=int,
        default=None,
        help="Total frame budget shared across all videos (default: 60).",
    )
    group.add_argument(
        "--max-per-video",
        type=int,
        default=None,
        help="Maximum frames to keep per video.",
    )
    parser.add_argument(
        "--exclude",
        nargs="*",
        default=[],
        help="Video filenames, stems, or paths to skip (for example held-out demo videos).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=5,
        help="Sample every Nth frame when scoring sharpness (default: 5).",
    )
    parser.add_argument(
        "--min-sharpness",
        type=float,
        default=20.0,
        help="Minimum Laplacian variance to consider a frame sharp (default: 20.0).",
    )
    parser.add_argument(
        "--diff-threshold",
        type=float,
        default=8.0,
        help="Minimum mean pixel difference (0-255) from already chosen frames (default: 8.0).",
    )
    parser.add_argument(
        "--format",
        choices=("jpg", "png"),
        default="jpg",
        help="Output image format (default: jpg).",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=95,
        help="JPEG quality when --format jpg (default: 95).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing extracted frames in --output.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run(args)
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
