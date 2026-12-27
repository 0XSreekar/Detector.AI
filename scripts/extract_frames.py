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
SRC = ROOT / "backend"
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


def _threshold_steps(diff_threshold: float) -> List[float]:
    """Return strictly decreasing fallback thresholds ending at 0.0."""
    steps: List[float] = []
    current = float(diff_threshold)
    while current > 0.25:
        nxt = current * 0.75
        if nxt <= 0.25:
            break
        steps.append(nxt)
        current = nxt
    if diff_threshold > 0.0:
        steps.append(0.0)
    return steps


def _select_candidates_with_threshold(
    candidates: List[Tuple[int, float, np.ndarray]],
    max_count: int,
    diff_threshold: float,
) -> Tuple[List[Tuple[int, float]], float]:
    """Pick sharpest distinct frames, relaxing diff_threshold step by step if short.

    When relaxing, prefer unused candidates spread farthest in time (frame index)
    from already chosen frames, breaking ties by sharpness. Never selects the same
    frame index twice.
    """
    if max_count <= 0 or not candidates:
        return [], float(diff_threshold)

    n = len(candidates)
    used = [False] * n
    chosen_indices: set[int] = set()
    min_diffs = [float("inf")] * n
    min_dists = [float("inf")] * n
    chosen: List[Tuple[int, float]] = []
    used_threshold = float(diff_threshold)

    def _add(pos: int) -> None:
        frame_idx, sharpness, thumb = candidates[pos]
        used[pos] = True
        chosen_indices.add(frame_idx)
        chosen.append((frame_idx, sharpness))
        for j in range(n):
            if used[j] or candidates[j][0] in chosen_indices:
                continue
            diff = float(np.mean(np.abs(candidates[j][2] - thumb)))
            if diff < min_diffs[j]:
                min_diffs[j] = diff
            dist = abs(candidates[j][0] - frame_idx)
            if dist < min_dists[j]:
                min_dists[j] = dist

    ranked_positions = sorted(range(n), key=lambda i: candidates[i][1], reverse=True)
    for pos in ranked_positions:
        if len(chosen) >= max_count:
            break
        if candidates[pos][0] in chosen_indices:
            continue
        if min_diffs[pos] >= diff_threshold:
            _add(pos)

    if len(chosen) < max_count:
        for threshold in _threshold_steps(diff_threshold):
            used_threshold = threshold
            while len(chosen) < max_count:
                best_pos = -1
                best_key: Tuple[float, float] = (-1.0, -1.0)
                for pos in range(n):
                    if used[pos] or candidates[pos][0] in chosen_indices:
                        continue
                    if min_diffs[pos] < threshold:
                        continue
                    key = (min_dists[pos], candidates[pos][1])
                    if key > best_key:
                        best_key = key
                        best_pos = pos
                if best_pos < 0:
                    break
                _add(best_pos)
            if len(chosen) >= max_count:
                break

    chosen.sort(key=lambda item: item[0])
    return chosen, used_threshold


def _select_candidates(
    candidates: List[Tuple[int, float, np.ndarray]],
    max_count: int,
    diff_threshold: float,
) -> List[Tuple[int, float]]:
    """Pick sharpest frames that differ from already chosen frames."""
    selected, _ = _select_candidates_with_threshold(candidates, max_count, diff_threshold)
    return selected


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

    selected, used_threshold = _select_candidates_with_threshold(
        candidates, target_count, diff_threshold
    )
    if not selected:
        print(
            f"WARNING: {video_path.name}: saved only 0 / {target_count} frame(s) "
            f"({len(candidates)} sharp candidate(s) available).",
            file=sys.stderr,
        )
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

    if len(saved) < target_count:
        print(
            f"WARNING: {video_path.name}: saved only {len(saved)} / {target_count} frame(s) "
            f"(diff threshold relaxed from {diff_threshold:g} to {used_threshold:.2f}; "
            f"{len(candidates)} sharp candidate(s) available).",
            file=sys.stderr,
        )
    elif used_threshold < diff_threshold:
        print(
            f"{video_path.name}: relaxed diff threshold {diff_threshold:g} -> "
            f"{used_threshold:.2f} to reach {len(saved)} / {target_count} frame(s)"
        )

    return saved


def _load_manifest_files(manifest_path: Path, output_dir: Path) -> List[Path]:
    """Return existing regular files listed in manifest.csv directly inside output_dir."""
    if not manifest_path.is_file():
        return []
    resolved_out = output_dir.resolve()
    files: List[Path] = []
    with manifest_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "filename" not in reader.fieldnames:
            return []
        for row in reader:
            raw_name = (row.get("filename") or "").strip()
            if not raw_name or Path(raw_name).name != raw_name or raw_name in {".", ".."}:
                continue
            candidate = output_dir / raw_name
            if not candidate.is_file() or candidate.is_symlink():
                continue
            try:
                if candidate.resolve().parent != resolved_out:
                    continue
            except OSError:
                continue
            files.append(candidate)
    return files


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
        # Delete only files recorded in manifest.csv so unrelated images are preserved.
        for old_file in _load_manifest_files(manifest_path, output_dir):
            old_file.unlink()
        if manifest_path.is_file() and not manifest_path.is_symlink():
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
    total_target = sum(targets)
    if len(all_rows) < total_target:
        print(
            f"WARNING: saved only {len(all_rows)} / {total_target} frame(s) across "
            f"{len(videos)} video(s).",
            file=sys.stderr,
        )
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
