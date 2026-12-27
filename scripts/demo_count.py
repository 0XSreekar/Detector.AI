"""Live Goal 1 counting demo for recorded video or phone stream.

Usage:
    python scripts/demo_count.py --source data/raw/box/box_03_count5.mp4 --sample 5
    python scripts/demo_count.py --source phone --sample 5
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Iterator, Optional, Sequence, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "backend"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from capqc.config import load_config
from capqc.contracts import CountResult, Frame, ModelMissing, Overlay, SourceError, Status
from capqc.lid_counter import LidCounter

_STATUS_BGR = {
    Status.GREEN: (60, 190, 60),
    Status.RED: (50, 50, 230),
    Status.AMBER: (0, 190, 245),
    Status.NONE: (210, 210, 210),
}

_STATUS_LABEL = {
    Status.GREEN: "GREEN",
    Status.RED: "RED",
    Status.AMBER: "AMBER",
    Status.NONE: "WAITING",
}


class RealTimeVideoFileSource:
    """Plays a video file at its real FPS, dropping skipped frames if processing is slower."""

    def __init__(self, video_path: Path) -> None:
        self._path = Path(video_path)
        if not self._path.is_file():
            raise SourceError(f"Video file not found: {self._path}")
        self._cap = cv2.VideoCapture(str(self._path))
        if not self._cap.isOpened():
            raise SourceError(f"Cannot open video file: {self._path}")
        fps = float(self._cap.get(cv2.CAP_PROP_FPS))
        self.fps: float = fps if math.isfinite(fps) and fps > 0 else 30.0
        self._closed = False

    def frames(self) -> Iterator[Frame]:
        start_time = time.monotonic()
        next_index = 0
        last_yielded = -1

        while not self._closed:
            elapsed = time.monotonic() - start_time
            target_index = int(elapsed * self.fps)
            if target_index <= last_yielded:
                wait_seconds = ((last_yielded + 1) / self.fps) - elapsed
                if wait_seconds > 0:
                    time.sleep(wait_seconds)
                if self._closed:
                    break
                target_index = int((time.monotonic() - start_time) * self.fps)
                if target_index < next_index:
                    target_index = next_index

            # Drop intermediate frames cheaply without decoding them.
            while next_index < target_index:
                if not self._cap.grab():
                    return
                next_index += 1

            if not self._cap.grab():
                return
            ok, image = self._cap.retrieve()
            if not ok or image is None:
                return
            current_index = next_index
            next_index += 1
            last_yielded = current_index
            yield Frame(image=image, index=current_index, timestamp=time.monotonic())

    def close(self) -> None:
        self._closed = True
        if self._cap is not None:
            self._cap.release()


def open_phone_source(cfg: dict, zoom: Optional[float] = None):
    """Lazily import capqc.capture only when live phone streaming is requested."""
    from capqc.capture import open_source

    return open_source("phone", cfg, zoom=zoom)


def _blend_rect(
    canvas: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    alpha: float,
) -> None:
    h, w = canvas.shape[:2]
    x1 = max(0, min(w, pt1[0]))
    y1 = max(0, min(h, pt1[1]))
    x2 = max(0, min(w, pt2[0]))
    y2 = max(0, min(h, pt2[1]))
    if x2 <= x1 or y2 <= y1:
        return
    roi = canvas[y1:y2, x1:x2]
    overlay = np.full_like(roi, color, dtype=np.uint8)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, dst=roi)


def draw_demo_frame(
    image: np.ndarray,
    overlays: Sequence[Overlay],
    result: Optional[CountResult],
    expected: int,
    sample_mode: bool,
    fps: float = 0.0,
) -> np.ndarray:
    """Render lid circles, large count badge, status colour, and SAMPLE MODE banner."""
    canvas = image.copy()
    h, w = canvas.shape[:2]

    for ov in overlays:
        if ov.kind == "circle" and ov.points:
            cx, cy = ov.points[0]
            color = _STATUS_BGR.get(ov.status, _STATUS_BGR[Status.NONE])
            radius = max(2, int(ov.radius))
            cv2.circle(canvas, (cx, cy), radius + 2, (20, 20, 20), 2, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), radius, color, 3, cv2.LINE_AA)

    status = result.status if result is not None else Status.NONE
    accent = _STATUS_BGR[status]
    status_text = _STATUS_LABEL[status]
    count_text = f"{result.count} / {expected}" if result is not None else f"-- / {expected}"
    reason_text = result.reason if result is not None else "Collecting frames..."

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale_base = max(0.55, min(1.3, w / 1280.0))

    if sample_mode:
        banner_text = "SAMPLE MODE"
        banner_scale = 0.9 * scale_base
        banner_thick = max(2, int(round(2.5 * scale_base)))
        (bw, bh), _ = cv2.getTextSize(banner_text, font, banner_scale, banner_thick)
        pad = int(14 * scale_base)
        _blend_rect(canvas, (pad, pad), (pad + bw + 2 * pad, pad + bh + 2 * pad), (15, 15, 15), 0.78)
        cv2.rectangle(canvas, (pad, pad), (pad + bw + 2 * pad, pad + bh + 2 * pad), (0, 190, 245), 2)
        cv2.putText(
            canvas,
            banner_text,
            (2 * pad, pad + bh + int(pad * 0.85)),
            font,
            banner_scale,
            (0, 215, 255),
            banner_thick,
            cv2.LINE_AA,
        )

    # Top-right large count card.
    count_scale = 2.0 * scale_base
    count_thick = max(3, int(round(5 * scale_base)))
    status_scale = 0.85 * scale_base
    status_thick = max(2, int(round(2 * scale_base)))
    reason_scale = 0.55 * scale_base
    reason_thick = max(1, int(round(1.5 * scale_base)))

    (cw, ch), _ = cv2.getTextSize(count_text, font, count_scale, count_thick)
    (sw, sh), _ = cv2.getTextSize(status_text, font, status_scale, status_thick)
    (rw, rh), _ = cv2.getTextSize(reason_text, font, reason_scale, reason_thick)

    pad = int(18 * scale_base)
    card_w = min(w - 2 * pad, max(cw, sw, rw) + 2 * pad)
    card_h = ch + sh + rh + int(3.4 * pad)
    x2 = w - pad
    x1 = max(pad, x2 - card_w)
    y1 = pad
    y2 = y1 + card_h

    _blend_rect(canvas, (x1, y1), (x2, y2), (18, 18, 18), 0.80)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), accent, 4)

    tx = x1 + pad
    ty = y1 + pad + ch
    cv2.putText(canvas, count_text, (tx, ty), font, count_scale, (255, 255, 255), count_thick, cv2.LINE_AA)
    ty += int(pad * 0.7) + sh
    cv2.putText(canvas, status_text, (tx, ty), font, status_scale, accent, status_thick, cv2.LINE_AA)
    ty += int(pad * 0.6) + rh
    cv2.putText(canvas, reason_text, (tx, ty), font, reason_scale, (230, 230, 230), reason_thick, cv2.LINE_AA)

    # Bottom-left FPS & keys.
    footer = f"FPS: {fps:.1f}   |   q: quit   r: reset"
    f_scale = 0.55 * scale_base
    (fw, fh), _ = cv2.getTextSize(footer, font, f_scale, 1)
    fx, fy = pad, h - pad
    _blend_rect(canvas, (fx - 8, fy - fh - 10), (fx + fw + 12, fy + 8), (15, 15, 15), 0.70)
    cv2.putText(canvas, footer, (fx, fy), font, f_scale, (230, 230, 230), 1, cv2.LINE_AA)
    return canvas


def _scale_overlays(overlays: Sequence[Overlay], scale_x: float, scale_y: float) -> list[Overlay]:
    scale_r = 0.5 * (scale_x + scale_y)
    scaled: list[Overlay] = []
    for ov in overlays:
        pts = tuple((int(round(px * scale_x)), int(round(py * scale_y))) for px, py in ov.points)
        scaled.append(
            Overlay(
                kind=ov.kind,
                points=pts,
                status=ov.status,
                text=ov.text,
                radius=max(1, int(round(ov.radius * scale_r))),
            )
        )
    return scaled


def format_final_summary(last_result: Optional[CountResult], processed: int) -> str:
    """Format the summary line printed when the demo finishes."""
    if last_result is None:
        return f"No result: only {processed} frames were processed"
    return (
        f"Final result: {last_result.status.value} "
        f"{last_result.count} / {last_result.expected} - {last_result.reason}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Live counting demo (Goal 1: SAMPLE MODE on a video or phone camera).",
    )
    parser.add_argument(
        "--source",
        default=None,
        help="Path to a video file, or 'phone' to stream via capqc.capture (default: config capture.source).",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Sample mode: count lids without the slot grid and compare with this number (e.g. 5).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional override path for lids.model.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional path to config.yaml.",
    )
    parser.add_argument(
        "--display-width",
        type=int,
        default=None,
        help="Display window width in pixels (default: web.video_width from config.yaml).",
    )
    parser.add_argument(
        "--zoom",
        type=float,
        default=None,
        help="Optional camera zoom override when --source phone.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Stop after processing this many frames.",
    )
    return parser


def run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if args.model:
        cfg["lids"]["model"] = str(Path(args.model).resolve())

    source_spec = args.source if args.source is not None else str(cfg["capture"]["source"])
    display_width = int(args.display_width) if args.display_width is not None else int(cfg["web"]["video_width"])
    if display_width <= 0:
        raise ValueError("--display-width must be positive")
    if args.max_frames is not None and args.max_frames <= 0:
        raise ValueError("--max-frames must be positive")

    model_path = Path(cfg["lids"]["model"])
    if not args.model and not model_path.is_file():
        from capqc.circle_lids import CircleLidDetector

        print("No trained model: finding the white tops directly")
        counter = LidCounter(
            cfg,
            detector=CircleLidDetector(cfg["box"]["rows"], cfg["box"]["cols"]),
            sample=args.sample,
        )
    else:
        counter = LidCounter(cfg, sample=args.sample)
    expected = args.sample if args.sample is not None else int(cfg["box"]["quantity"])
    sample_mode = args.sample is not None

    if source_spec.lower() == "phone":
        source = open_phone_source(cfg, zoom=args.zoom)
    else:
        source = RealTimeVideoFileSource(Path(source_spec))

    window_name = "Capacitor QC - SAMPLE MODE" if sample_mode else "Capacitor QC - Lid Counter"
    processed = 0
    last_result: Optional[CountResult] = None
    fps_est = 0.0
    prev_tick = time.monotonic()

    try:
        for frame in source.frames():
            result = counter.update(frame)
            processed += 1
            if result is not None:
                last_result = result
            now = time.monotonic()
            dt = now - prev_tick
            prev_tick = now
            if dt > 0:
                inst_fps = 1.0 / dt
                fps_est = inst_fps if fps_est == 0.0 else (0.8 * fps_est + 0.2 * inst_fps)

            image = frame.image
            orig_h, orig_w = image.shape[:2]
            if orig_w > display_width:
                scale = display_width / float(orig_w)
                disp_h = max(1, int(round(orig_h * scale)))
                display = cv2.resize(image, (display_width, disp_h), interpolation=cv2.INTER_AREA)
                scale_x = display_width / float(orig_w)
                scale_y = disp_h / float(orig_h)
            else:
                display = image
                scale_x = 1.0
                scale_y = 1.0

            overlays = _scale_overlays(counter.overlays(), scale_x, scale_y)
            rendered = draw_demo_frame(
                display,
                overlays=overlays,
                result=result,
                expected=expected,
                sample_mode=sample_mode,
                fps=fps_est,
            )
            cv2.imshow(window_name, rendered)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                counter.reset()

            if args.max_frames is not None and processed >= args.max_frames:
                break
    finally:
        source.close()
        cv2.destroyAllWindows()

    print(format_final_summary(last_result, processed))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return run(args)
    except (ModelMissing, SourceError, NotImplementedError, FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
