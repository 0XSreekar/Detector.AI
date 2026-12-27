"""Pre-label new frames with an existing YOLO model so a person can correct them.

Usage:
    python scripts/prelabel.py data/new_frames --output data/prelabeled
    python scripts/prelabel.py data/new_frames --model models/lids.pt --output data/prelabeled --save-previews
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "backend"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from capqc.config import load_config
from capqc.contracts import ModelMissing

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def choose_device(requested: str) -> str:
    """Resolve 'auto' to MPS, then CUDA device 0, then CPU."""
    if requested != "auto":
        return requested
    try:
        import torch

        backends = getattr(torch, "backends", None)
        mps = getattr(backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
        cuda = getattr(torch, "cuda", None)
        if cuda is not None and cuda.is_available():
            return "0"
    except Exception:
        pass
    return "cpu"


def collect_images(target: Path) -> List[Path]:
    """Return sorted image paths from a single image file or directory."""
    if target.is_file():
        if target.suffix.lower() not in IMAGE_EXTS:
            raise ValueError(f"Unsupported image file: {target}")
        return [target]
    if target.is_dir():
        found = sorted(
            p for p in target.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        if not found:
            raise FileNotFoundError(f"No images found in directory: {target}")
        return found
    raise FileNotFoundError(f"Input path not found: {target}")


def xyxy_to_yolo_line(
    cls_id: int,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    width: int,
    height: int,
) -> str:
    """Convert pixel xyxy box to a clamped normalized YOLO label line."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: {width}x{height}")
    x1 = max(0.0, min(float(width), float(x1)))
    x2 = max(0.0, min(float(width), float(x2)))
    y1 = max(0.0, min(float(height), float(y1)))
    y2 = max(0.0, min(float(height), float(y2)))
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    xc = x1 + 0.5 * bw
    yc = y1 + 0.5 * bh
    return f"{int(cls_id)} {xc / width:.6f} {yc / height:.6f} {bw / width:.6f} {bh / height:.6f}"


def _extract_names_map(model: object) -> Dict[int, str]:
    raw_names = getattr(model, "names", {})
    if isinstance(raw_names, dict):
        return {int(k): str(v) for k, v in sorted(raw_names.items())}
    return {i: str(v) for i, v in enumerate(raw_names)}


def _draw_preview(
    image: np.ndarray,
    boxes_xyxy: Sequence[Tuple[int, float, float, float, float, float]],
    names_map: Dict[int, str],
) -> np.ndarray:
    out = image.copy()
    for cls_id, x1, y1, x2, y2, conf in boxes_xyxy:
        name = names_map.get(cls_id, str(cls_id))
        colour = (60, 200, 80) if name == "lid" else (60, 60, 230)
        p1 = (int(round(x1)), int(round(y1)))
        p2 = (int(round(x2)), int(round(y2)))
        cv2.rectangle(out, p1, p2, colour, 2, cv2.LINE_AA)
        cv2.putText(
            out,
            f"{name} {conf:.2f}",
            (p1[0], max(18, p1[1] - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            colour,
            2,
            cv2.LINE_AA,
        )
    return out


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_unique_stems(images: Sequence[Path]) -> None:
    seen_by_stem: Dict[str, Path] = {}
    for img_path in images:
        key = img_path.stem.casefold()
        prev = seen_by_stem.get(key)
        if prev is not None:
            raise ValueError(
                f"Duplicate image stem '{img_path.stem}': {prev.name} and {img_path.name} "
                "would share the same label file."
            )
        seen_by_stem[key] = img_path


def _load_managed_outputs(
    summary_path: Path,
    output_dir: Path,
) -> Tuple[Dict[Path, Tuple[Optional[str], Dict[str, object]]], set[Path]]:
    """Return previously written labels (path -> (sha256_or_None, entry)) and previews."""
    if not summary_path.is_file():
        return {}, set()
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}, set()
    if not isinstance(data, dict):
        return {}, set()
    per_image = data.get("per_image")
    if not isinstance(per_image, list):
        return {}, set()

    resolved_out = output_dir.resolve()
    managed_labels: Dict[Path, Tuple[Optional[str], Dict[str, object]]] = {}
    managed_previews: set[Path] = set()
    for entry in per_image:
        if not isinstance(entry, dict):
            continue
        rel_lbl = entry.get("label")
        if isinstance(rel_lbl, str) and rel_lbl.strip():
            candidate = (output_dir / rel_lbl).resolve()
            if candidate.is_relative_to(resolved_out):
                raw_hash = entry.get("label_sha256")
                recorded_hash = (
                    raw_hash.strip()
                    if isinstance(raw_hash, str) and raw_hash.strip()
                    else None
                )
                managed_labels[candidate] = (recorded_hash, dict(entry))
        rel_prev = entry.get("preview")
        if isinstance(rel_prev, str) and rel_prev.strip():
            candidate = (output_dir / rel_prev).resolve()
            if candidate.is_relative_to(resolved_out):
                managed_previews.add(candidate)
    return managed_labels, managed_previews


def prelabel_images(
    images: Sequence[Path],
    output_dir: Path,
    model: object,
    imgsz: int,
    conf: float,
    device: str,
    save_previews: bool = False,
    overwrite: bool = False,
) -> Dict[str, object]:
    """Run YOLO prediction on each image and write YOLO .txt labels + classes.txt."""
    _check_unique_stems(images)

    labels_dir = output_dir / "labels"
    previews_dir = output_dir / "previews"
    classes_path = output_dir / "classes.txt"
    summary_path = output_dir / "prelabel_summary.json"

    protected_labels: Dict[Path, Dict[str, object]] = {}
    if not overwrite:
        existing_conflicts: List[Path] = []
        for path in (classes_path, summary_path):
            if path.exists():
                existing_conflicts.append(path)
        for img_path in images:
            lbl = labels_dir / f"{img_path.stem}.txt"
            if lbl.exists():
                existing_conflicts.append(lbl)
            if save_previews:
                prev = previews_dir / img_path.name
                if prev.exists():
                    existing_conflicts.append(prev)
        if existing_conflicts:
            raise FileExistsError(
                f"Output already exists (e.g. {existing_conflicts[0]}). Pass --overwrite to replace."
            )
    else:
        managed_labels, managed_previews = _load_managed_outputs(summary_path, output_dir)
        unmanaged_conflicts: List[Path] = []
        for img_path in images:
            lbl = labels_dir / f"{img_path.stem}.txt"
            if lbl.exists():
                resolved_lbl = lbl.resolve()
                if resolved_lbl not in managed_labels:
                    unmanaged_conflicts.append(lbl)
                else:
                    recorded_hash, prev_entry = managed_labels[resolved_lbl]
                    if recorded_hash is None or _sha256_file(lbl) != recorded_hash:
                        protected_labels[resolved_lbl] = prev_entry
            if save_previews:
                prev = previews_dir / img_path.name
                if prev.exists() and prev.resolve() not in managed_previews:
                    unmanaged_conflicts.append(prev)
        if unmanaged_conflicts:
            raise FileExistsError(
                f"Refusing to overwrite file not listed in {summary_path.name}: "
                f"{unmanaged_conflicts[0]}"
            )

    names_map = _extract_names_map(model)
    labels_dir.mkdir(parents=True, exist_ok=True)
    if save_previews:
        previews_dir.mkdir(parents=True, exist_ok=True)

    ordered_ids = sorted(names_map.keys())
    classes_path.write_text(
        "\n".join(names_map[i] for i in ordered_ids) + ("\n" if ordered_ids else ""),
        encoding="utf-8",
    )

    total_by_class: Counter[str] = Counter()
    empty_images = 0
    kept_labels = 0
    per_image: List[Dict[str, object]] = []

    for img_path in images:
        label_path = labels_dir / f"{img_path.stem}.txt"
        resolved_lbl = label_path.resolve()
        if resolved_lbl in protected_labels:
            prev_entry = dict(protected_labels[resolved_lbl])
            prev_counts = prev_entry.get("counts")
            if isinstance(prev_counts, dict):
                for cls_name, cnt in prev_counts.items():
                    total_by_class[str(cls_name)] += int(cnt)
            if int(prev_entry.get("total", 0)) == 0:
                empty_images += 1
            per_image.append(prev_entry)
            kept_labels += 1
            continue

        image = cv2.imread(str(img_path))
        if image is None:
            raise ValueError(f"Could not read image: {img_path}")
        height, width = image.shape[:2]

        results = model.predict(  # type: ignore[attr-defined]
            source=image,
            imgsz=imgsz,
            conf=conf,
            device=device,
            verbose=False,
        )
        lines: List[str] = []
        drawn_boxes: List[Tuple[int, float, float, float, float, float]] = []
        img_counts: Counter[str] = Counter()

        if results:
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                xyxy_arr = boxes.xyxy.cpu().numpy()
                confs_arr = boxes.conf.cpu().numpy()
                clss_arr = boxes.cls.cpu().numpy()
                for (x1, y1, x2, y2), score, raw_cls in zip(xyxy_arr, confs_arr, clss_arr):
                    cls_id = int(raw_cls)
                    if cls_id not in names_map:
                        continue
                    lines.append(
                        xyxy_to_yolo_line(cls_id, float(x1), float(y1), float(x2), float(y2), width, height)
                    )
                    drawn_boxes.append((cls_id, float(x1), float(y1), float(x2), float(y2), float(score)))
                    name = names_map[cls_id]
                    img_counts[name] += 1
                    total_by_class[name] += 1

        if not lines:
            empty_images += 1

        label_path.write_text(
            "\n".join(lines) + ("\n" if lines else ""),
            encoding="utf-8",
        )
        label_hash = _sha256_file(label_path)
        if save_previews:
            preview = _draw_preview(image, drawn_boxes, names_map)
            cv2.imwrite(str(previews_dir / img_path.name), preview)

        entry: Dict[str, object] = {
            "image": img_path.name,
            "label": str(label_path.relative_to(output_dir)),
            "label_sha256": label_hash,
            "counts": dict(sorted(img_counts.items())),
            "total": len(lines),
        }
        if save_previews:
            entry["preview"] = str((previews_dir / img_path.name).relative_to(output_dir))
        per_image.append(entry)

    if overwrite:
        print(f"Kept {kept_labels} changed label(s) (not overwritten).")

    summary: Dict[str, object] = {
        "images": len(images),
        "empty_images": empty_images,
        "kept_labels": kept_labels,
        "classes": [names_map[i] for i in ordered_ids],
        "counts_by_class": dict(sorted(total_by_class.items())),
        "per_image": per_image,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run(args: argparse.Namespace) -> Dict[str, object]:
    cfg = load_config(args.config)
    model_path = Path(args.model) if args.model else Path(cfg["lids"]["model"])
    if not model_path.is_file():
        raise ModelMissing(f"Counting model not trained: {model_path}")

    images = collect_images(Path(args.images))
    _check_unique_stems(images)
    imgsz = int(args.imgsz) if args.imgsz is not None else int(cfg["lids"]["image_size"])
    conf = float(args.conf) if args.conf is not None else float(cfg["lids"]["min_confidence"])
    if imgsz <= 0:
        raise ValueError("--imgsz must be positive")
    if not 0.0 < conf <= 1.0:
        raise ValueError("--conf must be between 0 and 1")

    device = choose_device(args.device)
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    summary = prelabel_images(
        images=images,
        output_dir=Path(args.output),
        model=model,
        imgsz=imgsz,
        conf=conf,
        device=device,
        save_previews=args.save_previews,
        overwrite=args.overwrite,
    )
    print(f"Pre-labeled {summary['images']} image(s) -> {args.output}")
    print(f"Counts by class: {summary['counts_by_class']}")
    print(f"Empty images (0 detections): {summary['empty_images']}")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Use a trained lid model to pre-label new frames in YOLO format for human review.",
    )
    parser.add_argument("images", help="Image file or directory of images to pre-label.")
    parser.add_argument(
        "--output",
        default="data/prelabeled",
        help="Output directory for labels/, classes.txt, and summary (default: data/prelabeled).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Path to YOLO model weights (default: lids.model from config.yaml).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=None,
        help="Inference image size (default: lids.image_size from config.yaml).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help="Minimum confidence threshold (default: lids.min_confidence from config.yaml).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Device: auto, mps, 0/cuda, or cpu (default: auto).",
    )
    parser.add_argument(
        "--save-previews",
        action="store_true",
        help="Also save annotated preview images in output/previews/.",
    )
    parser.add_argument("--config", default=None, help="Optional path to config.yaml.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing label files and summary.",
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
