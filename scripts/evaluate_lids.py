"""Evaluate lid counting at the box level: right, wrong, Amber, and false-Green counts.

Usage:
    python scripts/evaluate_lids.py --ground-truth data/eval/boxes.csv --output reports/eval.json
    python scripts/evaluate_lids.py --dataset data/dataset/data.yaml --run-val
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "backend"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from capqc.config import load_config
from capqc.contracts import CountResult, Frame, ModelMissing, Status
from capqc.lid_counter import LidCounter

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


@dataclass(frozen=True)
class EvalRecord:
    path: Path
    expected_count: int
    expected_status: Status
    notes: str = ""


def _parse_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in ("1", "true", "yes", "y")


def infer_expected_status(
    expected_count: int,
    box_quantity: int,
    has_hidden: bool = False,
    has_extra: bool = False,
    has_hole: bool = False,
) -> Status:
    if has_hole or has_extra or expected_count > box_quantity:
        return Status.RED
    if has_hidden:
        return Status.AMBER
    if expected_count == box_quantity:
        return Status.GREEN
    return Status.RED


def load_ground_truth_file(manifest_path: Path, box_quantity: int) -> List[EvalRecord]:
    """Load box-level evaluation records from a CSV or JSON file."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Ground truth file not found: {manifest_path}")

    base_dir = manifest_path.resolve().parent
    raw_rows: List[Dict[str, object]]
    if manifest_path.suffix.lower() == ".json":
        loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, list):
            raise ValueError(f"Expected a JSON list in {manifest_path}")
        raw_rows = loaded
    else:
        with manifest_path.open("r", encoding="utf-8", newline="") as handle:
            raw_rows = list(csv.DictReader(handle))

    if not raw_rows:
        raise ValueError(f"No evaluation records found in {manifest_path}")

    records: List[EvalRecord] = []
    for row in raw_rows:
        raw_path = Path(str(row["path"]))
        resolved = raw_path if raw_path.is_absolute() else (base_dir / raw_path)
        exp_count = int(row["expected_count"])
        raw_status = str(row.get("expected_status") or "").strip().upper()
        if raw_status:
            exp_status = Status(raw_status)
        else:
            exp_status = infer_expected_status(
                expected_count=exp_count,
                box_quantity=box_quantity,
                has_hidden=_parse_bool(row.get("has_hidden")),
                has_extra=_parse_bool(row.get("has_extra")),
                has_hole=_parse_bool(row.get("has_hole")),
            )
        records.append(
            EvalRecord(
                path=resolved,
                expected_count=exp_count,
                expected_status=exp_status,
                notes=str(row.get("notes") or ""),
            )
        )
    return records


def load_records_from_dataset(data_yaml: Path, split: str, box_quantity: int) -> List[EvalRecord]:
    """Build evaluation records from a YOLO dataset split (counts lid/empty_slot labels)."""
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or split not in data:
        raise ValueError(f"Dataset YAML {data_yaml} does not define split '{split}'")

    root_dir = Path(data.get("path") or data_yaml.parent)
    if not root_dir.is_absolute():
        root_dir = (data_yaml.parent / root_dir).resolve()
    images_dir = Path(data[split])
    if not images_dir.is_absolute():
        images_dir = root_dir / images_dir
    labels_dir = root_dir / "labels" / images_dir.name

    raw_names = data.get("names", {})
    if isinstance(raw_names, dict):
        names_map = {int(k): str(v) for k, v in raw_names.items()}
    else:
        names_map = {i: str(v) for i, v in enumerate(raw_names)}
    id_to_name = names_map

    records: List[EvalRecord] = []
    skipped_unlabeled = 0
    for img_path in sorted(images_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in {
            ".jpg",
            ".jpeg",
            ".png",
            ".bmp",
            ".webp",
        }:
            continue
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.is_file():
            skipped_unlabeled += 1
            continue
        lid_count = 0
        hole_count = 0
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if not parts:
                continue
            name = id_to_name.get(int(parts[0]))
            if name == "lid":
                lid_count += 1
            elif name == "empty_slot":
                hole_count += 1
        exp_status = infer_expected_status(
            expected_count=lid_count,
            box_quantity=box_quantity,
            has_hole=(hole_count > 0),
        )
        records.append(
            EvalRecord(
                path=img_path,
                expected_count=lid_count,
                expected_status=exp_status,
                notes=f"gt_holes={hole_count}",
            )
        )
    if skipped_unlabeled > 0:
        print(f"Left out {skipped_unlabeled} image(s) without label files.")
    if not records:
        if skipped_unlabeled > 0:
            raise ValueError(
                f"No labeled images left to evaluate in dataset split '{split}': {images_dir} "
                f"({skipped_unlabeled} image(s) left out without label files)"
            )
        raise ValueError(f"No images found in dataset split '{split}': {images_dir}")
    return records


def _run_counter_on_path(counter: LidCounter, path: Path, frames_needed: int) -> Optional[CountResult]:
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation input not found: {path}")
    counter.reset()
    last_result: Optional[CountResult] = None

    if path.suffix.lower() in VIDEO_EXTS:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {path}")
        idx = 0
        try:
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                res = counter.update(Frame(image=image, index=idx, timestamp=float(idx) * 0.033))
                if res is not None:
                    last_result = res
                idx += 1
        finally:
            cap.release()
        return last_result

    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    for i in range(frames_needed):
        res = counter.update(Frame(image=image, index=i, timestamp=float(i) * 0.033))
        if res is not None:
            last_result = res
    return last_result


def classify_outcome(record: EvalRecord, result: Optional[CountResult]) -> str:
    """Return 'right', 'amber', or 'wrong' for one evaluated box."""
    if result is None:
        return "amber"
    if result.status is Status.AMBER:
        return "right" if record.expected_status is Status.AMBER else "amber"
    if result.status is record.expected_status and result.count == record.expected_count:
        return "right"
    return "wrong"


def evaluate_records(
    records: Sequence[EvalRecord],
    counter_factory: Callable[[], LidCounter],
    frames_needed: int,
) -> Dict[str, object]:
    """Run the counter over every record and summarize right, amber, wrong, and false_green."""
    counter = counter_factory()
    right = 0
    amber = 0
    wrong = 0
    false_green = 0
    items: List[Dict[str, object]] = []

    for rec in records:
        result = _run_counter_on_path(counter, rec.path, frames_needed=frames_needed)
        outcome = classify_outcome(rec, result)
        pred_status = result.status.value if result is not None else "NONE"
        pred_count = result.count if result is not None else None
        reason = result.reason if result is not None else "No result produced"

        if outcome == "right":
            right += 1
        elif outcome == "amber":
            amber += 1
        else:
            wrong += 1
            if result is not None and result.status is Status.GREEN:
                false_green += 1

        items.append(
            {
                "path": str(rec.path),
                "expected_count": rec.expected_count,
                "expected_status": rec.expected_status.value,
                "predicted_count": pred_count,
                "predicted_status": pred_status,
                "outcome": outcome,
                "reason": reason,
                "notes": rec.notes,
            }
        )

    return {
        "total": len(records),
        "right": right,
        "amber": amber,
        "wrong": wrong,
        "false_green": false_green,
        "items": items,
    }


def _maybe_run_val(model_path: Path, data_yaml: Path, imgsz: int) -> Dict[str, float]:
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    metrics = model.val(data=str(data_yaml.resolve()), imgsz=imgsz, verbose=False)
    box = getattr(metrics, "box", None)
    return {
        "map50": float(getattr(box, "map50", 0.0)) if box is not None else 0.0,
        "map50_95": float(getattr(box, "map", 0.0)) if box is not None else 0.0,
    }


def run(args: argparse.Namespace) -> Dict[str, object]:
    if not args.ground_truth and not args.dataset:
        raise ValueError("Provide either --ground-truth <csv/json> or --dataset <data.yaml>.")
    if args.ground_truth and args.dataset:
        raise ValueError("Use only one of --ground-truth or --dataset.")

    cfg = load_config(args.config)
    if args.model:
        cfg["lids"]["model"] = str(Path(args.model).resolve())
    model_path = Path(cfg["lids"]["model"])
    if not model_path.is_file():
        raise ModelMissing(f"Counting model not trained: {model_path}")

    output_path = Path(args.output) if args.output else None
    if output_path is not None and output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Output report already exists: {output_path}. Pass --overwrite to replace it."
        )

    box_qty = int(args.sample) if args.sample is not None else int(cfg["box"]["quantity"])
    if args.ground_truth:
        records = load_ground_truth_file(Path(args.ground_truth), box_quantity=box_qty)
    else:
        records = load_records_from_dataset(Path(args.dataset), split=args.split, box_quantity=box_qty)

    sample = args.sample
    report = evaluate_records(
        records=records,
        counter_factory=lambda: LidCounter(cfg, sample=sample),
        frames_needed=int(cfg["lids"]["frames"]),
    )

    if args.run_val and args.dataset:
        report["yolo_val"] = _maybe_run_val(
            model_path=model_path,
            data_yaml=Path(args.dataset),
            imgsz=int(cfg["lids"]["image_size"]),
        )

    print(
        f"Evaluated {report['total']} box(es): "
        f"right={report['right']}, amber={report['amber']}, "
        f"wrong={report['wrong']}, false_green={report['false_green']}"
    )
    if "yolo_val" in report:
        val_info = report["yolo_val"]
        print(f"YOLO val: mAP50={val_info['map50']:.4f}, mAP50-95={val_info['map50_95']:.4f}")  # type: ignore[index]

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Saved report: {output_path}")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate lid counting by box-level outcomes (right, amber, wrong, false green).",
    )
    parser.add_argument(
        "--ground-truth",
        default=None,
        help="CSV or JSON file with path, expected_count, and optional expected_status/has_hidden/has_extra.",
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="YOLO data.yaml to evaluate on a dataset split (default split: test).",
    )
    parser.add_argument(
        "--split",
        default="test",
        help="Dataset split name when using --dataset (default: test).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Path to YOLO model weights (default: lids.model from config.yaml).",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Evaluate in sample mode with this expected lid count (default: full 50-box grid).",
    )
    parser.add_argument(
        "--run-val",
        action="store_true",
        help="Also run Ultralytics model.val() and include mAP metrics when --dataset is used.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to write a JSON report.",
    )
    parser.add_argument("--config", default=None, help="Optional path to config.yaml.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing output report.",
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
