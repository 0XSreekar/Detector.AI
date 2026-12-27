"""Train YOLO26s on labeled lid / empty_slot frames and copy best weights to models/lids.pt.

Usage:
    python scripts/train_lids.py --data data/dataset/data.yaml
    python scripts/train_lids.py --data data/dataset/data.yaml --device mps --epochs 80 --overwrite
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "backend"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from capqc.config import load_config


def choose_device(requested: str) -> str:
    """Resolve 'auto' to CUDA, then MPS, then CPU."""
    if requested != "auto":
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            return "0"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def build_train_kwargs(
    data_yaml: Path,
    imgsz: int,
    epochs: int,
    batch: int,
    patience: int,
    device: str,
    project: Path,
    name: str,
    seed: int,
    overwrite: bool,
) -> Dict[str, Any]:
    """Build Ultralytics training args with minimal colour jitter and no artificial holes."""
    return {
        "data": str(data_yaml.resolve()),
        "imgsz": imgsz,
        "epochs": epochs,
        "batch": batch,
        "patience": patience,
        "device": device,
        "project": str(project.resolve()),
        "name": name,
        "seed": seed,
        "exist_ok": overwrite,
        # Avoid strong colour changes (lid/wire/cloth cues) and synthetic mixing.
        "hsv_h": 0.0,
        "hsv_s": 0.1,
        "hsv_v": 0.15,
        "mosaic": 0.0,
        "mixup": 0.0,
        "copy_paste": 0.0,
        # Mild geometry variation only.
        "degrees": 10.0,
        "translate": 0.05,
        "scale": 0.15,
        "fliplr": 0.5,
        "flipud": 0.5,
    }


def _check_data_yaml(data_yaml: Path) -> Dict[str, Any]:
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")
    loaded = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Invalid dataset YAML: {data_yaml}")
    for key in ("train", "val", "names"):
        if key not in loaded:
            raise ValueError(f"Dataset YAML missing required key '{key}': {data_yaml}")
    return loaded


def run(args: argparse.Namespace) -> Path:
    cfg = load_config(args.config)
    data_yaml = Path(args.data)
    data_cfg = _check_data_yaml(data_yaml)

    output_path = Path(args.output) if args.output else Path(cfg["lids"]["model"])
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Output model already exists: {output_path}. Pass --overwrite to replace it."
        )

    imgsz = int(args.imgsz) if args.imgsz is not None else int(cfg["lids"]["image_size"])
    if imgsz <= 0 or args.epochs <= 0 or args.batch <= 0 or args.patience < 0:
        raise ValueError("--imgsz, --epochs, and --batch must be positive; --patience must be >= 0.")

    device = choose_device(args.device)
    train_kwargs = build_train_kwargs(
        data_yaml=data_yaml,
        imgsz=imgsz,
        epochs=args.epochs,
        batch=args.batch,
        patience=args.patience,
        device=device,
        project=Path(args.project),
        name=args.name,
        seed=args.seed,
        overwrite=args.overwrite,
    )

    print(f"Training {args.weights} on device='{device}' at imgsz={imgsz}")
    print(f"Classes: {data_cfg['names']}")
    print(f"Output model: {output_path}")

    from ultralytics import YOLO

    model = YOLO(args.weights)
    results = model.train(**train_kwargs)

    save_dir = getattr(getattr(model, "trainer", None), "save_dir", None)
    if save_dir is None:
        save_dir = getattr(results, "save_dir", None)
    if save_dir is None:
        save_dir = Path(args.project) / args.name

    best_pt = Path(save_dir) / "weights" / "best.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(f"Training finished, but best weights were not found: {best_pt}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, output_path)
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Copied best weights ({size_mb:.1f} MB): {best_pt} -> {output_path}")
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train YOLO26s for lid (and empty_slot) detection and copy best.pt to models/lids.pt.",
    )
    parser.add_argument(
        "--data",
        default="data/dataset/data.yaml",
        help="Path to YOLO data.yaml (default: data/dataset/data.yaml).",
    )
    parser.add_argument(
        "--weights",
        default="yolo26s.pt",
        help="Base YOLO weights to start from (default: yolo26s.pt).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=None,
        help="Training image size (default: lids.image_size from config.yaml).",
    )
    parser.add_argument("--epochs", type=int, default=80, help="Number of training epochs (default: 80).")
    parser.add_argument("--batch", type=int, default=8, help="Batch size (default: 8).")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience (default: 20).")
    parser.add_argument(
        "--device",
        default="auto",
        help="Device: auto, mps, 0/cuda, or cpu (default: auto).",
    )
    parser.add_argument(
        "--project",
        default="runs/lids",
        help="Directory for Ultralytics training runs (default: runs/lids).",
    )
    parser.add_argument(
        "--name",
        default="train",
        help="Run name inside --project (default: train).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Where to copy best.pt (default: lids.model from config.yaml).",
    )
    parser.add_argument("--config", default=None, help="Optional path to config.yaml.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing an existing output model file and run directory.",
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
