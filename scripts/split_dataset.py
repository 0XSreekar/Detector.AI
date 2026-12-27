"""Split a YOLO dataset by video (never by frame) into train, val, and test sets.

Usage:
    python scripts/split_dataset.py data/labeled --output data/dataset
    python scripts/split_dataset.py data/labeled --output data/dataset --test-videos box_03_count5 box_07_count3 box_14_count0
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "backend"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_LS_UUID_PREFIX = re.compile(r"^[0-9a-fA-F]{8}-(?=.+)")
_DEFAULT_FRAME_SUFFIXES = (
    re.compile(r"_f\d+$", re.IGNORECASE),
    re.compile(r"_frame_?\d+$", re.IGNORECASE),
    re.compile(r"_\d{4,}$"),
)


def infer_video_id(
    image_path: Path,
    manifest_map: Optional[Dict[str, str]] = None,
    group_regex: Optional[re.Pattern[str]] = None,
) -> str:
    """Recover the source video ID for an image filename."""
    if manifest_map:
        if image_path.name in manifest_map:
            return manifest_map[image_path.name]
        stripped_name = _LS_UUID_PREFIX.sub("", image_path.name)
        if stripped_name in manifest_map:
            return manifest_map[stripped_name]

    stem = _LS_UUID_PREFIX.sub("", image_path.stem)
    if group_regex is not None:
        match = group_regex.search(stem)
        if match:
            return match.group(1) if match.groups() else match.group(0)
        return stem

    for pattern in _DEFAULT_FRAME_SUFFIXES:
        new_stem = pattern.sub("", stem)
        if new_stem != stem and new_stem:
            return new_stem
    return stem


def _load_manifest(manifest_path: Optional[Path]) -> Dict[str, str]:
    if manifest_path is None or not manifest_path.is_file():
        return {}
    mapping: Dict[str, str] = {}
    with manifest_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            filename = (row.get("filename") or "").strip()
            video = (row.get("video") or "").strip()
            if filename and video:
                mapping[filename] = video
    return mapping


def _discover_pairs(input_dir: Path) -> List[Tuple[Path, Optional[Path]]]:
    """Find (image_path, label_path_or_None) pairs inside a YOLO export folder."""
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {input_dir}")

    images_root = input_dir / "images"
    labels_root = input_dir / "labels"

    image_files: List[Path] = []
    if images_root.is_dir():
        image_files = sorted(
            p
            for p in images_root.rglob("*")
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTENSIONS
        )
    else:
        image_files = sorted(
            p
            for p in input_dir.rglob("*")
            if p.is_file()
            and not p.name.startswith(".")
            and p.suffix.lower() in IMAGE_EXTENSIONS
        )

    if not image_files:
        raise RuntimeError(f"No images found in: {input_dir}")

    label_by_rel: Dict[str, Path] = {}
    label_by_stem: Dict[str, List[Path]] = defaultdict(list)
    search_labels = labels_root if labels_root.is_dir() else input_dir
    for txt in sorted(search_labels.rglob("*.txt")):
        if txt.name.lower() in {"classes.txt", "readme.txt"} or txt.name.startswith("."):
            continue
        rel_key = str(txt.relative_to(search_labels).with_suffix(""))
        label_by_rel[rel_key] = txt
        label_by_stem[txt.stem].append(txt)

    pairs: List[Tuple[Path, Optional[Path]]] = []
    search_images = images_root if images_root.is_dir() else input_dir
    for img in image_files:
        rel_key = str(img.relative_to(search_images).with_suffix(""))
        label = label_by_rel.get(rel_key)
        if label is None:
            same_dir = img.with_suffix(".txt")
            if same_dir.is_file() and same_dir.name.lower() not in {"classes.txt", "readme.txt"}:
                label = same_dir
        if label is None:
            stem_matches = label_by_stem.get(img.stem, [])
            if len(stem_matches) == 1:
                label = stem_matches[0]
        pairs.append((img, label))
    return pairs


def _resolve_class_names(
    input_dir: Path,
    pairs: Sequence[Tuple[Path, Optional[Path]]],
    explicit_classes: Optional[Sequence[str]],
) -> List[str]:
    if explicit_classes:
        return list(explicit_classes)

    for yaml_name in ("data.yaml", "dataset.yaml"):
        candidate = input_dir / yaml_name
        if candidate.is_file():
            loaded = yaml.safe_load(candidate.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and "names" in loaded:
                names = loaded["names"]
                if isinstance(names, dict):
                    return [str(names[k]) for k in sorted(names, key=lambda x: int(x))]
                if isinstance(names, list):
                    return [str(n) for n in names]

    classes_txt = input_dir / "classes.txt"
    if classes_txt.is_file():
        lines = [
            line.strip()
            for line in classes_txt.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if lines:
            return lines

    seen_ids: Set[int] = set()
    for _, label in pairs:
        if label is None:
            continue
        for line in label.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if parts:
                seen_ids.add(int(parts[0]))

    if not seen_ids or seen_ids <= {0}:
        print("Warning: no classes.txt or data.yaml found; assuming class 0 = 'lid'. Pass --classes to override.")
        return ["lid"]
    if seen_ids <= {0, 1}:
        print("Warning: no classes.txt or data.yaml found; assuming classes 0='lid', 1='empty_slot'. Pass --classes to override.")
        return ["lid", "empty_slot"]
    raise ValueError(
        f"Found class IDs {sorted(seen_ids)} without classes.txt or data.yaml. Pass --classes explicitly."
    )


def split_video_ids(
    video_ids: Sequence[str],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    pinned_test: Sequence[str] = (),
) -> Dict[str, List[str]]:
    """Assign each video ID to exactly one of train, val, or test."""
    unique = sorted(set(video_ids))
    if len(unique) < 2:
        raise ValueError(
            f"Need at least 2 distinct videos to split without leaking frames (found {len(unique)})."
        )
    if train_ratio <= 0 or val_ratio < 0 or test_ratio < 0:
        raise ValueError("Ratios must be non-negative, with --train > 0.")
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0 (got {train_ratio} + {val_ratio} + {test_ratio} = {total_ratio:.4f})."
        )

    pinned_set = set(pinned_test)
    unknown_pinned = sorted(pinned_set - set(unique))
    if unknown_pinned:
        raise ValueError(f"--test-videos not found in dataset: {unknown_pinned}")

    test_videos = sorted(pinned_set)
    remaining = [vid for vid in unique if vid not in pinned_set]

    rng = random.Random(seed)
    rng.shuffle(remaining)

    n_total = len(unique)
    if pinned_set:
        if len(remaining) < 2 and val_ratio > 0:
            raise ValueError(
                "Need at least 2 non-test videos to form both train and val splits."
            )
        non_test_ratio = train_ratio + val_ratio
        n_val = max(1, round(len(remaining) * (val_ratio / non_test_ratio))) if val_ratio > 0 else 0
        n_val = min(n_val, len(remaining) - 1)
        val_videos = sorted(remaining[:n_val])
        train_videos = sorted(remaining[n_val:])
    else:
        n_test = round(n_total * test_ratio) if test_ratio > 0 else 0
        n_val = round(n_total * val_ratio) if val_ratio > 0 else 0

        if test_ratio > 0 and n_total >= 3:
            n_test = max(1, n_test)
        if val_ratio > 0 and n_total >= 2:
            n_val = max(1, n_val)
        while n_test + n_val >= n_total:
            if n_test > 1:
                n_test -= 1
            elif n_val > 1:
                n_val -= 1
            elif n_test > 0:
                n_test -= 1
            else:
                n_val -= 1

        test_videos = sorted(remaining[:n_test])
        val_videos = sorted(remaining[n_test : n_test + n_val])
        train_videos = sorted(remaining[n_test + n_val :])

    assert not (set(train_videos) & set(val_videos))
    assert not (set(train_videos) & set(test_videos))
    assert not (set(val_videos) & set(test_videos))

    if not test_videos and test_ratio > 0:
        print("Warning: test split is empty because only 2 videos are available.")

    return {"train": train_videos, "val": val_videos, "test": test_videos}


def _copy_split(
    pairs_by_video: Dict[str, List[Tuple[Path, Optional[Path]]]],
    split_videos: Dict[str, List[str]],
    output_dir: Path,
) -> Tuple[Dict[str, int], int]:
    counts: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
    missing_labels = 0
    seen_dest_names: Dict[str, Set[str]] = {"train": set(), "val": set(), "test": set()}

    for split_name, videos in split_videos.items():
        if not videos:
            continue
        img_dir = output_dir / "images" / split_name
        lbl_dir = output_dir / "labels" / split_name
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for vid in videos:
            for img_path, lbl_path in pairs_by_video[vid]:
                dest_name = img_path.name
                if dest_name in seen_dest_names[split_name]:
                    raise FileExistsError(
                        f"Duplicate image filename inside split '{split_name}': {dest_name}"
                    )
                seen_dest_names[split_name].add(dest_name)
                shutil.copy2(img_path, img_dir / dest_name)

                dest_lbl = lbl_dir / f"{img_path.stem}.txt"
                if lbl_path is not None:
                    shutil.copy2(lbl_path, dest_lbl)
                else:
                    dest_lbl.write_text("", encoding="utf-8")
                    missing_labels += 1
                counts[split_name] += 1

    return counts, missing_labels


def _same_existing(a: Path, b: Path) -> bool:
    if not a.exists() or not b.exists():
        return False
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def _is_same_or_under(target: Path, base: Path) -> bool:
    """Return True if target equals or lies inside base, handling case-insensitivity and symlinks."""
    res_target = target.resolve()
    res_base = base.resolve()
    if res_target == res_base or res_target.is_relative_to(res_base):
        return True
    if not base.exists() and not res_base.exists():
        return False
    for candidate in (target, *target.parents, res_target, *res_target.parents):
        if _same_existing(candidate, base) or _same_existing(candidate, res_base):
            return True
    return False


def _validate_output_dir(input_dir: Path, output_dir: Path) -> None:
    """Refuse output directories that would collide with or delete input data."""
    if _is_same_or_under(output_dir, input_dir):
        raise ValueError(
            f"Output directory ({output_dir.resolve()}) must not be the same as or inside input directory ({input_dir.resolve()})"
        )
    if _is_same_or_under(input_dir, output_dir):
        raise ValueError(
            f"Output directory ({output_dir.resolve()}) must not contain input directory ({input_dir.resolve()})"
        )
    for sub_name in ("images", "labels"):
        sub_dir = input_dir / sub_name
        if not sub_dir.exists():
            continue
        if _is_same_or_under(output_dir, sub_dir):
            raise ValueError(
                f"Output directory ({output_dir.resolve()}) must not lie inside input {sub_name} folder ({sub_dir.resolve()})"
            )
        if _is_same_or_under(sub_dir, output_dir):
            raise ValueError(
                f"Output directory ({output_dir.resolve()}) must not be the same as or contain input {sub_name} folder ({sub_dir.resolve()})"
            )


def _validate_input_files_outside_output(
    pairs: Sequence[Tuple[Path, Optional[Path]]],
    output_dir: Path,
) -> None:
    """Refuse if any input image or label file (symlinks resolved) lies inside output_dir."""
    resolved_output = output_dir.resolve()
    for img_path, lbl_path in pairs:
        for src_path in (img_path, lbl_path):
            if src_path is None:
                continue
            resolved_src = src_path.resolve()
            if _is_same_or_under(resolved_src, resolved_output):
                raise ValueError(
                    f"Input file ({resolved_src}) lies inside output directory ({resolved_output})"
                )


def run(args: argparse.Namespace) -> dict:
    input_dir = Path(args.input)
    output_dir = Path(args.output)

    _validate_output_dir(input_dir, output_dir)

    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}. Pass --overwrite to replace the split."
        )

    pairs = _discover_pairs(input_dir)
    labeled_count = sum(1 for _, lbl in pairs if lbl is not None)
    if labeled_count == 0:
        raise RuntimeError(
            f"No label files found for any of the {len(pairs)} image(s) in: {input_dir}. "
            "Expected matching .txt YOLO label files in labels/ or alongside the images."
        )
    _validate_input_files_outside_output(pairs, output_dir)
    manifest_path = Path(args.manifest) if args.manifest else input_dir / "manifest.csv"
    manifest_map = _load_manifest(manifest_path)
    group_regex = re.compile(args.group_regex) if args.group_regex else None

    pairs_by_video: Dict[str, List[Tuple[Path, Optional[Path]]]] = defaultdict(list)
    for img_path, lbl_path in pairs:
        vid = infer_video_id(img_path, manifest_map=manifest_map, group_regex=group_regex)
        pairs_by_video[vid].append((img_path, lbl_path))

    class_names = _resolve_class_names(input_dir, pairs, args.classes)
    split_videos = split_video_ids(
        video_ids=list(pairs_by_video.keys()),
        train_ratio=args.train,
        val_ratio=args.val,
        test_ratio=args.test,
        seed=args.seed,
        pinned_test=args.test_videos,
    )

    if output_dir.exists() and args.overwrite:
        for managed_dir in ("images", "labels"):
            target = output_dir / managed_dir
            if target.exists():
                shutil.rmtree(target)
        for managed_file in ("data.yaml", "split_summary.json"):
            target = output_dir / managed_file
            if target.exists():
                target.unlink()
    output_dir.mkdir(parents=True, exist_ok=True)

    counts, missing_labels = _copy_split(pairs_by_video, split_videos, output_dir)

    data_cfg: dict = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
    }
    if split_videos["test"]:
        data_cfg["test"] = "images/test"
    data_cfg["names"] = {i: name for i, name in enumerate(class_names)}

    data_yaml_path = output_dir / "data.yaml"
    data_yaml_path.write_text(
        yaml.safe_dump(data_cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    summary = {
        "videos": split_videos,
        "image_counts": counts,
        "missing_label_files": missing_labels,
        "classes": class_names,
        "seed": args.seed,
    }
    (output_dir / "split_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(
        f"Split {len(pairs_by_video)} video(s): "
        f"train={len(split_videos['train'])} vids ({counts['train']} imgs), "
        f"val={len(split_videos['val'])} vids ({counts['val']} imgs), "
        f"test={len(split_videos['test'])} vids ({counts['test']} imgs)"
    )
    print(f"Classes: {data_cfg['names']}")
    if missing_labels:
        print(
            f"Warning: {missing_labels} image(s) had no .txt label file and were written with empty labels "
            "(background / 0 objects).",
            file=sys.stderr,
        )
    print(f"Wrote {data_yaml_path}")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Split a YOLO dataset by video ID into train, val, and test directories.",
    )
    parser.add_argument(
        "input",
        help="Folder containing labeled YOLO images and labels.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="data/dataset",
        help="Output dataset directory (default: data/dataset).",
    )
    parser.add_argument("--train", type=float, default=0.70, help="Train share of videos (default: 0.70).")
    parser.add_argument("--val", type=float, default=0.15, help="Val share of videos (default: 0.15).")
    parser.add_argument("--test", type=float, default=0.15, help="Test share of videos (default: 0.15).")
    parser.add_argument(
        "--test-videos",
        nargs="*",
        default=[],
        help="Video IDs pinned explicitly to the test split.",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=None,
        help="Class names in ID order (overrides classes.txt / data.yaml).",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Optional manifest.csv produced by extract_frames.py.",
    )
    parser.add_argument(
        "--group-regex",
        default=None,
        help="Optional regex applied to image stem to extract the video ID (group 1 or full match).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for video shuffling (default: 42).")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing split inside --output.",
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
