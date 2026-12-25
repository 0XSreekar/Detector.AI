"""Fast unit tests for scripts/draw_boxes.py."""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = ROOT / "scripts" / "draw_boxes.py"


def _load_draw_boxes() -> ModuleType:
    spec = importlib.util.spec_from_file_location("capqc_script_draw_boxes", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _assert_boxes_inside(img: np.ndarray, labels: list[tuple[str, float, float, float, float]]) -> None:
    h, w = img.shape[:2]
    assert img.dtype == np.uint8
    assert img.ndim == 3 and img.shape[2] == 3
    assert max(w, h) == 1280
    for cls_name, cx, cy, bw, bh in labels:
        assert cls_name in ("lid", "empty_slot")
        assert bw > 0.0 and bh > 0.0
        assert cx - bw * 0.5 >= -1e-6
        assert cy - bh * 0.5 >= -1e-6
        assert cx + bw * 0.5 <= w + 1e-6
        assert cy + bh * 0.5 <= h + 1e-6


def test_same_seed_gives_same_image_and_labels() -> None:
    mod = _load_draw_boxes()
    img1, lbl1 = mod.draw_box(np.random.default_rng(123), kind="full", occlude=False)
    img2, lbl2 = mod.draw_box(np.random.default_rng(123), kind="full", occlude=False)
    assert np.array_equal(img1, img2)
    assert lbl1 == lbl2


def test_full_has_40_to_50_lids_when_uncovered() -> None:
    mod = _load_draw_boxes()
    for seed in (1, 11, 23):
        img, labels = mod.draw_box(np.random.default_rng(seed), kind="full", occlude=False)
        _assert_boxes_inside(img, labels)
        assert all(lbl[0] == "lid" for lbl in labels)
        assert 40 <= len(labels) <= 50


def test_missing_has_at_most_50_and_at_least_one_empty_slot() -> None:
    mod = _load_draw_boxes()
    for seed in (2, 17, 31, 45):
        img, labels = mod.draw_box(np.random.default_rng(seed), kind="missing")
        _assert_boxes_inside(img, labels)
        n_empty = sum(1 for lbl in labels if lbl[0] == "empty_slot")
        assert n_empty >= 1
        assert len(labels) <= 50


def test_sparse_has_no_empty_slot() -> None:
    mod = _load_draw_boxes()
    for seed in (5, 19, 37):
        img, labels = mod.draw_box(np.random.default_rng(seed), kind="sparse")
        _assert_boxes_inside(img, labels)
        assert 1 <= len(labels) <= 8
        assert all(lbl[0] == "lid" for lbl in labels)


def test_empty_and_negative_have_no_labels() -> None:
    mod = _load_draw_boxes()
    for kind in ("empty", "negative"):
        img, labels = mod.draw_box(np.random.default_rng(9), kind=kind)
        _assert_boxes_inside(img, labels)
        assert labels == []


def test_dataset_layout_refuse_non_empty_and_safe_overwrite(tmp_path: Path) -> None:
    mod = _load_draw_boxes()
    out_dir = tmp_path / "drawn out"

    args = mod.build_parser().parse_args(
        ["--output", str(out_dir), "--count", "6", "--val", "0.2", "--seed", "7", "--workers", "1"]
    )
    summary = mod.run(args)
    assert summary["train"] + summary["val"] == 6
    assert summary["val"] >= 1

    data_yaml = out_dir / "data.yaml"
    assert data_yaml.is_file()
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    assert cfg["path"] == str(out_dir.resolve())
    assert cfg["train"] == "images/train"
    assert cfg["val"] == "images/val"
    assert cfg["names"] == {0: "lid", 1: "empty_slot"}

    total_imgs = 0
    for split in ("train", "val"):
        imgs = sorted((out_dir / "images" / split).glob("*.jpg"))
        lbls = sorted((out_dir / "labels" / split).glob("*.txt"))
        assert len(imgs) == len(lbls) == summary[split]
        assert {p.stem for p in imgs} == {p.stem for p in lbls}
        for lbl_path in lbls:
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                assert len(parts) == 5
                assert int(parts[0]) in (0, 1)
                vals = [float(x) for x in parts[1:]]
                assert all(0.0 <= v <= 1.0 for v in vals)
                assert vals[2] > 0.0 and vals[3] > 0.0
        total_imgs += len(imgs)
    assert total_imgs == 6

    # Refuse non-empty output directory without --overwrite.
    with pytest.raises(FileExistsError):
        mod.run(args)

    # With --overwrite, keep unrelated files and remove only script-made files.
    keep_file = out_dir / "keep_me.txt"
    keep_file.write_text("do not delete", encoding="utf-8")
    keep_in_train = out_dir / "images" / "train" / "custom.jpg"
    keep_in_train.write_bytes(b"user")

    overwrite_args = mod.build_parser().parse_args(
        ["--output", str(out_dir), "--count", "4", "--val", "0.25", "--seed", "7", "--workers", "1", "--overwrite"]
    )
    summary2 = mod.run(overwrite_args)
    assert summary2["train"] + summary2["val"] == 4
    assert keep_file.read_text(encoding="utf-8") == "do not delete"
    assert keep_in_train.read_bytes() == b"user"
    drawn_imgs = list((out_dir / "images").rglob("drawn_*.jpg"))
    drawn_lbls = list((out_dir / "labels").rglob("drawn_*.txt"))
    assert len(drawn_imgs) == 4
    assert len(drawn_lbls) == 4


def test_unknown_kind_and_invalid_args() -> None:
    mod = _load_draw_boxes()
    with pytest.raises(ValueError, match="Unknown kind"):
        mod.draw_box(np.random.default_rng(1), kind="bogus")
    with pytest.raises(ValueError, match="--count"):
        mod.run(mod.build_parser().parse_args(["--output", "/tmp/unused", "--count", "0"]))
    with pytest.raises(ValueError, match="--val"):
        mod.run(mod.build_parser().parse_args(["--output", "/tmp/unused", "--val", "1.0"]))
    with pytest.raises(ValueError, match="--workers"):
        mod.run(mod.build_parser().parse_args(["--output", "/tmp/unused", "--workers", "0"]))


def test_draw_boxes_imports_only_allowed_packages() -> None:
    tree = ast.parse(SCRIPT_PATH.read_text(encoding="utf-8"))
    forbidden = {"yaml", "torch", "ultralytics", "capqc", "PIL", "scipy"}
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split(".")[0])
    assert not (found & forbidden), f"Unexpected imports: {sorted(found & forbidden)}"
