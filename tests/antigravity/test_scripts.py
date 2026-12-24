"""Unit tests for Goal 1 scripts (extract, split, train, demo)."""
from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import cv2
import numpy as np
import pytest
import yaml

from capqc.contracts import CountResult, Overlay, Status

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT / "scripts"


def _load_script(name: str) -> ModuleType:
    path = SCRIPTS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"capqc_script_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_synthetic_video(path: Path) -> Path:
    size = (320, 240)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        size,
    )
    if not writer.isOpened():
        path = path.with_suffix(".avi")
        writer = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter_fourcc(*"MJPG"),
            10.0,
            size,
        )
    assert writer.isOpened(), "OpenCV VideoWriter failed to open"

    for i in range(25):
        frame = np.full((size[1], size[0], 3), 25, dtype=np.uint8)
        x = 20 + (i % 5) * 55
        y = 40 + (i // 5) * 35
        cv2.rectangle(frame, (x, y), (x + 60, y + 60), (245, 245, 245), -1)
        cv2.rectangle(frame, (x + 12, y + 12), (x + 48, y + 48), (40, 40, 40), 3)
        cv2.circle(frame, (x + 30, y + 30), 10, (255, 255, 255), -1)
        if i % 5 == 4:
            # Blurry frame should score lower sharpness.
            frame = cv2.GaussianBlur(frame, (21, 21), 0)
        writer.write(frame)
    writer.release()
    return path


def test_extract_frames_and_overwrite_guard(tmp_path: Path) -> None:
    extract_frames = _load_script("extract_frames")
    video = _write_synthetic_video(tmp_path / "box_01_count5.mp4")
    out_dir = tmp_path / "frames"

    args = extract_frames.build_parser().parse_args(
        [
            str(video),
            "--output",
            str(out_dir),
            "--max-per-video",
            "4",
            "--stride",
            "2",
            "--min-sharpness",
            "20",
            "--diff-threshold",
            "2",
        ]
    )
    rows = extract_frames.run(args)
    assert len(rows) >= 1
    assert len(rows) <= 4
    assert (out_dir / "manifest.csv").is_file()
    for row in rows:
        assert row["video"] == video.stem
        assert row["filename"].startswith(f"{video.stem}_f")
        assert (out_dir / row["filename"]).is_file()

    with pytest.raises(FileExistsError):
        extract_frames.run(args)

    overwrite_args = extract_frames.build_parser().parse_args(
        [
            str(video),
            "--output",
            str(out_dir),
            "--max-per-video",
            "4",
            "--stride",
            "2",
            "--min-sharpness",
            "20",
            "--diff-threshold",
            "2",
            "--overwrite",
        ]
    )
    rows_again = extract_frames.run(overwrite_args)
    assert len(rows_again) == len(rows)


def _write_slow_moving_video(path: Path, num_frames: int = 45, fps: float = 15.0) -> Path:
    size = (320, 240)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        size,
    )
    if not writer.isOpened():
        path = path.with_suffix(".avi")
        writer = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter_fourcc(*"MJPG"),
            fps,
            size,
        )
    assert writer.isOpened(), "OpenCV VideoWriter failed to open"

    for i in range(num_frames):
        frame = np.full((size[1], size[0], 3), 20, dtype=np.uint8)
        x = 80 + i
        y = 100
        cv2.rectangle(frame, (x, y), (x + 36, y + 36), (240, 240, 240), -1)
        cv2.rectangle(frame, (x + 8, y + 8), (x + 28, y + 28), (20, 20, 20), -1)
        writer.write(frame)
    writer.release()
    return path


def test_extract_frames_relaxes_threshold_for_slowly_moving_videos(tmp_path: Path) -> None:
    extract_frames = _load_script("extract_frames")
    videos_dir = tmp_path / "videos"
    videos_dir.mkdir()
    for i in range(7):
        _write_slow_moving_video(videos_dir / f"box_{i:02d}_count5.mp4", num_frames=45, fps=15.0)

    out_dir = tmp_path / "frames"
    args = extract_frames.build_parser().parse_args(
        [
            str(videos_dir),
            "--output",
            str(out_dir),
            "--total",
            "40",
            "--stride",
            "5",
            "--min-sharpness",
            "20",
            "--diff-threshold",
            "8.0",
        ]
    )
    rows = extract_frames.run(args)
    assert len(rows) == 40

    by_video: dict[str, list[int]] = {}
    for row in rows:
        by_video.setdefault(row["video"], []).append(int(row["frame_index"]))

    assert len(by_video) == 7
    assert sorted(len(indices) for indices in by_video.values()) == [5, 5, 6, 6, 6, 6, 6]
    for indices in by_video.values():
        assert len(indices) == len(set(indices))
        assert max(indices) - min(indices) >= 25


def test_extract_frames_warns_when_target_missed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    extract_frames = _load_script("extract_frames")
    video = _write_slow_moving_video(tmp_path / "short.mp4", num_frames=15, fps=10.0)
    out_dir = tmp_path / "frames_short"

    args = extract_frames.build_parser().parse_args(
        [
            str(video),
            "--output",
            str(out_dir),
            "--max-per-video",
            "6",
            "--stride",
            "5",
            "--min-sharpness",
            "20",
            "--diff-threshold",
            "8.0",
        ]
    )
    rows = extract_frames.run(args)
    assert len(rows) == 3
    indices = [int(row["frame_index"]) for row in rows]
    assert len(indices) == len(set(indices))

    captured = capsys.readouterr()
    assert "WARNING" in captured.err
    assert "3 / 6" in captured.err


def test_split_dataset_by_video_no_leakage(tmp_path: Path) -> None:
    split_dataset = _load_script("split_dataset")

    assert split_dataset.infer_video_id(Path("box_01_count5_f000012.jpg")) == "box_01_count5"
    assert (
        split_dataset.infer_video_id(Path("a1b2c3d4-box_02_count3_f000105.png"))
        == "box_02_count3"
    )

    src_dir = tmp_path / "labeled"
    (src_dir / "images").mkdir(parents=True)
    (src_dir / "labels").mkdir(parents=True)
    (src_dir / "classes.txt").write_text("lid\n", encoding="utf-8")

    videos = [f"box_{i:02d}_count{(i % 5) + 1}" for i in range(1, 7)]
    for vid in videos:
        for f_idx in (0, 10, 20):
            img_path = src_dir / "images" / f"{vid}_f{f_idx:06d}.jpg"
            cv2.imwrite(str(img_path), np.zeros((32, 32, 3), dtype=np.uint8))
            if vid != "box_06_count2":
                lbl_path = src_dir / "labels" / f"{vid}_f{f_idx:06d}.txt"
                lbl_path.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    out_dir = tmp_path / "dataset"
    args = split_dataset.build_parser().parse_args(
        [
            str(src_dir),
            "--output",
            str(out_dir),
            "--test-videos",
            "box_06_count2",
            "--seed",
            "7",
        ]
    )
    summary = split_dataset.run(args)

    train_vids = set(summary["videos"]["train"])
    val_vids = set(summary["videos"]["val"])
    test_vids = set(summary["videos"]["test"])
    assert test_vids == {"box_06_count2"}
    assert not (train_vids & val_vids)
    assert not (train_vids & test_vids)
    assert not (val_vids & test_vids)
    assert train_vids | val_vids | test_vids == set(videos)
    assert summary["missing_label_files"] == 3

    data_yaml = yaml.safe_load((out_dir / "data.yaml").read_text(encoding="utf-8"))
    assert data_yaml["names"] == {0: "lid"}
    assert data_yaml["train"] == "images/train"
    assert data_yaml["val"] == "images/val"
    assert data_yaml["test"] == "images/test"

    with pytest.raises(FileExistsError):
        split_dataset.run(args)


def test_split_dataset_rejects_single_video() -> None:
    split_dataset = _load_script("split_dataset")
    with pytest.raises(ValueError, match="at least 2"):
        split_dataset.split_video_ids(["only_one_video"], 0.7, 0.15, 0.15, seed=42)


def test_train_lids_kwargs_and_overwrite_guard(tmp_path: Path) -> None:
    train_lids = _load_script("train_lids")

    assert train_lids.choose_device("mps") == "mps"
    assert train_lids.choose_device("cpu") == "cpu"

    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(tmp_path),
                "train": "images/train",
                "val": "images/val",
                "names": {0: "lid"},
            }
        ),
        encoding="utf-8",
    )

    kwargs = train_lids.build_train_kwargs(
        data_yaml=data_yaml,
        imgsz=1280,
        epochs=10,
        batch=4,
        patience=5,
        device="cpu",
        project=tmp_path / "runs",
        name="t",
        seed=42,
        overwrite=False,
    )
    assert kwargs["imgsz"] == 1280
    assert kwargs["hsv_h"] == 0.0
    assert kwargs["hsv_s"] <= 0.15
    assert kwargs["hsv_v"] <= 0.2
    assert kwargs["mosaic"] == 0.0
    assert kwargs["mixup"] == 0.0
    assert kwargs["copy_paste"] == 0.0

    existing_model = tmp_path / "lids.pt"
    existing_model.write_bytes(b"existing")
    args = train_lids.build_parser().parse_args(
        ["--data", str(data_yaml), "--output", str(existing_model)]
    )
    with pytest.raises(FileExistsError):
        train_lids.run(args)


def test_demo_count_lazy_capture_import_and_draw() -> None:
    source_path = SCRIPTS_DIR / "demo_count.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            assert all(alias.name != "capqc.capture" for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            assert node.module != "capqc.capture"

    demo_count = _load_script("demo_count")
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    overlays = [Overlay(kind="circle", points=((300, 300),), status=Status.GREEN, radius=40)]

    waiting = demo_count.draw_demo_frame(
        frame, overlays=overlays, result=None, expected=5, sample_mode=True, fps=25.0
    )
    assert waiting.shape == frame.shape
    assert waiting.dtype == np.uint8

    res = CountResult(
        status=Status.RED,
        count=4,
        expected=5,
        missing=(),
        hidden=(),
        extra=0,
        votes=5,
        frames=5,
        reason="Expected 5, Found 4 (5/5 frames agree)",
    )
    rendered = demo_count.draw_demo_frame(
        frame, overlays=overlays, result=res, expected=5, sample_mode=True, fps=24.5
    )
    assert rendered.shape == frame.shape
    assert rendered.dtype == np.uint8
    assert not np.array_equal(rendered, frame)
