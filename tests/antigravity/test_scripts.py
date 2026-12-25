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


def test_split_dataset_refuses_dangerous_output_dirs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    split_dataset = _load_script("split_dataset")
    src_dir = tmp_path / "D"
    (src_dir / "images").mkdir(parents=True)
    (src_dir / "labels").mkdir(parents=True)
    img1 = src_dir / "images" / "v1_f000001.jpg"
    img2 = src_dir / "images" / "v2_f000001.jpg"
    lbl1 = src_dir / "labels" / "v1_f000001.txt"
    lbl2 = src_dir / "labels" / "v2_f000001.txt"
    cv2.imwrite(str(img1), np.zeros((16, 16, 3), dtype=np.uint8))
    cv2.imwrite(str(img2), np.zeros((16, 16, 3), dtype=np.uint8))
    lbl1.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    lbl2.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    symlink_out = tmp_path / "D_link"
    symlink_out.symlink_to(src_dir)

    dangerous_targets = [
        src_dir,
        tmp_path,
        src_dir / "images",
        src_dir / "images" / "sub",
        src_dir / "labels",
        src_dir / "labels" / "sub",
        symlink_out,
    ]
    for target in dangerous_targets:
        rc = split_dataset.main([str(src_dir), "-o", str(target), "--overwrite"])
        assert rc == 1, f"Expected refusal for output {target}"
        assert img1.is_file() and img2.is_file()
        assert lbl1.read_text(encoding="utf-8") == "0 0.5 0.5 0.2 0.2\n"
        assert lbl2.read_text(encoding="utf-8") == "0 0.5 0.5 0.2 0.2\n"

    # Relative path resolving to the same input folder.
    monkeypatch.chdir(tmp_path)
    assert split_dataset.main(["D", "-o", "D/../D", "--overwrite"]) == 1
    assert img1.is_file() and lbl1.is_file()


def test_split_dataset_no_labels_exits_nonzero(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    split_dataset = _load_script("split_dataset")
    src_dir = tmp_path / "unlabeled"
    (src_dir / "images").mkdir(parents=True)
    for vid in ("v1", "v2"):
        cv2.imwrite(
            str(src_dir / "images" / f"{vid}_f000001.jpg"),
            np.zeros((16, 16, 3), dtype=np.uint8),
        )
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    sentinel = out_dir / "keep.txt"
    sentinel.write_text("safe", encoding="utf-8")

    rc = split_dataset.main([str(src_dir), "-o", str(out_dir), "--overwrite"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "no label files" in err.lower()
    assert sentinel.read_text(encoding="utf-8") == "safe"


def test_split_dataset_partial_labels_warns_with_count(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    split_dataset = _load_script("split_dataset")
    src_dir = tmp_path / "partial"
    (src_dir / "images").mkdir(parents=True)
    (src_dir / "labels").mkdir(parents=True)
    (src_dir / "classes.txt").write_text("lid\n", encoding="utf-8")

    for vid in ("v1", "v2"):
        cv2.imwrite(
            str(src_dir / "images" / f"{vid}_f000001.jpg"),
            np.zeros((16, 16, 3), dtype=np.uint8),
        )
        (src_dir / "labels" / f"{vid}_f000001.txt").write_text(
            "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
        )
    for f_idx in (1, 2):
        cv2.imwrite(
            str(src_dir / "images" / f"v3_f{f_idx:06d}.jpg"),
            np.zeros((16, 16, 3), dtype=np.uint8),
        )

    out_dir = tmp_path / "out_partial"
    rc = split_dataset.main([str(src_dir), "-o", str(out_dir)])
    assert rc == 0
    err = capsys.readouterr().err
    assert "warning" in err.lower()
    assert "2" in err


def test_extract_frames_overwrite_deletes_only_manifest_files(tmp_path: Path) -> None:
    extract_frames = _load_script("extract_frames")
    video1 = _write_synthetic_video(tmp_path / "vid_one.mp4")
    video2 = _write_synthetic_video(tmp_path / "vid_two.mp4")
    out_dir = tmp_path / "frames_keep"
    out_dir.mkdir()

    # An unrelated .jpg in the output directory must survive --overwrite even without a manifest.
    unrelated = out_dir / "my_hand_photo.jpg"
    cv2.imwrite(str(unrelated), np.full((16, 16, 3), 123, dtype=np.uint8))

    args1 = extract_frames.build_parser().parse_args(
        [
            str(video1),
            "--output",
            str(out_dir),
            "--max-per-video",
            "2",
            "--stride",
            "2",
            "--min-sharpness",
            "20",
            "--diff-threshold",
            "2",
            "--overwrite",
        ]
    )
    rows1 = extract_frames.run(args1)
    assert len(rows1) >= 1
    assert unrelated.is_file()
    old_files = [out_dir / r["filename"] for r in rows1]
    assert all(p.is_file() for p in old_files)

    # Second --overwrite removes files from video1's manifest, keeps my_hand_photo.jpg.
    args2 = extract_frames.build_parser().parse_args(
        [
            str(video2),
            "--output",
            str(out_dir),
            "--max-per-video",
            "2",
            "--stride",
            "2",
            "--min-sharpness",
            "20",
            "--diff-threshold",
            "2",
            "--overwrite",
        ]
    )
    rows2 = extract_frames.run(args2)
    assert len(rows2) >= 1
    assert unrelated.is_file()
    assert all(not p.exists() for p in old_files)
    assert all((out_dir / r["filename"]).is_file() for r in rows2)


def test_prelabel_overwrite_preserves_unmanaged_and_refuses_collision(tmp_path: Path) -> None:
    prelabel = _load_script("prelabel")
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    img_a = img_dir / "a.jpg"
    img_c = img_dir / "c.jpg"
    cv2.imwrite(str(img_a), np.zeros((64, 64, 3), dtype=np.uint8))
    cv2.imwrite(str(img_c), np.zeros((64, 64, 3), dtype=np.uint8))

    class _Res:
        boxes = None

    class _FakeModel:
        names = {0: "lid"}

        def predict(self, **kwargs: object) -> list:
            return [_Res()]

    out_dir = tmp_path / "pre_out"
    prelabel.prelabel_images(
        images=[img_a],
        output_dir=out_dir,
        model=_FakeModel(),
        imgsz=640,
        conf=0.40,
        device="cpu",
        save_previews=True,
        overwrite=False,
    )
    hand_label = out_dir / "labels" / "hand.txt"
    hand_label.write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")

    # Overwriting managed a.jpg succeeds and leaves unmanaged hand.txt intact.
    prelabel.prelabel_images(
        images=[img_a],
        output_dir=out_dir,
        model=_FakeModel(),
        imgsz=640,
        conf=0.40,
        device="cpu",
        save_previews=True,
        overwrite=True,
    )
    assert hand_label.read_text(encoding="utf-8") == "0 0.5 0.5 0.1 0.1\n"

    # Unmanaged label colliding with c.jpg must be refused even with overwrite=True.
    collision_label = out_dir / "labels" / "c.txt"
    collision_label.write_text("0 0.25 0.25 0.1 0.1\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="not listed"):
        prelabel.prelabel_images(
            images=[img_c],
            output_dir=out_dir,
            model=_FakeModel(),
            imgsz=640,
            conf=0.40,
            device="cpu",
            overwrite=True,
        )
    assert collision_label.read_text(encoding="utf-8") == "0 0.25 0.25 0.1 0.1\n"


def test_demo_count_prints_final_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from capqc.contracts import Frame

    demo_count = _load_script("demo_count")
    assert demo_count.format_final_summary(None, 3) == "No result: only 3 frames were processed"

    settled = CountResult(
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
    summary = demo_count.format_final_summary(settled, 5)
    assert "4 / 5" in summary
    assert "RED" in summary

    def _run_fake_demo(num_frames: int, result_at_5: CountResult | None) -> str:
        class _FakeSource:
            def __init__(self, path: Path) -> None:
                self._path = path

            def frames(self):
                for i in range(num_frames):
                    yield Frame(
                        image=np.zeros((100, 100, 3), dtype=np.uint8),
                        index=i,
                        timestamp=float(i) * 0.03,
                    )

            def close(self) -> None:
                pass

        class _FakeCounter:
            def __init__(
                self,
                cfg: dict,
                detector: object = None,
                sample: int | None = None,
            ) -> None:
                self._n = 0

            def update(self, frame: Frame):
                self._n += 1
                if self._n >= 5:
                    return result_at_5
                return None

            def overlays(self) -> list:
                return []

            def reset(self) -> None:
                self._n = 0

        fake_circle_mod = ModuleType("capqc.circle_lids")

        class _FakeCircleLidDetector:
            names = {"lid", "empty_slot"}

            def __init__(self, rows: int = 10, cols: int = 5) -> None:
                pass

            def detect(self, image: np.ndarray) -> list:
                return []

        fake_circle_mod.CircleLidDetector = _FakeCircleLidDetector  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "capqc.circle_lids", fake_circle_mod)
        monkeypatch.setattr(demo_count, "RealTimeVideoFileSource", _FakeSource)
        monkeypatch.setattr(demo_count, "LidCounter", _FakeCounter)
        monkeypatch.setattr(demo_count.cv2, "imshow", lambda *a, **k: None)
        monkeypatch.setattr(demo_count.cv2, "waitKey", lambda *a, **k: 255)
        monkeypatch.setattr(demo_count.cv2, "destroyAllWindows", lambda *a, **k: None)

        rc = demo_count.main(["--source", str(tmp_path / "dummy.mp4"), "--sample", "5"])
        assert rc == 0
        return capsys.readouterr().out

    out_short = _run_fake_demo(3, settled)
    assert "No result: only 3 frames were processed" in out_short

    out_done = _run_fake_demo(5, settled)
    assert "RED" in out_done
    assert "4 / 5" in out_done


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


def test_prelabel_writes_yolo_labels_and_guards_overwrite(tmp_path: Path) -> None:
    prelabel = _load_script("prelabel")

    line = prelabel.xyxy_to_yolo_line(0, 10.0, 20.0, 50.0, 60.0, width=100, height=200)
    parts = line.split()
    assert parts[0] == "0"
    assert float(parts[1]) == pytest.approx(0.30)
    assert float(parts[2]) == pytest.approx(0.20)
    assert float(parts[3]) == pytest.approx(0.40)
    assert float(parts[4]) == pytest.approx(0.20)

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    img1 = img_dir / "a.jpg"
    img2 = img_dir / "b.jpg"
    cv2.imwrite(str(img1), np.zeros((100, 200, 3), dtype=np.uint8))
    cv2.imwrite(str(img2), np.zeros((100, 200, 3), dtype=np.uint8))

    class _Tensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def cpu(self) -> "_Tensor":
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    class _Boxes:
        def __init__(self, rows: list[list[float]], confs: list[float], clss: list[int]) -> None:
            self.xyxy = _Tensor(np.array(rows, dtype=np.float32))
            self.conf = _Tensor(np.array(confs, dtype=np.float32))
            self.cls = _Tensor(np.array(clss, dtype=np.float32))

        def __len__(self) -> int:
            return len(self.confs) if hasattr(self, "confs") else int(self.xyxy._arr.shape[0])

    class _Res:
        def __init__(self, boxes: object) -> None:
            self.boxes = boxes

    class _FakeModel:
        def __init__(self) -> None:
            self.names = {0: "lid", 1: "empty_slot"}
            self.calls = 0

        def predict(self, **kwargs: object) -> list:
            self.calls += 1
            if self.calls == 1:
                return [_Res(_Boxes([[20, 10, 60, 50], [80, 10, 120, 50]], [0.91, 0.84], [0, 1]))]
            return [_Res(None)]

    out_dir = tmp_path / "prelabeled"
    summary = prelabel.prelabel_images(
        images=[img1, img2],
        output_dir=out_dir,
        model=_FakeModel(),
        imgsz=1280,
        conf=0.40,
        device="cpu",
        save_previews=True,
        overwrite=False,
    )
    assert summary["images"] == 2
    assert summary["empty_images"] == 1
    assert summary["counts_by_class"] == {"empty_slot": 1, "lid": 1}
    assert (out_dir / "classes.txt").read_text(encoding="utf-8").splitlines() == ["lid", "empty_slot"]
    lbl_a = (out_dir / "labels" / "a.txt").read_text(encoding="utf-8").splitlines()
    assert len(lbl_a) == 2
    assert (out_dir / "labels" / "b.txt").read_text(encoding="utf-8") == ""
    assert (out_dir / "previews" / "a.jpg").is_file()

    with pytest.raises(FileExistsError):
        prelabel.prelabel_images(
            images=[img1, img2],
            output_dir=out_dir,
            model=_FakeModel(),
            imgsz=1280,
            conf=0.40,
            device="cpu",
        )


def test_evaluate_lids_reports_right_amber_wrong_and_false_green(tmp_path: Path) -> None:
    import copy
    from capqc.config import load_config
    from capqc.lid_counter import LidCounter

    evaluate_lids = _load_script("evaluate_lids")

    img_paths = []
    for name in ("full.jpg", "hole.jpg", "hidden.jpg", "bad_green.jpg"):
        p = tmp_path / name
        cv2.imwrite(str(p), np.zeros((32, 32, 3), dtype=np.uint8))
        img_paths.append(p)

    manifest = tmp_path / "boxes.csv"
    manifest.write_text(
        "path,expected_count,expected_status,has_hidden,has_extra,notes\n"
        f"{img_paths[0].name},5,GREEN,false,false,ok\n"
        f"{img_paths[1].name},4,RED,false,false,one missing\n"
        f"{img_paths[2].name},4,AMBER,true,false,wire\n"
        f"{img_paths[3].name},4,RED,false,false,should be red\n",
        encoding="utf-8",
    )
    records = evaluate_lids.load_ground_truth_file(manifest, box_quantity=5)
    assert len(records) == 4

    class _ScriptedCounter:
        def __init__(self) -> None:
            self._results = [
                CountResult(Status.GREEN, 5, 5, (), (), 0, 5, 5, "ok"),
                CountResult(Status.AMBER, 4, 5, (), (), 0, 2, 5, "uncertain"),
                CountResult(Status.AMBER, 4, 5, (), ((1, 1),), 0, 5, 5, "move wires"),
                CountResult(Status.GREEN, 5, 5, (), (), 0, 5, 5, "wrongly passed"),
            ]
            self._idx = -1

        def reset(self) -> None:
            self._idx += 1

        def update(self, frame: object) -> CountResult:
            return self._results[self._idx]

    report = evaluate_lids.evaluate_records(
        records=records,
        counter_factory=lambda: _ScriptedCounter(),  # type: ignore[arg-type,return-value]
        frames_needed=1,
    )
    assert report["total"] == 4
    assert report["right"] == 2  # full.jpg GREEN + hidden.jpg AMBER
    assert report["amber"] == 1  # hole.jpg AMBER when RED expected
    assert report["wrong"] == 1  # bad_green.jpg GREEN when RED expected
    assert report["false_green"] == 1

    # Missing model raises ModelMissing when running CLI logic directly.
    cfg = copy.deepcopy(load_config())
    missing = tmp_path / "nope.pt"
    args = evaluate_lids.build_parser().parse_args(
        ["--ground-truth", str(manifest), "--model", str(missing)]
    )
    with pytest.raises(Exception, match="Counting model not trained"):
        evaluate_lids.run(args)
    _ = (cfg, LidCounter)


def test_split_dataset_case_variants_and_symlinks_keep_files(tmp_path: Path) -> None:
    split_dataset = _load_script("split_dataset")

    def _make_labelled(root: Path) -> None:
        (root / "images").mkdir(parents=True)
        (root / "labels").mkdir(parents=True)
        for vid in ("v1", "v2"):
            cv2.imwrite(
                str(root / "images" / f"{vid}_f000.jpg"),
                np.zeros((16, 16, 3), dtype=np.uint8),
            )
            (root / "labels" / f"{vid}_f000.txt").write_text(
                "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
            )

    # Case-variant output directory and nested path under it (on case-insensitive FS).
    src_case = tmp_path / "Kase"
    _make_labelled(src_case)
    if (tmp_path / "kase").exists():
        assert split_dataset.main([str(src_case), "-o", str(tmp_path / "kase"), "--overwrite"]) == 1
        assert split_dataset.main([str(src_case), "-o", str(tmp_path / "kase" / "nested"), "--overwrite"]) == 1
        assert len(list((src_case / "labels").glob("*.txt"))) == 2

    # Symlinked input images/ and labels/ pointing inside output directory.
    real = tmp_path / "real"
    _make_labelled(real)
    link_in = tmp_path / "in_links"
    link_in.mkdir()
    (link_in / "images").symlink_to(real / "images")
    (link_in / "labels").symlink_to(real / "labels")
    assert split_dataset.main([str(link_in), "-o", str(real), "--overwrite"]) == 1
    assert len(list((real / "labels").glob("*.txt"))) == 2

    # Individual input image symlinked to a file inside the output folder.
    out_target = tmp_path / "out_target"
    (out_target / "images").mkdir(parents=True)
    real_img = out_target / "images" / "v1_f000.jpg"
    cv2.imwrite(str(real_img), np.zeros((16, 16, 3), dtype=np.uint8))
    sym_in = tmp_path / "sym_file_in"
    (sym_in / "images").mkdir(parents=True)
    (sym_in / "labels").mkdir(parents=True)
    (sym_in / "images" / "v1_f000.jpg").symlink_to(real_img)
    (sym_in / "labels" / "v1_f000.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    cv2.imwrite(str(sym_in / "images" / "v2_f000.jpg"), np.zeros((16, 16, 3), dtype=np.uint8))
    (sym_in / "labels" / "v2_f000.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    assert split_dataset.main([str(sym_in), "-o", str(out_target), "--overwrite"]) == 1
    assert real_img.is_file()


def test_evaluate_lids_skips_unlabeled_images_and_errors_when_none_left(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    evaluate_lids = _load_script("evaluate_lids")

    ds = tmp_path / "ds"
    img_dir = ds / "images" / "test"
    lbl_dir = ds / "labels" / "test"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)
    for name in ("a.jpg", "b.jpg", "empty_labeled.jpg"):
        cv2.imwrite(str(img_dir / name), np.zeros((16, 16, 3), dtype=np.uint8))
    (lbl_dir / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (lbl_dir / "empty_labeled.txt").write_text("", encoding="utf-8")
    # b.jpg has NO label file -> must be skipped, not scored as 0 lids.

    data_yaml = ds / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(ds),
                "train": "images/test",
                "val": "images/test",
                "test": "images/test",
                "names": {0: "lid", 1: "empty_slot"},
            }
        ),
        encoding="utf-8",
    )

    records = evaluate_lids.load_records_from_dataset(data_yaml, split="test", box_quantity=5)
    assert [r.path.name for r in records] == ["a.jpg", "empty_labeled.jpg"]
    assert records[0].expected_count == 1
    assert records[1].expected_count == 0
    out = capsys.readouterr().out
    assert "1" in out and "without label" in out.lower()

    # Remove remaining label files -> must raise an error.
    (lbl_dir / "a.txt").unlink()
    (lbl_dir / "empty_labeled.txt").unlink()
    with pytest.raises(ValueError, match="No labeled images left"):
        evaluate_lids.load_records_from_dataset(data_yaml, split="test", box_quantity=5)


def test_prelabel_keeps_edited_labels_and_rejects_duplicate_stems(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import json

    prelabel = _load_script("prelabel")
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    img_a = img_dir / "a.jpg"
    img_b = img_dir / "b.jpg"
    img_a_png = img_dir / "a.png"
    cv2.imwrite(str(img_a), np.zeros((64, 64, 3), dtype=np.uint8))
    cv2.imwrite(str(img_b), np.zeros((64, 64, 3), dtype=np.uint8))
    cv2.imwrite(str(img_a_png), np.zeros((64, 64, 3), dtype=np.uint8))

    class _Res:
        boxes = None

    class _FakeModel:
        names = {0: "lid"}

        def predict(self, **kwargs: object) -> list:
            return [_Res()]

    out_dir = tmp_path / "pre_hash"

    # Duplicate stems (a.jpg and a.png) must fail with a clear error.
    with pytest.raises(ValueError, match="share the same label file"):
        prelabel.prelabel_images(
            images=[img_a, img_a_png],
            output_dir=out_dir,
            model=_FakeModel(),
            imgsz=640,
            conf=0.40,
            device="cpu",
        )

    # First run writes labels and records label_sha256 hashes.
    prelabel.prelabel_images(
        images=[img_a, img_b],
        output_dir=out_dir,
        model=_FakeModel(),
        imgsz=640,
        conf=0.40,
        device="cpu",
        overwrite=False,
    )
    manifest = json.loads((out_dir / "prelabel_summary.json").read_text(encoding="utf-8"))
    for entry in manifest["per_image"]:
        assert isinstance(entry["label_sha256"], str) and len(entry["label_sha256"]) == 64

    # Human edits a.txt; b.txt stays untouched.
    edited = "0 0.5 0.5 0.1 0.1\n"
    (out_dir / "labels" / "a.txt").write_text(edited, encoding="utf-8")

    # Second run with overwrite=True keeps a.txt and overwrites b.txt.
    summary2 = prelabel.prelabel_images(
        images=[img_a, img_b],
        output_dir=out_dir,
        model=_FakeModel(),
        imgsz=640,
        conf=0.40,
        device="cpu",
        overwrite=True,
    )
    assert summary2["kept_labels"] == 1
    assert (out_dir / "labels" / "a.txt").read_text(encoding="utf-8") == edited
    assert "Kept 1" in capsys.readouterr().out

    # Third run with overwrite=True STILL keeps a.txt because original hash was preserved.
    summary3 = prelabel.prelabel_images(
        images=[img_a, img_b],
        output_dir=out_dir,
        model=_FakeModel(),
        imgsz=640,
        conf=0.40,
        device="cpu",
        overwrite=True,
    )
    assert summary3["kept_labels"] == 1
    assert (out_dir / "labels" / "a.txt").read_text(encoding="utf-8") == edited

    # Legacy manifest without label_sha256 also protects existing label file.
    for entry in manifest["per_image"]:
        entry.pop("label_sha256", None)
    (out_dir / "prelabel_summary.json").write_text(json.dumps(manifest), encoding="utf-8")
    summary4 = prelabel.prelabel_images(
        images=[img_a, img_b],
        output_dir=out_dir,
        model=_FakeModel(),
        imgsz=640,
        conf=0.40,
        device="cpu",
        overwrite=True,
    )
    assert summary4["kept_labels"] == 2
    assert (out_dir / "labels" / "a.txt").read_text(encoding="utf-8") == edited


def test_demo_count_uses_circle_lids_only_without_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from capqc.contracts import ModelMissing

    demo_count = _load_script("demo_count")
    created_detectors: list[tuple[int, int]] = []
    counter_calls: list[tuple[object, int | None]] = []

    class _FakeCircleLidDetector:
        names = {"lid", "empty_slot"}

        def __init__(self, rows: int = 10, cols: int = 5) -> None:
            created_detectors.append((rows, cols))

        def detect(self, image: np.ndarray) -> list:
            return []

    fake_circle_mod = ModuleType("capqc.circle_lids")
    fake_circle_mod.CircleLidDetector = _FakeCircleLidDetector  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "capqc.circle_lids", fake_circle_mod)

    class _FakeSource:
        def __init__(self, path: Path) -> None:
            self._path = path

        def frames(self):
            return iter(())

        def close(self) -> None:
            pass

    class _FakeCounter:
        def __init__(
            self,
            cfg: dict,
            detector: object = None,
            sample: int | None = None,
        ) -> None:
            counter_calls.append((detector, sample))
            if detector is None and not Path(cfg["lids"]["model"]).is_file():
                raise ModelMissing(f"Counting model not trained: {cfg['lids']['model']}")

    monkeypatch.setattr(demo_count, "RealTimeVideoFileSource", _FakeSource)
    monkeypatch.setattr(demo_count, "LidCounter", _FakeCounter)
    monkeypatch.setattr(demo_count.cv2, "destroyAllWindows", lambda *a, **k: None)

    cfg_data = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
    cfg_data["lids"]["model"] = str(tmp_path / "missing.pt")
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

    rc_no_model = demo_count.main(
        ["--config", str(cfg_path), "--source", str(tmp_path / "dummy.mp4"), "--sample", "5"]
    )
    assert rc_no_model == 0
    assert created_detectors == [(cfg_data["box"]["rows"], cfg_data["box"]["cols"])]
    assert len(counter_calls) == 1
    assert isinstance(counter_calls[0][0], _FakeCircleLidDetector)
    assert counter_calls[0][1] == 5
    assert "No trained model: finding the white tops directly" in capsys.readouterr().out

    # Named missing model -> CircleLidDetector is not used and the error is preserved.
    created_detectors.clear()
    counter_calls.clear()
    rc_named_missing = demo_count.main(
        [
            "--config",
            str(cfg_path),
            "--source",
            str(tmp_path / "dummy.mp4"),
            "--model",
            str(tmp_path / "named_missing.pt"),
        ]
    )
    assert rc_named_missing == 1
    assert created_detectors == []
    assert counter_calls == [(None, None)]
    assert "Counting model not trained" in capsys.readouterr().err

    # Named existing model -> CircleLidDetector is not used.
    existing_model = tmp_path / "real.pt"
    existing_model.write_bytes(b"weights")
    created_detectors.clear()
    counter_calls.clear()
    rc_named_exists = demo_count.main(
        [
            "--config",
            str(cfg_path),
            "--source",
            str(tmp_path / "dummy.mp4"),
            "--model",
            str(existing_model),
            "--sample",
            "5",
        ]
    )
    assert rc_named_exists == 0
    assert created_detectors == []
    assert counter_calls == [(None, 5)]
    assert "No trained model" not in capsys.readouterr().out
