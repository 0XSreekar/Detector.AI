"""Unit tests for Goal 1 sample-mode LidCounter."""
from __future__ import annotations

import copy
import sys
import types
from pathlib import Path
from typing import List, Sequence, Set, Tuple

import numpy as np
import pytest

from capqc.config import load_config
from capqc.contracts import Frame, ModelMissing, Status
from capqc.lid_counter import LidCounter, YoloLidDetector

Detection = Tuple[str, float, float, float, float]


class FakeDetector:
    def __init__(
        self,
        names: Set[str],
        script: Sequence[List[Detection]] = (),
    ) -> None:
        self.names: Set[str] = set(names)
        self._script = list(script)
        self._idx = 0

    def detect(self, image: np.ndarray) -> List[Detection]:
        if not self._script:
            return []
        item = self._script[min(self._idx, len(self._script) - 1)]
        self._idx += 1
        return list(item)


def _lids(n: int, conf: float = 0.90) -> List[Detection]:
    return [("lid", 100.0 + i * 80.0, 200.0, 30.0, conf) for i in range(n)]


def _frame(index: int = 0) -> Frame:
    return Frame(
        image=np.zeros((480, 640, 3), dtype=np.uint8),
        index=index,
        timestamp=float(index) * 0.033,
    )


def _cfg(tmp_path: Path) -> dict:
    cfg = copy.deepcopy(load_config())
    cfg["lids"]["model"] = str(tmp_path / "does_not_exist.pt")
    return cfg


def test_missing_model_raises(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    with pytest.raises(ModelMissing):
        LidCounter(cfg, sample=5)


def test_detector_missing_lid_class_raises(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    detector = FakeDetector({"empty_slot"})
    with pytest.raises(ModelMissing):
        LidCounter(cfg, detector=detector, sample=5)


def test_full_count_rejects_lid_only_detector(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    detector = FakeDetector({"lid"})
    with pytest.raises(ModelMissing, match="empty_slot"):
        LidCounter(cfg, detector=detector)


def test_full_count_not_implemented_in_goal1(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    detector = FakeDetector({"lid", "empty_slot"}, script=[_lids(5)])
    counter = LidCounter(cfg, detector=detector)
    with pytest.raises(NotImplementedError):
        counter.update(_frame(0))


def test_invalid_sample_count_raises(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    detector = FakeDetector({"lid"})
    with pytest.raises(ValueError):
        LidCounter(cfg, detector=detector, sample=-1)
    with pytest.raises(ValueError):
        LidCounter(cfg, detector=detector, sample=True)  # type: ignore[arg-type]


def test_sample_mode_5_lids_green(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    detector = FakeDetector({"lid"}, script=[_lids(5)] * 5)
    counter = LidCounter(cfg, detector=detector, sample=5)

    for i in range(4):
        assert counter.update(_frame(i)) is None
        overlays = counter.overlays()
        assert len(overlays) == 5
        assert all(ov.kind == "circle" and ov.status == Status.NONE for ov in overlays)

    result = counter.update(_frame(4))
    assert result is not None
    assert result.status == Status.GREEN
    assert result.count == 5
    assert result.expected == 5
    assert result.missing == ()
    assert result.hidden == ()
    assert result.extra == 0
    assert result.votes == 5
    assert result.frames == 5
    assert len(result.lids) == 5


def test_sample_mode_4_lids_red(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    detector = FakeDetector({"lid"}, script=[_lids(4)] * 5)
    counter = LidCounter(cfg, detector=detector, sample=5)

    result = None
    for i in range(5):
        result = counter.update(_frame(i))

    assert result is not None
    assert result.status == Status.RED
    assert result.count == 4
    assert result.expected == 5
    assert result.extra == 0
    assert result.votes == 5
    assert result.frames == 5
    assert "Expected 5" in result.reason
    assert "4" in result.reason


def test_sample_mode_6_lids_red_with_extra(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    detector = FakeDetector({"lid"}, script=[_lids(6)] * 5)
    counter = LidCounter(cfg, detector=detector, sample=5)

    result = None
    for i in range(5):
        result = counter.update(_frame(i))

    assert result is not None
    assert result.status == Status.RED
    assert result.count == 6
    assert result.expected == 5
    assert result.extra == 1


def test_sample_mode_agree_4_of_5_green(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    script = [_lids(5), _lids(5), _lids(4), _lids(5), _lids(5)]
    detector = FakeDetector({"lid"}, script=script)
    counter = LidCounter(cfg, detector=detector, sample=5)

    result = None
    for i in range(5):
        result = counter.update(_frame(i))

    assert result is not None
    assert result.status == Status.GREEN
    assert result.count == 5
    assert result.votes == 4
    assert result.frames == 5


def test_sample_mode_changing_frames_amber(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    script = [_lids(5), _lids(4), _lids(5), _lids(3), _lids(4)]
    detector = FakeDetector({"lid"}, script=script)
    counter = LidCounter(cfg, detector=detector, sample=5)

    result = None
    for i in range(5):
        result = counter.update(_frame(i))

    assert result is not None
    assert result.status == Status.AMBER
    assert result.votes == 2
    assert result.frames == 5
    assert result.extra == 0


def test_low_confidence_and_empty_slot_ignored_in_sample_mode(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    min_conf = float(cfg["lids"]["min_confidence"])
    mixed = _lids(4, conf=0.90) + [
        ("lid", 500.0, 200.0, 30.0, max(0.0, min_conf - 0.15)),
        ("empty_slot", 580.0, 200.0, 30.0, 0.95),
    ]
    detector = FakeDetector({"lid", "empty_slot"}, script=[mixed] * 5)
    counter = LidCounter(cfg, detector=detector, sample=5)

    result = None
    for i in range(5):
        result = counter.update(_frame(i))

    assert result is not None
    assert result.status == Status.RED
    assert result.count == 4
    assert len(result.lids) == 4


def test_overlays_and_reset(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    dets = [("lid", 123.4, 234.6, 28.2, 0.88), ("lid", 300.0, 250.0, 30.0, 0.92)]
    detector = FakeDetector({"lid"}, script=[dets] * 5)
    counter = LidCounter(cfg, detector=detector, sample=2)

    for i in range(5):
        counter.update(_frame(i))

    overlays = counter.overlays()
    assert len(overlays) == 2
    assert overlays[0].kind == "circle"
    assert overlays[0].points == ((123, 235),)
    assert overlays[0].radius == 28
    assert overlays[0].status == Status.GREEN

    counter.reset()
    assert counter.overlays() == []
    assert counter.update(_frame(5)) is None


@pytest.mark.parametrize(
    ("mps_avail", "cuda_avail", "expected_device"),
    [
        (True, True, "mps"),
        (True, False, "mps"),
        (False, True, "0"),
        (False, False, "cpu"),
    ],
)
def test_yolo_detector_selects_device_once_and_passes_to_predict(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mps_avail: bool,
    cuda_avail: bool,
    expected_device: str,
) -> None:
    model_file = tmp_path / "lids.pt"
    model_file.write_bytes(b"fake")

    mps_calls = 0
    cuda_calls = 0
    predict_calls: List[dict] = []

    def fake_mps_available() -> bool:
        nonlocal mps_calls
        mps_calls += 1
        return mps_avail

    def fake_cuda_available() -> bool:
        nonlocal cuda_calls
        cuda_calls += 1
        return cuda_avail

    fake_torch = types.ModuleType("torch")
    fake_torch.backends = types.SimpleNamespace(
        mps=types.SimpleNamespace(is_available=fake_mps_available)
    )
    fake_torch.cuda = types.SimpleNamespace(is_available=fake_cuda_available)

    class FakeYOLO:
        def __init__(self, path: str) -> None:
            self.path = path
            self.names = {0: "lid"}

        def predict(self, **kwargs: object) -> list:
            predict_calls.append(dict(kwargs))
            return []

    fake_ultralytics = types.ModuleType("ultralytics")
    fake_ultralytics.YOLO = FakeYOLO

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultralytics)

    detector = YoloLidDetector(model_file, image_size=1280, min_confidence=0.40)
    assert detector._device == expected_device
    mps_calls_after_init = mps_calls
    cuda_calls_after_init = cuda_calls
    assert mps_calls_after_init == 1
    assert cuda_calls_after_init == (0 if mps_avail else 1)

    image = np.zeros((100, 100, 3), dtype=np.uint8)
    assert detector.detect(image) == []
    assert detector.detect(image) == []

    assert len(predict_calls) == 2
    assert predict_calls[0]["device"] == expected_device
    assert predict_calls[1]["device"] == expected_device
    assert predict_calls[0]["imgsz"] == 1280
    assert predict_calls[0]["conf"] == 0.40
    assert mps_calls == mps_calls_after_init
    assert cuda_calls == cuda_calls_after_init
