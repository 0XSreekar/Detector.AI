"""Lid counting module (Goal 1: sample mode; Goal 2: 10 x 5 slot grid)."""
from __future__ import annotations

from collections import Counter, deque
from pathlib import Path
from typing import Deque, List, Optional, Protocol, Sequence, Set, Tuple, Union

import numpy as np

from capqc.contracts import CountResult, Frame, Lid, ModelMissing, Overlay, Status

Detection = Tuple[str, float, float, float, float]


class LidDetector(Protocol):
    names: Set[str]

    def detect(self, image: np.ndarray) -> List[Detection]:
        """Return (name, x, y, r, confidence) detections in pixels of the frame."""


def _choose_device() -> str:
    """Choose inference device once: MPS, then CUDA device 0, then CPU."""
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


class YoloLidDetector:
    """Ultralytics YOLO detector conforming to the LidDetector protocol."""

    def __init__(
        self,
        model_path: Union[str, Path],
        image_size: int = 1280,
        min_confidence: float = 0.40,
    ) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise ModelMissing(f"Counting model not trained: {path}")
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise ModelMissing(f"ultralytics is not installed: {error}") from error

        self._device: str = _choose_device()
        self._model = YOLO(str(path))
        self._image_size = int(image_size)
        self._min_confidence = float(min_confidence)
        raw_names = getattr(self._model, "names", {})
        if isinstance(raw_names, dict):
            self._names_map = {int(k): str(v) for k, v in raw_names.items()}
        else:
            self._names_map = {i: str(v) for i, v in enumerate(raw_names)}
        self.names: Set[str] = set(self._names_map.values())

    def detect(self, image: np.ndarray) -> List[Detection]:
        results = self._model.predict(
            source=image,
            imgsz=self._image_size,
            conf=self._min_confidence,
            device=self._device,
            verbose=False,
        )
        if not results:
            return []
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy()
        detections: List[Detection] = []
        for (x1, y1, x2, y2), conf, cls_id in zip(xyxy, confs, clss):
            name = self._names_map.get(int(cls_id))
            if name not in ("lid", "empty_slot"):
                continue
            cx = float((x1 + x2) * 0.5)
            cy = float((y1 + y2) * 0.5)
            r = float(0.25 * ((x2 - x1) + (y2 - y1)))
            detections.append((name, cx, cy, r, float(conf)))
        return detections


def _extract_names(detector: LidDetector) -> Set[str]:
    raw = detector.names
    if isinstance(raw, dict):
        return {str(v) for v in raw.values()}
    return {str(v) for v in raw}


class LidCounter:
    """Counts capacitor lids with sliding-window frame voting.

    Goal 1 implements sample mode (`sample=<expected_count>`), counting `lid`
    detections without a slot grid. Full 50-capacitor slot-grid counting is
    reserved for Goal 2.
    """

    def __init__(
        self,
        cfg: dict,
        detector: Optional[LidDetector] = None,
        sample: Optional[int] = None,
    ) -> None:
        lids_cfg = cfg["lids"]
        self._frames: int = int(lids_cfg["frames"])
        self._agree: int = int(lids_cfg["agree"])
        self._min_confidence: float = float(lids_cfg["min_confidence"])
        self._image_size: int = int(lids_cfg["image_size"])
        self._model_path = Path(lids_cfg["model"])

        if sample is not None:
            if isinstance(sample, bool) or not isinstance(sample, int) or sample < 0:
                raise ValueError(f"sample must be a non-negative integer, got {sample!r}")
        self._sample: Optional[int] = sample

        if detector is None:
            if not self._model_path.is_file():
                raise ModelMissing(f"Counting model not trained: {self._model_path}")
            detector = YoloLidDetector(
                model_path=self._model_path,
                image_size=self._image_size,
                min_confidence=self._min_confidence,
            )
        self._detector: LidDetector = detector

        known_names = _extract_names(self._detector)
        if "lid" not in known_names:
            raise ModelMissing(
                f"Counting model is missing required class 'lid' (found: {sorted(known_names)})."
            )
        if self._sample is None and "empty_slot" not in known_names:
            raise ModelMissing(
                "Counting model only knows 'lid'; the full 50-capacitor count requires "
                "'empty_slot' as well. Use sample mode (sample=5) or retrain with both classes."
            )

        self._window: Deque[int] = deque(maxlen=self._frames)
        self._last_lids: Tuple[Lid, ...] = ()
        self._last_result: Optional[CountResult] = None

    def update(self, frame: Union[Frame, np.ndarray]) -> Optional[CountResult]:
        if self._sample is None:
            raise NotImplementedError(
                "Full 50-capacitor slot-grid counting is scheduled for Goal 2. "
                "Pass sample=<count> (for example sample=5) for Goal 1 sample mode."
            )

        image = frame.image if hasattr(frame, "image") else frame
        raw_detections: Sequence[Detection] = self._detector.detect(image)

        lids = tuple(
            Lid(x=float(x), y=float(y), r=float(r), confidence=float(conf))
            for name, x, y, r, conf in raw_detections
            if name == "lid" and float(conf) >= self._min_confidence
        )
        self._last_lids = lids
        self._window.append(len(lids))

        if len(self._window) < self._frames:
            self._last_result = None
            return None

        counts = Counter(self._window)
        top_count, votes = counts.most_common(1)[0]
        n_frames = len(self._window)

        if votes >= self._agree:
            if top_count == self._sample:
                status = Status.GREEN
                extra = 0
                reason = f"Found {top_count} / {self._sample} lids ({votes}/{n_frames} frames agree)"
            else:
                status = Status.RED
                extra = max(0, top_count - self._sample)
                reason = f"Expected {self._sample}, Found {top_count} ({votes}/{n_frames} frames agree)"
        else:
            status = Status.AMBER
            extra = 0
            reason = f"Frames disagree (best: {top_count} in {votes}/{n_frames} frames)"

        result = CountResult(
            status=status,
            count=top_count,
            expected=self._sample,
            missing=(),
            hidden=(),
            extra=extra,
            votes=votes,
            frames=n_frames,
            reason=reason,
            lids=lids,
        )
        self._last_result = result
        return result

    def overlays(self) -> List[Overlay]:
        status = self._last_result.status if self._last_result is not None else Status.NONE
        return [
            Overlay(
                kind="circle",
                points=((int(round(lid.x)), int(round(lid.y))),),
                status=status,
                text=f"{lid.confidence:.2f}",
                radius=max(1, int(round(lid.r))),
            )
            for lid in self._last_lids
        ]

    def reset(self) -> None:
        self._window.clear()
        self._last_lids = ()
        self._last_result = None
