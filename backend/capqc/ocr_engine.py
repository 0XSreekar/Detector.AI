"""Text readers: PP-OCRv6 through RapidOCR first, SVTRv2 through OpenOCR as a second opinion."""
from __future__ import annotations

import logging
import threading
from typing import List, Optional

import numpy as np

from capqc.contracts import TextLine

log = logging.getLogger(__name__)


def _whole(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    return np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32)


class PrimaryReader:
    """PP-OCRv6 on ONNX Runtime. `model` is "small" or "tiny"."""

    def __init__(self, model: str = "small") -> None:
        from rapidocr import ModelType, OCRVersion, RapidOCR

        self._engine = RapidOCR(
            params={
                "Det.ocr_version": OCRVersion.PPOCRV6,
                "Det.model_type": ModelType(model),
                "Rec.ocr_version": OCRVersion.PPOCRV6,
                "Rec.model_type": ModelType(model),
                "Global.log_level": "error",
            }
        )

    # RapidOCR remembers the three use_ switches from the last call, so every call sets all of them.

    def read(self, image: np.ndarray) -> List[TextLine]:
        result = self._engine(image, use_det=True, use_cls=False, use_rec=True)
        if result.boxes is None or not result.txts:
            return []
        return [
            TextLine(text, float(score), np.asarray(box, np.float32))
            for text, score, box in zip(result.txts, result.scores, result.boxes)
        ]

    def read_line(self, image: np.ndarray) -> Optional[TextLine]:
        result = self._engine(image, use_det=False, use_cls=False, use_rec=True)
        if not result.txts or not result.txts[0]:
            return None
        return TextLine(result.txts[0], float(result.scores[0]), _whole(image))


class BackupReader:
    """SVTRv2 (server mode). It only reads single lines. Loaded on first use."""

    def __init__(self) -> None:
        self._engine = None
        self._failed = False
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._engine is None and not self._failed:
                try:
                    from openocr import OpenOCR

                    self._engine = OpenOCR(task="rec", mode="server", backend="torch")
                except Exception as error:  # any failure here means: carry on without a second opinion
                    self._failed = True
                    log.warning("Backup reader is not available: %s", error)
        return self._engine

    def read(self, image: np.ndarray) -> List[TextLine]:
        line = self.read_line(image)
        return [line] if line else []

    def read_line(self, image: np.ndarray) -> Optional[TextLine]:
        engine = self._load()
        if engine is None:
            return None
        result = engine(img_numpy=image)
        if not result or not result[0]["text"]:
            return None
        return TextLine(result[0]["text"], float(result[0]["score"]), _whole(image))
