from pathlib import Path

import cv2
import numpy as np
import pytest

from capqc.config import load_config
from capqc.contracts import TextLine
from capqc.ocr_engine import BackupReader, PrimaryReader

SAMPLES = Path(__file__).resolve().parents[2] / "samples"


def text_line(text, confidence=0.99):
    return TextLine(text, confidence, np.array([[0, 0], [100, 0], [100, 20], [0, 20]], np.float32))


class FakeReader:
    """Stands in for an OCR model, to test the decisions. `line` is the answer, or a function of the call number."""

    def __init__(self, line=None, lines=()):
        self.line, self.lines, self.calls = line, list(lines), 0

    def read(self, image):
        return self.lines

    def read_line(self, image):
        self.calls += 1
        return self.line(self.calls) if callable(self.line) else self.line


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def make_line():
    return text_line


@pytest.fixture
def fake():
    return FakeReader


@pytest.fixture
def sample():
    def load(name):
        image = cv2.imread(str(SAMPLES / name))
        assert image is not None, name
        return image

    return load


@pytest.fixture(scope="session")
def primary():
    return PrimaryReader()


@pytest.fixture(scope="session")
def finder():
    return PrimaryReader("tiny")


@pytest.fixture(scope="session")
def backup():
    return BackupReader()
