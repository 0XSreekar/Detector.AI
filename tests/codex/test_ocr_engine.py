import logging
import sys

import numpy as np

from capqc.contracts import TextReader
from capqc.ocr_engine import BackupReader

BLANK = np.full((48, 320, 3), 255, np.uint8)


def test_full_reading_still_works_after_a_single_line(primary, sample):
    image = sample("sticker_2.50_qty50.jpg")
    before = [line.text for line in primary.read(image)]
    assert "2.50 MFD" in before
    top = next(line for line in primary.read(image) if line.text == "2.50 MFD")
    (x0, y0), (x1, y1) = top.polygon.min(axis=0).astype(int), top.polygon.max(axis=0).astype(int)
    line = primary.read_line(image[y0:y1, x0:x1])
    assert line.text == "2.50 MFD" and 0.8 < line.confidence <= 1
    assert [line.text for line in primary.read(image)] == before


def test_backup_reads_a_line(backup, primary, sample):
    image = sample("sticker_2.50_qty50.jpg")
    top = next(line for line in primary.read(image) if line.text == "2.50 MFD")
    (x0, y0), (x1, y1) = top.polygon.min(axis=0).astype(int), top.polygon.max(axis=0).astype(int)
    assert backup.read_line(image[y0:y1, x0:x1]).text == "2.50 MFD"


def test_nothing_to_read(primary, backup):
    assert isinstance(primary, TextReader) and isinstance(backup, TextReader)
    assert primary.read(BLANK) == []
    assert primary.read_line(BLANK) is None
    assert backup.read_line(BLANK) is None


def test_missing_backup_says_so_once_and_returns_nothing(monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, "openocr", None)  # makes the import fail
    reader = BackupReader()
    with caplog.at_level(logging.WARNING):
        assert reader.read_line(BLANK) is None
        assert reader.read_line(BLANK) is None
    assert len([r for r in caplog.records if "Backup reader" in r.message]) == 1
