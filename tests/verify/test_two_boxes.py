"""Sonnet: two closed boxes, one right behind the other, with different stickers in view."""
import cv2
import numpy as np
import pytest
from test_goal2_readers import photo, readers  # noqa: F401

from capqc.contracts import Frame, Status
from capqc.sticker_reader import StickerReader


@pytest.mark.parametrize("step", [-20, -40])
def test_no_green_after_a_second_different_sticker_was_in_view(readers, step):  # noqa: F811
    cfg, primary, backup, _ = readers
    image = photo("sticker_2.50_qty50.jpg")
    first = image.copy()
    paper = tuple(int(v) for v in np.median(image[560:575, 1300:1450].reshape(-1, 3), 0))
    cv2.rectangle(first, (1110, 588), (1290, 628), paper, -1)
    cv2.putText(first, "3.15 MFD", (1115, 624), 0, 1.25, (25, 25, 25), 3, cv2.LINE_AA)
    pair = np.hstack([first[:, 700:2300], image[:, 700:2300]])  # the box with 3.15 leaves first
    size = image.shape[1], image.shape[0]
    reader = StickerReader(cfg, primary, backup)
    label = None
    for i in range(60):
        frame = cv2.warpAffine(pair, np.float32([[1, 0, step * i - 200], [0, 1, 0]]), size)
        label = label or reader.update(Frame(frame, i, i / 30))
    label = label or reader.finish()
    assert label is None or label.status is not Status.GREEN, label


