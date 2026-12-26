"""A wooden table has the colour of cardboard. Real pictures of 26 Dec 2026."""
import cv2
import numpy as np
import pytest

from capqc.config import ROOT, load_config
from capqc.contracts import AppState, CountResult, Frame, LabelRead, Overlay, ParsedCapacitor, Scene, Status
from capqc.main import Pipeline, _at_the_edge
from capqc.scene import SceneDetector
from test_pipeline import Fake


class Tops:
    def __init__(self, tops=()):
        self.tops = tops

    def find_tops(self, image):
        return self.tops

    def update(self, image):
        return None


def photo(name):
    return cv2.imread(str(ROOT / "samples" / name))


def look(image, tops=()):
    detector = SceneDetector(load_config(), Tops(tops).find_tops)
    return detector.look(image), detector


CLOSED = photo("box_closed_on_wood.jpg")
WOOD = CLOSED[:900, 700:2200]


def test_closed_box_on_wood_is_closed_and_the_capacitor_beside_it_is_known():
    scene, detector = look(CLOSED)
    assert scene is Scene.CLOSED_BOX and detector.cut_off
    (x, y, w, h), = detector.beside
    assert x < 1770 < x + w and y < 1290 < y + h


def test_tops_inside_the_white_side_make_it_an_open_box():
    assert look(CLOSED, [(250, 900, 60)])[0] is Scene.OPEN_BOX


def test_tops_beside_the_closed_box_do_not_open_it():
    assert look(CLOSED, [(1770, 1290, 60)])[0] is Scene.CLOSED_BOX


def test_bare_wood_is_empty_and_a_capacitor_on_it_is_a_capacitor():
    assert look(WOOD)[0] is Scene.EMPTY
    assert look(CLOSED[:, 700:])[0] is Scene.CAPACITOR


@pytest.mark.parametrize("name,tops", [("box_open_9_on_wood.jpg", [(105, 260, 27), (108, 317, 27)]),
                                       ("box_1_lying_blank.jpg", []), ("box_full_50.jpg", [(500, 600, 40)])])
def test_open_boxes_stay_open(name, tops):
    assert look(photo(name), tops)[0] is Scene.OPEN_BOX


def test_a_box_coming_in_does_not_end_the_reading_of_a_capacitor():
    detector = SceneDetector(load_config(), Tops().find_tops)
    for _ in range(5):
        detector.update(CLOSED[:, 700:])
    assert [detector.update(CLOSED) for _ in range(8)] == [Scene.CAPACITOR] * 8 and detector.seen is None


def line(label=None, **more):
    stickers = Fake()
    pipe = Pipeline(load_config(), AppState(), Fake(), Fake(), stickers, alarm=lambda: None, loose=Tops(), **more)
    return pipe, stickers


def test_unread_sticker_of_a_box_not_whole_in_view_is_tried_again():
    pipe, stickers = line()
    stickers.queue = [None, LabelRead(Status.RED, False, None, None, "", 0.0, "No sticker", False)]
    for k in range(12):
        pipe.step(Frame(CLOSED, k, k / 30))
    assert pipe._scene is Scene.CLOSED_BOX and pipe._state.snapshot()["label"] is None and not pipe._label_done


def test_text_at_the_edge_of_the_picture_can_miss_a_digit():
    image = np.zeros((1000, 2000, 3), np.uint8)

    def mark(x):
        return [Overlay("polygon", ((x, 400), (x + 300, 400), (x + 300, 460), (x, 460)))]
    assert not _at_the_edge(mark(500), image)
    assert _at_the_edge(mark(20), image) and _at_the_edge(mark(1690), image) and _at_the_edge([], image)


def test_label_in_the_open_box_is_shown_while_the_count_is_not_clear():
    class CloseUp:
        def show(self, image):
            return ParsedCapacitor("2.25", "MFD", voltage="440 VAC", confidence=.95), None

        def reset(self):
            pass
    pipe, _ = line(close_up=CloseUp())
    pipe._counter.queue = [CountResult(Status.AMBER, 1, 50, (), (), 0, 5, 5, "Too few points", ())]
    image = photo("box_1_lying_close.jpg")
    for k in range(6):
        pipe.step(Frame(image, k, k / 30))
    state = pipe._state.snapshot()
    assert "Label: 2.25 MFD, 440 VAC" in state["message"] and state["last_capacitor"]["rating"] == "2.25"
    assert state["status"] is not Status.GREEN


def test_real_reader_reads_this_sticker_and_not_the_capacitor_beside_it():
    pytest.importorskip("rapidocr")
    from capqc.ocr_engine import BackupReader, PrimaryReader
    from capqc.sticker_reader import StickerReader
    cfg = load_config()
    pipe = Pipeline(cfg, AppState(), Fake(), Fake(), StickerReader(cfg, PrimaryReader(), BackupReader()),
                    alarm=lambda: None, loose=Tops())
    for k in range(40):
        pipe.step(Frame(CLOSED, k, k / 30))
    label = pipe._state.snapshot()["label"]
    assert (str(label["rating_value"]), label["quantity"]) == ("2.50", 50)
