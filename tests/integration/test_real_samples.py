"""The joined app with the real text readers on the real photos. Only the lids are faked."""
import cv2
import pytest
from helpers import cap, count

pytest.importorskip("capqc.capacitor_reader")
pytest.importorskip("capqc.sticker_reader")

from test_pipeline import Fake  # noqa: E402
from test_scene import BROWN, belt, box  # noqa: E402

from capqc.capacitor_reader import CapacitorReader  # noqa: E402
from capqc.config import ROOT, load_config  # noqa: E402
from capqc.contracts import AppState, Frame  # noqa: E402
from capqc.main import Pipeline  # noqa: E402
from capqc.ocr_engine import BackupReader, PrimaryReader  # noqa: E402
from capqc.sticker_reader import StickerReader  # noqa: E402

RATINGS = ["2.00", "2.25", "2.50", "3.15", "4.00"]


@pytest.fixture(scope="module")
def readers():
    return PrimaryReader(), BackupReader()


def photo(name):
    return cv2.imread(str(ROOT / "samples" / name))


def closed_box(name, area):
    """The box face from a photo, laid flat on a dark belt."""
    x, y, w, h = area
    face = photo(name)[y:y + h, x:x + w]
    image = cv2.resize(belt(), (3840, 2160))
    scale = 2400 / w
    face = cv2.resize(face, None, fx=scale, fy=scale)[:1700]
    image[200:200 + face.shape[0], 700:700 + face.shape[1]] = face
    return image


STICKER = closed_box("sticker_2.50_qty50.jpg", (700, 380, 1380, 760))
PLAIN_BOX = cv2.resize(box((235, 235, 235)), (3840, 2160))


class Line:
    def __init__(self, readers):
        cfg = load_config()
        self.lids, self.state = Fake(), AppState()
        self.pipe = Pipeline(cfg, self.state, CapacitorReader(cfg, *readers), self.lids, StickerReader(cfg, *readers),
                             alarm=lambda: None)
        self.index = 0

    def show(self, image, times):
        for _ in range(times):
            self.pipe.step(Frame(image, self.index, self.index / 30))
            self.index += 1

    def capacitor(self, rating):
        self.show(photo(f"belt_{rating}.jpg"), 12)
        self.show(belt(), 14)

    def fill(self, rating="2.50"):
        """The photos show one capacitor each; the others of the 50 are made up."""
        while self.pipe.session.capacitors_read < 50:
            self.pipe.session.add_capacitor(cap(rating))

    def finish(self, sticker=STICKER):
        self.lids.queue = [count()]
        self.show(box(BROWN), 8)
        self.show(belt(), 6)
        self.show(sticker, 26)
        return self.state.snapshot()


@pytest.mark.parametrize("rating", RATINGS)
def test_each_type_is_read_once(readers, rating):
    line = Line(readers)
    line.capacitor(rating)
    state = line.state.snapshot()
    assert (state["run_rating"], state["capacitors_read"], state["status"]) == (rating, 1, "GREEN")


@pytest.mark.parametrize("ratings,expected", [
    (["2.50"], "GREEN"),
    (["2.00"], "RED"),  # the sticker says 2.50
    (["2.50", "2.00"], "RED"),  # wrong type in the run
])
def test_whole_box(readers, ratings, expected):
    line = Line(readers)
    for rating in ratings:
        line.capacitor(rating)
    line.fill(ratings[0])
    verdict = line.finish()["verdict"]
    assert verdict["status"] == expected, verdict["reasons"]
    assert (verdict["label_rating"], verdict["label_quantity"]) == ("2.50", 50)


def test_box_without_sticker_is_red(readers):
    line = Line(readers)
    line.capacitor("2.50")
    verdict = line.finish(PLAIN_BOX)["verdict"]
    assert verdict["status"] == "RED"
    assert "No sticker" in verdict["reasons"]


def test_unread_capacitor_just_before_the_box_is_not_forgotten(readers):
    line = Line(readers)
    line.capacitor("2.50")
    for _ in range(48):
        line.pipe.session.add_capacitor(cap("2.50"))
    line.show(photo("belt_2.00.jpg"), 2)  # too short to read, then the box comes at once
    assert line.finish()["verdict"]["status"] != "GREEN"
