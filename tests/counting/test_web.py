"""Unit tests for the FastAPI operator screen."""
from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from capqc.contracts import AppState, BoxVerdict, Status
from capqc.web import create_app

EXPECTED_STATE_KEYS = {
    "scene",
    "status",
    "message",
    "run_rating",
    "capacitors_read",
    "last_capacitor",
    "count",
    "label",
    "verdict",
    "fps",
    "error",
    "time",
}


def _make_jpeg(colour: tuple[int, int, int] = (40, 180, 60)) -> bytes:
    img = np.full((120, 160, 3), colour, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    assert ok
    return buf.tobytes()


def test_web_routes_without_frame() -> None:
    state = AppState()
    app = create_app(state)
    with TestClient(app) as client:
        r_index = client.get("/")
        assert r_index.status_code == 200
        assert "text/html" in r_index.headers["content-type"]
        assert "Capacitor QC" in r_index.text

        r_state = client.get("/state")
        assert r_state.status_code == 200
        payload = r_state.json()
        assert set(payload.keys()) == EXPECTED_STATE_KEYS

        r_log = client.get("/log")
        assert r_log.status_code == 200
        assert r_log.json() == []

        with client.stream("GET", "/video") as r_video:
            assert r_video.status_code == 200
            assert "multipart/x-mixed-replace" in r_video.headers["content-type"]
            first_chunk = next(r_video.iter_bytes())
            assert b"Content-Type: image/jpeg" in first_chunk
            assert b"\xff\xd8" in first_chunk


def test_web_state_keys_and_log_newest_first() -> None:
    state = AppState()
    state.update(status=Status.GREEN, message="Found 50 / 50 lids", run_rating="2.50", capacitors_read=5)
    state.add_verdict(
        BoxVerdict(
            box_id=1,
            status=Status.GREEN,
            reasons=("All three checks passed",),
            rating="2.50",
            count=50,
            expected=50,
            label_rating="2.50",
            label_quantity=50,
            capacitors_read=5,
            finished_at=1000.0,
        )
    )
    state.add_verdict(
        BoxVerdict(
            box_id=2,
            status=Status.RED,
            reasons=("Expected 50, Found 48",),
            rating="2.50",
            count=48,
            expected=50,
            label_rating="2.50",
            label_quantity=50,
            capacitors_read=5,
            finished_at=2000.0,
        )
    )

    app = create_app(state)
    with TestClient(app) as client:
        snap = client.get("/state").json()
        assert set(snap.keys()) == EXPECTED_STATE_KEYS
        assert snap["status"] == "GREEN"
        assert snap["message"] == "Found 50 / 50 lids"
        assert snap["run_rating"] == "2.50"

        log = client.get("/log").json()
        assert [row["box_id"] for row in log] == [2, 1]
        assert log[0]["status"] == "RED"
        assert log[1]["status"] == "GREEN"


def test_web_video_with_frame_does_not_block_other_routes() -> None:
    state = AppState()
    jpeg = _make_jpeg((10, 200, 10))
    state.set_frame(jpeg)

    app = create_app(state)
    with TestClient(app) as client:
        with client.stream("GET", "/video") as r_video:
            assert r_video.status_code == 200
            chunk = next(r_video.iter_bytes())
            assert b"Content-Type: image/jpeg" in chunk
            assert jpeg in chunk

            # Other routes answer while /video stream is open.
            assert client.get("/state").status_code == 200
            assert client.get("/log").status_code == 200


def test_web_video_resends_unchanged_still_frame() -> None:
    state = AppState()
    jpeg = _make_jpeg((10, 200, 10))
    state.set_frame(jpeg)

    app = create_app(state)
    with TestClient(app) as client:
        with client.stream("GET", "/video") as r_video:
            assert r_video.status_code == 200
            buf = bytearray()
            for chunk in r_video.iter_bytes():
                buf.extend(chunk)
                if buf.count(jpeg) >= 2:
                    break
            assert buf.count(jpeg) >= 2


def test_web_layout_fills_height_and_sticker_two_lines() -> None:
    frontend = Path(__file__).resolve().parents[2] / "frontend"
    html = "".join((frontend / name).read_text(encoding="utf-8") for name in ("index.html", "style.css", "app.js"))

    # Video panel stretches to match the results column height instead of leaving an empty gap.
    assert "align-items: stretch" in html
    assert "video-panel" in html
    assert "flex: 1 1 auto" in html
    # Sticker tile shows rating and QTY on two lines rather than breaking after a separator.
    assert '"QTY " + String(label.quantity)' in html
    assert "tile-value-line" in html
    assert 'rVal + " · " + qVal' not in html


def test_web_index_offline_and_safety_rules() -> None:
    frontend = Path(__file__).resolve().parents[2] / "frontend"
    html = "".join((frontend / name).read_text(encoding="utf-8") for name in ("index.html", "style.css", "app.js"))

    # No external links or CDNs.
    assert not re.search(r"https?://", html)
    # Calm factory display: no gradients or glows.
    assert "gradient" not in html.lower()
    assert "box-shadow" not in html.lower()
    assert "text-shadow" not in html.lower()
    assert "prefers-reduced-motion" in html
    # All dynamic HTML escaping present.
    assert "function escapeHtml" in html
    # Old GREEN never stays on screen when error is set or /state disconnects.
    assert "NO CONNECTION" in html
    assert "if (err.length > 0)" in html


def test_web_camera_detect_button() -> None:
    frontend = Path(__file__).resolve().parents[2] / "frontend"
    html = "".join((frontend / name).read_text(encoding="utf-8") for name in ("index.html", "style.css", "app.js"))

    # Button sits outside the Adjust/checking rows so it stays visible in both modes.
    assert 'id="cameraDetectBtn"' in html
    assert html.index('id="cameraStartBtn"') < html.index('id="cameraDetectBtn"') < html.index('id="cameraError"')
    assert "Stop detecting" in html
    assert "Start detecting" in html
    assert "STOPPED" in html
    assert "Detection is off. Press Start detecting" in html
    assert "Detection is off" in html
    assert 'typeof data.detecting === "boolean"' in html
    assert "postCamera({ detecting: Boolean(nextDetecting) }" in html
