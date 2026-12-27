"""FastAPI operator screen for live Capacitor QC."""
from __future__ import annotations

import asyncio
import time
from typing import AsyncIterator

import cv2
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse

from capqc.config import ROOT
from capqc.contracts import AppState

_FRONTEND = ROOT / "frontend"
_NO_CACHE_HEADERS = {
    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
    "Pragma": "no-cache",
}
_FRAME_BOUNDARY = "frame"
_POLL_INTERVAL_SECONDS = 0.05
_KEEPALIVE_INTERVAL_SECONDS = 0.5


def _make_placeholder_jpeg() -> bytes:
    """Create a calm neutral placeholder JPEG shown before the first camera frame arrives."""
    img = np.full((360, 640, 3), (28, 34, 42), dtype=np.uint8)
    text = "Waiting for video"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 1.0
    thickness = 2
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x = max(10, (img.shape[1] - tw) // 2)
    y = max(th + 10, (img.shape[0] + th) // 2)
    cv2.putText(img, text, (x, y), font, scale, (210, 218, 226), thickness, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
    if not ok:
        raise RuntimeError("Failed to encode placeholder JPEG")
    return buf.tobytes()


_PLACEHOLDER_JPEG: bytes = _make_placeholder_jpeg()


def _mjpeg_chunk(jpeg: bytes) -> bytes:
    header = (
        f"--{_FRAME_BOUNDARY}\r\n"
        f"Content-Type: image/jpeg\r\n"
        f"Content-Length: {len(jpeg)}\r\n\r\n"
    ).encode("ascii")
    return header + jpeg + b"\r\n"


def create_app(state: AppState) -> FastAPI:
    """Create the FastAPI web app reading from a shared AppState."""
    app = FastAPI(title="Capacitor QC", docs_url=None, redoc_url=None, openapi_url=None)
    html_text = (_FRONTEND / "index.html").read_text(encoding="utf-8")

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(content=html_text, headers=_NO_CACHE_HEADERS)

    @app.get("/style.css")
    async def style() -> FileResponse:
        return FileResponse(_FRONTEND / "style.css", headers=_NO_CACHE_HEADERS)

    @app.get("/app.js")
    async def script() -> FileResponse:
        return FileResponse(_FRONTEND / "app.js", media_type="text/javascript", headers=_NO_CACHE_HEADERS)

    @app.get("/state")
    async def get_state() -> JSONResponse:
        return JSONResponse(content=state.snapshot(), headers=_NO_CACHE_HEADERS)

    @app.get("/log")
    async def get_log() -> JSONResponse:
        return JSONResponse(content=state.log(), headers=_NO_CACHE_HEADERS)

    @app.get("/video")
    async def get_video(request: Request) -> StreamingResponse:
        async def stream() -> AsyncIterator[bytes]:
            last_sent: bytes | None = None
            last_sent_at: float = 0.0
            # Yield immediately so clients work before the first real frame exists.
            initial = state.frame()
            if initial is not None:
                last_sent = initial
                yield _mjpeg_chunk(initial)
            else:
                last_sent = _PLACEHOLDER_JPEG
                yield _mjpeg_chunk(_PLACEHOLDER_JPEG)
            last_sent_at = time.monotonic()

            while True:
                if await request.is_disconnected():
                    break
                await asyncio.sleep(_POLL_INTERVAL_SECONDS)
                current = state.frame()
                frame_to_send = current if current is not None else _PLACEHOLDER_JPEG
                now = time.monotonic()
                if (
                    frame_to_send is not last_sent
                    or (now - last_sent_at) >= _KEEPALIVE_INTERVAL_SECONDS
                ):
                    last_sent = frame_to_send
                    last_sent_at = now
                    yield _mjpeg_chunk(frame_to_send)

        return StreamingResponse(
            stream(),
            media_type=f"multipart/x-mixed-replace; boundary={_FRAME_BOUNDARY}",
            headers=_NO_CACHE_HEADERS,
        )

    return app


__all__ = ["create_app"]
