"""Loads and checks config/config.yaml. Returns a plain nested dict."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional, Union

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATH = ROOT / "config" / "config.yaml"

_POSITIVE = {
    "box": ("quantity", "rows", "cols"),
    "capture": ("width", "height", "zoom", "bit_rate", "port"),
    "capacitor": ("frames", "agree", "min_length_px", "read_length_px", "aspect_min", "aspect_max", "lost_after_frames"),
    "lids": ("image_size", "frames", "agree"),
    "sticker": ("frames", "agree", "no_sticker_frames"),
    "scene": ("work_width", "settle_frames"),
    "web": ("port", "video_width"),
}
_SHARE = {
    "capacitor": ("min_confidence",),
    "lids": ("min_confidence",),
    "sticker": ("min_confidence",),
    "scene": ("box_min_area",),
}


class ConfigError(ValueError):
    """config.yaml is missing a setting or has a wrong value."""


def _number(cfg: dict, section: str, key: str) -> float:
    value = cfg.get(section, {}).get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{section}.{key} must be a number, found {value!r}")
    return value


def check(cfg: dict) -> dict:
    ratings = cfg.get("ratings")
    if not ratings or not all(isinstance(r, str) and re.fullmatch(r"\d{1,2}\.\d{2}", r) for r in ratings):
        raise ConfigError('ratings must be quoted text such as "2.50"')
    for section, keys in _POSITIVE.items():
        for key in keys:
            if _number(cfg, section, key) <= 0:
                raise ConfigError(f"{section}.{key} must be above 0")
    for section, keys in _SHARE.items():
        for key in keys:
            if not 0 < _number(cfg, section, key) <= 1:
                raise ConfigError(f"{section}.{key} must be between 0 and 1")
    box = cfg["box"]
    if box["rows"] * box["cols"] != box["quantity"]:
        raise ConfigError("box.rows x box.cols must equal box.quantity")
    for section in ("capacitor", "lids", "sticker"):
        if not cfg[section]["frames"] / 2 < cfg[section]["agree"] <= cfg[section]["frames"]:
            raise ConfigError(f"{section}.agree must be more than half of {section}.frames, and not above it")
    return cfg


def load_config(path: Optional[Union[str, Path]] = None) -> dict:
    """Read the settings. `lids.model` comes back as an absolute path."""
    path = Path(path) if path else DEFAULT_PATH
    try:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ConfigError(f"Settings file not found: {path}") from error
    if not isinstance(cfg, dict):
        raise ConfigError(f"Settings file is empty: {path}")
    check(cfg)
    cfg["lids"]["model"] = str(ROOT / cfg["lids"]["model"])
    if "rating_net" in cfg["capacitor"]:
        cfg["capacitor"]["rating_net"] = str(ROOT / cfg["capacitor"]["rating_net"])
    return cfg
