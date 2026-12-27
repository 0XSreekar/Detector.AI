"""Lid counting module (Goal 1: sample mode; Goal 2: 10 x 5 slot grid)."""
from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, List, Optional, Protocol, Sequence, Set, Tuple, Union

import numpy as np

from capqc.contracts import CountResult, Frame, Lid, ModelMissing, Overlay, Status
from capqc.slot_grid import GridAssignment, GridFit, Slot, assign, fit_grid, flip_grid_fit

Detection = Tuple[str, float, float, float, float]


class LidDetector(Protocol):
    names: Set[str]

    def detect(self, image: np.ndarray) -> List[Detection]:
        """Return (name, x, y, r, confidence) detections in pixels of the frame."""


@dataclass(frozen=True)
class _GridFrameVote:
    fit_ok: bool
    ambiguous: bool
    reason: str
    slot_states: Dict[Slot, str]
    extra_count: int
    centers: Optional[np.ndarray]
    unreliable: bool = False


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


def _deduplicate_same_class(detections: Sequence[Detection]) -> List[Detection]:
    """Keep the highest-confidence detection when two of the same class overlap.

    Two detections of the same class are merged when their centres are closer than
    1.5 times the mean of the two radii. Real touching neighbouring lids have centres
    about two radii apart and remain separate.
    Returns kept detections in the order the detector gave them.
    """
    ordered = sorted(enumerate(detections), key=lambda item: float(item[1][4]), reverse=True)
    kept: List[Tuple[int, Detection]] = []
    for idx, (name, x, y, r, conf) in ordered:
        fx, fy, fr, fconf = float(x), float(y), max(0.0, float(r)), float(conf)
        is_dup = False
        for _, (k_name, kx, ky, kr, _) in kept:
            if k_name != name:
                continue
            thresh = 1.5 * 0.5 * (fr + kr)
            dist = math.hypot(fx - kx, fy - ky)
            if (thresh > 0.0 and dist < thresh) or (thresh == 0.0 and dist == 0.0):
                is_dup = True
                break
        if not is_dup:
            kept.append((idx, (name, fx, fy, fr, fconf)))
    kept.sort(key=lambda item: item[0])
    return [det for _, det in kept]


def _partition_reliable_lids(
    detections: Sequence[Detection],
) -> Tuple[List[Detection], List[Detection], float]:
    """Separate unreliable lids (radius >= 1.5x or <= 0.6x median) when >= 3 lids exist.

    Returns (reliable_detections, unreliable_lids, median_radius).
    Non-lid detections (e.g. empty_slot) are always kept in reliable_detections.
    Note: >= 1.5x is used because a bounding box around two touching circular lids
    has mean radius 0.25 * (4r + 2r) = 1.5 * r.
    """
    lid_radii = [max(0.0, float(r)) for name, _, _, r, _ in detections if name == "lid"]
    if len(lid_radii) < 3:
        return list(detections), [], (float(np.median(lid_radii)) if lid_radii else 0.0)

    median_r = float(np.median(lid_radii))
    if median_r <= 0.0:
        return list(detections), [], median_r

    high = 1.5 * median_r
    low = 0.6 * median_r
    reliable: List[Detection] = []
    unreliable: List[Detection] = []
    for det in detections:
        name, x, y, r, conf = det
        fr = max(0.0, float(r))
        if name == "lid" and (fr >= high or fr <= low):
            unreliable.append((name, float(x), float(y), fr, float(conf)))
        else:
            reliable.append((name, float(x), float(y), fr, float(conf)))
    return reliable, unreliable, median_r


def _slots_touched_by_unreliable(
    centers: np.ndarray,
    unreliable_lids: Sequence[Detection],
    median_r: float,
    rows: int,
    cols: int,
) -> Set[Slot]:
    """Return every grid slot touched by an unreliable lid detection."""
    if not unreliable_lids:
        return set()
    steps: List[float] = []
    if rows > 1:
        steps.extend(np.linalg.norm(centers[1:, :, :] - centers[:-1, :, :], axis=2).ravel().tolist())
    if cols > 1:
        steps.extend(np.linalg.norm(centers[:, 1:, :] - centers[:, :-1, :], axis=2).ravel().tolist())
    half_pitch = 0.5 * float(np.min(steps)) if steps else 0.0

    touched: Set[Slot] = set()
    for _, ux, uy, ur, _ in unreliable_lids:
        reach = max(float(ur) + 0.35 * max(0.0, median_r), half_pitch)
        for r in range(rows):
            for c in range(cols):
                cx, cy = float(centers[r, c, 0]), float(centers[r, c, 1])
                if math.hypot(ux - cx, uy - cy) <= reach:
                    touched.add((r, c))
    return touched


def _collapse_close_points(detections: Sequence[Detection]) -> List[Tuple[float, float]]:
    """Collapse cross-class detections closer than one radius for grid fitting only."""
    ordered = sorted(detections, key=lambda d: float(d[4]), reverse=True)
    kept: List[Tuple[float, float, float]] = []
    for _, x, y, r, _ in ordered:
        fx, fy, fr = float(x), float(y), max(0.0, float(r))
        is_close = False
        for kx, ky, kr in kept:
            thresh = max(fr, kr)
            dist = math.hypot(fx - kx, fy - ky)
            if (thresh > 0.0 and dist < thresh) or (thresh == 0.0 and dist == 0.0):
                is_close = True
                break
        if not is_close:
            kept.append((fx, fy, fr))
    return [(x, y) for x, y, _ in kept]


def _extract_names(detector: LidDetector) -> Set[str]:
    raw = detector.names
    if isinstance(raw, dict):
        return {str(v) for v in raw.values()}
    return {str(v) for v in raw}


def _align_fit_to_previous(fit: GridFit, prev_centers: np.ndarray) -> GridFit:
    """Keep slot numbering consistent with the previous frame across movement or 180° flips."""
    if not fit.ok or fit.centers is None or fit.centers.shape != prev_centers.shape:
        return fit
    ks = (0, 1, 2, 3) if fit.rows == fit.cols else (0, 2)
    best_fit = fit
    best_err = float(np.mean(np.linalg.norm(fit.centers - prev_centers, axis=2)))
    for k in ks:
        if k == 0:
            continue
        cand = flip_grid_fit(fit, rot90_k=k)
        if not cand.ok or cand.centers is None:
            continue
        err = float(np.mean(np.linalg.norm(cand.centers - prev_centers, axis=2)))
        if err < best_err:
            best_err = err
            best_fit = cand
    return best_fit


def _slot_overlay_radius(centers: np.ndarray, rows: int, cols: int) -> int:
    steps: List[float] = []
    if rows > 1:
        steps.extend(np.linalg.norm(centers[1:, :, :] - centers[:-1, :, :], axis=2).ravel().tolist())
    if cols > 1:
        steps.extend(np.linalg.norm(centers[:, 1:, :] - centers[:, :-1, :], axis=2).ravel().tolist())
    if not steps:
        return 12
    return max(4, int(round(0.35 * float(np.median(steps)))))


class LidCounter:
    """Counts capacitor lids with sliding-window frame voting.

    - Sample mode (`sample=<expected_count>`): counts `lid` detections without a slot grid.
    - Full-box mode (`sample=None`): fits the `rows x cols` slot grid, assigns `lid` and
      `empty_slot` detections, aligns slot identities across frames, and votes per slot.
    """

    def __init__(
        self,
        cfg: dict,
        detector: Optional[LidDetector] = None,
        sample: Optional[int] = None,
    ) -> None:
        lids_cfg = cfg["lids"]
        box_cfg = cfg["box"]
        self._frames: int = int(lids_cfg["frames"])
        self._agree: int = int(lids_cfg["agree"])
        self._min_confidence: float = float(lids_cfg["min_confidence"])
        self._image_size: int = int(lids_cfg["image_size"])
        self._model_path = Path(lids_cfg["model"])
        self._rows: int = int(box_cfg["rows"])
        self._cols: int = int(box_cfg["cols"])
        self._expected: int = int(box_cfg["quantity"])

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

        # Sample-mode state.
        self._window: Deque[Optional[int]] = deque(maxlen=self._frames)
        self._last_lids: Tuple[Lid, ...] = ()
        self._last_unreliable_lids: List[Detection] = []
        self._last_result: Optional[CountResult] = None

        # Full-box slot-grid state.
        self._grid_window: Deque[_GridFrameVote] = deque(maxlen=self._frames)
        self._prev_centers: Optional[np.ndarray] = None
        self._last_kept: List[Detection] = []
        self._last_centers: Optional[np.ndarray] = None
        self._last_assignment: Optional[GridAssignment] = None
        self._last_touched_hidden: Set[Slot] = set()

    def update(self, frame: Union[Frame, np.ndarray]) -> Optional[CountResult]:
        image = frame.image if hasattr(frame, "image") else frame
        raw_detections: Sequence[Detection] = self._detector.detect(image)
        filtered: List[Detection] = [
            (name, float(x), float(y), float(r), float(conf))
            for name, x, y, r, conf in raw_detections
            if name in ("lid", "empty_slot") and float(conf) >= self._min_confidence
        ]
        reliable, unreliable_lids, median_r = _partition_reliable_lids(filtered)
        deduped = _deduplicate_same_class(reliable)

        if self._sample is not None:
            return self._update_sample(deduped, unreliable_lids)
        return self._update_grid(deduped, unreliable_lids, median_r)

    def _update_sample(
        self,
        detections: Sequence[Detection],
        unreliable_lids: Sequence[Detection] = (),
    ) -> Optional[CountResult]:
        lids = tuple(
            Lid(x=float(x), y=float(y), r=float(r), confidence=float(conf))
            for name, x, y, r, conf in detections
            if name == "lid"
        )
        self._last_lids = lids
        self._last_unreliable_lids = list(unreliable_lids)
        if unreliable_lids:
            self._window.append(None)
        else:
            self._window.append(len(lids))

        if len(self._window) < self._frames:
            self._last_result = None
            return None

        n_frames = len(self._window)
        unclear_votes = sum(1 for v in self._window if v is None)
        clear_counts = Counter(v for v in self._window if v is not None)
        if clear_counts:
            top_count, votes = clear_counts.most_common(1)[0]
        else:
            top_count, votes = len(lids), 0

        if votes >= self._agree:
            if top_count == self._sample:
                if unclear_votes > 0:
                    status = Status.AMBER
                    extra = 0
                    votes = unclear_votes
                    reason = (
                        f"Unreliable lid detection in {unclear_votes}/{n_frames} frame(s)"
                    )
                else:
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
            if unclear_votes > 0 and unclear_votes >= votes:
                votes = unclear_votes
                reason = (
                    f"Unreliable lid detection in {unclear_votes}/{n_frames} frame(s)"
                )
            else:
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

    def _update_grid(
        self,
        detections: Sequence[Detection],
        unreliable_lids: Sequence[Detection] = (),
        median_r: float = 0.0,
    ) -> Optional[CountResult]:
        kept: List[Detection] = list(detections)
        lids = tuple(
            Lid(x=x, y=y, r=r, confidence=conf)
            for name, x, y, r, conf in kept
            if name == "lid"
        )
        self._last_kept = kept
        self._last_lids = lids
        self._last_unreliable_lids = list(unreliable_lids)
        has_unreliable = bool(unreliable_lids)

        points = _collapse_close_points(kept)
        fit = fit_grid(points, rows=self._rows, cols=self._cols)
        if fit.ok and self._prev_centers is not None:
            fit = _align_fit_to_previous(fit, self._prev_centers)

        if fit.ok:
            assignment = assign(fit, kept)
            if assignment.ok:
                touched_hidden = (
                    _slots_touched_by_unreliable(
                        fit.centers, unreliable_lids, median_r, self._rows, self._cols
                    )
                    if (has_unreliable and fit.centers is not None)
                    else set()
                )
                self._prev_centers = fit.centers
                self._last_centers = fit.centers
                self._last_assignment = assignment
                self._last_touched_hidden = touched_hidden
                slot_states: Dict[Slot, str] = {}
                for slot in assignment.filled:
                    slot_states[slot] = "filled"
                for slot in assignment.empty:
                    slot_states[slot] = "empty"
                for slot in assignment.hidden:
                    slot_states[slot] = "hidden"
                for slot in touched_hidden:
                    slot_states[slot] = "hidden"
                self._grid_window.append(
                    _GridFrameVote(
                        fit_ok=True,
                        ambiguous=False,
                        reason="",
                        slot_states=slot_states,
                        extra_count=len(assignment.extra_lids),
                        centers=fit.centers,
                        unreliable=has_unreliable,
                    )
                )
            else:
                self._last_centers = None
                self._last_assignment = assignment
                self._last_touched_hidden = set()
                self._grid_window.append(
                    _GridFrameVote(
                        fit_ok=False,
                        ambiguous=assignment.ambiguous,
                        reason=assignment.reason,
                        slot_states={},
                        extra_count=0,
                        centers=None,
                        unreliable=has_unreliable,
                    )
                )
        else:
            self._last_centers = None
            self._last_assignment = None
            self._last_touched_hidden = set()
            self._grid_window.append(
                _GridFrameVote(
                    fit_ok=False,
                    ambiguous=fit.ambiguous,
                    reason=fit.reason,
                    slot_states={},
                    extra_count=0,
                    centers=None,
                    unreliable=has_unreliable,
                )
            )

        if len(self._grid_window) < self._frames:
            self._last_result = None
            return None

        result = self._decide_grid_result(lids)
        self._last_result = result
        return result

    def _decide_grid_result(self, lids: Tuple[Lid, ...]) -> CountResult:
        n_frames = len(self._grid_window)
        valid_frames = [fv for fv in self._grid_window if fv.fit_ok]

        if len(valid_frames) < self._agree:
            bad_reasons = [fv.reason for fv in self._grid_window if not fv.fit_ok and fv.reason]
            reason = (
                Counter(bad_reasons).most_common(1)[0][0]
                if bad_reasons
                else f"Grid fit unstable ({len(valid_frames)}/{n_frames} valid frames)"
            )
            return CountResult(
                status=Status.AMBER,
                count=len(lids),
                expected=self._expected,
                missing=(),
                hidden=(),
                extra=0,
                votes=len(self._grid_window) - len(valid_frames),
                frames=n_frames,
                reason=reason,
                lids=lids,
            )

        # Vote per slot across all frames in the window (invalid frames count as hidden).
        filled: List[Slot] = []
        missing: List[Slot] = []
        hidden: List[Slot] = []
        filled_votes_map: Dict[Slot, int] = {}
        empty_votes_map: Dict[Slot, int] = {}
        hidden_votes_map: Dict[Slot, int] = {}

        for r in range(self._rows):
            for c in range(self._cols):
                slot = (r, c)
                f_votes = sum(
                    1 for fv in self._grid_window if fv.fit_ok and fv.slot_states.get(slot) == "filled"
                )
                e_votes = sum(
                    1 for fv in self._grid_window if fv.fit_ok and fv.slot_states.get(slot) == "empty"
                )
                h_votes = n_frames - f_votes - e_votes
                if f_votes >= self._agree:
                    filled.append(slot)
                    filled_votes_map[slot] = f_votes
                elif e_votes >= self._agree:
                    missing.append(slot)
                    empty_votes_map[slot] = e_votes
                else:
                    hidden.append(slot)
                    hidden_votes_map[slot] = max(f_votes, e_votes, h_votes)

        # Vote on extra lids across all frames (invalid frames contribute no zero-extra vote).
        extra_counts = Counter(fv.extra_count for fv in valid_frames)
        zero_extra_votes = extra_counts.get(0, 0)
        nonzero_extra_frames = sum(1 for fv in valid_frames if fv.extra_count > 0)

        extra = 0
        extra_votes = zero_extra_votes
        extra_uncertain = False
        if zero_extra_votes >= self._agree:
            extra = 0
            extra_votes = zero_extra_votes
        elif nonzero_extra_frames >= self._agree:
            nonzero_counts = Counter(fv.extra_count for fv in valid_frames if fv.extra_count > 0)
            top_extra, top_extra_votes = nonzero_counts.most_common(1)[0]
            if top_extra_votes >= self._agree:
                extra = top_extra
                extra_votes = top_extra_votes
            else:
                extra = min(fv.extra_count for fv in valid_frames if fv.extra_count > 0)
                extra_votes = nonzero_extra_frames
        else:
            extra_uncertain = True
            extra = 0
            extra_votes = max(zero_extra_votes, nonzero_extra_frames)

        count = len(filled) + extra
        missing_t = tuple(missing)
        hidden_t = tuple(hidden)
        unreliable_votes = sum(1 for fv in self._grid_window if fv.unreliable)

        if missing_t or extra > 0:
            status = Status.RED
            vote_parts: List[int] = []
            details: List[str] = []
            if missing_t:
                vote_parts.append(min(empty_votes_map[s] for s in missing_t))
                details.append(f"{len(missing_t)} empty slot(s) seen")
            if extra > 0:
                vote_parts.append(extra_votes)
                details.append(f"{extra} extra lid(s)")
            if hidden_t:
                details.append(f"{len(hidden_t)} hidden slot(s) - move the wires")
            votes = min(vote_parts)
            reason = f"Expected {self._expected}, Found {count} ({', '.join(details)})"
        elif hidden_t or extra_uncertain:
            status = Status.AMBER
            if hidden_t and extra_uncertain:
                votes = min(min(hidden_votes_map[s] for s in hidden_t), extra_votes)
                reason = (
                    f"Move the wires: {len(hidden_t)} hidden slot(s) and frames disagree on extra lids"
                )
            elif hidden_t:
                votes = min(hidden_votes_map[s] for s in hidden_t)
                reason = f"Move the wires: {len(hidden_t)} hidden slot(s)"
            else:
                votes = extra_votes
                reason = "Frames disagree on extra lid count"
        elif unreliable_votes > 0:
            status = Status.AMBER
            votes = unreliable_votes
            reason = f"Unreliable lid detection in {unreliable_votes}/{n_frames} frame(s)"
        elif len(filled) == self._expected and extra == 0:
            status = Status.GREEN
            votes = min(
                min(filled_votes_map[s] for s in filled) if filled else n_frames,
                zero_extra_votes,
            )
            reason = f"Found {count} / {self._expected} lids ({votes}/{n_frames} frames agree)"
        else:
            status = Status.AMBER
            votes = len(valid_frames)
            reason = f"Count uncertain: {count} / {self._expected}"

        return CountResult(
            status=status,
            count=count,
            expected=self._expected,
            missing=missing_t,
            hidden=hidden_t,
            extra=extra,
            votes=votes,
            frames=n_frames,
            reason=reason,
            lids=lids,
        )

    def overlays(self) -> List[Overlay]:
        if self._sample is not None:
            status = self._last_result.status if self._last_result is not None else Status.NONE
            overlays = [
                Overlay(
                    kind="circle",
                    points=((int(round(lid.x)), int(round(lid.y))),),
                    status=status,
                    text=f"{lid.confidence:.2f}",
                    radius=max(1, int(round(lid.r))),
                )
                for lid in self._last_lids
            ]
            for _, x, y, r, _ in self._last_unreliable_lids:
                overlays.append(
                    Overlay(
                        kind="circle",
                        points=((int(round(x)), int(round(y))),),
                        status=Status.AMBER,
                        text="?",
                        radius=max(1, int(round(r))),
                    )
                )
            return overlays

        overlays: List[Overlay] = []
        assignment = self._last_assignment
        centers = self._last_centers
        if assignment is not None and assignment.ok and centers is not None:
            extra_set = set(assignment.extra_lids)
            hidden_set = set(assignment.hidden) | self._last_touched_hidden
            for idx, (name, x, y, r, conf) in enumerate(self._last_kept):
                pt = (int(round(x)), int(round(y)))
                rad = max(1, int(round(r)))
                if name == "lid":
                    if idx in extra_set:
                        overlays.append(Overlay("circle", (pt,), Status.RED, "extra", rad))
                    elif assignment.lid_to_slot.get(idx) in hidden_set:
                        overlays.append(Overlay("circle", (pt,), Status.AMBER, "?", rad))
                    else:
                        overlays.append(Overlay("circle", (pt,), Status.GREEN, f"{conf:.2f}", rad))
                elif name == "empty_slot":
                    if (
                        idx in assignment.hole_to_slot
                        and assignment.hole_to_slot[idx] not in hidden_set
                    ):
                        overlays.append(Overlay("circle", (pt,), Status.RED, "empty", rad))
            for _, x, y, r, _ in self._last_unreliable_lids:
                overlays.append(
                    Overlay(
                        "circle",
                        ((int(round(x)), int(round(y))),),
                        Status.AMBER,
                        "?",
                        max(1, int(round(r))),
                    )
                )
            slot_rad = _slot_overlay_radius(centers, self._rows, self._cols)
            for r_idx, c_idx in sorted(hidden_set):
                cx, cy = centers[r_idx, c_idx]
                overlays.append(
                    Overlay("circle", ((int(round(cx)), int(round(cy))),), Status.AMBER, "?", slot_rad)
                )
            return overlays

        for name, x, y, r, conf in self._last_kept:
            pt = (int(round(x)), int(round(y)))
            rad = max(1, int(round(r)))
            st = Status.AMBER if name == "lid" else Status.RED
            label = f"{conf:.2f}" if name == "lid" else "empty"
            overlays.append(Overlay("circle", (pt,), st, label, rad))
        for _, x, y, r, _ in self._last_unreliable_lids:
            overlays.append(
                Overlay(
                    "circle",
                    ((int(round(x)), int(round(y))),),
                    Status.AMBER,
                    "?",
                    max(1, int(round(r))),
                )
            )
        return overlays

    def reset(self) -> None:
        self._window.clear()
        self._grid_window.clear()
        self._prev_centers = None
        self._last_lids = ()
        self._last_unreliable_lids = []
        self._last_kept = []
        self._last_centers = None
        self._last_assignment = None
        self._last_touched_hidden = set()
        self._last_result = None