"""Joins the three checks of one box and decides the verdict."""
from __future__ import annotations

import time
from decimal import Decimal
from typing import List, Optional, Tuple

from capqc.contracts import BoxVerdict, CapacitorRead, CountResult, LabelRead, Status


class BoxSession:
    """Order on the belt: capacitors, then the open box, then the closed box.

    A sticker that comes before the count is refused, and a new capacitor clears an
    old count. Otherwise the result of one box could be used for the next one.
    """

    def __init__(self, cfg: dict) -> None:
        self._quantity = cfg["box"]["quantity"]
        self._box_id = 0
        self._start_run()

    def _start_run(self) -> None:
        self.run_rating: Optional[str] = None
        self.capacitors_read = 0
        self._capacitor_reds: List[str] = []
        self._capacitor_ambers = 0
        self._interrupted = False
        self._run_closed = False
        self._count: Optional[CountResult] = None

    def add_capacitor(self, read: CapacitorRead) -> Tuple[Status, str]:
        """Returns the result of this capacitor judged against the run."""
        self._count = None
        self._run_closed = False
        self.capacitors_read += 1
        if read.status is Status.GREEN and read.rating:
            if self.run_rating is None:
                self.run_rating = read.rating
            if read.rating == self.run_rating:
                return Status.GREEN, f"{read.rating} MFD"
            reason = f"Wrong type: {read.rating} in a {self.run_rating} run"
        elif read.status is Status.RED:
            reason = f"{read.reason}: {read.rating}" if read.rating else read.reason
        else:
            self._capacitor_ambers += 1
            return Status.AMBER, read.reason
        if reason not in self._capacitor_reds:
            self._capacitor_reds.append(reason)
        return Status.RED, reason

    def add_count(self, result: CountResult) -> None:
        """An unsure count never replaces a clear one of the same box."""
        if self._count is None or result.status is not Status.AMBER:
            self._count = result

    def box_arrived(self) -> bool:
        """The box is here, so no more capacitors come. True if fewer passed than fit in the box."""
        self._run_closed = True
        return self.capacitors_read < self._quantity

    def interrupt(self) -> None:
        """The video stopped: items may have passed unseen, so this box cannot be Green."""
        self._count = None
        self._interrupted = True

    def restart(self) -> None:
        """The operator starts again and nothing was read yet."""
        self._start_run()

    def clear_count(self) -> None:
        self._count = None

    @property
    def capacitor_reds(self) -> Tuple[str, ...]:
        reds = list(self._capacitor_reds)
        if self._run_closed and self.capacitors_read < self._quantity:
            reds.append(f"Only {self.capacitors_read} of {self._quantity} capacitors were read")
        return tuple(reds)

    @property
    def count(self) -> Optional[CountResult]:
        return self._count

    def add_label(self, label: LabelRead) -> Optional[BoxVerdict]:
        """Returns the verdict and starts the next run. None if the box was not counted yet."""
        if self._count is None:
            return None
        self._run_closed = True
        reds = list(self.capacitor_reds)
        ambers: List[str] = ["The video stopped during this box"] if self._interrupted else []
        if self._capacitor_ambers:
            ambers.append(f"{self._capacitor_ambers} capacitor(s) not clear")
        self._judge_count(self._count, reds, ambers)
        self._judge_label(label, reds, ambers)
        status = Status.RED if reds else Status.AMBER if ambers else Status.GREEN
        self._box_id += 1
        verdict = BoxVerdict(
            box_id=self._box_id,
            status=status,
            reasons=tuple(reds + ambers) or ("All three checks passed",),
            rating=self.run_rating,
            count=self._count.count,
            expected=self._quantity,
            label_rating=None if label.rating_value is None else str(label.rating_value),
            label_quantity=label.quantity,
            capacitors_read=self.capacitors_read,
            finished_at=time.time(),
        )
        self._start_run()
        return verdict

    def _judge_count(self, result: CountResult, reds: List[str], ambers: List[str]) -> None:
        if result.status is Status.RED:
            reds.append(result.reason)
        elif result.status is not Status.GREEN:
            ambers.append(result.reason)
        elif not result.count == result.expected == self._quantity:
            reds.append(f"Expected {self._quantity}, Found {result.count}")

    def _judge_label(self, label: LabelRead, reds: List[str], ambers: List[str]) -> None:
        if not label.sticker_found:
            reds.append("No sticker")
        elif label.status is Status.AMBER:
            ambers.append(label.reason)
        elif label.status is not Status.GREEN or label.rating_value is None or label.quantity is None:
            reds.append(label.reason or "Unreadable sticker")
        else:
            if label.quantity != self._quantity:
                reds.append(f"Sticker quantity is {label.quantity}, not {self._quantity}")
            if self.run_rating is not None and label.rating_value != Decimal(self.run_rating):
                reds.append(f"Sticker says {label.rating_value}, capacitors are {self.run_rating}")
