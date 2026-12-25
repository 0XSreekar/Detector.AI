"""Fakes and small builders shared by the integration tests."""
from decimal import Decimal

from capqc.contracts import CapacitorRead, CountResult, LabelRead, Status


def cap(rating="2.50", status=Status.GREEN, reason="read"):
    return CapacitorRead(1, status, rating, 0.99, 5, 5, reason, (0, 0, 10, 10))


def count(n=50, status=None, reason=None, missing=(), hidden=()):
    status = status or (Status.GREEN if n == 50 else Status.RED)
    return CountResult(status, n, 50, tuple(missing), tuple(hidden), max(0, n - 50), 5, 5,
                       reason or f"Expected 50, Found {n}")


def label(rating="2.50", quantity=50, status=Status.GREEN, found=True, reason="read"):
    return LabelRead(status, found, None if rating is None else Decimal(rating), quantity, "", 0.99, reason)


NO_STICKER = label(None, None, Status.RED, False, "No sticker")


def full(caps):
    """The same run with good capacitors added up to the 50 that belong to a box."""
    return list(caps) + [caps[0] if caps[0].rating else cap()] * (50 - len(caps))
