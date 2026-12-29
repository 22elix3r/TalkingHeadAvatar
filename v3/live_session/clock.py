"""Exact 48 kHz / 30 Hz integer sample clock, pacing, and bounded timing statistics."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import math
import time
from typing import Any

from v3.live_session.contracts import SAMPLE_RATE_HZ, SAMPLES_PER_TICK, VIDEO_FPS

NS_PER_SECOND: int = 1_000_000_000


def pts_for_tick(tick_index: int) -> int:
    """Return exact 48 kHz sample PTS for zero-based tick index."""
    if tick_index < 0:
        raise ValueError(f"tick_index must be >= 0, got {tick_index}")
    return tick_index * SAMPLES_PER_TICK


def tick_interval_samples(pts: int) -> tuple[int, int]:
    """Return half-open [pts, pts + 1600) sample interval at 48 kHz."""
    if pts < 0 or pts % SAMPLES_PER_TICK != 0:
        raise ValueError(f"pts must be a non-negative multiple of {SAMPLES_PER_TICK}, got {pts}")
    return pts, pts + SAMPLES_PER_TICK


def sample_offset_ns(samples: int, sample_rate_hz: int = SAMPLE_RATE_HZ) -> int:
    """Exact integer nanosecond offset for `samples` at `sample_rate_hz` with zero cumulative drift."""
    if samples < 0:
        raise ValueError(f"samples must be >= 0, got {samples}")
    if sample_rate_hz <= 0:
        raise ValueError(f"sample_rate_hz must be > 0, got {sample_rate_hz}")
    return (samples * NS_PER_SECOND) // sample_rate_hz


class EpochPacer:
    """Drift-free tick pacer anchored per epoch with bounded catch-up after stalls."""

    def __init__(
        self,
        *,
        tick_period_s: float | None = None,
        max_catchup_ticks: int = 1,
    ) -> None:
        self._tick_period_s = tick_period_s
        self._max_catchup_ticks = max_catchup_ticks
        self._anchor_ns: int = 0
        self._anchored: bool = False
        self._nominal_period_ns: int = (
            NS_PER_SECOND // VIDEO_FPS
            if tick_period_s is None
            else int(round(float(tick_period_s) * NS_PER_SECOND))
        )

    @property
    def nominal_period_ns(self) -> int:
        return self._nominal_period_ns

    def reset(self, now_ns: int | None = None) -> None:
        """Reset pacing anchor for a new epoch so tick 0 starts immediately."""
        self._anchor_ns = time.monotonic_ns() if now_ns is None else int(now_ns)
        self._anchored = True

    def offset_ns_for_tick(self, tick_index: int) -> int:
        """Return target monotonic offset (ns) from epoch anchor for `tick_index`."""
        if tick_index <= 0:
            return 0
        if self._tick_period_s is None:
            # Exact rational 48 kHz / 30 Hz: 3 ticks == 100_000_000 ns exactly.
            return (tick_index * NS_PER_SECOND) // VIDEO_FPS
        if self._tick_period_s == 0.0:
            return 0
        return int(round(tick_index * float(self._tick_period_s) * NS_PER_SECOND))

    def deadline_ns(self, tick_index: int) -> int:
        """Return target monotonic deadline (ns) for `tick_index`."""
        if not self._anchored:
            self.reset()
        return self._anchor_ns + self.offset_ns_for_tick(tick_index)

    def reanchor_for_tick(self, tick_index: int, now_ns: int) -> None:
        """Re-anchor clock so `tick_index` is due at `now_ns` without burst debt."""
        self._anchor_ns = int(now_ns) - self.offset_ns_for_tick(tick_index)
        self._anchored = True

    def evaluate_lateness(self, tick_index: int, now_ns: int) -> int:
        """Return lateness (ns) beyond `tick_index`'s deadline and clamp excessive burst debt.

        If `now_ns` exceeds the deadline by more than `max_catchup_ticks` periods,
        the anchor advances to prevent runaway bursts after a slow render or pause.
        """
        if not self._anchored:
            self.reset(now_ns)
            return 0
        if self._tick_period_s == 0.0:
            return 0
        deadline = self.deadline_ns(tick_index)
        lateness = max(0, int(now_ns) - deadline)
        max_debt_ns = self._max_catchup_ticks * max(1, self._nominal_period_ns)
        if lateness > max_debt_ns:
            self.reanchor_for_tick(tick_index, now_ns)
        return lateness


@dataclass(frozen=True)
class LatencyStats:
    """Bounded window timing statistics in integer nanoseconds."""

    count: int
    min_ns: int | None
    p50_ns: int | None
    p95_ns: int | None
    max_ns: int | None
    last_ns: int | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BoundedLatencyTracker:
    """O(1)-memory rolling latency recorder with exact lifetime min/max and windowed percentiles."""

    def __init__(self, *, window_size: int = 1024) -> None:
        if window_size < 1:
            raise ValueError("window_size must be >= 1")
        self._window: deque[int] = deque(maxlen=window_size)
        self._count: int = 0
        self._min_ns: int | None = None
        self._max_ns: int | None = None
        self._last_ns: int | None = None

    def record(self, duration_ns: int) -> None:
        val = max(0, int(duration_ns))
        self._window.append(val)
        self._count += 1
        self._last_ns = val
        if self._min_ns is None or val < self._min_ns:
            self._min_ns = val
        if self._max_ns is None or val > self._max_ns:
            self._max_ns = val

    def snapshot(self) -> LatencyStats:
        if self._count == 0:
            return LatencyStats(
                count=0,
                min_ns=None,
                p50_ns=None,
                p95_ns=None,
                max_ns=None,
                last_ns=None,
            )
        ordered = sorted(self._window)
        n = len(ordered)
        p50_idx = min(n - 1, max(0, int(math.ceil(0.50 * n)) - 1))
        p95_idx = min(n - 1, max(0, int(math.ceil(0.95 * n)) - 1))
        return LatencyStats(
            count=self._count,
            min_ns=self._min_ns,
            p50_ns=ordered[p50_idx],
            p95_ns=ordered[p95_idx],
            max_ns=self._max_ns,
            last_ns=self._last_ns,
        )
