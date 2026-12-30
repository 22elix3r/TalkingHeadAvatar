"""Exact 48 kHz / 30 Hz integer sample clock, AudioWorklet drift servo, ClockMapping, and timing stats."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import math
import time
from typing import Any

from v3.live_session.contracts import SAMPLE_RATE_HZ, SAMPLES_PER_TICK, VIDEO_FPS

NS_PER_SECOND: int = 1_000_000_000
CAPTURE_SAMPLE_RATE_HZ: int = 16_000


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


@dataclass(frozen=True)
class ClockMapping:
    """Explicit affine mapping between two independent hardware/software clocks.

    Positive `drift_ppm` means `source_clock_id` runs faster than `target_clock_id`
    (i.e. d(source_ns) / d(target_ns) = 1 + drift_ppm * 1e-6).
    """

    source_clock_id: str
    target_clock_id: str
    offset_ns: int
    drift_ppm: float
    uncertainty_ns: int
    anchor_source_ns: int = 0
    anchor_target_ns: int = 0
    sample_count: int = 0
    last_updated_ns: int = 0

    def source_to_target_ns(self, source_ns: int) -> int:
        """Convert a timestamp from `source_clock_id` into `target_clock_id`."""
        rate = 1.0 + (float(self.drift_ppm) * 1e-6)
        ds = float(int(source_ns) - self.anchor_source_ns)
        return self.anchor_target_ns + int(round(ds / rate))

    def target_to_source_ns(self, target_ns: int) -> int:
        """Convert a timestamp from `target_clock_id` into `source_clock_id`."""
        rate = 1.0 + (float(self.drift_ppm) * 1e-6)
        dt = float(int(target_ns) - self.anchor_target_ns)
        return self.anchor_source_ns + int(round(dt * rate))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ClockMappingEstimator:
    """Online ordinary-least-squares clock skew & offset estimator with bounded uncertainty.

    Keeps capture (e.g. 16 kHz mic) and playout (48 kHz browser AudioWorklet) timelines
    strictly separate so quartz drift on one device never contaminates the other.
    """

    def __init__(
        self,
        *,
        source_clock_id: str,
        target_clock_id: str = "host-monotonic",
        max_drift_ppm: float = 1_000.0,
        min_span_s: float = 0.5,
        initial_uncertainty_ns: int = 20_000_000,
    ) -> None:
        self.source_clock_id = str(source_clock_id)
        self.target_clock_id = str(target_clock_id)
        self._max_drift_ppm = float(max_drift_ppm)
        self._min_span_s = float(min_span_s)
        self._initial_uncertainty_ns = int(initial_uncertainty_ns)
        self.reset()

    def reset(self) -> None:
        self._n: int = 0
        self._s0_ns: int = 0
        self._t0_ns: int = 0
        self._last_t_ns: int = 0
        self._sum_x: float = 0.0
        self._sum_y: float = 0.0
        self._sum_xx: float = 0.0
        self._sum_xy: float = 0.0
        self._ewma_abs_resid_ns: float = float(self._initial_uncertainty_ns)
        self._mapping = ClockMapping(
            source_clock_id=self.source_clock_id,
            target_clock_id=self.target_clock_id,
            offset_ns=0,
            drift_ppm=0.0,
            uncertainty_ns=self._initial_uncertainty_ns,
            anchor_source_ns=0,
            anchor_target_ns=0,
            sample_count=0,
            last_updated_ns=0,
        )

    @property
    def mapping(self) -> ClockMapping:
        return self._mapping

    def update(self, *, source_ns: int, target_ns: int) -> ClockMapping:
        """Observe one paired `(source_ns, target_ns)` timestamp reading."""
        s_ns = int(source_ns)
        t_ns = int(target_ns)
        if self._n == 0:
            self._s0_ns = s_ns
            self._t0_ns = t_ns
            self._last_t_ns = t_ns
            self._n = 1
            self._mapping = ClockMapping(
                source_clock_id=self.source_clock_id,
                target_clock_id=self.target_clock_id,
                offset_ns=t_ns - s_ns,
                drift_ppm=0.0,
                uncertainty_ns=self._initial_uncertainty_ns,
                anchor_source_ns=s_ns,
                anchor_target_ns=t_ns,
                sample_count=1,
                last_updated_ns=t_ns,
            )
            return self._mapping

        x_s = (t_ns - self._t0_ns) / float(NS_PER_SECOND)
        y_s = ((s_ns - self._s0_ns) - (t_ns - self._t0_ns)) / float(NS_PER_SECOND)
        self._n += 1
        self._last_t_ns = t_ns
        self._sum_x += x_s
        self._sum_y += y_s
        self._sum_xx += x_s * x_s
        self._sum_xy += x_s * y_s

        denom = self._n * self._sum_xx - self._sum_x * self._sum_x
        if x_s >= self._min_span_s and denom > 1e-12:
            slope = (self._n * self._sum_xy - self._sum_x * self._sum_y) / denom
            drift_ppm = max(-self._max_drift_ppm, min(self._max_drift_ppm, slope * 1e6))
            intercept_s = (self._sum_y - (drift_ppm * 1e-6) * self._sum_x) / float(self._n)
            pred_y_s = (drift_ppm * 1e-6) * x_s + intercept_s
            resid_ns = abs(y_s - pred_y_s) * float(NS_PER_SECOND)
            if self._n <= 5:
                self._ewma_abs_resid_ns = resid_ns
            else:
                self._ewma_abs_resid_ns = 0.85 * self._ewma_abs_resid_ns + 0.15 * resid_ns
            uncertainty_ns = max(500_000, int(round(3.0 * self._ewma_abs_resid_ns)))
            offset_ns = (self._t0_ns - self._s0_ns) - int(round(intercept_s * float(NS_PER_SECOND)))
        else:
            drift_ppm = 0.0
            offset_ns = self._t0_ns - self._s0_ns
            uncertainty_ns = self._initial_uncertainty_ns

        self._mapping = ClockMapping(
            source_clock_id=self.source_clock_id,
            target_clock_id=self.target_clock_id,
            offset_ns=offset_ns,
            drift_ppm=round(drift_ppm, 3),
            uncertainty_ns=uncertainty_ns,
            anchor_source_ns=self._s0_ns,
            anchor_target_ns=self._t0_ns,
            sample_count=self._n,
            last_updated_ns=t_ns,
        )
        return self._mapping


class AudioWorkletDriftServo:
    """Critically damped PI clock-drift servo driven by browser AudioWorklet played-sample acks.

    Maintains exact 1,600 samples/tick (zero audio resampling or word dropping) while locking
    host tick production rate to the physical audio DAC crystal so receiver queue depth remains
    centered around `target_lead_samples` with zero drift accumulation and zero starvation over
    10+ minute calls under +/-200..500 ppm crystal skew.
    """

    def __init__(
        self,
        *,
        sample_rate_hz: int = SAMPLE_RATE_HZ,
        target_lead_samples: float | None = None,
        max_drift_ppm: float = 500.0,
        max_rate_adjust_ppm: float = 2_500.0,
        natural_freq_rad_s: float = 0.25,
        damping_ratio: float = 1.0,
    ) -> None:
        self._sample_rate_hz = int(sample_rate_hz)
        self._configured_target_lead = target_lead_samples
        self._max_drift_ppm = float(max_drift_ppm)
        self._max_rate_adjust_ppm = float(max_rate_adjust_ppm)
        self._kp_ppm_per_s = 2.0 * float(damping_ratio) * float(natural_freq_rad_s) * 1e6
        self._ki_ppm_per_s2 = (float(natural_freq_rad_s) ** 2) * 1e6
        self._estimator = ClockMappingEstimator(
            source_clock_id="browser-audioworklet-48k",
            target_clock_id="host-monotonic",
            max_drift_ppm=max(1_000.0, self._max_drift_ppm * 2.0),
        )
        self.reset()

    def reset(self) -> None:
        self._estimator.reset()
        self._target_lead_samples: float | None = (
            None if self._configured_target_lead is None else float(self._configured_target_lead)
        )
        self._integral_ppm: float = 0.0
        self._rate_adjust_ppm: float = 0.0
        self._last_ack_ns: int | None = None
        self._last_queue_error_samples: float = 0.0
        self._max_abs_queue_error_samples: float = 0.0
        self._ack_count: int = 0

    @property
    def rate_adjust_ppm(self) -> float:
        """Signed host tick-rate correction in ppm (+ppm shortens host period)."""
        return self._rate_adjust_ppm

    @property
    def integral_drift_ppm(self) -> float:
        """Estimated steady-state crystal frequency skew in ppm."""
        return self._integral_ppm

    @property
    def clock_mapping(self) -> ClockMapping:
        m = self._estimator.mapping
        if m.sample_count >= 15:
            return m
        # Before OLS has enough span, expose PI integral estimate with conservative uncertainty.
        return ClockMapping(
            source_clock_id=m.source_clock_id,
            target_clock_id=m.target_clock_id,
            offset_ns=m.offset_ns,
            drift_ppm=round(self._integral_ppm, 3),
            uncertainty_ns=m.uncertainty_ns,
            anchor_source_ns=m.anchor_source_ns,
            anchor_target_ns=m.anchor_target_ns,
            sample_count=m.sample_count,
            last_updated_ns=m.last_updated_ns,
        )

    @property
    def target_lead_samples(self) -> float | None:
        return self._target_lead_samples

    @property
    def last_queue_error_samples(self) -> float:
        return self._last_queue_error_samples

    @property
    def max_abs_queue_error_samples(self) -> float:
        return self._max_abs_queue_error_samples

    def observe_ack(
        self,
        *,
        ack_monotonic_ns: int,
        played_sample: int,
        produced_samples: int,
        queued_samples: int | None = None,
        reported_drift_ppm: float | None = None,
    ) -> float:
        """Process one browser AudioWorklet ack and return updated `rate_adjust_ppm`."""
        now_ns = int(ack_monotonic_ns)
        played = max(0, int(played_sample))
        produced = max(0, int(produced_samples))

        played_ns = sample_offset_ns(played, self._sample_rate_hz)
        self._estimator.update(source_ns=played_ns, target_ns=now_ns)

        q_samples = (
            float(max(0, int(queued_samples)))
            if queued_samples is not None
            else float(max(0, produced - played))
        )
        if self._target_lead_samples is None:
            self._target_lead_samples = max(float(SAMPLES_PER_TICK), q_samples)

        err_samples = self._target_lead_samples - q_samples
        self._last_queue_error_samples = err_samples
        if abs(err_samples) > self._max_abs_queue_error_samples:
            self._max_abs_queue_error_samples = abs(err_samples)
        err_s = err_samples / float(self._sample_rate_hz)

        if self._last_ack_ns is None:
            dt_s = SAMPLES_PER_TICK / float(self._sample_rate_hz)
        else:
            dt_s = max(0.005, min(0.25, (now_ns - self._last_ack_ns) / float(NS_PER_SECOND)))
        self._last_ack_ns = now_ns
        self._ack_count += 1

        # PI controller with anti-windup clamping.
        self._integral_ppm += self._ki_ppm_per_s2 * err_s * dt_s
        if reported_drift_ppm is not None and math.isfinite(float(reported_drift_ppm)):
            clamped_rep = max(-self._max_drift_ppm, min(self._max_drift_ppm, float(reported_drift_ppm)))
            self._integral_ppm = 0.9 * self._integral_ppm + 0.1 * clamped_rep
        self._integral_ppm = max(-self._max_drift_ppm, min(self._max_drift_ppm, self._integral_ppm))

        prop_ppm = self._kp_ppm_per_s * err_s
        total_ppm = self._integral_ppm + prop_ppm
        self._rate_adjust_ppm = max(
            -self._max_rate_adjust_ppm,
            min(self._max_rate_adjust_ppm, total_ppm),
        )
        return self._rate_adjust_ppm


class EpochPacer:
    """Drift-free tick pacer anchored per epoch with optional AudioWorklet drift servo."""

    def __init__(
        self,
        *,
        tick_period_s: float | None = None,
        max_catchup_ticks: int = 1,
        enable_drift_servo: bool = False,
        target_lead_samples: float | None = None,
        max_drift_ppm: float = 500.0,
    ) -> None:
        self._tick_period_s = tick_period_s
        self._max_catchup_ticks = max_catchup_ticks
        self._enable_drift_servo = bool(enable_drift_servo)
        self._anchor_ns: int = 0
        self._anchored: bool = False
        self._nominal_period_ns: int = (
            NS_PER_SECOND // VIDEO_FPS
            if tick_period_s is None
            else int(round(float(tick_period_s) * NS_PER_SECOND))
        )
        self._nominal_period_f_ns: float = (
            float(NS_PER_SECOND) / float(VIDEO_FPS)
            if tick_period_s is None
            else float(tick_period_s) * float(NS_PER_SECOND)
        )
        self._servo = AudioWorkletDriftServo(
            target_lead_samples=target_lead_samples,
            max_drift_ppm=max_drift_ppm,
        )
        self._servo_engaged: bool = False
        self._last_tick_index: int = 0
        self._last_tick_deadline_f_ns: float = 0.0

    @property
    def nominal_period_ns(self) -> int:
        return self._nominal_period_ns

    @property
    def drift_servo(self) -> AudioWorkletDriftServo:
        return self._servo

    @property
    def playout_clock_mapping(self) -> ClockMapping:
        return self._servo.clock_mapping

    def reset(self, now_ns: int | None = None) -> None:
        """Reset pacing anchor and servo state for a new epoch so tick 0 starts immediately."""
        self._anchor_ns = time.monotonic_ns() if now_ns is None else int(now_ns)
        self._anchored = True
        self._servo.reset()
        self._servo_engaged = False
        self._last_tick_index = 0
        self._last_tick_deadline_f_ns = float(self._anchor_ns)

    def observe_playout_ack(
        self,
        *,
        ack_monotonic_ns: int,
        played_sample: int,
        produced_samples: int,
        queued_samples: int | None = None,
        reported_drift_ppm: float | None = None,
    ) -> float:
        """Feed one browser AudioWorklet played-sample ack into the drift servo."""
        rate_ppm = self._servo.observe_ack(
            ack_monotonic_ns=ack_monotonic_ns,
            played_sample=played_sample,
            produced_samples=produced_samples,
            queued_samples=queued_samples,
            reported_drift_ppm=reported_drift_ppm,
        )
        if self._enable_drift_servo and self._tick_period_s != 0.0:
            self._servo_engaged = True
        return rate_ppm

    def offset_ns_for_tick(self, tick_index: int) -> int:
        """Return nominal monotonic offset (ns) from epoch anchor for `tick_index`."""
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
        if not self._servo_engaged or self._tick_period_s == 0.0:
            deadline = self._anchor_ns + self.offset_ns_for_tick(tick_index)
            if tick_index >= self._last_tick_index:
                self._last_tick_index = tick_index
                self._last_tick_deadline_f_ns = float(deadline)
            return deadline

        # Servo-adjusted incremental step from the last scheduled tick deadline.
        if tick_index <= self._last_tick_index:
            return int(round(self._last_tick_deadline_f_ns))
        delta_ticks = tick_index - self._last_tick_index
        rate_scale = 1.0 + (self._servo.rate_adjust_ppm * 1e-6)
        step_ns = self._nominal_period_f_ns / rate_scale
        self._last_tick_deadline_f_ns += float(delta_ticks) * step_ns
        self._last_tick_index = tick_index
        return int(round(self._last_tick_deadline_f_ns))

    def reanchor_for_tick(self, tick_index: int, now_ns: int) -> None:
        """Re-anchor clock so `tick_index` is due at `now_ns` without burst debt."""
        self._anchor_ns = int(now_ns) - self.offset_ns_for_tick(tick_index)
        self._anchored = True
        self._last_tick_index = int(tick_index)
        self._last_tick_deadline_f_ns = float(now_ns)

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
