"""Pure-CPU test doubles for v3.live_render contract tests (zero GPU/torch imports)."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from v3.live_render.contracts import (
    ALL_CONTROL_NAMES,
    BackendFrame,
    BackendMetadata,
    FrameEncoder,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
    RendererLifecycleError,
)
from v3.portrait.contracts import ControlState


class StubCharacterBackend:
    """Deterministic pure-CPU single-character backend double for contract tests.

    Maintains persistent cached appearance + continuous lagged shoulder dynamics across
    epoch-local `pts` resets, and paints deterministic 720p RGB visual patterns that
    reflect pose, jaw, blink, seal, and breathing controls so decoded JPEGs can be verified.
    """

    def __init__(
        self,
        *,
        character_id: str = "v3_test_double_01",
        character_revision: str = "banana01-double-v1",
        basis_revision: str = "basis-double00000001",
        output_width: int = OUTPUT_WIDTH,
        output_height: int = OUTPUT_HEIGHT,
        supported_controls: frozenset[str] = frozenset(ALL_CONTROL_NAMES),
        render_sleep_s: float = 0.0,
        bad_frame: np.ndarray | None = None,
        fail_on_start: Exception | None = None,
        fail_on_render: Exception | None = None,
        memory_mib: dict[str, float] | None = None,
    ) -> None:
        self.character_id = character_id
        self.character_revision = character_revision
        self.basis_revision = basis_revision
        self.output_width = output_width
        self.output_height = output_height
        self.supported_controls = frozenset(supported_controls)
        self.render_sleep_s = float(render_sleep_s)
        self.bad_frame = bad_frame
        self.fail_on_start = fail_on_start
        self.fail_on_render = fail_on_render
        self._memory_mib = dict(
            memory_mib
            or {
                "allocated_mib": 0.0,
                "max_allocated_mib": 0.0,
                "reserved_mib": 0.0,
                "max_reserved_mib": 0.0,
            }
        )

        self.started = False
        self.closed = False
        self.start_calls = 0
        self.render_calls = 0
        self.close_calls = 0
        self.received_states: list[ControlState] = []
        self.received_pts: list[int] = []
        self.received_epochs: list[int] = []
        self.shoulder_yaw_history: list[float] = []

        self._base_backdrop: np.ndarray | None = None
        self._shoulder_yaw = 0.0
        self._surface_cursor = 0

    def start(self) -> BackendMetadata:
        self.start_calls += 1
        if self.fail_on_start is not None:
            raise self.fail_on_start
        # Cache static backdrop once in RAM (zero per-frame disk I/O).
        yy = np.linspace(48, 84, self.output_height, dtype=np.uint8)[:, None]
        xx = np.linspace(54, 96, self.output_width, dtype=np.uint8)[None, :]
        bg = np.empty((self.output_height, self.output_width, 3), dtype=np.uint8)
        bg[:, :, 0] = yy
        bg[:, :, 1] = xx
        bg[:, :, 2] = 72
        self._base_backdrop = bg
        self.started = True
        return BackendMetadata(
            backend_name="stub_cpu_character_backend",
            character_id=self.character_id,
            character_revision=self.character_revision,
            basis_revision=self.basis_revision,
            evidence_class="synthetic_test_double",
            synthetic_or_measured="synthetic",
            device="cpu",
            output_width=self.output_width,
            output_height=self.output_height,
            moving_region_size=512,
            supported_controls=self.supported_controls,
            compiled_active=False,
            compositor_cuda=False,
            extract_feature_calls=1,
        )

    def render_frame(self, *, state: ControlState, pts: int, epoch: int) -> BackendFrame:
        if not self.started or self.closed:
            raise RendererLifecycleError("StubCharacterBackend is not running")
        if self.fail_on_render is not None:
            raise self.fail_on_render

        t0 = time.perf_counter_ns()
        if self.render_sleep_s > 0.0:
            time.sleep(self.render_sleep_s)

        self.render_calls += 1
        self.received_states.append(state)
        self.received_pts.append(pts)
        self.received_epochs.append(epoch)

        # Continuous lagged shoulder dynamics across epoch-local pts resets (never snaps).
        alpha = 1.0 - math.exp(-(1.0 / 30.0) / 0.28)
        self._shoulder_yaw += alpha * (0.30 * state.yaw_deg - self._shoulder_yaw)
        self.shoulder_yaw_history.append(self._shoulder_yaw)

        t_model_end = time.perf_counter_ns()
        if self.bad_frame is not None:
            rgb = self.bad_frame
        else:
            assert self._base_backdrop is not None
            rgb = self._base_backdrop.copy()
            h, w, _ = rgb.shape
            cx = int(round(w * 0.5 + state.yaw_deg * 4.0))
            cy = int(round(h * 0.45 + state.pitch_deg * 3.0))

            # Torso block shifts smoothly with lagged shoulder_yaw + breathing.
            breath_px = int(round(4.0 * state.breath_amplitude * 0.5 * (1.0 - math.cos(state.breath_phase_rad))))
            tx = int(round(w * 0.5 + self._shoulder_yaw * 5.0))
            ty0 = max(0, int(h * 0.70) - breath_px)
            tx0, tx1 = max(0, tx - 160), min(w, tx + 160)
            rgb[ty0:h, tx0:tx1] = (46, 66, 98)

            # Face oval region.
            fy0, fy1 = max(0, cy - 110), min(h, cy + 110)
            fx0, fx1 = max(0, cx - 90), min(w, cx + 90)
            rgb[fy0:fy1, fx0:fx1] = (214, 174, 150)

            # Eyes respond visibly to blink_l / blink_r.
            blink_l = float(state.controls.get("blink_l", 0.0))
            blink_r = float(state.controls.get("blink_r", 0.0))
            eye_l_val = int(round(240 - 180 * max(0.0, min(1.0, blink_l))))
            eye_r_val = int(round(240 - 180 * max(0.0, min(1.0, blink_r))))
            ey0, ey1 = max(0, cy - 45), min(h, cy - 25)
            el0, el1 = max(0, cx - 55), min(w, cx - 20)
            er0, er1 = max(0, cx + 20), min(w, cx + 55)
            rgb[ey0:ey1, el0:el1] = (eye_l_val, eye_l_val, eye_l_val)
            rgb[ey0:ey1, er0:er1] = (eye_r_val, eye_r_val, eye_r_val)

            # Mouth cavity opens visibly with jaw and closes with seal.
            jaw = max(0.0, min(1.0, float(state.controls.get("jaw", 0.0))))
            seal = max(0.0, min(1.0, float(state.controls.get("seal", 0.0))))
            eff_open = jaw * (1.0 - seal)
            mh = max(2, int(round(2 + 28 * eff_open)))
            my0, my1 = max(0, cy + 35), min(h, cy + 35 + mh)
            mx0, mx1 = max(0, cx - 42), min(w, cx + 42)
            mouth_col = (42, 22, 24) if eff_open > 0.1 else (168, 96, 94)
            rgb[my0:my1, mx0:mx1] = mouth_col

        t_end = time.perf_counter_ns()
        slot = self._surface_cursor % 3
        self._surface_cursor += 1
        return BackendFrame(
            rgb_frame=rgb,
            render_model_ns=max(0, t_model_end - t0),
            compose_ns=max(0, t_end - t_model_end),
            render_total_ns=max(0, t_end - t0),
            applied_pose_deg=(float(state.yaw_deg), float(state.pitch_deg), float(state.roll_deg)),
            surface_idx=slot,
            seam_l1_linear=0.002,
            background_restoration_l1_u8=0.0,
        )

    def memory_stats_mib(self) -> dict[str, float]:
        return dict(self._memory_mib)

    def close(self) -> None:
        self.close_calls += 1
        self.closed = True
        self.started = False
        self._base_backdrop = None


class DelayingEncoder:
    """Wraps a FrameEncoder with a controlled sleep to verify independent encode timing."""

    def __init__(self, inner: FrameEncoder, *, sleep_s: float = 0.0) -> None:
        self._inner = inner
        self.sleep_s = float(sleep_s)
        self.encoding = inner.encoding
        self.quality = inner.quality
        self.backend_name = f"delaying({inner.backend_name})"
        self.encode_calls = 0

    def encode(self, rgb_frame: np.ndarray) -> bytes:
        self.encode_calls += 1
        if self.sleep_s > 0.0:
            time.sleep(self.sleep_s)
        return self._inner.encode(rgb_frame)


class CorruptEncoder:
    """Encoder test double that returns an invalid or truncated JPEG payload."""

    encoding = "jpeg"
    quality = 85
    backend_name = "corrupt_encoder"

    def __init__(self, payload: Any) -> None:
        self.payload = payload

    def encode(self, rgb_frame: np.ndarray) -> bytes:
        return self.payload  # type: ignore[return-value]
