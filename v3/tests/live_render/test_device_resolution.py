"""Pure-CPU regression tests for concrete CUDA/CPU device resolution and reuse.

Exercises `resolve_torch_device()` and `LivePortraitBackend` (`start`, cross-thread
scheduler `render`, startup-failure cleanup, and `close`) using fake PyTorch and fake
R1 runtime modules so zero real GPU/CUDA calls or model downloads occur.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import threading
import types
from typing import Any

import numpy as np
import pytest

from v3.live_render import (
    AssetValidationError,
    ControlState,
    ENV_DEVICE,
    LivePortraitBackend,
    LivePortraitConfig,
    Renderer,
    SAMPLES_PER_FRAME,
    decode_jpeg_rgb,
    resolve_torch_device,
)
from v3.portrait.contracts import (
    EVIDENCE_VETTED_REAL,
    MOVING_REGION_SIZE,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
)

from .test_liveportrait_preflight import _create_isolated_asset_tree

_UNSET = object()


class FakeDevice:
    """Minimal stand-in for `torch.device` preserving `.type`, `.index`, and `str()`."""

    def __init__(self, spec: Any, index: int | None = None) -> None:
        if isinstance(spec, FakeDevice):
            self.type = spec.type
            self.index = spec.index if index is None else index
            return
        if not isinstance(spec, str):
            raise TypeError(f"Unsupported fake device spec: {spec!r}")
        if ":" in spec:
            if index is not None:
                raise ValueError("Cannot pass both indexed device string and explicit index")
            dev_type, idx_str = spec.split(":", 1)
            self.type = dev_type
            self.index = int(idx_str)
        else:
            self.type = spec
            self.index = index

    def __str__(self) -> str:
        if self.index is None:
            return self.type
        return f"{self.type}:{self.index}"

    def __repr__(self) -> str:
        return f"FakeDevice(type={self.type!r}, index={self.index!r})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FakeDevice):
            return NotImplemented
        return self.type == other.type and self.index == other.index

    def __hash__(self) -> int:
        return hash((self.type, self.index))


class FakeCuda:
    """Fake `torch.cuda` enforcing PyTorch 2.10+ `set_device` index requirements."""

    def __init__(
        self,
        *,
        available: bool = True,
        count: int = 1,
        initial_current: int = 0,
        default_worker_current: int = 0,
        forbid_all: bool = False,
        device_count_override: Any = _UNSET,
        current_device_override: Any = _UNSET,
        is_available_error: Exception | None = None,
        device_count_error: Exception | None = None,
        current_device_error: Exception | None = None,
    ) -> None:
        self._available = available
        self._count = count
        self._startup_tid = threading.get_ident()
        self._initial_current = initial_current
        self._default_worker_current = default_worker_current
        self._forbid_all = forbid_all
        self._device_count_override = device_count_override
        self._current_device_override = current_device_override
        self._is_available_error = is_available_error
        self._device_count_error = device_count_error
        self._current_device_error = current_device_error

        self._lock = threading.Lock()
        self._thread_devices: dict[int, int] = {self._startup_tid: initial_current}

        self.is_available_calls = 0
        self.device_count_calls = 0
        self.current_device_calls: list[int] = []
        self.set_device_calls: list[tuple[int, Any]] = []
        self.reset_peak_calls: list[tuple[int, Any]] = []
        self.synchronize_calls: list[tuple[int, Any]] = []
        self.empty_cache_calls: list[tuple[int, int]] = []
        self.memory_query_devices: list[Any] = []

    def _check_allowed(self, op: str) -> None:
        if self._forbid_all:
            raise AssertionError(f"torch.cuda.{op}() must not be called in CPU mode")

    def active_device_for_current_thread(self) -> int:
        tid = threading.get_ident()
        with self._lock:
            return self._thread_devices.get(tid, self._default_worker_current)

    def force_thread_device(self, idx: int) -> None:
        tid = threading.get_ident()
        with self._lock:
            self._thread_devices[tid] = idx

    def is_available(self) -> bool:
        self._check_allowed("is_available")
        self.is_available_calls += 1
        if self._is_available_error is not None:
            raise self._is_available_error
        return self._available

    def device_count(self) -> Any:
        self._check_allowed("device_count")
        self.device_count_calls += 1
        if self._device_count_error is not None:
            raise self._device_count_error
        if self._device_count_override is not _UNSET:
            return self._device_count_override
        return self._count

    def current_device(self) -> Any:
        self._check_allowed("current_device")
        tid = threading.get_ident()
        self.current_device_calls.append(tid)
        if self._current_device_error is not None:
            raise self._current_device_error
        if self._current_device_override is not _UNSET:
            return self._current_device_override
        return self.active_device_for_current_thread()

    def set_device(self, device: Any) -> None:
        self._check_allowed("set_device")
        # Mirror torch 2.10.0+cu128 torch._utils._get_device_index(device, optional=False).
        if isinstance(device, str):
            device = FakeDevice(device)
        if isinstance(device, FakeDevice):
            if device.type == "cpu":
                raise ValueError(f"Expected a non cpu device, but got: {device}")
            idx = device.index
        elif isinstance(device, int) and not isinstance(device, bool):
            idx = device
        else:
            idx = None
        if idx is None:
            raise ValueError(
                f"Expected a torch.device with a specified index or an integer, but got:{device}"
            )
        if idx < 0 or idx >= self._count:
            raise RuntimeError(f"CUDA error: invalid device ordinal {idx}")
        tid = threading.get_ident()
        with self._lock:
            self._thread_devices[tid] = idx
            self.set_device_calls.append((tid, device))

    def reset_peak_memory_stats(self, device: Any = None) -> None:
        self._check_allowed("reset_peak_memory_stats")
        self.reset_peak_calls.append((threading.get_ident(), device))

    def synchronize(self, device: Any = None) -> None:
        self._check_allowed("synchronize")
        self.synchronize_calls.append((threading.get_ident(), device))

    def empty_cache(self) -> None:
        self._check_allowed("empty_cache")
        self.empty_cache_calls.append(
            (threading.get_ident(), self.active_device_for_current_thread())
        )

    def memory_allocated(self, device: Any = None) -> int:
        self._check_allowed("memory_allocated")
        self.memory_query_devices.append(device)
        return 128 * 1024 * 1024

    def max_memory_allocated(self, device: Any = None) -> int:
        self._check_allowed("max_memory_allocated")
        self.memory_query_devices.append(device)
        return 256 * 1024 * 1024

    def memory_reserved(self, device: Any = None) -> int:
        self._check_allowed("memory_reserved")
        self.memory_query_devices.append(device)
        return 512 * 1024 * 1024

    def max_memory_reserved(self, device: Any = None) -> int:
        self._check_allowed("max_memory_reserved")
        self.memory_query_devices.append(device)
        return 512 * 1024 * 1024


class FakeTorch(types.ModuleType):
    """Pure-CPU fake `torch` module injected into `sys.modules` for backend tests."""

    def __init__(self, cuda: FakeCuda | None) -> None:
        super().__init__("torch")
        self.cuda = cuda

    @staticmethod
    def device(spec: Any, index: int | None = None) -> FakeDevice:
        return FakeDevice(spec, index)


@dataclass
class _RuntimeSpy:
    bundle_devices: list[Any]
    renderer_devices: list[Any]
    renderer_use_fp16: list[bool]
    renderer_compile_models: list[bool]
    compositor_devices: list[Any]
    compositor_use_cuda: list[bool]
    render_active_devices: list[int | None]
    render_return_cpu_rgb: list[bool]
    compose_active_devices: list[int | None]


def _install_fake_liveportrait_runtime(
    monkeypatch: pytest.MonkeyPatch,
    fake_torch: FakeTorch,
    *,
    fail_in_compositor_init: Exception | None = None,
    switch_device_before_compositor_fail: int | None = None,
) -> _RuntimeSpy:
    """Patch `torch` and R1 runtime modules lazily imported by `LivePortraitBackend.start()`."""
    spy = _RuntimeSpy(
        bundle_devices=[],
        renderer_devices=[],
        renderer_use_fp16=[],
        renderer_compile_models=[],
        compositor_devices=[],
        compositor_use_cuda=[],
        render_active_devices=[],
        render_return_cpu_rgb=[],
        compose_active_devices=[],
    )

    @dataclass
    class _FakeSourcePack:
        character_id: str
        character_revision: str
        evidence_class: str
        source_crop_512: np.ndarray

    @dataclass
    class _FakeBundle:
        device: FakeDevice

    @dataclass
    class _FakeCache:
        extract_feature_calls: int = 1
        extract_ns: int = 1_200_000

    @dataclass
    class _FakeRegion:
        rgb_512: np.ndarray
        rgb_512_gpu: Any
        render_ns: int
        applied_pose_deg: tuple[float, float, float]
        surface_idx: int

    @dataclass
    class _FakeComposeDiag:
        compose_ns: int = 500_000
        boundary_seam_l1_linear: float = 0.001
        background_restoration_l1_u8: float = 0.0

    def _load_vetted_character_pack(manifest: dict[str, Any], repo_root: Path) -> _FakeSourcePack:
        return _FakeSourcePack(
            character_id=str(manifest["character_id"]),
            character_revision=str(manifest["character_revision"]),
            evidence_class=EVIDENCE_VETTED_REAL,
            source_crop_512=np.zeros((MOVING_REGION_SIZE, MOVING_REGION_SIZE, 3), dtype=np.uint8),
        )

    def _load_liveportrait_human_bundle(
        manifest: dict[str, Any],
        repo_root: Path,
        device: Any = "cuda",
    ) -> _FakeBundle:
        dev = fake_torch.device(device)
        spy.bundle_devices.append(dev)
        return _FakeBundle(device=dev)

    class _FakeLivePortraitRenderer:
        def __init__(
            self,
            bundle: _FakeBundle,
            *,
            pose_bounds: Any = None,
            use_fp16: bool = True,
            compile_models: bool = False,
            surface_ring_size: int = 3,
            evidence_class: str = EVIDENCE_VETTED_REAL,
        ) -> None:
            self.device = bundle.device
            self.use_fp16 = bool(use_fp16 and self.device.type == "cuda")
            self.compile_models = bool(compile_models and self.device.type == "cuda")
            self.compiled_active = self.compile_models
            self.evidence_class = evidence_class
            self._cursor = 0
            spy.renderer_devices.append(self.device)
            spy.renderer_use_fp16.append(self.use_fp16)
            spy.renderer_compile_models.append(self.compile_models)

        def prepare_source(self, source_crop_512: np.ndarray, character_revision: str) -> _FakeCache:
            return _FakeCache()

        def render_state(
            self,
            state: ControlState,
            calibration: Any,
            *,
            use_stitching: bool = True,
            return_cpu_rgb: bool = True,
        ) -> _FakeRegion:
            active_dev: int | None = None
            if self.device.type == "cuda":
                assert fake_torch.cuda is not None
                active_dev = fake_torch.cuda.active_device_for_current_thread()
                assert active_dev == self.device.index, (
                    f"render_state ran with thread CUDA device {active_dev}, "
                    f"expected {self.device.index}"
                )
            spy.render_active_devices.append(active_dev)
            spy.render_return_cpu_rgb.append(bool(return_cpu_rgb))
            slot = self._cursor % 3
            self._cursor += 1
            rgb_512 = (
                np.full((MOVING_REGION_SIZE, MOVING_REGION_SIZE, 3), 90 + slot * 10, dtype=np.uint8)
                if return_cpu_rgb
                else np.empty((0, 0, 3), dtype=np.uint8)
            )
            gpu_token = {"device": self.device, "slot": slot} if self.device.type == "cuda" else None
            return _FakeRegion(
                rgb_512=rgb_512,
                rgb_512_gpu=gpu_token,
                render_ns=1_000_000,
                applied_pose_deg=(float(state.yaw_deg), float(state.pitch_deg), float(state.roll_deg)),
                surface_idx=slot,
            )

        def memory_stats_mib(self) -> dict[str, float]:
            if self.device.type != "cuda":
                return {
                    "allocated_mib": 0.0,
                    "max_allocated_mib": 0.0,
                    "reserved_mib": 0.0,
                    "max_reserved_mib": 0.0,
                }
            assert fake_torch.cuda is not None
            mib = 1024.0 * 1024.0
            return {
                "allocated_mib": fake_torch.cuda.memory_allocated(self.device) / mib,
                "max_allocated_mib": fake_torch.cuda.max_memory_allocated(self.device) / mib,
                "reserved_mib": fake_torch.cuda.memory_reserved(self.device) / mib,
                "max_reserved_mib": fake_torch.cuda.max_memory_reserved(self.device) / mib,
            }

    class _FakeWholeShotCompositor:
        def __init__(
            self,
            source_pack: _FakeSourcePack,
            *,
            fps: int = 30,
            oral_atlas: Any = None,
            enable_oral_interior: bool = False,
            disclosure_label: str = "",
            device: Any = "cpu",
        ) -> None:
            dev = fake_torch.device(device)
            spy.compositor_devices.append(dev)
            if switch_device_before_compositor_fail is not None and fake_torch.cuda is not None:
                fake_torch.cuda.force_thread_device(switch_device_before_compositor_fail)
            if fail_in_compositor_init is not None:
                raise fail_in_compositor_init
            self.use_cuda = bool(dev.type == "cuda")
            self.device = dev if self.use_cuda else fake_torch.device("cpu")
            spy.compositor_use_cuda.append(self.use_cuda)
            self._tick = 0

        def reset_dynamics(self) -> None:
            self._tick = 0

        def compose(
            self,
            face_rgb_512: np.ndarray,
            state: ControlState,
            *,
            stamp_disclosure: bool = True,
            evidence_class: str = EVIDENCE_VETTED_REAL,
            face_gpu_512: Any = None,
        ) -> tuple[np.ndarray, _FakeComposeDiag]:
            active_dev: int | None = None
            if self.use_cuda:
                assert fake_torch.cuda is not None
                active_dev = fake_torch.cuda.active_device_for_current_thread()
                assert active_dev == self.device.index, (
                    f"compose ran with thread CUDA device {active_dev}, expected {self.device.index}"
                )
                assert face_gpu_512 is not None and face_gpu_512["device"] == self.device
            else:
                assert face_gpu_512 is None
                assert face_rgb_512.shape == (MOVING_REGION_SIZE, MOVING_REGION_SIZE, 3)
            spy.compose_active_devices.append(active_dev)
            self._tick += 1
            frame = np.full((OUTPUT_HEIGHT, OUTPUT_WIDTH, 3), 40, dtype=np.uint8)
            stripe = min(OUTPUT_WIDTH, 120 + int(abs(state.yaw_deg) * 20) + self._tick * 15)
            frame[100:300, 100:stripe] = (180, 120, 90)
            return frame, _FakeComposeDiag()

    mod_lp_model = types.ModuleType("v3.portrait.liveportrait_model")
    mod_lp_model.load_liveportrait_human_bundle = _load_liveportrait_human_bundle  # type: ignore[attr-defined]

    mod_render = types.ModuleType("v3.portrait.render")
    mod_render.LivePortraitRenderer = _FakeLivePortraitRenderer  # type: ignore[attr-defined]
    mod_render.load_vetted_character_pack = _load_vetted_character_pack  # type: ignore[attr-defined]

    mod_compose = types.ModuleType("v3.portrait.compose")
    mod_compose.WholeShotCompositor = _FakeWholeShotCompositor  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "v3.portrait.liveportrait_model", mod_lp_model)
    monkeypatch.setitem(sys.modules, "v3.portrait.render", mod_render)
    monkeypatch.setitem(sys.modules, "v3.portrait.compose", mod_compose)
    return spy


def test_fake_torch_reproduces_pytorch_210_unindexed_cuda_set_device_error() -> None:
    """Guard against tautological mocks: unindexed torch.device('cuda') must fail set_device."""
    fake_cuda = FakeCuda(available=True, count=2, initial_current=0)
    fake_torch = FakeTorch(fake_cuda)
    with pytest.raises(
        ValueError,
        match=r"Expected a torch\.device with a specified index or an integer, but got:cuda",
    ):
        fake_torch.cuda.set_device(fake_torch.device("cuda"))


@pytest.mark.parametrize(
    ("device_count", "initial_current"),
    [
        (1, 0),
        (4, 2),
    ],
    ids=["current_device_0", "nonzero_current_device_2"],
)
def test_unindexed_cuda_resolves_once_and_reuses_concrete_device_across_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    device_count: int,
    initial_current: int,
) -> None:
    """Default unindexed 'cuda' resolves once at start() and reuses concrete cuda:<idx> everywhere."""
    monkeypatch.delenv(ENV_DEVICE, raising=False)
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    manifest_path, _, _ = _create_isolated_asset_tree(tmp_path)
    fake_cuda = FakeCuda(
        available=True,
        count=device_count,
        initial_current=initial_current,
        default_worker_current=0,
    )
    fake_torch = FakeTorch(fake_cuda)
    spy = _install_fake_liveportrait_runtime(monkeypatch, fake_torch)

    cfg = LivePortraitConfig.from_env(
        repo_root=tmp_path,
        manifest_path=manifest_path,
        warmup_frames=2,
        inductor_cache_dir=tmp_path / "inductor_cache",
    )
    assert cfg.device == "cuda"
    renderer = Renderer(backend=LivePortraitBackend(cfg))
    expected_dev = FakeDevice("cuda", initial_current)

    renderer.start()
    renderer.start()  # Idempotent start must not re-resolve or re-query current_device.

    assert renderer.metadata is not None
    assert renderer.metadata.device == f"cuda:{initial_current}"
    assert renderer.metadata.details["requested_device"] == "cuda"
    assert renderer.metadata.details["resolved_device"] == f"cuda:{initial_current}"
    assert renderer.metadata.compiled_active is True
    assert renderer.metadata.compositor_cuda is True

    # Resolved ONCE at startup, and concrete indexed device used everywhere at startup.
    assert len(fake_cuda.current_device_calls) == 1
    assert spy.bundle_devices == [expected_dev]
    assert spy.renderer_devices == [expected_dev]
    assert spy.compositor_devices == [expected_dev]
    assert fake_cuda.set_device_calls == [(threading.get_ident(), expected_dev)]
    assert fake_cuda.reset_peak_calls == [(threading.get_ident(), expected_dev)]
    assert fake_cuda.synchronize_calls == [(threading.get_ident(), expected_dev)]

    # Render from a separate scheduler worker thread whose thread-local CUDA device defaults to 0.
    rendered_jpegs: list[bytes] = []
    worker_errors: list[Exception] = []
    worker_tids: list[int] = []

    def scheduler_worker() -> None:
        worker_tids.append(threading.get_ident())
        try:
            # First tick starts on thread-local default device 0 (differs from nonzero current=2).
            rendered_jpegs.append(
                renderer.render(
                    state=ControlState(yaw_deg=3.0, controls={"jaw": 0.5}),
                    pts=0,
                    epoch=0,
                )
            )
            # Simulate external thread-local device drift back to 0 before the next scheduler tick.
            fake_cuda.force_thread_device(0)
            rendered_jpegs.append(
                renderer.render(
                    state=ControlState(yaw_deg=-4.0, controls={"jaw": 0.2}),
                    pts=SAMPLES_PER_FRAME,
                    epoch=0,
                )
            )
        except Exception as exc:
            worker_errors.append(exc)

    t = threading.Thread(target=scheduler_worker)
    t.start()
    t.join(timeout=5.0)

    assert not worker_errors, f"Scheduler render failed: {worker_errors}"
    assert len(rendered_jpegs) == 2
    for jpg in rendered_jpegs:
        assert decode_jpeg_rgb(jpg).shape == (OUTPUT_HEIGHT, OUTPUT_WIDTH, 3)

    # Scheduler thread bound concrete device on each render without re-querying current_device().
    assert len(fake_cuda.current_device_calls) == 1
    assert len(worker_tids) == 1 and worker_tids[0] != threading.get_ident()
    worker_set_calls = [dev for tid, dev in fake_cuda.set_device_calls if tid == worker_tids[0]]
    assert worker_set_calls == [expected_dev, expected_dev]
    assert all(dev == initial_current for dev in spy.render_active_devices)
    assert all(dev == initial_current for dev in spy.compose_active_devices)

    # stats() / memory_stats_mib() queries the concrete indexed device.
    stats = renderer.stats()
    assert stats["metadata"]["device"] == f"cuda:{initial_current}"
    assert stats["memory_mib"]["allocated_mib"] == pytest.approx(128.0)
    assert fake_cuda.memory_query_devices == [expected_dev] * 4

    # Even if main thread's current CUDA device drifted to 0 before cleanup, close() reuses cuda:<idx>.
    fake_cuda.force_thread_device(0)
    renderer.close()

    assert len(fake_cuda.current_device_calls) == 1
    assert fake_cuda.set_device_calls[-1] == (threading.get_ident(), expected_dev)
    assert fake_cuda.synchronize_calls[-1] == (threading.get_ident(), expected_dev)
    assert fake_cuda.empty_cache_calls == [(threading.get_ident(), initial_current)]


@pytest.mark.parametrize("via_env", [False, True], ids=["explicit_arg", "explicit_env"])
def test_explicit_indexed_cuda_choice_is_preserved_without_consulting_current_device(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    via_env: bool,
) -> None:
    """Explicit cuda:1 must be preserved even when current_device() is 2 and worker default is 0."""
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    manifest_path, _, _ = _create_isolated_asset_tree(tmp_path)
    fake_cuda = FakeCuda(available=True, count=3, initial_current=2, default_worker_current=0)
    fake_torch = FakeTorch(fake_cuda)
    spy = _install_fake_liveportrait_runtime(monkeypatch, fake_torch)

    if via_env:
        monkeypatch.setenv(ENV_DEVICE, "cuda:1")
        cfg = LivePortraitConfig.from_env(
            repo_root=tmp_path,
            manifest_path=manifest_path,
            warmup_frames=1,
            inductor_cache_dir=tmp_path / "inductor_cache",
        )
    else:
        cfg = LivePortraitConfig(
            repo_root=tmp_path,
            manifest_path=manifest_path,
            device="cuda:1",
            warmup_frames=1,
            inductor_cache_dir=tmp_path / "inductor_cache",
        )

    expected_dev = FakeDevice("cuda", 1)
    renderer = Renderer(backend=LivePortraitBackend(cfg))
    renderer.start()
    try:
        assert renderer.metadata is not None
        assert renderer.metadata.device == "cuda:1"
        assert renderer.metadata.details["requested_device"] == "cuda:1"
        assert renderer.metadata.details["resolved_device"] == "cuda:1"
        assert fake_cuda.current_device_calls == []
        assert spy.bundle_devices == [expected_dev]
        assert spy.compositor_devices == [expected_dev]

        out: list[bytes] = []
        errs: list[Exception] = []

        def worker() -> None:
            try:
                out.append(renderer.render(state=ControlState(yaw_deg=2.0), pts=0, epoch=0))
            except Exception as exc:
                errs.append(exc)

        t = threading.Thread(target=worker)
        t.start()
        t.join(timeout=5.0)
        assert not errs
        assert len(out) == 1
        assert decode_jpeg_rgb(out[0]).shape == (OUTPUT_HEIGHT, OUTPUT_WIDTH, 3)
    finally:
        renderer.close()

    assert fake_cuda.current_device_calls == []
    assert all(dev == expected_dev for _, dev in fake_cuda.set_device_calls)
    assert all(dev == expected_dev for _, dev in fake_cuda.synchronize_calls)
    assert fake_cuda.empty_cache_calls == [(threading.get_ident(), 1)]


@pytest.mark.parametrize("via_env", [False, True], ids=["explicit_cpu_arg", "explicit_cpu_env"])
def test_cpu_device_is_preserved_and_never_touches_cuda(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    via_env: bool,
) -> None:
    """Explicit CPU device works across start, scheduler render, stats, and close with zero CUDA calls."""
    manifest_path, _, _ = _create_isolated_asset_tree(tmp_path)
    fake_cuda = FakeCuda(available=False, count=0, forbid_all=True)
    fake_torch = FakeTorch(fake_cuda)
    spy = _install_fake_liveportrait_runtime(monkeypatch, fake_torch)

    if via_env:
        monkeypatch.setenv(ENV_DEVICE, "cpu")
        cfg = LivePortraitConfig.from_env(
            repo_root=tmp_path,
            manifest_path=manifest_path,
            warmup_frames=1,
            use_fp16=True,
            compile_models=True,
        )
    else:
        cfg = LivePortraitConfig(
            repo_root=tmp_path,
            manifest_path=manifest_path,
            device="cpu",
            warmup_frames=1,
            use_fp16=True,
            compile_models=True,
        )

    renderer = Renderer(backend=LivePortraitBackend(cfg))
    renderer.start()
    try:
        assert renderer.metadata is not None
        assert renderer.metadata.device == "cpu"
        assert renderer.metadata.details["requested_device"] == "cpu"
        assert renderer.metadata.details["resolved_device"] == "cpu"
        assert renderer.metadata.compiled_active is False
        assert renderer.metadata.compositor_cuda is False
        assert spy.bundle_devices == [FakeDevice("cpu")]
        assert spy.renderer_devices == [FakeDevice("cpu")]
        assert spy.compositor_devices == [FakeDevice("cpu")]
        assert spy.renderer_use_fp16 == [False]
        assert spy.renderer_compile_models == [False]
        assert spy.compositor_use_cuda == [False]

        out: list[bytes] = []
        errs: list[Exception] = []

        def worker() -> None:
            try:
                out.append(renderer.render(state=ControlState(yaw_deg=1.5), pts=0, epoch=0))
            except Exception as exc:
                errs.append(exc)

        t = threading.Thread(target=worker)
        t.start()
        t.join(timeout=5.0)
        assert not errs
        assert len(out) == 1
        assert decode_jpeg_rgb(out[0]).shape == (OUTPUT_HEIGHT, OUTPUT_WIDTH, 3)
        assert all(flag is True for flag in spy.render_return_cpu_rgb)
        assert renderer.stats()["memory_mib"]["allocated_mib"] == 0.0
    finally:
        renderer.close()

    # FakeCuda(forbid_all=True) already asserts zero CUDA calls; double-check counters explicitly.
    assert fake_cuda.is_available_calls == 0
    assert fake_cuda.device_count_calls == 0
    assert fake_cuda.current_device_calls == []
    assert fake_cuda.set_device_calls == []
    assert fake_cuda.synchronize_calls == []
    assert fake_cuda.empty_cache_calls == []


def test_startup_failure_cleanup_reuses_concrete_cuda_device_and_skips_cuda_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Mid-startup exceptions clean up on the resolved concrete CUDA device (and never touch CUDA on CPU)."""
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    manifest_path, _, _ = _create_isolated_asset_tree(tmp_path)

    # 1. Unindexed CUDA resolving to nonzero cuda:2, compositor fails after thread device drifts to 0.
    fake_cuda = FakeCuda(available=True, count=3, initial_current=2)
    fake_torch = FakeTorch(fake_cuda)
    _install_fake_liveportrait_runtime(
        monkeypatch,
        fake_torch,
        fail_in_compositor_init=RuntimeError("simulated compositor OOM"),
        switch_device_before_compositor_fail=0,
    )
    cfg = LivePortraitConfig(repo_root=tmp_path, manifest_path=manifest_path, device="cuda")
    renderer = Renderer(backend=LivePortraitBackend(cfg))
    with pytest.raises(RuntimeError, match="simulated compositor OOM"):
        renderer.start()

    expected_dev = FakeDevice("cuda", 2)
    assert len(fake_cuda.current_device_calls) == 1
    assert fake_cuda.set_device_calls == [
        (threading.get_ident(), expected_dev),
        (threading.get_ident(), expected_dev),
    ]
    assert fake_cuda.synchronize_calls == [(threading.get_ident(), expected_dev)]
    assert fake_cuda.empty_cache_calls == [(threading.get_ident(), 2)]
    renderer.close()  # Must stay safe and idempotent after failed start.

    # 2. CPU mode startup failure never touches CUDA during cleanup.
    cpu_cuda = FakeCuda(available=False, count=0, forbid_all=True)
    cpu_torch = FakeTorch(cpu_cuda)
    _install_fake_liveportrait_runtime(
        monkeypatch,
        cpu_torch,
        fail_in_compositor_init=RuntimeError("simulated cpu failure"),
    )
    cfg_cpu = LivePortraitConfig(repo_root=tmp_path, manifest_path=manifest_path, device="cpu")
    r_cpu = Renderer(backend=LivePortraitBackend(cfg_cpu))
    with pytest.raises(RuntimeError, match="simulated cpu failure"):
        r_cpu.start()
    r_cpu.close()


def test_invalid_device_specs_and_runtime_cuda_index_validation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Reject invalid device strings, unavailable CUDA, out-of-range explicit indices, and bad current_device."""
    fake_cuda = FakeCuda(available=True, count=2, initial_current=0)
    fake_torch = FakeTorch(fake_cuda)

    # 1. Syntactically invalid specs fail with ValueError (config and helper).
    for bad_spec in ("", "   ", "mps", "gpu:0", "cuda:", "cuda:-1", "cuda:abc", "cuda:0:1", "cuda:²", None, 0):
        with pytest.raises(ValueError):
            LivePortraitConfig(device=bad_spec)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            resolve_torch_device(bad_spec, fake_torch)  # type: ignore[arg-type]

    # Leading-zero ASCII index normalizes cleanly to concrete cuda:1.
    cfg_norm = LivePortraitConfig(device="cuda:01")
    assert cfg_norm.device == "cuda:1"
    assert resolve_torch_device("cuda:01", fake_torch) == FakeDevice("cuda", 1)

    # CPU succeeds even if torch.cuda attribute is None.
    assert resolve_torch_device("cpu", FakeTorch(None)) == FakeDevice("cpu")

    # 2. CUDA unavailable fails explicitly for both bare 'cuda' and explicit 'cuda:0'.
    no_cuda_torch = FakeTorch(FakeCuda(available=False, count=0))
    for req in ("cuda", "cuda:0"):
        with pytest.raises(AssetValidationError, match="is_available\\(\\) is False"):
            resolve_torch_device(req, no_cuda_torch)

    # 3. Explicit index out of range fails explicitly without calling set_device() or loading models.
    manifest_path, _, _ = _create_isolated_asset_tree(tmp_path)
    oob_cuda = FakeCuda(available=True, count=2, initial_current=0)
    oob_torch = FakeTorch(oob_cuda)
    spy = _install_fake_liveportrait_runtime(monkeypatch, oob_torch)

    for bad_explicit in ("cuda:2", "cuda:99"):
        cfg_oob = LivePortraitConfig(repo_root=tmp_path, manifest_path=manifest_path, device=bad_explicit)
        renderer = Renderer(backend=LivePortraitBackend(cfg_oob))
        with pytest.raises(AssetValidationError, match="Requested CUDA device index"):
            renderer.start()
        renderer.close()

    assert oob_cuda.set_device_calls == []
    assert oob_cuda.current_device_calls == []
    assert spy.bundle_devices == []

    # 4. Zero/invalid device_count fails explicitly.
    for bad_count in (0, -1, True, None, "1"):
        t_bad_cnt = FakeTorch(FakeCuda(available=True, device_count_override=bad_count))
        with pytest.raises(AssetValidationError, match="device_count"):
            resolve_torch_device("cuda", t_bad_cnt)
        with pytest.raises(AssetValidationError, match="device_count"):
            resolve_torch_device("cuda:0", t_bad_cnt)

    t_cnt_err = FakeTorch(FakeCuda(available=True, device_count_error=RuntimeError("nvml failed")))
    with pytest.raises(AssetValidationError, match="device count"):
        resolve_torch_device("cuda", t_cnt_err)

    # 5. Invalid current_device() return values or errors fail explicitly for unindexed 'cuda'.
    for bad_cur in (-1, 2, 99, True, None, "0"):
        t_bad_cur = FakeTorch(FakeCuda(available=True, count=2, current_device_override=bad_cur))
        with pytest.raises(AssetValidationError):
            resolve_torch_device("cuda", t_bad_cur)

    t_cur_err = FakeTorch(FakeCuda(available=True, count=2, current_device_error=RuntimeError("cuda init fail")))
    with pytest.raises(AssetValidationError, match="V3_LIVE_RENDER_DEVICE=cuda:0"):
        resolve_torch_device("cuda", t_cur_err)

    # 6. Guard against broken torch.device implementations dropping the CUDA index.
    class _BrokenTorch(FakeTorch):
        @staticmethod
        def device(spec: Any, index: int | None = None) -> FakeDevice:
            return FakeDevice("cuda", None)

    with pytest.raises(AssetValidationError, match="did not preserve concrete index"):
        resolve_torch_device("cuda", _BrokenTorch(FakeCuda(available=True, count=1, initial_current=0)))
