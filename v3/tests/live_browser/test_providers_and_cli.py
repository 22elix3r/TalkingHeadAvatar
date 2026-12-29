"""Tests for lazy provider composition, explicit missing-dep failures, and CLI parsing."""

from __future__ import annotations

import subprocess
import sys
import types
from typing import Any

import pytest

from v3.live_browser.__main__ import parse_config
from v3.live_browser.providers import ProviderCompositionError, create_real_session


def test_import_live_browser_is_cpu_safe_and_lazy() -> None:
    """Importing v3.live_browser must NOT eagerly import provider or GPU modules."""
    code = (
        "import sys, v3.live_browser\n"
        "forbidden = ['v3.live_voice', 'v3.live_motion', 'v3.live_render', "
        "'v3.live_session', 'torch', 'cv2']\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded, f'Eagerly loaded forbidden modules: {loaded}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"


def test_create_real_session_fails_explicitly_when_provider_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Ensure missing provider fails with actionable ProviderCompositionError, never a silent double.
    monkeypatch.setitem(sys.modules, "v3.live_voice", None)  # type: ignore[arg-type]
    with pytest.raises(ProviderCompositionError, match="v3.live_voice"):
        create_real_session()


def test_create_real_session_composes_all_four_providers_with_keyword_args(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    class StubVoice:
        def __init__(self) -> None:
            calls.append("Voice()")

        def close(self) -> None:
            calls.append("Voice.close()")

    class StubMotion:
        def __init__(self) -> None:
            calls.append("Motion()")

    class StubRenderer:
        def __init__(self) -> None:
            calls.append("Renderer()")

        def close(self) -> None:
            calls.append("Renderer.close()")

    class StubSession:
        def __init__(self, *, voice: Any, motion: Any, renderer: Any) -> None:
            calls.append("Session(voice,motion,renderer)")
            self.voice = voice
            self.motion = motion
            self.renderer = renderer

        def start(self) -> None:
            pass

        def speak(self, *, text: str) -> int:
            return 1

        def interrupt(self) -> int:
            return 2

        def ack(self, *, epoch: int, pts: int) -> None:
            pass

        def pull(self, *, timeout: float) -> dict[str, Any] | None:
            return None

        def close(self) -> None:
            pass

    mod_v = types.ModuleType("v3.live_voice")
    mod_v.Voice = StubVoice  # type: ignore[attr-defined]
    mod_m = types.ModuleType("v3.live_motion")
    mod_m.Motion = StubMotion  # type: ignore[attr-defined]
    mod_r = types.ModuleType("v3.live_render")
    mod_r.Renderer = StubRenderer  # type: ignore[attr-defined]
    mod_s = types.ModuleType("v3.live_session")
    mod_s.Session = StubSession  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "v3.live_voice", mod_v)
    monkeypatch.setitem(sys.modules, "v3.live_motion", mod_m)
    monkeypatch.setitem(sys.modules, "v3.live_render", mod_r)
    monkeypatch.setitem(sys.modules, "v3.live_session", mod_s)

    session = create_real_session()
    assert isinstance(session, StubSession)
    assert isinstance(session.voice, StubVoice)
    assert isinstance(session.motion, StubMotion)
    assert isinstance(session.renderer, StubRenderer)
    assert calls == ["Voice()", "Motion()", "Renderer()", "Session(voice,motion,renderer)"]


def test_create_real_session_cleans_up_partial_providers_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed: list[str] = []

    class StubVoice:
        def close(self) -> None:
            closed.append("voice")

    class StubMotion:
        pass

    class StubRenderer:
        def __init__(self) -> None:
            raise RuntimeError("GPU unavailable")

    class StubSession:
        def __init__(self, *, voice: Any, motion: Any, renderer: Any) -> None:
            pass

    for name, attr, obj in (
        ("v3.live_voice", "Voice", StubVoice),
        ("v3.live_motion", "Motion", StubMotion),
        ("v3.live_render", "Renderer", StubRenderer),
        ("v3.live_session", "Session", StubSession),
    ):
        mod = types.ModuleType(name)
        setattr(mod, attr, obj)
        monkeypatch.setitem(sys.modules, name, mod)

    with pytest.raises(ProviderCompositionError, match="GPU unavailable"):
        create_real_session()
    assert closed == ["voice"]


def test_cli_parse_config_loopback_and_bounds() -> None:
    cfg, level = parse_config(["--host", "localhost", "--port", "0", "--max-unacked-ticks", "4"])
    assert cfg.host == "localhost"
    assert cfg.port == 0
    assert cfg.max_unacked_ticks == 4
    assert level == "INFO"

    with pytest.raises(SystemExit):
        parse_config(["--host", "0.0.0.0"])

    with pytest.raises(SystemExit):
        parse_config(["--max-unacked-ticks", "7"])
