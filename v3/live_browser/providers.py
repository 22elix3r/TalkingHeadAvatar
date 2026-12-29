"""Lazy composition of the real V3 live providers per docs/v3/LIVE_SLICE.md.

Module imports stay strictly CPU-safe: none of v3.live_voice, v3.live_motion,
v3.live_render, or v3.live_session are imported until create_real_session() is
called at runtime. Missing packages or dependencies fail explicitly with
actionable errors; no silent fallback to synthetic test doubles occurs.
"""

from __future__ import annotations

import importlib
from typing import Any, Callable, Protocol, runtime_checkable


@runtime_checkable
class SessionProtocol(Protocol):
    """Binding synchronous thread-safe session contract from docs/v3/LIVE_SLICE.md."""

    def start(self) -> Any: ...

    def speak(self, *, text: str) -> int: ...

    def interrupt(self) -> int: ...

    def ack(self, *, epoch: int, pts: int) -> Any: ...

    def pull(self, *, timeout: float) -> dict[str, Any] | None: ...

    def close(self) -> Any: ...


SessionFactory = Callable[[], SessionProtocol]


class ProviderCompositionError(RuntimeError):
    """Raised when one or more real V3 live provider modules cannot be loaded or constructed."""


_REQUIRED_PROVIDERS: tuple[tuple[str, str], ...] = (
    ("v3.live_voice", "Voice"),
    ("v3.live_motion", "Motion"),
    ("v3.live_render", "Renderer"),
    ("v3.live_session", "Session"),
)


def _lazy_import_symbol(module_name: str, symbol_name: str) -> Any:
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        raise ProviderCompositionError(
            f"Failed to import {module_name} ({symbol_name}): {type(exc).__name__}: {exc}. "
            "Ensure the V3 live provider modules and their R1/R2 dependencies are installed "
            "and run from the repository root."
        ) from exc
    if not hasattr(module, symbol_name):
        raise ProviderCompositionError(
            f"Module {module_name} does not export required symbol {symbol_name!r} "
            "per docs/v3/LIVE_SLICE.md."
        )
    return getattr(module, symbol_name)


def _best_effort_close(obj: Any) -> None:
    close_fn = getattr(obj, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            pass


def create_real_session() -> SessionProtocol:
    """Lazily import and compose Voice, Motion, Renderer, and Session."""
    symbols: dict[str, Any] = {}
    for module_name, symbol_name in _REQUIRED_PROVIDERS:
        symbols[symbol_name] = _lazy_import_symbol(module_name, symbol_name)

    voice = None
    renderer = None
    try:
        voice = symbols["Voice"]()
        motion = symbols["Motion"]()
        renderer = symbols["Renderer"]()
        session = symbols["Session"](voice=voice, motion=motion, renderer=renderer)
    except Exception as exc:
        _best_effort_close(renderer)
        _best_effort_close(voice)
        if isinstance(exc, ProviderCompositionError):
            raise
        raise ProviderCompositionError(
            f"Failed to construct real V3 live session providers: {type(exc).__name__}: {exc}"
        ) from exc

    if not isinstance(session, SessionProtocol):
        _best_effort_close(session)
        raise ProviderCompositionError(
            "v3.live_session.Session instance does not satisfy SessionProtocol "
            "(expected start, speak, interrupt, ack, pull, close)."
        )
    return session
