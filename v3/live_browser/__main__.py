"""Runnable CLI entry point: python -m v3.live_browser."""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path
import signal
import sys
from typing import Sequence

from .protocol import MAX_UNACKED_TICKS_DEFAULT, MAX_UNACKED_TICKS_LIMIT, validate_loopback_host
from .server import LiveBrowserConfig, LiveBrowserServer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m v3.live_browser",
        description=(
            "Loopback-only local V3 browser server composing v3.live_voice, v3.live_motion, "
            "v3.live_render, and v3.live_session via lazy imports."
        ),
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Loopback bind host only (127.0.0.1, localhost, or ::1). Default: 127.0.0.1.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="TCP port to listen on (0 for ephemeral). Default: 8765.",
    )
    parser.add_argument(
        "--max-unacked-ticks",
        type=int,
        default=MAX_UNACKED_TICKS_DEFAULT,
        help=f"Bounded unacknowledged tick lead (1..{MAX_UNACKED_TICKS_LIMIT}). Default: {MAX_UNACKED_TICKS_DEFAULT}.",
    )
    parser.add_argument(
        "--pull-timeout-ms",
        type=float,
        default=50.0,
        help="Session.pull() poll timeout in milliseconds (5..1000). Default: 50.",
    )
    parser.add_argument(
        "--trace-out",
        type=Path,
        default=None,
        help="Optional JSONL trace output path (never logs raw text, PCM, or JPEG).",
    )
    parser.add_argument(
        "--run-id",
        default="v3-live-browser",
        help="Run identifier recorded in JSONL traces. Default: v3-live-browser.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity. Default: INFO.",
    )
    return parser


def parse_config(argv: Sequence[str] | None = None) -> tuple[LiveBrowserConfig, str]:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        validate_loopback_host(args.host)
        config = LiveBrowserConfig(
            host=args.host,
            port=args.port,
            max_unacked_ticks=args.max_unacked_ticks,
            pull_timeout_s=args.pull_timeout_ms / 1000.0,
            trace_out=args.trace_out,
            run_id=args.run_id,
        )
    except ValueError as exc:
        parser.error(str(exc))
    return config, args.log_level


async def _run_server(config: LiveBrowserConfig) -> None:
    server = LiveBrowserServer(config=config)
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    await server.start()
    print(
        f"v3.live_browser listening on {server.base_url}/ "
        "(loopback-only, single client, providers load lazily on Start call)",
        flush=True,
    )
    try:
        await stop_event.wait()
    finally:
        await server.stop()


def main(argv: Sequence[str] | None = None) -> int:
    config, log_level = parse_config(argv)
    logging.basicConfig(
        level=getattr(logging, log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        asyncio.run(_run_server(config))
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        print(f"v3.live_browser error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
