"""Allow running the ocular CLI via `python3 -m v3.ocular`."""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
