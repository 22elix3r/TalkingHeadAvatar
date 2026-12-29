"""Allow invoking the fork CLI via `python -m v3.forks`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
