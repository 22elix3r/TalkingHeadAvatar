"""Module entrypoint enabling ``python3 -m v3.eye_surface``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
