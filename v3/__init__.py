"""V3 clean-rebuild package for single-avatar local duplex research."""

from pathlib import Path

__version__ = "0.1.0"

V3_ROOT = Path(__file__).resolve().parent
REPO_ROOT = V3_ROOT.parent

__all__ = ["__version__", "V3_ROOT", "REPO_ROOT"]
