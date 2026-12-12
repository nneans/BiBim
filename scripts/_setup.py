"""Imported first by every script: makes `bibim` importable, the console UTF-8, and keeps the work on stable CPU cores."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bibim.cpu import pin_to_efficiency_cores  # noqa: E402

pin_to_efficiency_cores()
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")
