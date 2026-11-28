#!/usr/bin/env python3
"""Absolute-path CLI for a separate LeRobot Python environment."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ego_umi_DC.recording.convert import main

if __name__ == "__main__":
    raise SystemExit(main())
