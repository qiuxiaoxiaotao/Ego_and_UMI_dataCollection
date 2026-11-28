#!/usr/bin/env python3
"""Absolute-path entry point, usable from any working directory."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ego_umi_DC.app import main

if __name__ == "__main__":
    raise SystemExit(main())
