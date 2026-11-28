#!/usr/bin/env python3
"""Capture/replay entry point. Paths are independent of the shell working directory."""
from ego_umi_DC.app import main

if __name__ == "__main__":
    raise SystemExit(main())
