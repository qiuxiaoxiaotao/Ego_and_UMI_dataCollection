#!/usr/bin/env python3
"""Run offline regressions in the viewer and converter environments; no cameras."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ego_umi_DC.recording.config import load_recording_config, converter_python
with tempfile.TemporaryDirectory(prefix="ego-tests-cache-") as cache:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", HF_HOME=cache,
               HF_DATASETS_CACHE=cache+"/datasets", HF_HUB_OFFLINE="1")
    commands = [[sys.executable, "-m", "unittest", "discover", "-s", "ego_umi_DC/tests", "-v"],
                [converter_python(load_recording_config()), "-m", "unittest",
                 "ego_umi_DC.tests.test_recording.LeRobotRoundtripTests", "-v"]]
    for command in commands:
        result = subprocess.run(command, cwd=ROOT, env=env)
        if result.returncode:
            raise SystemExit(result.returncode)
