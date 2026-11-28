"""Keep native regression tests usable with a runtime-only build/ directory."""
from pathlib import Path
import shlex
root = Path(__file__).resolve().parents[1]
build = root / "ORB_SLAM3-Cyperstereo/build"
flags = shlex.split((build / "CMakeFiles/cyperstereo_online.dir/link.txt").read_text())
flags = flags[flags.index("libORB_SLAM3.a"):]
# CMake emits local g2o paths relative to build/; make any absolute ones portable.
import os
flags = [os.path.relpath(p, build) if Path(p).is_absolute() and Path(p).is_relative_to(root) else p for p in flags]
(build / "link-libraries.txt").write_text(shlex.join(flags) + "\n")
