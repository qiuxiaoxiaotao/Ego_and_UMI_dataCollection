#!/usr/bin/env bash
# Build only the camera VIO used by this application; no ROS or offline examples.
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
vio_root="$project_root/ORB_SLAM3-Cyperstereo"
build_jobs="${BUILD_JOBS:-4}"
# Match the working VIO: Python may be in Conda, native OpenCV must be the system development package.
vio_opencv_dir="${OpenCV_DIR:-/usr/lib/$(gcc -dumpmachine)/cmake/opencv4}"
if [[ ! -f "$vio_opencv_dir/OpenCVConfig.cmake" ]]; then
    echo "System OpenCV development config not found. Set OpenCV_DIR to the native OpenCV 4 CMake directory." >&2
    exit 1
fi
cmake -S "$vio_root/Thirdparty/DBoW2" -B "$vio_root/Thirdparty/DBoW2/build" -DCMAKE_BUILD_TYPE=Release -DOpenCV_DIR="$vio_opencv_dir"
cmake --build "$vio_root/Thirdparty/DBoW2/build" --parallel "$build_jobs"
cmake -S "$vio_root" -B "$vio_root/build" -DCMAKE_BUILD_TYPE=Release -DOpenCV_DIR="$vio_opencv_dir"
cmake --build "$vio_root/build" --target cyperstereo_online --parallel "$build_jobs"
python3 "$project_root/scripts/save_link_flags.py"
