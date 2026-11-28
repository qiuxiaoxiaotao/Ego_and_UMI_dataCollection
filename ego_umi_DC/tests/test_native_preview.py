"""Opt-in desktop regression test; opens blank windows, never cameras or VIO.

Run with EGO_TEST_X11=1 and DISPLAY set in an X11/XWayland desktop session.
Requires the same installed Pangolin/X11/OpenGL development files as the VIO.
"""
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest


@unittest.skipUnless(os.environ.get("EGO_TEST_X11") == "1", "requires explicit desktop test opt-in")
class NativeEmbeddingTests(unittest.TestCase):
    def test_single_and_three_rows_remain_embedded(self):
        import tkinter as tk
        from ego_umi_DC.config import load_config
        from ego_umi_DC.native_preview import NativePreviewWindow

        repo = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory(prefix="ego-native-regression-") as tmp:
            executable = Path(tmp) / "probe"
            subprocess.run([
                "g++", "-std=c++14", str(Path(__file__).with_name("native_window_probe.cc")),
                "-I" + str(repo / "ORB_SLAM3-Cyperstereo/include"), "-I/usr/include/eigen3",
                "-L/usr/local/lib", "-Wl,-rpath,/usr/local/lib", "-lpangolin", "-lGL",
                "-lGLEW", "-lX11", "-pthread", "-o", str(executable),
            ], check=True, capture_output=True, text=True)
            root = tk.Tk()
            root.withdraw()
            try:
                for count in (1, 3):
                    with self.subTest(rows=count):
                        preview = NativePreviewWindow(root, load_config().devices[:count], lambda: None)
                        processes = []
                        try:
                            for serial, parent in preview.parents.items():
                                stop = Path(tmp) / f"{count}-{serial}"
                                process = subprocess.Popen([str(executable), str(parent), str(stop)],
                                                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                                processes.append((process, stop))

                            def pump_until(condition, allow_exit=False):
                                deadline = time.monotonic() + 15
                                while not condition():
                                    root.update()
                                    for process, _ in processes:
                                        code = process.poll()
                                        if code is not None and (code != 0 or not allow_exit):
                                            self.fail(process.stderr.read().decode() or f"Probe exited: {code}")
                                    if time.monotonic() > deadline:
                                        self.fail("Native window lifecycle timed out")
                                    time.sleep(.02)

                            pump_until(lambda: all(Path(str(p) + ".ready").exists() for _, p in processes))
                            preview.window.geometry("1100x780")
                            pump_until(lambda: all(Path(str(p) + ".checked").exists() for _, p in processes))
                            for _, stop in processes:
                                stop.touch()
                            pump_until(lambda: all(p.poll() is not None for p, _ in processes), allow_exit=True)
                            for process, stop in processes:
                                self.assertEqual(process.returncode, 0, process.stderr.read().decode())
                                self.assertTrue(Path(str(stop) + ".closed").exists())
                        finally:
                            for process, _ in processes:
                                if process.poll() is None:
                                    process.terminate()
                                    try:
                                        process.wait(timeout=2)
                                    except subprocess.TimeoutExpired:
                                        process.kill()
                                        process.wait()
                                process.stdout.close()
                                process.stderr.close()
                            preview.close()
            finally:
                root.destroy()


if __name__ == "__main__":
    unittest.main()
