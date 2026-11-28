"""Offline native/Python wire and repeated start/stop integration."""
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import subprocess
import tempfile
import time
import unittest

from ego_umi_DC.config import load_config
from ego_umi_DC.recording.bridge import CaptureClient
from ego_umi_DC.recording.config import RecordingConfig
from ego_umi_DC.recording.raw import read_jsonl, read_pair


def wait_for(predicate, seconds=5):
    deadline = time.monotonic()+seconds
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.02)
    raise AssertionError("Timed out waiting for capture bridge")


class NativeBridgeTests(unittest.TestCase):
    def test_native_python_roundtrip_and_second_capture(self):
        with tempfile.TemporaryDirectory(prefix="umi-bridge-test-") as td:
            root = Path(td)
            binary = root / "probe"
            subprocess.run(["g++", "-std=c++14", "-O2", "-I/usr/include/opencv4",
                            str(Path(__file__).with_name("capture_bridge_probe.cc")),
                            "-lopencv_core", "-lzmq", "-pthread", "-o", str(binary)], check=True)
            endpoint = "ipc://"+str(root / "capture.sock")
            device = replace(load_config().devices[0], role="head")
            client = CaptureClient(device, endpoint, replace(RecordingConfig(), drain_seconds=.3))
            client.start()
            process = subprocess.Popen([str(binary), endpoint], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                wait_for(lambda: client.snapshot()["hello"] > 0)
                for number in range(2):
                    raw = root / f"session{number}"
                    client.begin(raw, str(number)*32, time.monotonic_ns())
                    wait_for(lambda: client.snapshot()["started"])
                    time.sleep(.8)
                    client.end(time.monotonic_ns())
                    wait_for(client.finished.is_set)
                    self.assertFalse(client.snapshot()["error"], client.snapshot()["error"])
                    rows = read_jsonl(raw / "head/images.jsonl")
                    self.assertGreater(len(rows), 7)
                    poses = read_jsonl(raw / "head/poses.jsonl")
                    self.assertTrue(all(p["epoch"] == 123456 and p["valid"] for p in poses))
                    for row in rows:
                        left, right = read_pair(raw / "head", row)
                        self.assertEqual(int(left[0,0,0]),160)
                        self.assertEqual(int(right[0,0,2]),190)
                    summary = read_jsonl(raw / "head/events.jsonl")[-1]
                    self.assertEqual(summary["received"], summary["expected"])
            finally:
                client.close()
                process.terminate()
                process.communicate(timeout=3)

    def test_controller_stop_time_folder_and_real_lerobot_subprocess(self):
        # End-to-end controller test with an offline native fixture. No Viewer,
        # cameras, keyboard grabs, notifications, or generated live demo.
        from ego_umi_DC.geometry import DisplayAnchor
        from ego_umi_DC.recording.controller import RecordingController
        with tempfile.TemporaryDirectory(prefix="umi-controller-test-") as td:
            root = Path(td)
            binary = root / "probe"
            subprocess.run(["g++", "-std=c++14", "-O2", "-I/usr/include/opencv4",
                str(Path(__file__).with_name("capture_bridge_probe.cc")),
                "-lopencv_core", "-lzmq", "-pthread", "-o", str(binary)], check=True)
            base = load_config()
            device = replace(base.devices[0], pose_endpoint="ipc://"+str(root / "pose"))
            config = replace(base, devices=(device,))
            anchor = DisplayAnchor([0,0,0]); anchor.apply([0,0,0])
            state = SimpleNamespace(input_ended=False, history=[True], last_pose_received=0., relative=None,
                                    anchor=anchor, midpoint_offset=None, pose_epoch=123456, segment=0)
            view = SimpleNamespace(states={device.serial: state}, anchoring=True)
            cfg = replace(RecordingConfig(), output_root=str(root / "output"), min_frames=4,
                          drain_seconds=.3, hotkey_backend="disabled", min_free_gb=.01)
            started = time.monotonic()
            endpoint = device.pose_endpoint+".capture"
            process = subprocess.Popen([str(binary), endpoint], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            controller = None
            with patch("ego_umi_DC.recording.controller.notify"):
                try:
                    controller = RecordingController(config, cfg, view, started, enable_hotkey=False)
                    wait_for(controller.prepared.is_set, seconds=30)
                    self.assertFalse(controller.prepare_error, controller.prepare_error)
                    wait_for(lambda: len(controller.clients["head"].snapshot()["images"]) >= 15)
                    for _ in range(2):
                        state.last_pose_received = time.monotonic()-started
                        controller.begin()
                        deadline = time.monotonic()+.8
                        while time.monotonic() < deadline:
                            state.last_pose_received = time.monotonic()-started
                            controller.tick(); time.sleep(.02)
                        self.assertEqual(controller.state, "RECORDING")
                        controller.stop()
                        deadline = time.monotonic()+30
                        while controller.state != "IDLE" and time.monotonic() < deadline:
                            controller.tick(); time.sleep(.05)
                        self.assertEqual(controller.state, "IDLE")
                        manifest = json.loads((controller.session / "recording.json").read_text())
                        if manifest["status"] != "complete":
                            self.fail((controller.session / "conversion.log").read_text()[-3000:])
                        self.assertRegex(controller.session.name, r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}-\d{3}")
                        self.assertTrue((controller.session / "lerobot/meta/info.json").is_file())
                    self.assertEqual(len(controller.completed), 2)
                    self.assertNotEqual(controller.completed[0], controller.completed[1])
                finally:
                    if controller:
                        controller.close()
                    process.terminate()
                    process.communicate(timeout=3)


if __name__ == "__main__":
    unittest.main()
