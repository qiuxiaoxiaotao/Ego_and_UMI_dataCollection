"""Offline startup/lifecycle tests: no real camera, VIO or Viewer is launched."""
from dataclasses import replace
from itertools import combinations
from pathlib import Path
import signal
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

from ego_umi_DC.config import load_config
from ego_umi_DC.discovery import discover_cameras
from ego_umi_DC.startup_config import (
    ROLES, Selection, StartupConfig, load_startup, load_remembered, save_remembered, selected_config,
)
from ego_umi_DC.transport import Packet, PacketBuffer
from ego_umi_DC.vio_launcher import LaunchSession, OwnedProcess, Readiness, stop_owned


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.base = load_config()
        self.selections = [Selection(role[0], device.serial, Path("/params") / (device.serial + ".yaml"))
                           for role, device in zip(ROLES, self.base.devices)]

    def test_role_order_and_ports_are_independent_of_sn_and_input_order(self):
        selections = [replace(s, serial=self.base.devices[2-i].serial) for i, s in enumerate(self.selections)]
        config = selected_config(self.base, selections[::-1])
        self.assertEqual([d.name for d in config.devices], ["Head", "Left Hand", "Right Hand"])
        self.assertEqual([d.serial for d in config.devices], [d.serial for d in self.base.devices][::-1])
        self.assertEqual([d.pose_endpoint for d in config.devices],
                         ["tcp://127.0.0.1:5555", "tcp://127.0.0.1:5565", "tcp://127.0.0.1:5575"])
        self.assertEqual([d.offset for d in config.devices], [r[4] for r in ROLES])

    def test_reject_duplicate_roles_cameras_and_port_collision(self):
        with self.assertRaises(ValueError):
            selected_config(self.base, [])
        with self.assertRaises(ValueError):
            selected_config(self.base, [replace(self.selections[0], role="unknown")])
        with self.assertRaises(ValueError):
            selected_config(self.base, [self.selections[0], self.selections[1], self.selections[1]])
        with self.assertRaises(ValueError):
            selected_config(self.base, [self.selections[0], replace(self.selections[1], serial=self.selections[0].serial), self.selections[2]])
        with self.assertRaises(ValueError):
            selected_config(replace(self.base, settings=replace(self.base.settings, viewer_port=5555)), self.selections)

    def test_every_nonempty_subset_keeps_role_identity_ports_and_calibration(self):
        for count in (1, 2, 3):
            for subset in combinations(self.selections, count):
                with self.subTest(roles=[s.role for s in subset]):
                    config = selected_config(self.base, subset[::-1])
                    self.assertEqual([d.serial for d in config.devices], [s.serial for s in subset])
                    for device, selection in zip(config.devices, subset):
                        role = next(r for r in ROLES if r[0] == selection.role)
                        self.assertEqual(device.name, role[2])
                        self.assertEqual(device.offset, role[4])
                        self.assertTrue(device.pose_endpoint.endswith(str(role[-2])))
                    session = LaunchSession(config, StartupConfig(), subset, "/bin/rerun")
                    self.assertEqual(set(session.processes), {s.serial for s in subset})
                    for selection in subset:
                        process = session.processes[selection.serial]
                        self.assertEqual(process.argv[-1], str(selection.calibration))
                        self.assertEqual(process.env["CYPERSTEREO_SERIAL"], selection.serial)

    def test_unused_role_ports_are_not_reserved(self):
        base = replace(self.base, settings=replace(self.base.settings, viewer_port=5555))
        config = selected_config(base, [self.selections[2]])
        self.assertEqual(config.devices[0].name, "Right Hand")

    def test_source_swap_eyes_follows_sn_but_managed_pose_is_tcw(self):
        old = self.base.devices[0]
        base = replace(self.base, devices=(replace(old, swap_eyes=True, pose_convention="T_wc"), *self.base.devices[1:]))
        config = selected_config(base, self.selections)
        self.assertTrue(config.devices[0].swap_eyes)
        self.assertEqual(config.devices[0].pose_convention, "T_cw")

    def test_save_restore_configuration_only(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "last.json"
            save_remembered(path, self.selections)
            saved = load_remembered(path)
            self.assertEqual(saved["left_hand"]["serial"], self.selections[1].serial)
            self.assertEqual(len(list(Path(temp).iterdir())), 1)
            path.write_text("[]")
            self.assertEqual(load_remembered(path), {})

    def test_startup_paths_resolve_relative_to_config(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "startup.yaml"
            path.write_text("binary: ./vio\nready_seconds: 2\n")
            options = load_startup(path)
            self.assertEqual(options.binary, Path(temp) / "vio")
            self.assertEqual(options.ready_seconds, 2)
            path.write_text("ready_seconds: .nan")
            with self.assertRaises(ValueError):
                load_startup(path)


class DiscoveryTests(unittest.TestCase):
    def test_usb_id_filter_serial_dedup_and_multiple_uvc_nodes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            usb, video = root / "usb", root / "video"
            usb.mkdir()
            video.mkdir()
            for name, vendor, serial in (("1-1", "04b4", "s200032"), ("1-2", "1111", "webcam")):
                device = usb / name
                device.mkdir()
                (device / "idVendor").write_text(vendor)
                (device / "idProduct").write_text("00f9")
                (device / "serial").write_text(serial)
            for index in (0, 1):
                node = video / f"video{index}"
                node.mkdir()
                interface = usb / "1-1" / f"1-1:{index}"
                interface.mkdir()
                (node / "device").symlink_to(interface)
            found = discover_cameras(usb, video)
            self.assertEqual([c.serial for c in found], ["s200032"])
            self.assertEqual(found[0].video_nodes, ("/dev/video0", "/dev/video1"))


class PanelTests(unittest.TestCase):
    """Exercise selection and the readiness gate without opening a GUI or VIO."""
    def panel(self):
        from ego_umi_DC.startup_panel import NOT_USED, StartupPanel
        panel = StartupPanel.__new__(StartupPanel)
        panel.base, panel.options = load_config(), StartupConfig()
        panel.vars = {r[0]: MagicMock() for r in ROLES}
        for var in panel.vars.values():
            # Give mocked StringVars real set/get state for refresh and selection.
            value = [NOT_USED]
            var.get.side_effect = lambda value=value: value[0]
            var.set.side_effect = lambda new, value=value: value.__setitem__(0, new)
        panel.paths = {r[0]: MagicMock() for r in ROLES}
        panel.combos = {r[0]: MagicMock() for r in ROLES}
        panel.preview_window = None
        panel.calibrations, panel.saved = {}, {}
        panel.mode, panel.job, panel.future = "select", None, None
        panel.session, panel.result, panel.error = None, None, None
        panel.selections = []
        panel.cancelled = threading.Event()
        for name in ("root", "message", "status", "retry_button", "executor", "set_editable"):
            setattr(panel, name, MagicMock())
        return panel

    def test_sn_selects_its_yaml_and_remembered_override_follows_sn(self):
        panel = self.panel()
        panel.vars["right_hand"].set("s200032")
        panel.chosen("right_hand")
        panel.paths["right_hand"].set.assert_called_with(
            str(panel.options.calibration_dir / "cyperstereo_sn_s200032.yaml"))
        panel.calibrations["s200032"] = "/custom/head.yaml"
        panel.vars["left_hand"].set("s200032")
        panel.chosen("left_hand")
        panel.paths["left_hand"].set.assert_called_with("/custom/head.yaml")

    def test_begin_passes_only_selected_roles_to_preflight_and_launch(self):
        panel = self.panel()
        panel.vars["right_hand"].set("s200085")
        panel.paths["right_hand"].get.return_value = "/params/s200085.yaml"
        with patch("ego_umi_DC.startup_panel.NativePreviewWindow") as preview:
            preview.return_value.parents = {"s200085": 12345}
            panel.begin()
        self.assertEqual(panel.selections, [Selection("right_hand", "s200085", Path("/params/s200085.yaml"))])
        prepare = panel.executor.submit.call_args.args[0]
        with patch("ego_umi_DC.startup_panel.preflight", return_value=(panel.base, "/bin/rerun")) as preflight, \
             patch("ego_umi_DC.startup_panel.LaunchSession") as launch:
            session = prepare()
            preflight.assert_called_once_with(panel.base, panel.options, panel.selections)
            launch.assert_called_once_with(panel.base, panel.options, panel.selections, "/bin/rerun")
            session.start.assert_called_once_with(panel.cancelled, {"s200085": 12345})

    def test_no_selection_does_not_start_and_unused_role_cannot_retry(self):
        panel = self.panel()
        panel.begin()
        panel.executor.submit.assert_not_called()
        self.assertEqual(panel.mode, "select")
        panel.mode = "initializing"
        panel.status.selection.return_value = ("head",)
        panel.retry()
        panel.executor.submit.assert_not_called()
        self.assertFalse(panel.cancelled.is_set())

    def test_all_selected_must_be_ready_including_missing_or_failed_status(self):
        for count in (1, 2, 3):
            for last_status in (None, "Initializing / waiting for stable VIO", "VIO exited (1)", "Ready"):
                with self.subTest(count=count, last_status=last_status):
                    panel = self.panel()
                    panel.selections = [Selection(r[0], d.serial, Path("/params") / f"{d.serial}.yaml")
                                        for r, d in zip(ROLES[-count:], panel.base.devices[-count:])]
                    statuses = {s.serial: "Ready" for s in panel.selections[:-1]}
                    if last_status is not None:
                        statuses[panel.selections[-1].serial] = last_status
                    panel.session = MagicMock(start_time=0)
                    panel.session.poll.return_value = statuses
                    panel.mode = "initializing"
                    with patch("ego_umi_DC.startup_panel.save_remembered") as save:
                        panel.tick()
                        self.assertIsNone(panel.error)
                        if last_status == "Ready":
                            # The transition must first close the preview off the Tk thread.
                            self.assertIsNone(panel.result)
                            panel.root.destroy.assert_not_called()
                            panel.executor.submit.assert_called_once_with(panel.session.finish_initialization)
                            panel.future.done.return_value = True
                            panel.future.result.return_value = None
                            panel.tick()
                            self.assertIs(panel.result, panel.session)
                            panel.root.destroy.assert_called_once()
                            save.assert_called_once_with(panel.options.remembered, panel.selections)
                        else:
                            self.assertIsNone(panel.result)
                            panel.root.destroy.assert_not_called()
                            save.assert_not_called()

    def test_refresh_preserves_explicit_unused_and_saved_partial_selection(self):
        from ego_umi_DC.startup_panel import NOT_USED
        panel = self.panel()
        head, left = panel.base.devices[:2]
        found = [MagicMock(serial=head.serial), MagicMock(serial=left.serial)]
        with patch("ego_umi_DC.startup_panel.discover_cameras", return_value=found), patch.object(panel, "chosen"):
            panel.refresh()
            self.assertEqual(panel.vars["head"].get(), NOT_USED)
            for var in panel.vars.values():
                var.set("")
            panel.saved = {"left_hand": {"serial": left.serial, "calibration": "/params/left.yaml"}}
            panel.refresh()
            self.assertEqual(panel.vars["head"].get(), NOT_USED)
            self.assertEqual(panel.vars["left_hand"].get(), left.serial)
            self.assertEqual(panel.vars["right_hand"].get(), NOT_USED)

    def test_cancel_during_preview_close_does_not_enter_main_view(self):
        panel = self.panel()
        panel.session = MagicMock()
        panel.mode, panel.job = "finishing", "finish"
        panel.future = MagicMock()
        panel.future.done.return_value = True
        panel.future.result.return_value = None
        panel.cancelled.set()
        panel.tick()
        self.assertIsNone(panel.result)
        panel.root.destroy.assert_not_called()
        panel.executor.submit.assert_called_once_with(panel.session.close)
        self.assertEqual(panel.job, "stop")


class ReadinessTests(unittest.TestCase):
    def setUp(self):
        self.devices = load_config().devices
        self.monitor = Readiness(self.devices, StartupConfig())

    def observations(self, serial, samples=12, start=0):
        # Only timestamp events, not generated images, poses or publishers.
        for i in range(samples):
            elapsed = start + i * .11
            self.monitor.observe(Packet(serial, "image", 100 + elapsed, elapsed, ()))
            self.monitor.observe(Packet(serial, "pose", 100 + elapsed, elapsed, ()))

    def test_all_three_must_be_currently_ready_not_previously_ready(self):
        for device in self.devices:
            self.observations(device.serial)
        self.assertTrue(all(self.monitor.status(d.serial, 1.22) == "Ready" for d in self.devices))
        self.assertTrue(all(self.monitor.status(d.serial, 3) != "Ready" for d in self.devices))
        self.observations(self.devices[0].serial, start=3)
        self.assertNotEqual(self.monitor.status(self.devices[1].serial, 4.22), "Ready")

    def test_frozen_timestamps_and_buffered_burst_do_not_count_as_stability(self):
        sn = self.devices[0].serial
        for i in range(30):
            self.monitor.observe(Packet(sn, "image", 100, i / 10, ()))
            self.monitor.observe(Packet(sn, "pose", 100, i / 10, ()))
        self.assertNotEqual(self.monitor.status(sn, 3), "Ready")
        self.monitor.reset(sn)
        for i in range(30):
            self.monitor.observe(Packet(sn, "image", 100 + i / 10, 3, ()))
            self.monitor.observe(Packet(sn, "pose", 100 + i / 10, 3, ()))
        self.assertNotEqual(self.monitor.status(sn, 3), "Ready")

    def test_image_without_pose_and_old_pose_do_not_mark_imu_ready(self):
        sn = self.devices[0].serial
        for i in range(20):
            self.monitor.observe(Packet(sn, "image", 100 + i / 10, i / 10, ()))
            self.monitor.observe(Packet(sn, "pose", 95 + i / 10, i / 10, ()))
        self.assertNotEqual(self.monitor.status(sn, 2), "Ready")

    def test_clock_reset_and_retry_reset_stability(self):
        sn = self.devices[0].serial
        self.observations(sn)
        self.monitor.observe(Packet(sn, "image", 0, 1.3, ()))
        self.monitor.observe(Packet(sn, "pose", 0, 1.3, ()))
        self.assertNotEqual(self.monitor.status(sn, 1.3), "Ready")
        self.monitor.reset(sn)
        self.assertEqual(self.monitor.status(sn, 1.3), "Waiting for images")


class LifecycleTests(unittest.TestCase):
    def session(self):
        config = load_config()
        selections = [Selection(r[0], d.serial, Path("/params") / f"{d.serial}.yaml") for r, d in zip(ROLES, config.devices)]
        return LaunchSession(selected_config(config, selections), StartupConfig(), selections, "/bin/rerun")

    def test_vio_specs_have_distinct_sn_calibration_ports_and_no_window(self):
        session = self.session()
        for sn, process in session.processes.items():
            self.assertEqual(process.env["CYPERSTEREO_SERIAL"], sn)
            self.assertEqual(process.env["VIO_HEADLESS"], "1")
            self.assertEqual(process.env["VIO_ENV_BOARD"], "0")
            self.assertEqual(process.env["VIO_STABLE_WORLD"], "1")
            self.assertEqual(process.env["VIO_POSE_STATUS"], "1")
            self.assertEqual(process.env["VIO_POSE_EPOCH"], "1")
            self.assertEqual(process.argv[-1], f"/params/{sn}.yaml")
            self.assertNotIn("gnome-terminal", process.argv)
        self.assertEqual(len({p.env["VIO_IMG_ZMQ_ENDPOINT"] for p in session.processes.values()}), 3)
        self.assertTrue(all(not p.env["VIO_BOARD_ENDPOINT"] for p in session.processes.values()))

    def test_black_first_render_does_not_satisfy_preview_readiness(self):
        session = self.session()
        session.start_preview({sn: i+1 for i, sn in enumerate(session.processes)})
        try:
            sn = next(iter(session.processes))
            session.processes[sn].process = MagicMock()
            session.processes[sn].process.poll.return_value = None
            session.readiness.states[sn].image_time = 110.
            marker = str(session.preview_stop_files[sn])
            Path(marker + ".ready").write_text("ready")
            with patch.object(session.readiness, "status", return_value="Ready"):
                self.assertEqual(session.poll()[sn], "Waiting for live preview image")
                Path(marker + ".frame").write_text("108.0")
                self.assertEqual(session.poll()[sn], "Waiting for live preview image")
                Path(marker + ".frame").write_text("109.8")
                self.assertEqual(session.poll()[sn], "Ready")
        finally:
            session.preview_directory.cleanup()

    def test_subscribe_before_starting_all_three_without_waiting(self):
        session = self.session()
        order = []
        with patch.object(session, "start_preview", side_effect=lambda parents: order.append("preview")), \
             patch.object(session.source, "start", side_effect=lambda: order.append("subscribe")), \
             patch.object(OwnedProcess, "start", autospec=True, side_effect=lambda p: order.append(p.name)):
            session.start(threading.Event())
        self.assertEqual(order, ["preview", "subscribe", *session.processes.keys()])

    def test_partial_start_failure_does_not_leak_other_processes_on_cancel(self):
        session = self.session()
        names = list(session.processes)
        def start(process):
            if process.name == names[1]:
                raise OSError("busy")
        with patch.object(session, "start_preview"), patch.object(session.source, "start"), \
             patch.object(OwnedProcess, "start", autospec=True, side_effect=start):
            session.start(threading.Event())
        self.assertIn(names[1], session.errors)
        with patch("ego_umi_DC.vio_launcher.stop_owned") as stop, patch.object(session.source, "close") as close:
            session.close()
            session.close()
            stop.assert_called_once_with(list(session.processes.values()))
            close.assert_called_once()

    def test_native_close_ack_preserves_vio_and_does_not_start_rerun(self):
        session = self.session()
        with patch("ego_umi_DC.vio_launcher.stop_owned") as stop, patch.object(session.source, "close") as close:
            with patch.object(session, "start_viewer") as viewer:
                session.start_preview({sn: index+1 for index, sn in enumerate(session.processes)})
                try:
                    for sn, path in session.preview_stop_files.items():
                        session.processes[sn].process = MagicMock()
                        session.processes[sn].process.poll.return_value = None
                        Path(str(path) + ".closed").touch()
                    session.finish_initialization()
                    self.assertTrue(all(p.exists() for p in session.preview_stop_files.values()))
                    viewer.assert_not_called()
                finally:
                    session.preview_directory.cleanup()
            stop.assert_not_called()
            close.assert_not_called()
        self.assertIsNone(session.viewer)
        self.assertFalse(session.closed)

    def test_cancel_before_start_does_not_open_preview_or_start_vio(self):
        session = self.session()
        cancel = threading.Event()
        cancel.set()
        with patch.object(session, "start_preview") as preview, patch.object(session.source, "start") as start:
            session.start(cancel)
            preview.assert_not_called()
            start.assert_not_called()

    def test_native_preview_error_prevents_ready_and_is_reported(self):
        session = self.session()
        session.start_preview({sn: index+1 for index, sn in enumerate(session.processes)})
        try:
            sn = next(iter(session.processes))
            session.processes[sn].process = MagicMock()
            session.processes[sn].process.poll.return_value = None
            Path(str(session.preview_stop_files[sn]) + ".error").write_text("GLX unavailable")
            with patch.object(session.readiness, "status", return_value="Ready"):
                self.assertEqual(session.poll()[sn], "Preview failed: GLX unavailable")
        finally:
            session.preview_directory.cleanup()

    def test_missing_native_close_ack_cannot_destroy_parent_or_enter_rerun(self):
        session = self.session()
        session.start_preview({sn: index+1 for index, sn in enumerate(session.processes)})
        try:
            for process in session.processes.values():
                process.process = MagicMock()
                process.process.poll.return_value = None
            with patch("ego_umi_DC.vio_launcher.time.monotonic", side_effect=[0, 6]), \
                 self.assertRaisesRegex(RuntimeError, "did not close"):
                session.finish_initialization()
        finally:
            session.preview_directory.cleanup()

    def test_retry_clears_only_selected_device_and_uses_owned_process(self):
        session = self.session()
        sn, other, _ = session.processes
        for key in (sn, other):
            session.buffer.put(Packet(key, "pose", 0, 0, ()))
        with patch("ego_umi_DC.vio_launcher.stop_owned") as stop, \
             patch("ego_umi_DC.vio_launcher.check_free_port"), \
             patch.object(session.processes[sn], "start") as start:
            session.retry(sn)
            stop.assert_called_once_with([session.processes[sn]])
            start.assert_called_once()
        self.assertEqual([p.serial for p in session.buffer.drain()], [other])

    def test_group_signals_target_only_owned_running_pid(self):
        process = OwnedProcess("a", [], Path("/tmp"))
        process.process = MagicMock(pid=34567)
        process.process.poll.return_value = None
        with patch("os.killpg") as kill:
            process.send(signal.SIGINT)
            kill.assert_called_once_with(34567, signal.SIGINT)
            process.process.poll.return_value = 0
            process.send(signal.SIGTERM)
            self.assertEqual(kill.call_count, 1)

    def test_default_cli_uses_panel_but_attach_does_not(self):
        from ego_umi_DC.app import main
        session = MagicMock(config=load_config())
        with patch("ego_umi_DC.app.check_runtime"), patch("ego_umi_DC.app.run", return_value=0) as run, \
             patch("ego_umi_DC.startup_panel.configure_and_initialize", return_value=session) as panel:
            self.assertEqual(main([]), 0)
            panel.assert_called_once()
            session.close.assert_called_once()
            self.assertIs(run.call_args.args[2], session)
            panel.reset_mock()
            self.assertEqual(main(["--attach"]), 0)
            panel.assert_not_called()


if __name__ == "__main__":
    unittest.main()
