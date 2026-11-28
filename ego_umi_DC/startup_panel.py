"""A temporary Tk selection/initialization dialog. Rerun stays a native window."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue
import signal
import threading
import time
import tkinter as tk
from tkinter import filedialog, ttk

from .discovery import discover_cameras
from .startup_config import ROLES, Selection, load_remembered, save_remembered, selected_config
from .vio_launcher import LaunchSession, preflight
from .native_preview import NativePreviewWindow

NOT_USED = "(Not used)"
CAPTURE_MODE = "Capture"
REPLAY_MODE = "Replay"


class StartupPanel:
    def __init__(self, base, options, replay_options=None):
        self.base, self.options = base, options
        from .replay.config import load_replay_config
        self.replay_options = replay_options or load_replay_config()
        self.progress = Queue()
        self.root = tk.Tk()
        self.root.title("UMI | Capture / Replay")
        self.root.geometry("1000x640")
        self.root.minsize(900, 600)
        self.root.option_add("*Font", ("DejaVu Sans", 10))
        style = ttk.Style(self.root)
        style.configure("TLabel", font=("DejaVu Sans", 10))
        style.configure("TButton", font=("DejaVu Sans", 10))
        style.configure("Treeview", font=("DejaVu Sans", 9), rowheight=26)
        style.configure("Treeview.Heading", font=("DejaVu Sans", 9))
        self.session = None
        self.result = None
        self.error = None
        self.selections = []
        self.mode = "select"
        self.cancelled = threading.Event()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vio-launch")
        self.future = None
        self.job = None
        self.vars, self.combos, self.paths = {}, {}, {}
        self.editable = []
        self.saved = load_remembered(options.remembered)
        self.calibrations = {v["serial"]: v["calibration"] for v in self.saved.values()}
        self.cameras = []
        self.preview_window = None
        self.operation = tk.StringVar(value=CAPTURE_MODE)
        self.replay_directory = tk.StringVar()
        self.build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.cancel)
        self.refresh()
        self.root.after(100, self.tick)

    def build_ui(self):
        frame = ttk.Frame(self.root, padding=18)
        frame.pack(fill="both", expand=True)
        self.heading = ttk.Label(frame, text="Multi-camera VIO setup", font=("DejaVu Sans", 14, "bold"))
        self.heading.pack(anchor="w")
        self.description = ttk.Label(frame, text="Select 1-3 cameras; leave other roles as (Not used). Continue opens one shared VIO initialization preview.", wraplength=820)
        self.description.pack(anchor="w", pady=(8, 12))
        grid = ttk.Frame(frame)
        self.capture_grid = grid
        grid.pack(fill="x")
        grid.columnconfigure(2, weight=1)
        for col, text in enumerate(("Role", "Connected camera SN", "ORB_SLAM3 settings file", "")):
            ttk.Label(grid, text=text).grid(row=0, column=col, sticky="w", padx=5)
        for index, (role, _, label, *_rest) in enumerate(ROLES):
            row = index + 1
            ttk.Label(grid, text=label).grid(row=row, column=0, sticky="w", padx=5, pady=9)
            var, path = tk.StringVar(), tk.StringVar()
            combo = ttk.Combobox(grid, textvariable=var, state="readonly", width=20)
            combo.grid(row=row, column=1, sticky="ew", padx=5)
            combo.bind("<<ComboboxSelected>>", lambda event, key=role: self.chosen(key))
            entry = ttk.Entry(grid, textvariable=path)
            entry.grid(row=row, column=2, sticky="ew", padx=5)
            entry.bind("<FocusOut>", lambda event, key=role: self.remember_path(key))
            browse = ttk.Button(grid, text="Browse...", command=lambda key=role: self.browse(key))
            browse.grid(row=row, column=3, padx=5)
            self.vars[role], self.paths[role], self.combos[role] = var, path, combo
            self.editable.extend((entry, browse))
        self.replay_fields = ttk.Frame(frame)
        ttk.Label(self.replay_fields, text="Capture folder").pack(anchor="w", pady=(4, 8))
        folder_row = ttk.Frame(self.replay_fields)
        folder_row.pack(fill="x")
        self.replay_entry = ttk.Entry(folder_row, textvariable=self.replay_directory)
        self.replay_entry.pack(side="left", fill="x", expand=True)
        self.replay_browse = ttk.Button(folder_row, text="Browse...", command=self.browse_replay)
        self.replay_browse.pack(side="right", padx=(8, 0))
        self.mode_frame = ttk.Frame(frame)
        self.mode_frame.pack(fill="x", pady=(14, 0))
        ttk.Label(self.mode_frame, text="Mode").pack(side="left", padx=(5, 12))
        self.mode_combo = ttk.Combobox(self.mode_frame, textvariable=self.operation,
                                       values=(CAPTURE_MODE, REPLAY_MODE), state="readonly", width=20)
        self.mode_combo.pack(side="left")
        self.mode_combo.bind("<<ComboboxSelected>>", self.change_operation)
        self.message = tk.StringVar(value="")
        ttk.Label(frame, textvariable=self.message, wraplength=930, foreground="#805400").pack(fill="x", pady=14)
        self.status = ttk.Treeview(frame, columns=("role", "serial", "status"), show="headings", height=3, selectmode="browse")
        for key, name, width in (("role", "Role", 100), ("serial", "SN", 150), ("status", "Status", 600)):
            self.status.heading(key, text=name)
            self.status.column(key, width=width, minwidth=70)
        self.status.pack(fill="both", expand=True)
        for role, _, label, *_ in ROLES:
            self.status.insert("", "end", iid=role, values=(label, "—", "Not started"))
        buttons = ttk.Frame(frame)
        self.buttons = buttons
        buttons.pack(fill="x", pady=(14, 0))
        self.refresh_button = ttk.Button(buttons, text="Refresh cameras", command=self.refresh)
        self.refresh_button.pack(side="left")
        self.retry_button = ttk.Button(buttons, text="Retry selected", command=self.retry, state="disabled")
        self.retry_button.pack(side="left", padx=8)
        self.continue_button = ttk.Button(buttons, text="Continue", command=self.begin)
        self.continue_button.pack(side="right")
        self.cancel_button = ttk.Button(buttons, text="Cancel", command=self.cancel)
        self.cancel_button.pack(side="right", padx=8)

    def change_operation(self, event=None):
        if self.mode != "select":
            return
        replay = self.operation.get() == REPLAY_MODE
        self.capture_grid.pack_forget()
        self.replay_fields.pack_forget()
        (self.replay_fields if replay else self.capture_grid).pack(fill="x", before=self.mode_frame)
        self.heading.configure(text="Saved recording replay" if replay else "Multi-camera VIO setup")
        self.description.configure(text=("Choose a capture folder. Start opens the native Rerun viewer paused at the first frame."
            if replay else "Select 1-3 cameras; leave other roles as (Not used). Continue opens one shared VIO initialization preview."))
        self.continue_button.configure(text="Start" if replay else "Continue")
        for widget in (self.status, self.refresh_button, self.retry_button, self.cancel_button):
            widget.pack_forget()
        if not replay:
            self.status.pack(fill="both", expand=True, before=self.buttons)
            self.refresh_button.pack(side="left")
            self.retry_button.pack(side="left", padx=8)
            self.cancel_button.pack(side="right", padx=8)
        self.message.set("")

    def browse_replay(self):
        previous = Path(self.replay_directory.get()).expanduser()
        folder = filedialog.askdirectory(parent=self.root, title="Choose a saved capture folder",
            initialdir=str(previous if previous.is_dir() and self.replay_directory.get() else Path.home()))
        if folder:
            self.replay_directory.set(folder)

    def begin_replay(self):
        folder = self.replay_directory.get().strip()
        if not folder or not Path(folder).expanduser().is_dir():
            self.message.set("Choose an existing capture folder before starting replay.")
            return
        from .replay.player import prepare_replay
        self.set_editable(False)
        self.mode = "loading_replay"
        self.message.set("Checking and loading the saved recording...")
        self.job = "replay"
        self.future = self.executor.submit(prepare_replay, folder, self.replay_options,
            self.options.rerun_binary, cancelled=self.cancelled, progress=self.progress.put, viewer_config=self.base)

    def refresh(self):
        try:
            self.cameras = discover_cameras()
            serials = tuple(c.serial for c in self.cameras)
            for role, *_ in ROLES:
                self.combos[role]["values"] = (NOT_USED, *serials)
                current = self.vars[role].get()
                previous = self.saved.get(role, {}).get("serial", "")
                # Do not infer left vs. right from the former Gripper A/B names.
                # An explicit unused role (including a saved subset) stays unused.
                default = self.base.devices[0].serial if role == "head" and not self.saved else ""
                if current:
                    chosen = current if current in serials else NOT_USED
                else:
                    chosen = previous if previous in serials else default if default in serials else NOT_USED
                self.vars[role].set(chosen)
                self.chosen(role)
            self.message.set(f"Found {len(serials)} camera(s). Choose 1-3 distinct serial numbers; unused roles are skipped." if serials else "No Cyperstereo cameras found. Connect the cameras, then click Refresh cameras.")
        except (OSError, ValueError) as exc:
            self.message.set(str(exc))

    def chosen(self, role):
        sn = self.selected_serial(role)
        path = self.calibrations.get(sn, str(self.options.calibration_dir / f"cyperstereo_sn_{sn}.yaml")) if sn else ""
        self.paths[role].set(path)

    def selected_serial(self, role):
        serial = self.vars[role].get()
        return "" if serial == NOT_USED else serial

    def remember_path(self, role):
        serial = self.selected_serial(role)
        path = self.paths[role].get().strip()
        if serial and path:
            self.calibrations[serial] = path

    def browse(self, role):
        if not self.selected_serial(role):
            self.message.set("Select a camera for this role before choosing its settings file.")
            return
        path = filedialog.askopenfilename(parent=self.root, title="Choose the ORB_SLAM3 settings for this camera",
                                          initialdir=str(self.options.calibration_dir), filetypes=(("YAML", "*.yaml *.yml"), ("All files", "*")))
        if path:
            self.paths[role].set(path)
            self.remember_path(role)

    def set_editable(self, enabled):
        for combo in self.combos.values():
            combo.configure(state="readonly" if enabled else "disabled")
        for widget in [*self.editable, self.refresh_button, self.continue_button]:
            widget.configure(state="normal" if enabled else "disabled")
        self.mode_combo.configure(state="readonly" if enabled else "disabled")
        for widget in (self.replay_entry, self.replay_browse):
            widget.configure(state="normal" if enabled else "disabled")

    def begin(self):
        if self.mode != "select":
            return
        if hasattr(self, "operation") and self.operation.get() == REPLAY_MODE:
            self.begin_replay()
            return
        self.selections = [Selection(role, self.selected_serial(role), Path(self.paths[role].get()).expanduser().resolve())
                           for role, *_ in ROLES if self.selected_serial(role)]
        if not self.selections:
            self.message.set("Choose at least one camera before continuing.")
            return
        try:
            config = selected_config(self.base, self.selections)
            self.preview_window = NativePreviewWindow(self.root, config.devices, self.cancel)
            native_parents = dict(self.preview_window.parents)
        except (ValueError, RuntimeError, tk.TclError) as exc:
            self.message.set(str(exc))
            return
        for role, _, label, *_ in ROLES:
            serial = self.selected_serial(role)
            self.status.item(role, values=(label, serial or "-", "Checking" if serial else "Not used"))
        self.set_editable(False)
        self.mode = "starting"
        self.message.set(f"Checking cameras, settings and ports; starting {len(self.selections)} background VIO process(es)...")

        def prepare():
            config, executable = preflight(self.base, self.options, self.selections)
            session = LaunchSession(config, self.options, self.selections, executable)
            try:
                if not self.cancelled.is_set():
                    session.start(self.cancelled, native_parents)
                return session
            except BaseException:
                session.close()
                raise

        self.job, self.future = "start", self.executor.submit(prepare)

    def retry(self):
        if self.mode != "initializing" or self.future is not None:
            return
        rows = self.status.selection()
        if not rows:
            self.message.set("Select a device in the status list before retrying.")
            return
        role = rows[0]
        serial = next((s.serial for s in self.selections if s.role == role), None)
        if serial is None:
            self.message.set("This role is not used. Select an active device to retry.")
            return
        if self.session.poll()[serial] == "Ready":
            self.message.set("This device is ready. Select a device that is still waiting or has failed.")
            return
        self.mode = "retrying"
        self.retry_button.configure(state="disabled")
        self.message.set(f"Restarting {serial}. The other devices keep running...")
        self.job, self.future = "retry", self.executor.submit(self.session.retry, serial)

    def cancel(self):
        if self.cancelled.is_set():
            return
        self.cancelled.set()
        self.set_editable(False)
        self.retry_button.configure(state="disabled")
        self.cancel_button.configure(state="disabled")
        self.message.set("Cancelling replay loading..." if self.mode == "loading_replay" else
                         "Stopping the VIO processes started by this session and releasing cameras...")

    def close_preview_window(self):
        if self.preview_window is not None:
            self.preview_window.close()
            self.preview_window = None

    def tick(self):
        try:
            if hasattr(self, "progress"):
                while True:
                    try:
                        message = self.progress.get_nowait()
                    except Empty:
                        break
                    if not self.cancelled.is_set():
                        self.message.set(message)
            if self.future is not None and self.future.done():
                future, job = self.future, self.job
                self.future = self.job = None
                try:
                    value = future.result()
                    if job == "replay" and not self.cancelled.is_set():
                        self.result = value
                        self.root.destroy()
                        return
                    elif job == "start":
                        self.session = value
                        self.mode = "initializing"
                    elif job == "retry":
                        self.mode = "initializing"
                    elif job == "finish" and not self.cancelled.is_set():
                        self.close_preview_window()
                        try:
                            save_remembered(self.options.remembered, self.selections)
                        except OSError as exc:
                            print(f"Could not remember camera selection: {exc}", flush=True)
                        self.result = self.session
                        self.root.destroy()
                        return
                    elif job == "stop":
                        self.session = None
                except Exception as exc:
                    if self.session is None:
                        self.close_preview_window()
                        self.mode = "select"
                        self.set_editable(True)
                    else:
                        self.cancelled.set()
                    self.message.set(f"{'Replay loading' if job == 'replay' else 'Startup check'} failed: {exc}")
                if job == "stop":
                    self.close_preview_window()
                    self.root.destroy()
                    return
            if self.cancelled.is_set() and self.future is None:
                if self.session is None:
                    self.close_preview_window()
                    self.root.destroy()
                    return
                self.job, self.future = "stop", self.executor.submit(self.session.close)
            elif self.mode == "initializing" and self.future is None:
                statuses = self.session.poll()
                for role, _, label, *_ in ROLES:
                    serial = next((s.serial for s in self.selections if s.role == role), None)
                    self.status.item(role, values=(label, serial or "-", statuses.get(serial, "Not used")))
                self.retry_button.configure(state="normal")
                if self.selections and all(statuses.get(s.serial) == "Ready" for s in self.selections):
                    self.mode = "finishing"
                    self.retry_button.configure(state="disabled")
                    self.message.set("All selected cameras are ready. Closing initialization preview; opening the main Rerun view...")
                    self.job, self.future = "finish", self.executor.submit(self.session.finish_initialization)
                    self.root.after(100, self.tick)
                    return
                waited = time.monotonic() - self.session.start_time
                suffix = " Taking longer than usual. Check the device status or retry the affected device." if waited > self.options.initialization_notice_seconds else ""
                self.message.set("Move and rotate each selected device. Observe ORB features and maps in the preview; the main view opens when all selected cameras are ready." + suffix)
        except Exception as exc:
            self.error = str(exc)
            self.message.set(f"Initialization error: {exc}")
            self.cancel()
        self.root.after(100, self.tick)

    def run(self):
        previous = signal.signal(signal.SIGINT, lambda *_: self.cancel())
        try:
            self.root.mainloop()
            if self.error is not None:
                raise RuntimeError(self.error)
            return self.result
        finally:
            signal.signal(signal.SIGINT, previous)
            self.cancelled.set()
            self.executor.shutdown(wait=True, cancel_futures=False)
            if self.result is None:
                # Also covers an unexpected Tk failure while a start job was pending.
                if self.future is not None:
                    try:
                        pending = self.future.result()
                        if isinstance(pending, LaunchSession):
                            pending.close()
                    except Exception:
                        pass
                if self.session is not None:
                    self.session.close()
                self.close_preview_window()


def configure_and_initialize(base, options, replay_options=None):
    try:
        return StartupPanel(base, options, replay_options).run()
    except tk.TclError as exc:
        raise RuntimeError(f"Cannot open startup panel. Run in a desktop terminal with tkinter available: {exc}") from exc
