"""Tk owns only the outer X11 window; each VIO renders its own Pangolin row."""
import tkinter as tk
from tkinter import ttk


class NativePreviewWindow:
    def __init__(self, root, devices, on_cancel):
        if root.tk.call("tk", "windowingsystem") != "x11":
            raise RuntimeError("Native ORB preview requires Linux X11/XWayland")
        self.window = tk.Toplevel(root)
        self.window.title("ORB_SLAM3 initialization")
        width = min(1400, max(700, root.winfo_screenwidth() - 100))
        height = min(80 + 340 * len(devices), max(400, root.winfo_screenheight() - 100))
        self.window.geometry(f"{width}x{height}")
        self.window.minsize(650, 240 * len(devices))
        self.window.protocol("WM_DELETE_WINDOW", on_cancel)
        self.window.columnconfigure(0, weight=1)
        self.parents = {}
        for index, device in enumerate(devices):
            row = ttk.Frame(self.window, padding=(8, 4))
            row.grid(row=index, column=0, sticky="nsew")
            self.window.rowconfigure(index, weight=1, uniform="camera")
            row.columnconfigure(0, weight=1, uniform="view")
            row.columnconfigure(1, weight=1, uniform="view")
            row.rowconfigure(1, weight=1)
            ttk.Label(row, text=f"{device.name} | {device.serial} | ORB features").grid(row=0, column=0, sticky="w")
            ttk.Label(row, text="ORB map | drag to rotate, scroll to zoom").grid(row=0, column=1, sticky="w")
            surface = tk.Frame(row, background="#151515", width=1000, height=300)
            surface.grid(row=1, column=0, columnspan=2, sticky="nsew", pady=(4, 0))
            self.parents[device.serial] = surface.winfo_id()
        self.window.update_idletasks()

    def close(self):
        # Caller must first receive child-window close acknowledgements or stop VIO.
        if self.window.winfo_exists():
            self.window.destroy()
