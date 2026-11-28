#!/usr/bin/env python3
"""Desktop-only helper. Uses system Python for dbus/gi, stdlib ctypes on X11."""
import ctypes as C
import json
import os
import select
import sys
import time
import uuid


def emit(event, **kwargs):
    print(json.dumps({"event": event, **kwargs}, ensure_ascii=False), flush=True)


def x11():
    class KeyEvent(C.Structure):
        _fields_ = [("type", C.c_int), ("serial", C.c_ulong), ("send_event", C.c_int),
                    ("display", C.c_void_p), ("window", C.c_ulong), ("root", C.c_ulong),
                    ("subwindow", C.c_ulong), ("time", C.c_ulong), ("x", C.c_int), ("y", C.c_int),
                    ("x_root", C.c_int), ("y_root", C.c_int), ("state", C.c_uint),
                    ("keycode", C.c_uint), ("same_screen", C.c_int)]

    class Event(C.Union):
        _fields_ = [("type", C.c_int), ("key", KeyEvent), ("pad", C.c_long*24)]

    lib = C.CDLL("libX11.so.6")
    def bind(name, result, *args):
        f = getattr(lib, name)
        f.restype, f.argtypes = result, list(args)
        return f
    bind("XOpenDisplay", C.c_void_p, C.c_char_p)
    bind("XCloseDisplay", C.c_int, C.c_void_p)
    bind("XDefaultRootWindow", C.c_ulong, C.c_void_p)
    bind("XKeysymToKeycode", C.c_uint, C.c_void_p, C.c_ulong)
    bind("XGrabKey", C.c_int, C.c_void_p, C.c_int, C.c_uint, C.c_ulong, C.c_int, C.c_int, C.c_int)
    bind("XUngrabKey", C.c_int, C.c_void_p, C.c_int, C.c_uint, C.c_ulong)
    bind("XSync", C.c_int, C.c_void_p, C.c_int)
    bind("XPending", C.c_int, C.c_void_p)
    bind("XNextEvent", C.c_int, C.c_void_p, C.POINTER(Event))
    bind("XConnectionNumber", C.c_int, C.c_void_p)
    bind("XkbSetDetectableAutoRepeat", C.c_int, C.c_void_p, C.c_int, C.POINTER(C.c_int))
    bind("XSetErrorHandler", C.c_void_p, C.c_void_p)
    errors = []
    callback_type = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_void_p)
    @callback_type
    def on_error(display, error):
        errors.append(True)
        return 0
    display = lib.XOpenDisplay(None)
    if not display:
        raise RuntimeError("无法连接 X11 显示服务")
    old = lib.XSetErrorHandler(C.cast(on_error, C.c_void_p))
    root = lib.XDefaultRootWindow(display)
    key = lib.XKeysymToKeycode(display, 0x20)
    modifiers = (0, 2, 16, 18)  # plain, CapsLock, NumLock, both
    try:
        supported = C.c_int()
        lib.XkbSetDetectableAutoRepeat(display, 1, C.byref(supported))
        if not supported.value:
            raise RuntimeError("X11 不支持可靠的按键重复抑制")
        for mod in modifiers:
            # owner_events=False consumes Space before Rerun's playback shortcut.
            lib.XGrabKey(display, key, mod, root, 0, 1, 1)
        lib.XSync(display, 0)
        if errors:
            raise RuntimeError("全局空格已被其他程序占用，无法注册")
        emit("ready", backend="x11", trigger="Space")
        down = False
        while True:
            if not lib.XPending(display):
                select.select([lib.XConnectionNumber(display)], [], [], .2)
                continue
            event = Event()
            lib.XNextEvent(display, C.byref(event))
            if event.key.keycode != key:
                continue
            if event.type == 2 and not down:
                down = True
                emit("toggle", monotonic_ns=time.monotonic_ns())
            elif event.type == 3:
                down = False
    finally:
        for mod in modifiers:
            lib.XUngrabKey(display, key, mod, root)
        lib.XSync(display, 0)
        lib.XSetErrorHandler(old)
        lib.XCloseDisplay(display)


def portal():
    import dbus
    from dbus.mainloop.glib import DBusGMainLoop
    from gi.repository import GLib
    DBusGMainLoop(set_as_default=True)
    bus = dbus.SessionBus()
    name = "org.freedesktop.portal.Desktop"
    iface = "org.freedesktop.portal.GlobalShortcuts"
    obj = bus.get_object(name, "/org/freedesktop/portal/desktop")
    api = dbus.Interface(obj, iface)
    session = [None]
    requests = {}
    pressed = [False]
    loop = GLib.MainLoop()

    def response(code, results, path=None):
        try:
            stage = requests.pop(str(path), None)
            if stage is None:
                return
            if int(code) != 0:
                raise RuntimeError("桌面未批准全局空格绑定；采集快捷键未启用")
            if stage == "create":
                session[0] = results["session_handle"]
                request = api.BindShortcuts(session[0], dbus.Array([
                    ("toggle_capture", dbus.Dictionary({"description": "Start / stop UMI recording",
                                                        "preferred_trigger": "space"}, signature="sv"))
                ], signature="(sa{sv})"), "", dbus.Dictionary({}, signature="sv"))
                requests[str(request)] = "bind"
            else:
                shortcuts = results.get("shortcuts", [])
                if not shortcuts:
                    raise RuntimeError("桌面未绑定任何采集快捷键")
                trigger = str(shortcuts[0][1].get("trigger_description", ""))
                # Do not claim Space is ready if the compositor chose a modifier.
                if trigger.strip().lower() not in ("space", "空格", "空格键"):
                    raise RuntimeError(f"桌面绑定为 {trigger!r}，不是要求的空格；可在 X11 会话使用全局空格")
                emit("ready", backend="portal", trigger=trigger)
        except Exception as exc:
            emit("error", message=str(exc))
            loop.quit()

    def activated(handle, shortcut, timestamp, options):
        if str(handle) == str(session[0]) and str(shortcut) == "toggle_capture" and not pressed[0]:
            pressed[0] = True
            emit("toggle", monotonic_ns=time.monotonic_ns())

    def deactivated(handle, shortcut, timestamp, options):
        if str(handle) == str(session[0]) and str(shortcut) == "toggle_capture":
            pressed[0] = False

    bus.add_signal_receiver(response, signal_name="Response", dbus_interface="org.freedesktop.portal.Request",
                            bus_name=name, path_keyword="path")
    bus.add_signal_receiver(activated, signal_name="Activated", dbus_interface=iface, bus_name=name)
    bus.add_signal_receiver(deactivated, signal_name="Deactivated", dbus_interface=iface, bus_name=name)
    token = "umi" + uuid.uuid4().hex
    request = api.CreateSession(dbus.Dictionary({"handle_token": token, "session_handle_token": token}, signature="sv"))
    requests[str(request)] = "create"
    emit("pending", message="请在桌面快捷键面板中允许绑定 Space")
    loop.run()


if __name__ == "__main__":
    try:
        backend = sys.argv[1] if len(sys.argv) > 1 else "auto"
        if backend == "auto":
            backend = "portal" if os.environ.get("XDG_SESSION_TYPE") == "wayland" or os.environ.get("WAYLAND_DISPLAY") else "x11"
        (portal if backend == "portal" else x11)()
    except Exception as exc:
        emit("error", message=str(exc))
        raise SystemExit(1)
