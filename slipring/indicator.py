"""The on-screen label. Runs on its own under /usr/bin/python3:   indicator.py CORNER MONITOR < status lines

It only ever appears on the user's screens, never in the meeting's picture. A full-screen share does include it.
"""
import json
import queue
import sys
import threading

CSS = """
window { background: transparent; }
.box { background: rgba(20, 16, 24, .88); border-radius: 10px; padding: 10px 16px; border: 2px solid #ff8c80; }
.state { color: #ffb3a8; font: 700 17px sans-serif; }
.muted { color: #cfcad6; }
.warning { color: #ffd479; font: 500 13px sans-serif; }
"""


def _mic(status: dict) -> str:
    return "LOST" if status.get("mic_lost") else "MUTED" if status["mic_muted"] else "LIVE"


def stopped(last: dict) -> str:
    """The text after a crash. The voice, or its mute, carries on without Slipring."""
    return f"SLIPRING STOPPED, MIC {_mic(last)}"


def describe(status: dict) -> tuple[str, list[str]]:
    """The label's text (empty when hidden) and the smaller lines under it."""
    word = {"PRESENT": "", "STARTING": "STARTING"}.get(status["state"], "INVISIBLE")
    text = f"{word}, MIC {_mic(status)}" if word else ""
    if status.get("holding"):
        text = "GESTURE SEEN, KEEP HOLDING"
    muted = ["Mic muted"] if status["state"] == "PRESENT" and status["mic_muted"] else []
    return text, muted + status["warnings"]


def main_gtk(corner: str, monitor: str):
    from ctypes import CDLL
    CDLL("libgtk4-layer-shell.so.0")  # must be loaded before GTK opens the display
    import cairo
    import gi
    gi.require_version("Gdk", "4.0")
    gi.require_version("Gtk", "4.0")
    gi.require_version("Gtk4LayerShell", "1.0")
    from gi.repository import Gdk, GLib, Gtk, Gtk4LayerShell as Shell

    Gtk.init()
    display = Gdk.Display.get_default()
    style = Gtk.CssProvider()
    style.load_from_string(CSS)
    Gtk.StyleContext.add_provider_for_display(display, style, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)
    monitors = [display.get_monitors().get_item(i) for i in range(display.get_monitors().get_n_items())]
    chosen = [m for m in monitors if m.get_connector() == monitor] or monitors
    loop, labels = GLib.MainLoop(), []
    for screen in chosen:
        window = Gtk.Window()
        Shell.init_for_window(window)
        Shell.set_namespace(window, "slipring")
        Shell.set_layer(window, Shell.Layer.OVERLAY)
        Shell.set_keyboard_mode(window, Shell.KeyboardMode.NONE)
        Shell.set_monitor(window, screen)
        for edge in corner.split("-"):
            edge = getattr(Shell.Edge, edge.upper())
            Shell.set_anchor(window, edge, True)
            Shell.set_margin(window, edge, 16)
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        box.add_css_class("box")
        state, below = Gtk.Label(), Gtk.Label()
        state.add_css_class("state"), below.add_css_class("warning")
        box.append(state), box.append(below)
        window.set_child(box)
        window.connect("map", lambda w: w.get_surface().set_input_region(cairo.Region()))  # clicks pass through
        labels.append((window, state, below))

    shown = [None]

    def show(text, lines):
        if (text, lines) == shown[0]:
            return
        shown[0] = (text, lines)
        for window, state, below in labels:
            state.set_text(text), state.set_visible(bool(text))
            (state.add_css_class if text.endswith("MUTED") else state.remove_css_class)("muted")
            below.set_text("\n".join(lines)), below.set_visible(bool(lines))
            window.set_default_size(1, 1)  # shrink back after a long warning
            window.set_visible(bool(text or lines))

    def listen():
        status = {"mic_muted": False}
        for line in sys.stdin:
            status = json.loads(line)
            if status.get("quit"):
                GLib.idle_add(loop.quit)
                return
            GLib.idle_add(show, *describe(status))
        GLib.idle_add(show, stopped(status), ["Choose your real camera and mic in the call, or start Slipring again."])
        GLib.timeout_add_seconds(20, loop.quit)

    threading.Thread(target=listen, daemon=True).start()
    loop.run()


def main_tk(corner: str, monitor: str):
    """Always-on-top label for macOS. Tk is in the uv Python, so no extra desktop packages are needed."""
    import tkinter as tk

    root = tk.Tk()
    root.withdraw()
    root.overrideredirect(True)
    try:
        root.attributes("-alpha", 0.94)
    except tk.TclError:
        pass
    box = tk.Frame(root, bg="#141018", highlightbackground="#ff8c80", highlightthickness=2, padx=16, pady=10)
    box.pack()
    state = tk.Label(box, bg="#141018", fg="#ffb3a8", font=("Helvetica", 17, "bold"))
    below = tk.Label(box, bg="#141018", fg="#ffd479", font=("Helvetica", 13), justify="left", wraplength=460)
    state.pack(), below.pack()
    shown = [None]

    def place():
        root.update_idletasks()
        width, height = root.winfo_reqwidth(), root.winfo_reqheight()
        screen_w, screen_h = root.winfo_screenwidth(), root.winfo_screenheight()
        x = 16 if "left" in corner else screen_w - width - 16
        y = 16 if "top" in corner else screen_h - height - 16
        root.geometry(f"+{x}+{y}")

    def show(text, lines):
        if (text, lines) == shown[0]:
            return
        shown[0] = (text, lines)
        state.config(text=text, fg="#cfcad6" if text.endswith("MUTED") else "#ffb3a8")
        below.config(text="\n".join(lines))
        if text or lines:
            root.deiconify()
            root.attributes("-topmost", False)  # macOS forgets this each time the window is hidden: without it the
            root.attributes("-topmost", True)   # label ends up behind the call
            place()
        else:
            root.withdraw()

    # Tk may only be touched from this thread: with Tcl 9, root.after() called from another one is silently lost.
    todo = queue.SimpleQueue()

    def listen():
        status = {"mic_muted": False}
        for line in sys.stdin:
            status = json.loads(line)
            if status.get("quit"):
                todo.put(root.destroy)
                return
            todo.put(lambda shot=describe(status): show(*shot))
        todo.put(lambda: show(stopped(status), ["Choose your real camera and mic in the call, or start Slipring again."]))
        todo.put(lambda: root.after(20000, root.destroy))

    def work():
        root.after(50, work)  # first, so that destroying the window is the last thing done
        while not todo.empty():
            todo.get()()

    threading.Thread(target=listen, daemon=True).start()
    work()
    root.mainloop()


def main(corner: str, monitor: str):
    if sys.platform == "darwin":
        return main_tk(corner, monitor)
    return main_gtk(corner, monitor)


if __name__ == "__main__":
    main(*sys.argv[1:3])
