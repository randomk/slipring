"""Small helpers that differ between Linux and a MacBook."""
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

DARWIN = sys.platform == "darwin"
INTEL_MAC = DARWIN and platform.machine() == "x86_64"


def default_camera() -> str:
    """OpenCV camera id: the built-in FaceTime camera on a Mac, /dev/video0 on Linux."""
    return "0" if DARWIN else "/dev/video0"


def default_output() -> str:
    """Virtual camera path on Linux. On a Mac the OBS camera is opened by name, not by path."""
    return "OBS Virtual Camera" if DARWIN else "/dev/video43"


def config_home() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "slipring"


def runtime_socket() -> Path:
    """Unix socket used by hotkeys. macOS has no XDG_RUNTIME_DIR, and AF_UNIX paths must stay short."""
    if runtime := os.environ.get("XDG_RUNTIME_DIR"):
        return Path(runtime) / "slipring/control.sock"
    if DARWIN:
        return Path.home() / "Library/Caches/slipring/control.sock"
    return Path(f"/run/user/{os.getuid()}") / "slipring/control.sock"


def notify(title: str, text: str):
    """Desktop notice for a hotkey press, when there is no terminal and no label."""
    if DARWIN:
        script = f"display notification {json.dumps(text)} with title {json.dumps(title)}"
        subprocess.run(["osascript", "-e", script], check=False)
        return
    subprocess.run(["notify-send", title, text], check=False)


def label_python() -> str:
    """GTK lives in the system Python on Linux. On a Mac the overlay uses this interpreter's Tk."""
    return sys.executable if DARWIN else "/usr/bin/python3"


def camera_hint(device: str) -> str:
    if DARWIN:
        return (f"No picture from camera {device}. Is the camera awake? Grant Camera access in "
                "System Settings → Privacy & Security → Camera, then start Slipring again. "
                "If macOS never asked, start Slipring from Terminal so the permission prompt can appear.")
    return f"No picture from {device}. Is the camera plugged in and awake?"
