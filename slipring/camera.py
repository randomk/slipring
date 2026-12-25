"""Reads the webcam on its own thread, and locks exposure, white balance and focus. Never pans, tilts or zooms."""
import json
import logging
import os
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .camera_darwin import CameraDenied, authorize_camera
from .host import DARWIN, camera_hint, default_camera

SAVED = Path.home() / ".local/state/slipring/camera.json"
AUTO_OFF = {"auto_exposure": 1, "white_balance_automatic": 0, "focus_automatic_continuous": 0}  # exposure 1 is Manual
# This camera uses whichever of temperature or red/blue was written last. Locking uses red/blue.
MANUAL = ("exposure_time_absolute", "gain", "red_balance", "blue_balance", "white_balance_temperature", "focus_absolute")
LONGEST = 333    # exposure in 0.1 ms; longer would drop below 30 frames a second
MAX_GAIN = 64
COLOUR = 2.9     # how steeply red_balance and blue_balance act: colour ratio is about setting ** 2.9
FOCUS = range(0, 33, 4)  # 0 is far; a seated person is around 8
FRESH = 0.5      # seconds before the picture counts as stalled
log = logging.getLogger(__name__)


class CameraMissing(RuntimeError):
    pass


class CameraClosed(RuntimeError):
    pass


class CameraBusy(RuntimeError):
    def __init__(self, program: str, pid: int):
        super().__init__(f"The camera is in use by {program} (process {pid}). Close it there, then start Slipring again.")
        self.program, self.pid = program, pid


def _device_id(device):
    """AVFoundation wants a camera index. Linux wants a /dev/video path."""
    text = str(device)
    return int(text) if DARWIN and text.isdigit() else device


def _fit(frame: np.ndarray) -> np.ndarray:
    """MacBook cameras sometimes deliver 720p. The rest of Slipring draws 1080p."""
    if frame.shape[1] == 1920 and frame.shape[0] == 1080:
        return frame
    return cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_LINEAR)


def _open(device):
    if DARWIN:
        cap = cv2.VideoCapture(_device_id(device), cv2.CAP_AVFOUNDATION)
        for prop, value in ((cv2.CAP_PROP_FRAME_WIDTH, 1920), (cv2.CAP_PROP_FRAME_HEIGHT, 1080),
                            (cv2.CAP_PROP_FPS, 30), (cv2.CAP_PROP_BUFFERSIZE, 1)):
            cap.set(prop, value)
        return cap
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    for prop, value in ((cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")), (cv2.CAP_PROP_FRAME_WIDTH, 1920),
                        (cv2.CAP_PROP_FRAME_HEIGHT, 1080), (cv2.CAP_PROP_FPS, 30), (cv2.CAP_PROP_BUFFERSIZE, 1)):
        cap.set(prop, value)
    return cap


def _holder(device):
    """The (program, pid) using the device, if any. Desktop media services are named only if nothing else has it."""
    if DARWIN:
        return None  # AVFoundation cameras are not Unix device files, so fuser cannot name a holder
    pids = [int(p) for p in subprocess.run(["fuser", device], capture_output=True, text=True).stdout.split()]
    found = [(subprocess.run(["ps", "-o", "comm=", "-p", str(p)], capture_output=True, text=True).stdout.strip(), p)
             for p in pids if p != os.getpid()]
    return min(found, key=lambda f: f[0] in ("pipewire", "wireplumber"), default=None)


def sharpness(frame: np.ndarray, box=None) -> float:
    """Fine detail, independent of brightness. box is (x, y, w, h); without it, the middle of the picture."""
    h, w = frame.shape[:2]
    x, y, bw, bh = (max(0, int(v)) for v in box or (w * .35, h * .1, w * .3, h * .5))
    grey = cv2.GaussianBlur(cv2.cvtColor(frame[y:y + bh, x:x + bw], cv2.COLOR_BGR2GRAY), (0, 0), 1.5)
    return float(cv2.Laplacian(grey, cv2.CV_32F).var() / max(grey.mean(), 1) ** 2 * 1e5)


def match_look(target: np.ndarray, measure, apply, tries: int = 12) -> dict[str, int]:
    """Find exposure, gain, red and blue that reproduce the target average colour (blue, green, red)."""
    use = {"exposure_time_absolute": LONGEST, "gain": 24, "red_balance": 120, "blue_balance": 140}
    tint = lambda c: np.array([c[2] / c[1], c[0] / c[1]])  # red, blue against green
    best = None
    for _ in range(tries):
        apply(use)
        now = np.maximum(measure(), 1)
        brighter, colour = target[1] / now[1], tint(target) / tint(now)
        error = max(abs(brighter - 1), *abs(colour - 1))
        if best is None or error < best[0]:
            best = (error, use)
        if error <= 0.015:
            break
        light = use["exposure_time_absolute"] * use["gain"] * float(np.clip(brighter, 0.3, 3)) ** 1.8
        gain = light / LONGEST
        gain = round(gain) if gain >= 8 else np.ceil(gain)  # below 8, gain steps are coarse, so exposure does the rest
        gain = int(np.clip(gain, 1, MAX_GAIN))
        red, blue = np.clip(colour, 0.3, 3) ** (1 / COLOUR) * (use["red_balance"], use["blue_balance"])
        use = {"exposure_time_absolute": LONGEST if gain >= 8 else int(np.clip(round(light / gain), 1, LONGEST)),
               "gain": gain, "red_balance": int(np.clip(round(red), 0, 255)), "blue_balance": int(np.clip(round(blue), 0, 255))}
    if best[1] != use:
        apply(best[1])
    return best[1]


class Camera:
    def __init__(self, device: str | None = None, saved: Path = SAVED, opener=_open, pace: float = 1.0):
        device = default_camera() if device is None else device
        self._device, self._saved, self._opener, self._pace = device, saved, opener, pace
        self._newest, self._locked, self._closing = None, None, threading.Event()
        self._settling = threading.Lock()
        self._cap = None
        self.lockable = not DARWIN  # macOS offers no exposure, white balance or focus lock for a MacBook's camera
        if DARWIN:  # permission first, on this thread: the capture thread cannot show the prompt
            try:
                authorize_camera(device)
            except CameraDenied as e:
                raise CameraMissing(str(e)) from e
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        end = time.monotonic() + 4
        while self._newest is None and time.monotonic() < end:
            holder = _holder(device) if time.monotonic() > end - 2.5 else None
            if holder:
                self._stop()
                raise CameraBusy(*holder)
            time.sleep(0.02)
        if self._newest is None:
            self._stop()
            raise CameraMissing(camera_hint(device))
        if saved.exists():  # a previous run was killed while locked. Not before this point: the camera may be another's
            self.restore()

    # Frames

    def _run(self):
        first = True
        while not self._closing.is_set():
            self._cap = self._opener(self._device)
            working = False
            while not self._closing.is_set():
                got, frame = self._cap.read()
                if not got:
                    break
                if DARWIN:
                    frame = _fit(frame)
                if not working and not first and self._locked:  # replugged cameras forget their settings
                    self._apply(self._locked)
                working, first = True, False
                self._newest = (frame, time.monotonic())
            self._cap.release()
            self._closing.wait(1)

    def latest(self) -> tuple[np.ndarray, float] | None:
        return self._newest

    @property
    def ok(self) -> bool:
        return self._newest is not None and time.monotonic() - self._newest[1] < FRESH

    def _stop(self):
        self._closing.set()
        self._thread.join(timeout=3)

    # Settings

    def _read(self) -> dict[str, int]:
        out = subprocess.run(["v4l2-ctl", "-d", self._device, "--get-ctrl=" + ",".join((*AUTO_OFF, *MANUAL))],
                             capture_output=True, text=True, check=True).stdout
        return {name: int(value.split()[0]) for name, value in (line.split(":", 1) for line in out.splitlines() if ":" in line)}

    def _write(self, name: str, value: int) -> bool:
        done = subprocess.run(["v4l2-ctl", "-d", self._device, f"--set-ctrl={name}={value}"], capture_output=True, text=True)
        if done.returncode:
            log.warning("Camera refused %s=%s: %s", name, value, done.stderr.strip())
        return done.returncode == 0

    def _apply(self, values: dict[str, int]):
        for name in (*AUTO_OFF, *MANUAL):  # automatic modes off first, or the values are ignored
            if name in values:
                self._write(name, values[name])

    def _pause(self, seconds: float):
        if self._closing.wait(seconds):
            raise CameraClosed("The camera was closed while settling")

    def _steady(self, window: float, least: float, most: float, tolerance: float) -> np.ndarray:
        """Average colour (blue, green, red), once it has stopped changing. Times are in seconds."""
        window, least, most = (v * self._pace for v in (window, least, most))
        start, seen = time.monotonic(), []
        while True:
            self._pause(0.02)
            now = time.monotonic()
            seen.append((now, self._newest[0][::8, ::8].reshape(-1, 3).mean(0)))
            recent = np.array([c for t, c in seen if t >= now - window])
            settled = (np.ptp(recent, axis=0) <= tolerance * recent.mean(0) + 0.5).all()
            if now - start >= most or (now - start >= least and settled):
                return np.median(recent, axis=0)

    def _find_focus(self, box) -> int:
        """The sharpest focus. The camera will not say which focus its automatic mode chose."""
        def score(focus):
            self._write("focus_absolute", focus)
            self._pause(0.45 * self._pace)
            shots = []
            for _ in range(4):
                shots.append(sharpness(self._newest[0], box))
                self._pause(0.04)
            return float(np.median(shots))
        scores = {f: score(f) for f in FOCUS}
        top = max(scores, key=scores.get)
        scores |= {f: score(f) for f in (top - 2, top + 2) if f >= 0}
        best = max(scores, key=scores.get)
        self._write("focus_absolute", best)
        return best

    def lock(self, face=None) -> bool:
        """Hold the current automatic picture: brightness, colour and focus. Takes about 20 seconds, person seated.

        The camera reports stale numbers while automatic, and jumps to them when switched to manual. So this
        measures the automatic picture and searches for settings that reproduce it. face is (x, y, w, h), for focus.
        False, with nothing changed, if this camera does not have all the controls that needs.
        """
        if not self.lockable:
            return False
        with self._settling:
            try:
                self._read()
            except (subprocess.CalledProcessError, OSError, FileNotFoundError) as e:
                log.warning("Not locking the camera: %s", (getattr(e, "stderr", None) or str(e)).strip())
                return False
            self._lock(face)
            return True

    def _lock(self, face):
        target = self._steady(window=2, least=5, most=15, tolerance=0.02)
        if not self._saved.exists():
            self._saved.parent.mkdir(parents=True, exist_ok=True)
            part = self._saved.with_suffix(".part")
            part.write_text(json.dumps(self._read()))
            part.replace(self._saved)
        self._apply(AUTO_OFF)
        look = match_look(target, lambda: self._steady(window=0.25, least=0.8, most=1.5, tolerance=0.01), self._apply)
        self._locked = AUTO_OFF | look | {"focus_absolute": self._find_focus(face)}

    def restore(self):
        """Put back the settings from before lock(). Safe to call at any time."""
        self._locked = None
        if not self._saved.exists():
            return
        try:
            originals = {k: int(v) for k, v in json.loads(self._saved.read_text()).items() if k in (*AUTO_OFF, *MANUAL)}
        except (ValueError, AttributeError, TypeError):
            log.warning("Ignoring a damaged %s", self._saved)
            self._saved.unlink()
            return
        self._apply(AUTO_OFF)  # the camera ignores manual values while automatic is on
        for name in MANUAL:
            if name in originals:
                self._write(name, originals[name])
        if all([self._write(name, originals[name]) for name in AUTO_OFF if name in originals]):
            self._saved.unlink()

    def close(self):
        self._closing.set()  # ends any settling first, so nothing is written after the restore
        with self._settling:
            self.restore()
        self._stop()
