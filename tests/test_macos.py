"""macOS backends, exercised with fakes so they can run on Linux too. The last two need a real Mac."""
import json
import subprocess
import sys
import threading

import numpy as np
import pytest

from slipring import audio_darwin, camera, output_darwin
from slipring.audio_darwin import Mixer, find_blackhole, find_device, find_input
from slipring.camera import Camera, CameraMissing, _device_id, _fit
from slipring.camera_darwin import (AUTHORIZED, DENIED, NOT_DETERMINED, RESTRICTED, CameraDenied,
                                    authorize_camera)


DEVICES = [
    {"name": "MacBook Pro Microphone", "max_input_channels": 1, "max_output_channels": 0},
    {"name": "MacBook Pro Speakers", "max_input_channels": 0, "max_output_channels": 2},
    {"name": "BlackHole 2ch", "max_input_channels": 2, "max_output_channels": 2},
]


def test_blackhole_is_found_by_name():
    assert find_blackhole(DEVICES) == 2
    assert find_device(("macbook pro microphone",), inputs=True, devices_=DEVICES) == 0


def test_missing_blackhole_says_how_to_install_it():
    with pytest.raises(audio_darwin.MicMissing, match="blackhole-2ch"):
        find_blackhole(DEVICES[:2])


def test_named_microphone_must_exist_and_must_not_be_blackhole():
    assert find_input("MacBook Pro Microphone", DEVICES) == 0
    with pytest.raises(audio_darwin.MicMissing, match="not found"):
        find_input("Studio Mic", DEVICES)
    with pytest.raises(audio_darwin.MicMissing, match="own source"):
        find_input("BlackHole 2ch", DEVICES)


def test_mixer_still_clips():
    mixer = Mixer()
    mixer.add(1, np.full(960, 0.8, np.float32))
    mixer.add(2, np.full(960, 0.8, np.float32))
    assert np.allclose(mixer.next_block(), 1.0)


def test_720p_frames_are_scaled_to_1080p():
    frame = np.zeros((720, 1280, 3), np.uint8)
    fitted = _fit(frame)
    assert fitted.shape == (1080, 1920, 3)
    assert _fit(np.zeros((1080, 1920, 3), np.uint8)).shape == (1080, 1920, 3)


def test_mac_camera_ids_become_indexes(monkeypatch):
    monkeypatch.setattr("slipring.camera.DARWIN", True)
    assert _device_id("0") == 0
    assert _device_id("FaceTime") == "FaceTime"


class FakeCam:
    def __init__(self, **kwargs):
        self.kwargs, self.frames, self.closed = kwargs, [], False

    def send(self, frame):
        self.frames.append(frame)

    def close(self):
        self.closed = True


def test_obs_camera_receives_1080p_bgr(monkeypatch):
    created = {}

    class FakeModule:
        class PixelFormat:
            BGR = "BGR"

        @staticmethod
        def Camera(**kwargs):
            created["cam"] = FakeCam(**kwargs)
            return created["cam"]

    monkeypatch.setitem(__import__("sys").modules, "pyvirtualcam", FakeModule)
    cam = output_darwin.VirtualCamera()
    picture = np.zeros((1080, 1920, 3), np.uint8)
    cam.send(picture)
    cam.close()
    assert created["cam"].kwargs["width"] == 1920 and created["cam"].kwargs["fmt"] == "BGR"
    assert created["cam"].frames[0].shape == (1080, 1920, 3) and created["cam"].closed
    with pytest.raises(ValueError, match="1920x1080"):
        output_darwin.VirtualCamera().send(np.zeros((720, 1280, 3), np.uint8))


def test_obs_open_failure_names_both_camera_extension_settings(monkeypatch):
    class FakeModule:
        class PixelFormat:
            BGR = "BGR"

        @staticmethod
        def Camera(**kwargs):
            raise RuntimeError("Device not found")

    monkeypatch.setitem(__import__("sys").modules, "pyvirtualcam", FakeModule)
    with pytest.raises(OSError, match="Camera Extensions") as e:
        output_darwin.VirtualCamera()
    text = str(e.value)
    assert "Login Items & Extensions" in text and "Privacy & Security" in text


def _auth(**kwargs):
    kwargs.setdefault("say", lambda *_: None)
    kwargs.setdefault("spin", lambda *_: None)
    kwargs.setdefault("on_main", lambda: True)
    authorize_camera("0", **kwargs)


def test_authorized_camera_does_not_probe():
    probed = []
    _auth(status=lambda: AUTHORIZED, probe=lambda device: probed.append(device) or True)
    assert probed == []


def test_camera_permission_is_requested_on_the_main_thread_and_waited_for():
    states = iter([NOT_DETERMINED, NOT_DETERMINED, AUTHORIZED])
    probed, spun = [], []
    _auth(status=lambda: next(states), probe=lambda device: probed.append(device) or False,
          spin=lambda seconds: spun.append(seconds), wait=1)
    assert probed == ["0"] and spun


@pytest.mark.parametrize("state", [DENIED, RESTRICTED])
def test_denied_camera_permission_points_at_privacy_settings(state):
    with pytest.raises(CameraDenied, match="Privacy & Security → Camera"):
        _auth(status=lambda: state, probe=lambda device: False)


def test_camera_permission_must_run_on_the_main_thread():
    with pytest.raises(CameraDenied, match="main thread"):
        _auth(status=lambda: AUTHORIZED, probe=lambda device: True, on_main=lambda: False)


def test_camera_permission_timeout_says_how_to_allow_it():
    with pytest.raises(CameraDenied, match="Privacy & Security → Camera"):
        _auth(status=lambda: NOT_DETERMINED, probe=lambda device: False, wait=0.05)


def test_refusing_the_camera_prompt_is_reported():
    states = iter([NOT_DETERMINED, DENIED])
    with pytest.raises(CameraDenied, match="denied or restricted"):
        _auth(status=lambda: next(states), probe=lambda device: False)


class _Frames:
    def read(self):
        return True, np.zeros((720, 1280, 3), np.uint8)

    def release(self):
        pass


def test_mac_camera_asks_for_permission_before_the_worker_opens_it(monkeypatch, tmp_path):
    order = []
    monkeypatch.setattr(camera, "DARWIN", True)
    monkeypatch.setattr(camera, "authorize_camera",
                        lambda device: order.append(("auth", device, threading.current_thread() is threading.main_thread())))
    cam = Camera("0", saved=tmp_path / "camera.json", opener=lambda device: order.append("open") or _Frames())
    cam.close()
    assert order[0] == ("auth", "0", True) and "open" in order


def test_a_mac_camera_is_never_locked(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(camera, "DARWIN", True)
    monkeypatch.setattr(camera, "authorize_camera", lambda device: None)
    cam = Camera("0", saved=tmp_path / "camera.json", opener=lambda device: _Frames())
    assert cam.lockable is False and cam.lock() is False
    cam.close()
    assert not caplog.records  # no word about a missing v4l2-ctl


def test_denied_mac_camera_permission_is_a_camera_missing_error(monkeypatch, tmp_path):
    monkeypatch.setattr(camera, "DARWIN", True)

    def deny(device):
        raise CameraDenied("Camera access is denied or restricted. Allow Camera in "
                           "System Settings → Privacy & Security → Camera.")

    monkeypatch.setattr(camera, "authorize_camera", deny)
    with pytest.raises(CameraMissing, match="Privacy & Security → Camera"):
        Camera("0", saved=tmp_path / "camera.json", opener=lambda device: _Frames())


def test_linux_camera_start_does_not_ask_macos_for_permission(monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(camera, "DARWIN", False)
    monkeypatch.setattr(camera, "authorize_camera", lambda device: asked.append(device))
    cam = Camera("/dev/fake", saved=tmp_path / "camera.json", opener=lambda device: _Frames())
    cam.close()
    assert asked == []


on_a_mac = pytest.mark.skipif(sys.platform != "darwin", reason="needs a Mac")


@on_a_mac
def test_the_label_hears_what_it_is_told():
    """With Tcl 9 every message was lost on its way to the window. Told only PRESENT, the label stays hidden."""
    label = subprocess.Popen([sys.executable, "slipring/indicator.py", "top-right", "all"], stdin=subprocess.PIPE, text=True)
    for status in ({"state": "PRESENT", "mic_muted": False, "warnings": []}, {"quit": True}):
        label.stdin.write(json.dumps(status) + "\n")
        label.stdin.flush()
    try:
        assert label.wait(timeout=10) == 0
    finally:
        label.kill()


@on_a_mac
def test_the_outline_is_the_same_as_on_the_processor(capfd):
    """CoreML's default format lost heads and raised arms."""
    import ctypes

    import cv2
    import onnxruntime as ort
    from slipring.matte import MODEL, Matte
    video = cv2.VideoCapture("docs/media/slipring-demo.mp4")
    video.set(cv2.CAP_PROP_POS_FRAMES, 380)
    picture = cv2.resize(video.read()[1][8:495, 208:1074], (1920, 1080))
    ours, exact = Matte(), Matte()
    exact._net = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    for _ in range(3):
        a, b = ours.update(picture), exact.update(picture)
    assert (b > 0.5).mean() > 0.2 and abs(a - b).mean() < 0.005
    print("still here", flush=True)
    ctypes.CDLL(None).fflush(None)  # what CoreML prints would otherwise only come out at the very end
    assert capfd.readouterr().out == "still here\n"  # none of CoreML's pages about sizes, and nothing of ours lost
