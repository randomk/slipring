"""macOS backends, exercised with fakes so they can run on Linux too."""
import numpy as np
import pytest

from slipring import audio_darwin, output_darwin
from slipring.audio_darwin import Mixer, find_blackhole, find_device, find_input
from slipring.camera import _device_id, _fit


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
