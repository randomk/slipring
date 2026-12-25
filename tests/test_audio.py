"""The PipeWire side of slipring.audio. On a Mac that module hands over to audio_darwin, which test_macos.py covers."""
import importlib.util
import json
import subprocess
from unittest import mock

import numpy as np
import pytest

_spec = importlib.util.find_spec("slipring.audio")
audio = importlib.util.module_from_spec(_spec)
with mock.patch("sys.platform", "linux"):
    _spec.loader.exec_module(audio)
Mixer, MicMissing, VirtualMic = audio.Mixer, audio.MicMissing, audio.VirtualMic


class FakePactl:
    def __init__(self):
        self.calls, self.modules, self.next_id = [], [], 100
        self.muted, self.source, self.others, self.link_up = False, 7, [], True

    def __call__(self, *args):
        self.calls.append(args)
        if args[:3] == ("list", "short", "sources"):
            return "7\tshure\tPipeWire\ts24le 1ch 48000Hz\tRUNNING\n8\twebcam\tPipeWire\ts24le 2ch 48000Hz\tIDLE\n"
        if args[:3] == ("list", "short", "modules"):
            return "".join(f"{i}\t{n}\t{a}\t\n" for i, n, a in self.modules)
        if args[0] == "load-module":
            self.next_id += 1
            self.modules.append((self.next_id, args[1], " ".join(args[2:])))
            return f"{self.next_id}\n"
        if args[0] == "unload-module":
            self.modules = [m for m in self.modules if str(m[0]) != args[1]]
        if args == ("-f", "json", "list", "sink-inputs"):
            loop = next((m[0] for m in self.modules if m[1] == "module-loopback"), None)
            return json.dumps([
                {"index": 40, "owner_module": None, "sink": 2, "mute": False, "properties": {"application.name": "Music"}},
                {"index": 42, "owner_module": None, "sink": 1, "mute": False, "properties": {"application.name": "pw-cat"}},
                *([{"index": 41, "owner_module": str(loop), "sink": 1, "mute": self.muted, "properties": {}}] if self.link_up else []),
                *({"index": 50, "owner_module": None, "sink": 1, "mute": False, "properties": {"application.name": n}}
                  for n in self.others)])
        if args == ("-f", "json", "list", "source-outputs"):
            loop = next((m[0] for m in self.modules if m[1] == "module-loopback"), None)
            return json.dumps([{"index": 60, "owner_module": str(loop), "source": self.source}])
        return ""


@pytest.fixture
def fake_pactl(monkeypatch):
    fake = FakePactl()
    monkeypatch.setattr(audio, "pactl", fake)
    return fake


def loads(fake):
    return [c for c in fake.calls if c[0] == "load-module"]


def test_missing_mic_is_named(fake_pactl):
    with pytest.raises(MicMissing, match="nope"):
        VirtualMic("nope").up()
    assert loads(fake_pactl) == []


def test_up_twice_loads_modules_once(fake_pactl):
    VirtualMic("shure").up()
    VirtualMic("shure").up()
    assert [c[1] for c in loads(fake_pactl)] == ["module-null-sink", "module-loopback", "module-remap-source"]


def test_down_removes_only_our_modules(fake_pactl):
    fake_pactl.modules.append((9, "module-loopback", "source=other sink=speakers"))
    mic = VirtualMic("shure")
    mic.up()
    mic.down()
    assert [m[0] for m in fake_pactl.modules] == [9]


def test_mute_voice_only_touches_loopback(fake_pactl):
    mic = VirtualMic("shure")
    mic.up()
    fake_pactl.calls.clear()
    mic.mute_voice(True)
    assert [c for c in fake_pactl.calls if "mute" in c[0]] == [("set-sink-input-mute", "41", "1")]


def test_changing_mic_replaces_the_old_voice_link(fake_pactl):
    VirtualMic("shure").up()
    fake_pactl.modules = [(i, n, a.replace("source=shure", "source=old")) for i, n, a in fake_pactl.modules]
    VirtualMic("shure").up()
    links = [a for _, n, a in fake_pactl.modules if n == "module-loopback"]
    assert len(links) == 1 and "source=shure" in links[0]


def test_mixer_mixes_overlaps_stops_one_and_never_clips():
    m = Mixer()
    m.add(1, np.full(960, 0.8, np.float32))
    m.add(2, np.full(960, 0.8, np.float32))
    assert np.allclose(m.next_block(), 1.0)
    m.remove(2)
    assert np.allclose(m.next_block(), 0.8)
    assert np.allclose(m.next_block(), 0.0)


@pytest.fixture
def mic(fake_pactl):
    m = VirtualMic("shure")
    m.up()
    return m


def test_state_of_a_healthy_link(mic, fake_pactl):
    assert mic.state() == audio.MicState(muted=False, lost=False, problem="")
    fake_pactl.muted = True
    assert mic.state().muted


@pytest.mark.parametrize("gone", ["link_up", "modules"])
def test_state_sees_a_lost_link(mic, fake_pactl, gone):
    setattr(fake_pactl, gone, False if gone == "link_up" else [])
    assert mic.state().lost and "cannot hear" in mic.state().problem


def test_state_sees_another_microphone(mic, fake_pactl):
    fake_pactl.source = 8  # the Shure was unplugged and the link moved to the webcam
    assert "webcam" in mic.state().problem and not mic.state().lost


def test_state_sees_a_program_playing_into_the_call(mic, fake_pactl):
    fake_pactl.others = ["Google Chrome"]
    assert "Google Chrome" in mic.state().problem and "speaker" in mic.state().problem.lower()


def test_state_when_sound_itself_is_down(mic, monkeypatch):
    def broken(*args):
        raise subprocess.CalledProcessError(1, "pactl")
    monkeypatch.setattr(audio, "pactl", broken)
    assert mic.state().lost


def test_no_microphone_named_means_the_computers_own_choice(fake_pactl, monkeypatch):
    monkeypatch.setattr(audio, "pactl", lambda *a: "webcam\n" if a == ("get-default-source",) else fake_pactl(*a))
    mic = VirtualMic("")
    mic.up()
    assert mic.source == "webcam" and mic.state().problem == "The call hears shure, not your microphone. Is it plugged in?"


def test_our_own_virtual_mic_is_never_its_own_source(fake_pactl, monkeypatch):
    monkeypatch.setattr(audio, "pactl", lambda *a: "slipring_mic\n" if a == ("get-default-source",) else fake_pactl(*a))
    with pytest.raises(MicMissing, match="config"):
        VirtualMic("")
