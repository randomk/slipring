import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

from slipring import audio, cli, config
from slipring.control import AlreadyRunning, NotRunning, Server, send
from slipring.config import SetupError
from slipring.indicator import describe, stopped


class Engine:
    draws_room = False

    def __init__(self):
        self.log, self.state, self.muted, self.accept = [], "GONE", False, True
        self.stopped = threading.Event()

    def toggle(self):
        self.log.append("toggle")
        return self.accept

    def retake(self, patience=0):
        self.log.append(("retake", patience))
        return self.accept

    def mute(self, muted):
        self.muted = muted
        self.log.append(("mute", muted))

    def status(self):
        return {"state": self.state, "mic_muted": self.muted, "warnings": [], "fps": 30.0}

    def stop(self):
        self.stopped.set()

    def run(self):
        assert self.stopped.wait(5)


@pytest.fixture
def path():
    """Not in tmp_path: on a Mac that is longer than the 104 characters a socket's path may have."""
    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        yield Path(folder) / "slipring" / "control.sock"


@pytest.fixture
def engine(path):
    e = Engine()
    server = Server(cli.commands(e), path)
    yield e
    server.close()


def test_toggle_round_trip(engine, path):
    assert send("toggle", path)["ok"] is True
    assert engine.log == ["toggle"]


def test_refused_toggle_says_so(engine, path):
    engine.accept = False
    answer = send("toggle", path)
    assert answer["ok"] is False and answer["message"]


def test_status(engine, path):
    answer = send("status", path)
    assert answer["ok"] and answer["state"] == "GONE" and answer["fps"] == 30.0


def test_mute_changes_voice_only(engine, path):
    assert "muted" in send("mute", path)["message"].lower()
    send("mute", path)
    assert engine.log == [("mute", True), ("mute", False)]


def test_retake_gives_time_to_step_out(engine, path):
    send("retake", path)
    assert engine.log == [("retake", 30)]


def test_retake_with_ai_does_not_send_anyone_out(engine, path):
    engine.draws_room = True
    assert "Stay in the picture" in send("retake", path)["message"]


def test_unknown_command_and_rubbish_do_not_stop_the_server(engine, path):
    assert send("dance", path)["ok"] is False
    with socket.socket(socket.AF_UNIX) as s:
        s.connect(str(path))
        s.sendall(b"\xff{nonsense\n")
        assert json.loads(s.makefile().readline())["ok"] is False
    with socket.socket(socket.AF_UNIX) as s:
        s.connect(str(path))  # and hangs up without a word
    assert send("status", path)["ok"]


def test_a_failing_command_reports_it(engine, path, monkeypatch):
    monkeypatch.setattr(engine, "mute", lambda m: 1 / 0)
    assert send("mute", path)["ok"] is False
    assert send("status", path)["ok"]


def test_not_running_is_said_clearly(path):
    with pytest.raises(NotRunning, match="slipring run"):
        send("toggle", path)


def test_stale_socket_is_replaced(path):
    path.parent.mkdir()
    dead = socket.socket(socket.AF_UNIX)
    dead.bind(str(path))
    dead.close()  # what a killed Slipring leaves behind
    with pytest.raises(NotRunning):
        send("status", path)
    server = Server(cli.commands(Engine()), path)
    assert send("status", path)["ok"]
    server.close()
    assert not path.exists()


def test_close_survives_shutdown_on_a_listening_socket(path):
    """macOS raises ENOTCONN when shutdown() is called on a listening Unix socket."""
    server = Server(cli.commands(Engine()), path)

    class Unconnected:
        def __init__(self, real):
            self._real = real

        def shutdown(self, how):
            raise OSError(57, "Socket is not connected")

        def __getattr__(self, name):
            return getattr(self._real, name)

    server._socket = Unconnected(server._socket)
    server.close()
    assert not path.exists()
    with pytest.raises(NotRunning):
        send("status", path)


def test_second_start_is_refused_and_leaves_the_first_alone(engine, path):
    with pytest.raises(AlreadyRunning):
        Server({}, path)
    assert send("status", path)["ok"]


def test_only_the_user_can_reach_it(engine, path):
    assert os.stat(path.parent).st_mode & 0o077 == 0


@pytest.fixture
def program(path, tmp_path, monkeypatch):
    """`slipring run` with fake hardware."""
    engine, events = Engine(), []

    @contextmanager
    def assemble(settings, say):
        events.append("camera open")
        try:
            yield engine
        finally:
            events.append("camera restored")
    monkeypatch.setattr(cli, "_assemble", lambda: assemble)
    monkeypatch.setattr(cli, "SOCKET", path)
    monkeypatch.setattr(config, "HOME", tmp_path / "config")
    monkeypatch.setattr(cli, "_start_label", lambda settings: None)
    return engine, events


def test_quit_restores_the_camera(program, path):
    _, events = program
    threading.Thread(target=lambda: (time.sleep(0.5), send("quit", path))).start()
    assert cli.main(["run"]) == 0
    assert events == ["camera open", "camera restored"] and not path.exists()


@pytest.mark.parametrize("mac, word", [(False, "tracking"), (True, "blackhole")])
def test_run_creates_the_settings_and_reminds(program, path, tmp_path, monkeypatch, capsys, mac, word):
    monkeypatch.setattr(cli, "DARWIN", mac)
    threading.Thread(target=lambda: (time.sleep(0.5), send("quit", path))).start()
    cli.main(["run"])
    said = capsys.readouterr().out.lower()
    assert "headphones" in said and word in said
    assert (tmp_path / "config/config.toml").exists()


def test_bad_config_stops_before_the_camera(program, tmp_path, capsys):
    (tmp_path / "config").mkdir()
    (tmp_path / "config/config.toml").write_text("hold = 9")
    assert cli.main(["run"]) == 1
    assert "hold" in capsys.readouterr().err and program[1] == []


def test_command_when_not_running(program, capsys):
    assert cli.main(["toggle"]) == 1
    assert "slipring run" in capsys.readouterr().err


def test_help_prints_the_commands(capsys):
    assert cli.main(["--help"]) == 0
    assert "slipring" in capsys.readouterr().out.lower()


def test_hotkey_commands_start_fast():
    """They must not load the camera, the GPU or the models."""
    code = "import sys, slipring.cli; print(any(m in sys.modules for m in ('cv2', 'mediapipe', 'onnxruntime', 'numpy')))"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.strip() == "False"


@pytest.mark.parametrize("state, muted, warnings, label, below", [
    ("GONE", False, [], "INVISIBLE, MIC LIVE", []),
    ("GONE", True, [], "INVISIBLE, MIC MUTED", []),
    ("ARRIVING", False, [], "INVISIBLE, MIC LIVE", []),
    ("VANISHING", False, [], "INVISIBLE, MIC LIVE", []),
    ("PRESENT", False, [], "", []),
    ("PRESENT", True, [], "", ["Mic muted"]),
    ("STARTING", False, [], "STARTING, MIC LIVE", []),
    ("STARTING", True, [], "STARTING, MIC MUTED", []),
    ("GONE", False, ["Camera stopped."], "INVISIBLE, MIC LIVE", ["Camera stopped."]),
])
def test_label_text(state, muted, warnings, label, below):
    assert describe({"state": state, "mic_muted": muted, "warnings": warnings}) == (label, below)


@pytest.mark.parametrize("state", ["GONE", "PRESENT"])
def test_label_says_that_the_gesture_is_seen(state):
    status = {"state": state, "mic_muted": False, "warnings": []}
    assert describe(status | {"holding": True})[0] == "GESTURE SEEN, KEEP HOLDING"
    assert describe(status | {"holding": False}) == describe(status)


def test_label_never_calls_a_lost_mic_live():
    status = {"state": "GONE", "mic_muted": False, "mic_lost": True, "warnings": []}
    assert describe(status)[0] == "INVISIBLE, MIC LOST"
    assert describe(status | {"state": "PRESENT"})[0] == ""


@pytest.mark.parametrize("muted, text", [(True, "SLIPRING STOPPED, MIC MUTED"), (False, "SLIPRING STOPPED, MIC LIVE")])
def test_crash_label_remembers_the_mic(muted, text):
    assert stopped({"state": "PRESENT", "mic_muted": muted, "warnings": []}) == text


class Label:
    """Collects what the label process is told."""
    def __init__(self):
        self.lines, self.stdin, self.closed = [], self, False

    def write(self, text):
        self.lines.append(json.loads(text))

    def flush(self):
        pass

    def close(self):
        self.closed = True

    def wait(self, timeout=None):
        raise subprocess.TimeoutExpired("label", timeout)

    def kill(self):
        self.killed = True


def test_a_stuck_label_does_not_break_quitting(program, path, monkeypatch):
    label = Label()
    monkeypatch.setattr(cli, "_start_label", lambda s: label)
    threading.Thread(target=lambda: (time.sleep(0.5), send("quit", path))).start()
    assert cli.main(["run"]) == 0
    assert label.lines[-1] == {"quit": True} and label.killed


def test_an_unexpected_error_leaves_the_crash_label(program, monkeypatch):
    engine, events = program
    label = Label()
    monkeypatch.setattr(cli, "_start_label", lambda s: label)
    monkeypatch.setattr(engine, "run", lambda: (time.sleep(0.4), 1 / 0))
    with pytest.raises(ZeroDivisionError):
        cli.main(["run"])
    assert {"quit": True} not in label.lines and label.closed    # closing without "quit" is what a crash looks like
    assert events[-1] == "camera restored"


def test_mute_works_after_slipring_has_stopped(program, monkeypatch, capsys):
    class Voice:
        muted = True

        def __init__(self, source):
            pass

        def state(self):
            return audio.MicState(Voice.muted, False, "")

        def mute_voice(self, muted):
            Voice.muted = muted
    monkeypatch.setattr(audio, "VirtualMic", Voice)
    told = []
    monkeypatch.setattr(cli, "notify", lambda title, text: told.append((title, text)))  # no real desktop notification
    assert cli.main(["mute"]) == 0 and Voice.muted is False
    assert "live" in capsys.readouterr().out.lower()
    assert told[0][0] == "Slipring"  # a hotkey has no terminal, and there is no label any more


def test_setup_problem_is_a_message_not_a_traceback(program, monkeypatch, capsys):
    @contextmanager
    def assemble(settings, say):
        raise SetupError("The Slipring camera is missing. See docs/setup.md")
        yield
    monkeypatch.setattr(cli, "_assemble", lambda: assemble)
    assert cli.main(["run"]) == 1
    assert "docs/setup.md" in capsys.readouterr().err
