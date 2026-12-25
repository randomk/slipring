import subprocess

import numpy as np
import pytest

from slipring import app
from slipring.config import Config, SetupError


@pytest.fixture
def parts(monkeypatch, tmp_path):
    """The real assemble() with fake hardware. Returns what happened, in order."""
    log, broken = [], set()

    def part(name):
        class Part:
            def __init__(self, *a, **k):
                if f"open {name}" in broken:
                    raise subprocess.CalledProcessError(1, name)
                log.append(f"open {name}")

            def close(self):
                log.append(f"close {name}")
                if name in broken:
                    raise subprocess.TimeoutExpired(name, 2)

            up = state = lambda self: log.append(f"{name} up") if False else None
            mute_voice = lambda self, m: log.append("mute changed")
            latest = lambda self: (np.zeros((1080, 1920, 3), np.uint8), 0.0)
        return Part
    for name in ("Camera", "VirtualMic", "Player", "Blink", "Sink", "Matte", "Engine"):
        monkeypatch.setattr(app, name, part(name))
    monkeypatch.setattr(app, "MODELS", tmp_path)
    for model in app.NEEDED:
        (tmp_path / model).touch()
    monkeypatch.setattr(app, "_output_name", lambda: "Slipring")
    monkeypatch.setattr(app, "DARWIN", False)
    return log, broken, tmp_path


def test_every_part_is_closed_camera_first_even_if_one_fails(parts):
    log, broken, _ = parts
    broken |= {"Player", "Sink"}
    with app.assemble(Config(None, None)):
        pass
    closed = [e for e in log if e.startswith("close")]
    assert closed[0] == "close Camera" and set(closed) == {"close Camera", "close Player", "close Blink", "close Sink"}


def test_starting_never_changes_the_mute(parts):
    with app.assemble(Config(None, None)):
        pass
    assert "mute changed" not in parts[0]


@pytest.mark.parametrize("name", [None, "Some other camera"])
def test_missing_virtual_camera_is_explained_before_the_webcam_opens(parts, monkeypatch, name):
    monkeypatch.setattr(app, "_output_name", lambda: name)
    with pytest.raises(SetupError, match="docs/setup.md"), app.assemble(Config(None, None)):
        pass
    assert parts[0] == []


def test_missing_model_is_explained(parts):
    (parts[2] / app.NEEDED[0]).unlink()
    with pytest.raises(SetupError, match="fetch_models"), app.assemble(Config(None, None)):
        pass


def test_sound_system_failure_is_explained_and_the_camera_restored(parts):
    parts[1].add("open Player")
    with pytest.raises(SetupError, match="sound"), app.assemble(Config(None, None)):
        pass
    assert "close Camera" in parts[0]


def test_a_camera_that_is_not_1080p_is_explained(parts, monkeypatch):
    monkeypatch.setattr(app.Camera, "latest", lambda self: (np.zeros((720, 1280, 3), np.uint8), 0.0))
    with pytest.raises(SetupError, match="1280x720"), app.assemble(Config(None, None)):
        pass
    assert "close Camera" in parts[0]
