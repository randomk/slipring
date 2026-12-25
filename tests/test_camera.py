import json
import os
import threading
import time

import cv2
import numpy as np
import pytest

from slipring import camera
from slipring.camera import Camera, CameraBusy, CameraClosed, CameraMissing

AUTO = {"auto_exposure": 0, "white_balance_automatic": 1, "focus_automatic_continuous": 1}
MANUAL = {"exposure_time_absolute": 330, "gain": 1, "white_balance_temperature": 3700, "red_balance": 136,
          "blue_balance": 157, "focus_absolute": 3}
SWITCH = {"exposure_time_absolute": "auto_exposure=1", "gain": "auto_exposure=1", "focus_absolute": "focus_automatic_continuous=0",
          "white_balance_temperature": "white_balance_automatic=0", "red_balance": "white_balance_automatic=0",
          "blue_balance": "white_balance_automatic=0"}

# Like the real camera: accepts manual values while automatic is on, but silently ignores them.
FAKE_CTL = """#!/bin/bash
echo "$*" >> "$FAKE/calls"
for a in "$@"; do case "$a" in
  --get-ctrl=*) for c in $(tr , ' ' <<< "${a#*=}"); do echo "$c: $(cat "$FAKE/$c") (Some Mode)"; done;;
  --set-ctrl=*) kv=${a#*=}; name=${kv%%=*}; need=$(cat "$FAKE/$name.needs" 2>/dev/null)
     if [ -z "$need" ] || [ "$(cat "$FAKE/${need%=*}")" = "${need#*=}" ]; then echo "${kv#*=}" > "$FAKE/$name"; fi;;
esac; done
"""
TEXTURE = cv2.resize(np.random.default_rng(1).integers(60, 256, (45, 80), np.uint8), (320, 180), interpolation=cv2.INTER_NEAREST)


class Capture:
    """Stands in for the webcam. In automatic it uses its own true values, which it never reports."""
    plugged = True
    truth = {"exposure_time_absolute": 330, "gain": 36, "red_balance": 112, "blue_balance": 138, "focus_absolute": 8}
    folder = None

    def _in_use(self, name):
        try:
            switch, manual = SWITCH[name].split("=")
            source = int((self.folder / switch).read_text()) == int(manual)
            return int((self.folder / name).read_text()) if source else self.truth[name]
        except ValueError:  # caught mid-write
            return self.truth[name]

    def read(self):
        time.sleep(0.01)
        if not type(self).plugged:
            return False, None
        e, g, r, b, f = (self._in_use(n) for n in self.truth)
        picture = cv2.GaussianBlur(TEXTURE, (0, 0), 0.6 + abs(f - self.truth["focus_absolute"]) / 6).astype(np.float32) / 255
        light = 95 * (e / 330) ** 0.78 * (g / 32) ** 0.35  # exponents measured on the real camera
        gains = np.array([(b / 138) ** 2.9 * 0.85, 1, (r / 112) ** 2.9 * 0.83], np.float32)
        return True, np.clip(picture[..., None] * light * 1.6 * gains, 0, 255).astype(np.uint8)

    def release(self):
        pass


def script(path, text):
    path.write_text(text)
    path.chmod(0o755)


@pytest.fixture
def ctl(tmp_path, monkeypatch):
    monkeypatch.setattr(camera, "DARWIN", False)  # on a Mac too: or every test waits for the real camera's permission
    fake = tmp_path / "fake"
    fake.mkdir()
    script(fake / "v4l2-ctl", FAKE_CTL)
    monkeypatch.setenv("FAKE", str(fake))
    monkeypatch.setenv("PATH", f"{fake}:{os.environ['PATH']}")
    for name, value in (AUTO | MANUAL).items():
        (fake / name).write_text(str(value))
        if name in SWITCH:
            (fake / f"{name}.needs").write_text(SWITCH[name])
    monkeypatch.setattr(Capture, "folder", fake)

    class Ctl:
        saved = tmp_path / "state" / "camera.json"

        def values(self):
            return {n: int((fake / n).read_text()) for n in AUTO | MANUAL}

        def calls(self):
            return (fake / "calls").read_text().splitlines() if (fake / "calls").exists() else []

        def writes(self):
            return [c.split("--set-ctrl=")[1] for c in self.calls() if "--set-ctrl=" in c]

        def camera(self):
            return Camera("/dev/fake", saved=self.saved, opener=lambda device: Capture(), pace=0.05)
    monkeypatch.setattr(Capture, "plugged", True)
    return Ctl()


def wait(condition, seconds=3):
    end = time.monotonic() + seconds
    while not condition() and time.monotonic() < end:
        time.sleep(0.01)
    return condition()


def test_lock_order(ctl):
    cam = ctl.camera()
    cam.lock()
    assert "--get-ctrl=" in ctl.calls()[0]
    writes = ctl.writes()
    assert set(writes[:3]) == {"auto_exposure=1", "white_balance_automatic=0", "focus_automatic_continuous=0"}
    assert {w.split("=")[0] for w in writes[3:]} == set(MANUAL) - {"white_balance_temperature"}
    cam.close()


def test_originals_are_saved_before_anything_changes(ctl, monkeypatch):
    cam = ctl.camera()
    seen = []
    write = cam._write
    monkeypatch.setattr(cam, "_write", lambda *a: (seen.append(ctl.saved.exists()), write(*a))[1])
    cam.lock()
    assert seen and all(seen)
    cam.close()


def test_never_writes_pan_tilt_zoom(ctl):
    cam = ctl.camera()
    cam.lock(), cam.restore(), cam.close()
    assert ctl.writes()
    assert not [w for w in ctl.writes() if any(x in w for x in ("pan", "tilt", "zoom"))]


def test_restore_puts_back_every_original(ctl):
    before = ctl.values()
    cam = ctl.camera()
    cam.lock()
    assert ctl.values() != before
    cam.restore()
    assert ctl.values() == before
    assert not ctl.saved.exists()
    cam.close()


def test_close_restores(ctl):
    before = ctl.values()
    cam = ctl.camera()
    cam.lock()
    cam.close()
    assert ctl.values() == before


def test_quitting_while_settling_restores_and_stops(ctl):
    before = ctl.values()
    cam = ctl.camera()
    settling = threading.Thread(target=lambda: pytest.raises(CameraClosed, cam.lock))
    settling.start()
    assert wait(lambda: ctl.values()["auto_exposure"] == 1)
    cam.close()
    settling.join(timeout=1)
    assert not settling.is_alive()
    assert ctl.values() == before and not ctl.saved.exists()


def test_locking_twice_keeps_the_first_originals(ctl):
    before = ctl.values()
    cam = ctl.camera()
    cam.lock(), cam.lock(), cam.close()
    assert ctl.values() == before


def test_leftover_state_file_is_restored_on_start(ctl):
    ctl.saved.parent.mkdir()
    ctl.saved.write_text(json.dumps(AUTO | MANUAL | {"gain": 9}))
    cam = ctl.camera()
    assert ctl.values()["gain"] == 9
    assert not ctl.saved.exists()
    cam.close()


def test_a_damaged_state_file_does_not_stop_the_start(ctl):
    ctl.saved.parent.mkdir()
    ctl.saved.write_text("{")
    ctl.camera().close()


def test_frames_arrive_and_go_stale(ctl, monkeypatch):
    cam = ctl.camera()
    frame, t = cam.latest()
    assert frame.shape == (180, 320, 3) and time.monotonic() - t < 0.5 and cam.ok
    monkeypatch.setattr(Capture, "plugged", False)
    assert wait(lambda: not cam.ok)
    assert cam.latest() is not None  # the last frame stays available
    cam.close()


def test_replugged_camera_comes_back_with_the_lock(ctl, monkeypatch):
    cam = ctl.camera()
    cam.lock()
    monkeypatch.setattr(Capture, "plugged", False)
    assert wait(lambda: not cam.ok)
    before = len(ctl.writes())
    monkeypatch.setattr(Capture, "plugged", True)
    assert wait(lambda: cam.ok)
    assert set(ctl.writes()[before:]) >= {"auto_exposure=1", f"gain={cam._locked['gain']}"}
    cam.close()


def test_busy_names_the_program(ctl, tmp_path, monkeypatch):
    monkeypatch.setattr(Capture, "plugged", False)
    script(tmp_path / "fake" / "fuser", "#!/bin/bash\necho ' 11 4242'\n")
    script(tmp_path / "fake" / "ps", '#!/bin/bash\n[[ "$*" == *4242* ]] && echo obs || echo wireplumber\n')
    with pytest.raises(CameraBusy, match="obs") as e:
        ctl.camera()
    assert e.value.pid == 4242


def test_a_busy_camera_keeps_the_settings_of_whoever_is_using_it(ctl, tmp_path, monkeypatch):
    ctl.saved.parent.mkdir()
    ctl.saved.write_text(json.dumps(AUTO | MANUAL))  # written by the Slipring that is running
    monkeypatch.setattr(Capture, "plugged", False)
    script(tmp_path / "fake" / "fuser", "#!/bin/bash\necho 4242\n")
    script(tmp_path / "fake" / "ps", "#!/bin/bash\necho slipring\n")
    with pytest.raises(CameraBusy):
        ctl.camera()
    assert ctl.writes() == [] and ctl.saved.exists()


def test_missing_camera_says_so(ctl, tmp_path, monkeypatch):
    monkeypatch.setattr(Capture, "plugged", False)
    script(tmp_path / "fake" / "fuser", "#!/bin/bash\nexit 1\n")
    with pytest.raises(CameraMissing, match="/dev/fake"):
        ctl.camera()


@pytest.mark.parametrize("truth", [
    {},                                                      # the light the real camera was measured in
    {"red_balance": 150, "blue_balance": 100, "gain": 12},   # warm, brighter
    {"exposure_time_absolute": 150, "gain": 1, "focus_absolute": 20},  # daylight, sitting closer
])
def test_locking_keeps_the_automatic_picture(ctl, monkeypatch, truth):
    monkeypatch.setattr(Capture, "truth", Capture.truth | truth)
    cam = ctl.camera()
    auto = cam.latest()[0].reshape(-1, 3).mean(0)
    cam.lock()
    time.sleep(0.1)
    locked = cam.latest()[0].reshape(-1, 3).mean(0)
    assert locked == pytest.approx(auto, rel=0.04)
    now = ctl.values()
    assert abs(now["focus_absolute"] - Capture.truth["focus_absolute"]) <= 2
    assert now["exposure_time_absolute"] <= 333  # longer would drop below 30 frames a second
    cam.close()


def test_a_camera_without_these_controls_is_left_alone(ctl):
    """Most webcams have no red or blue balance, for example."""
    (ctl.saved.parent.parent / "fake/v4l2-ctl").write_text("""#!/bin/bash
echo "$*" >> "$FAKE/calls"
echo "unknown control 'red_balance'" >&2
exit 1
""")
    cam = ctl.camera()
    assert cam.lock() is False
    cam.close()
    assert ctl.writes() == [] and not ctl.saved.exists()


def test_lock_says_when_it_worked(ctl):
    cam = ctl.camera()
    assert cam.lock() is True
    cam.close()
