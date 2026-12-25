import threading
import time

import numpy as np
import pytest

from slipring import sounds
from slipring.audio import MicState
from slipring.blink import Blink
from slipring.engine import Engine
from slipring.gesture import Event
from slipring.hands import HandWatcher
from slipring.imagine import NoRoom

MAGENTA = (255, 0, 255)
EMPTY = np.full((1080, 1920, 3), (90, 110, 100), np.uint8)
SEATED = np.full_like(EMPTY, MAGENTA)


def leaked(picture):
    b, g, r = picture[::4, ::4, 0], picture[::4, ::4, 1], picture[::4, ::4, 2]
    return bool(((b > 200) & (r > 200) & (g < 90)).any())


class Camera:
    lockable = True

    def __init__(self):
        self.frame, self.t, self.ok, self.locked = SEATED, 0.0, True, None

    def latest(self):
        return self.frame, self.t

    def lock(self, face=None):
        self.locked = face


class Matte:
    healthy = True

    def update(self, frame):
        person = np.zeros((540, 960), np.float32)
        if self.healthy and leaked(frame):
            person[150:, 300:600] = 1
        return person


class Mic:
    def __init__(self, muted=False):
        self.now = MicState(muted, False, "")

    def state(self):
        return self.now

    def mute_voice(self, muted):
        self.now = MicState(muted, False, "")


class Player:
    healthy = True

    def __init__(self):
        self.playing, self.log, self.now = {}, [], 0

    def play(self, samples, local=False):
        self.log.append((self.now, samples, local))
        self.playing[len(self.log)] = samples
        return len(self.log)

    def stop(self, key):
        self.playing.pop(key, None)


class Watcher:
    healthy = True

    def __init__(self, on_event):
        self.on_event, self.seen, self.face = on_event, 0, True

    def submit(self, frame, t):
        self.seen += 1

    def sees_face(self, t):
        return self.face

    def close(self):
        pass


class Clock:
    t = 100.0

    def now(self):
        return self.t


@pytest.fixture(scope="module")
def blink():
    effect = Blink()
    yield effect
    effect.close()


class Rig:
    """Drives the engine one frame at a time, with outline tracking in step."""
    def __init__(self, blink, imagine=None):
        self.camera, self.matte, self.player, self.clock, self.said = Camera(), Matte(), Player(), Clock(), []
        self.engine = Engine(self.camera, self.matte, Watcher, blink, self.player, None, self.clock,
                             mic=Mic(), say=self.said.append, imagine=imagine)
        self.sent = []

    def run(self, n, each=None):
        for _ in range(n):
            self.clock.t += 1 / 30
            if self.camera.ok:
                self.camera.t = self.clock.t
            self.player.now = len(self.sent)
            self.sent.append(self.engine.step())
            if self.camera.ok:
                self.engine.track(*self.camera.latest())
        return self.sent[-n:]

    def ready(self):
        """Go through the real start: seated, settle, step out, photo, sit back."""
        self.run(40)
        self.camera.frame = EMPTY
        self.run(45)
        assert self.state == "GONE", self.said
        self.camera.frame = SEATED
        self.run(5)
        self.sent.clear(), self.player.log.clear(), self.player.playing.clear()
        return self

    @property
    def state(self):
        return self.engine.status()["state"]


@pytest.fixture
def rig(blink):
    return Rig(blink).ready()


def appear(rig):
    assert rig.engine.toggle()
    rig.run(10)
    assert rig.state == "PRESENT"
    rig.sent.clear(), rig.player.log.clear()


def test_start_shows_a_plain_dark_card_until_the_photo(blink):
    rig = Rig(blink)
    assert rig.state == "STARTING"
    pictures = rig.run(40)
    assert rig.camera.locked is not None
    assert all(p.max() < 60 and np.ptp(p, axis=(0, 1)).max() == 0 for p in pictures)
    assert not rig.engine.toggle()
    assert rig.state == "STARTING"
    rig.camera.frame = EMPTY
    rig.run(45)
    assert rig.state == "GONE"
    assert [local for _, _, local in rig.player.log] == [True]  # the beep is for the user, not the call


def test_start_does_not_lock_an_empty_room(blink):
    rig = Rig(blink)
    rig.camera.frame = EMPTY
    rig.run(90)
    assert rig.state == "STARTING" and rig.camera.locked is None


def test_starts_gone(rig):
    assert rig.state == "GONE"
    assert abs(rig.run(1)[0].astype(int) - EMPTY).max() < 40


def test_no_magenta_while_gone(rig):
    pictures = rig.run(100)
    assert not any(map(leaked, pictures))
    rig.engine.toggle()
    arriving = [leaked(p) for p in rig.run(5)]
    assert arriving[:3] == [False] * 3 and arriving[4]          # glint, pinch, silhouette, body, live
    rig.run(20)
    rig.engine.toggle()
    leaving = [leaked(p) for p in rig.run(195)]
    assert not any(leaving[1:])


def test_present_passes_the_camera_through(rig):
    appear(rig)
    assert (rig.run(1)[0] == SEATED).all()


@pytest.mark.parametrize("first, sound", [("GONE", "arrive"), ("PRESENT", "vanish")])
def test_ping_lands_on_silhouette_frame(rig, first, sound):
    if first == "PRESENT":
        appear(rig)
    rig.engine.toggle()
    rig.run(20)
    (at, samples, local), = rig.player.log
    assert at == (1 if sound == "vanish" else 2)
    assert (rig.sent[at][600, 900] >= 235).all()
    assert len(samples) == len(getattr(sounds, sound)()) and not local


def test_gesture_hums_then_toggles(rig):
    rig.engine.on_gesture(Event.HOLD_START)
    assert len(rig.player.playing) == 1
    rig.engine.on_gesture(Event.FIRE)
    assert not rig.player.playing and rig.state == "ARRIVING"


def test_hum_stops_on_abandon(rig):
    rig.engine.on_gesture(Event.HOLD_START)
    rig.engine.on_gesture(Event.ABANDON)
    assert not rig.player.playing and rig.state == "GONE"


def test_camera_stall_present_holds_last_frame_and_warns(rig):
    appear(rig)
    rig.camera.ok = False
    assert all((p == SEATED).all() for p in rig.run(30))
    assert any("camera" in w.lower() for w in rig.engine.status()["warnings"])
    rig.camera.ok = True
    rig.run(1)
    assert rig.engine.status()["warnings"] == []


def test_camera_stall_gone_keeps_room_and_refuses_arrival(rig):
    rig.camera.ok = False
    assert not any(map(leaked, rig.run(30)))
    assert rig.engine.toggle() is False
    assert rig.state == "GONE"


def test_matte_failure_fades(rig):
    appear(rig)
    rig.matte.healthy = False
    rig.run(1)
    assert rig.engine.toggle()
    shares = [int(p[500, 500, 1]) for p in rig.run(6)]           # magenta has no green, the room does
    assert shares == sorted(shares) and len(set(shares)) == 6
    assert rig.state == "GONE" and len(rig.player.log) == 1
    assert any("outline" in w.lower() for w in rig.engine.status()["warnings"])


def test_late_outline_fades(rig):
    appear(rig)
    rig.clock.t += 0.5                                           # tracking has not reported for half a second
    rig.camera.t = rig.clock.t
    rig.engine.toggle()
    assert rig.engine.step()[600, 900, 1] < 60                   # a fade; the blink would whiten the body here


def test_failed_outline_never_takes_a_photo_of_the_person(blink):
    rig = Rig(blink)
    rig.run(40)
    rig.matte.healthy = False                                    # still seated, but the outline says "nobody"
    rig.run(60)
    assert rig.state == "STARTING"


def test_effect_failure_shows_the_room_not_the_person(rig, monkeypatch):
    appear(rig)
    monkeypatch.setattr(rig.engine._blink, "render", lambda *a: 1 / 0)
    rig.engine.toggle()
    assert not any(map(leaked, rig.run(20)))


def test_retake_refused_with_person_visible(rig):
    assert rig.engine.retake() is False


def test_retake_replaces_the_photo(rig):
    lamp = EMPTY.copy()
    lamp[:300, :300] = 200
    rig.camera.frame = lamp
    rig.run(2)
    assert rig.engine.retake() is True
    rig.run(45)
    assert rig.run(1)[0][100, 100].min() > 150


def test_retake_can_wait_for_the_person_to_step_out(rig):
    lamp = EMPTY.copy()
    lamp[:300, :300] = 200
    assert rig.engine.retake(patience=30) is True
    rig.run(60)
    rig.camera.frame = lamp
    rig.run(45)
    assert rig.run(1)[0][100, 100].min() > 150


def test_waiting_retake_gives_up(rig):
    rig.engine.retake(patience=1)
    rig.run(45)
    rig.camera.frame = np.full_like(EMPTY, 30)
    before = rig.run(1)[0].mean()
    rig.run(3)
    assert "taken" not in rig.said[-1].lower() and rig.run(45)[-1].mean() == pytest.approx(before, rel=0.3)


def test_changed_room_warns(rig):
    moved = EMPTY.copy()
    moved[:, 960:] = 255 - moved[:, 960:] // 4
    rig.camera.frame = moved
    rig.run(150)
    assert any("retake" in w.lower() for w in rig.engine.status()["warnings"])


def test_a_late_gesture_does_not_undo_the_hotkey(rig):
    appear(rig)
    rig.run(60)
    assert rig.engine.toggle()                                   # hotkey, while the hand is already going up
    rig.run(6)
    rig.engine.on_gesture(Event.FIRE)
    rig.run(30)
    assert rig.state == "GONE"
    rig.run(20)
    rig.engine.on_gesture(Event.FIRE)                            # later it counts again
    assert rig.state == "ARRIVING"


def test_a_late_hotkey_does_not_undo_the_gesture(rig):
    rig.engine.on_gesture(Event.FIRE)
    rig.run(10)
    assert rig.engine.toggle() is False and rig.state == "PRESENT"


def test_an_existing_mute_is_kept_and_reported(blink):
    engine = Engine(Camera(), Matte(), Watcher, blink, Player(), None, Clock(), mic=Mic(muted=True), say=lambda s: None)
    assert engine.status()["mic_muted"] is True


def test_mic_problems_reach_the_status(rig):
    rig.engine._mic.now = MicState(False, True, "The call cannot hear you")
    rig.engine.check_mic()
    assert rig.engine.status()["mic_lost"] and "The call cannot hear you" in rig.engine.status()["warnings"]


def test_dead_effect_player_warns(rig):
    rig.player.healthy = False
    assert any("sound" in w.lower() for w in rig.engine.status()["warnings"])


def test_retake_is_refused_without_an_outline(rig):
    rig.matte.healthy = False
    rig.run(1)
    assert rig.engine.retake(patience=30) is False


@pytest.mark.parametrize("breaks", ["outline", "camera"])
def test_retake_gives_up_even_if_tracking_stops(rig, breaks):
    assert rig.engine.retake(patience=2)
    assert any("step out" in w.lower() for w in rig.engine.status()["warnings"])
    if breaks == "outline":
        rig.matte.healthy = False
    else:
        rig.camera.ok = False
    rig.run(70)
    assert "no new" in rig.said[-1].lower()
    assert any("no new" in w.lower() for w in rig.engine.status()["warnings"])
    rig.run(300)
    assert not any("no new" in w.lower() for w in rig.engine.status()["warnings"])


def test_failed_hand_tracking_warns(rig):
    rig.engine._watcher.healthy = False
    assert any("gesture" in w.lower() for w in rig.engine.status()["warnings"])


def test_slow_hand_tracking_does_not_slow_output():
    """The real loop and threads, with a hand tracker that takes a third of a second."""
    class Slow:
        face_t = 0.0

        def pose(self, frame, t):
            time.sleep(0.33)
            return False

        def close(self):
            pass

    class Live(Camera):
        def latest(self):
            now = time.monotonic()
            return self.frame, now - now % (1 / 30)

    class Sink:
        times = []

        def send(self, picture):
            self.times.append(time.monotonic())

    def main():
        effect = Blink()
        engine = Engine(Live(), Matte(), lambda on: HandWatcher(on, tracker=Slow()), effect, Player(), Sink(), say=lambda s: None)
        threading.Timer(2, engine.stop).start()
        engine.run()
        results.update(engine.status())
        effect.close()
    results = {}
    main()
    assert len(Sink.times) == pytest.approx(60, abs=4)
    assert np.percentile(np.diff(Sink.times), 90) < 0.045
    assert results["fps"] == pytest.approx(30, abs=2)


def test_start_explains_why_there_is_no_photo_yet(blink):
    rig = Rig(blink)
    rig.run(40)          # seated and locked, but nobody steps out
    before = len(rig.said)
    rig.run(8 * 30)
    assert not any("someone" in s for s in rig.said[before:])  # time to walk out first
    rig.run(8 * 30)
    hints = [s for s in rig.said[before:] if "someone" in s]
    assert len(hints) == 1 and any("someone" in w for w in rig.engine.status()["warnings"])
    rig.run(20 * 30)
    assert 2 <= len([s for s in rig.said if "someone" in s]) <= 4  # repeated, not a flood
    rig.camera.frame = EMPTY
    rig.run(45)
    assert rig.state == "GONE" and not any("someone" in w for w in rig.engine.status()["warnings"])


def test_a_gesture_before_the_photo_says_what_is_missing(blink):
    rig = Rig(blink)
    rig.engine.on_gesture(Event.FIRE)
    assert "stay a little longer" in rig.said[-1].lower()
    rig.run(40)
    rig.engine.on_gesture(Event.HOLD_START), rig.engine.on_gesture(Event.FIRE)
    assert "step out" in rig.said[-1].lower() and rig.said[-1] in rig.engine.status()["warnings"]
    assert rig.state == "STARTING" and not rig.player.log


def test_status_shows_a_gesture_being_held(rig):
    assert rig.engine.status()["holding"] is False
    rig.engine.on_gesture(Event.HOLD_START)
    assert rig.engine.status()["holding"] is True
    rig.engine.on_gesture(Event.ABANDON)
    assert rig.engine.status()["holding"] is False


def test_a_chair_shaped_like_a_person_does_not_stop_the_start(blink):
    rig = Rig(blink)
    rig.run(40)
    rig.engine._watcher.face = False   # the user has left; the outline still takes the chair for someone
    rig.run(4 * 30)
    assert rig.state == "STARTING"
    rig.run(2 * 30)
    assert rig.state == "GONE"


def test_the_label_leads_through_the_start(blink):
    """The terminal may be behind the call by then."""
    rig = Rig(blink)
    rig.run(40)
    assert any("step out" in w.lower() for w in rig.engine.status()["warnings"])
    rig.camera.frame = EMPTY
    rig.run(45)
    assert any("to appear" in w.lower() for w in rig.engine.status()["warnings"])
    rig.camera.frame = SEATED
    rig.run(5)
    assert rig.engine.toggle() and rig.engine.status()["warnings"] == []


def test_no_wait_is_announced_for_a_camera_that_cannot_be_locked(blink):
    rig = Rig(blink)
    rig.camera.lockable, rig.camera.lock = False, lambda face=None: False
    rig.run(40)
    assert not any("25 seconds" in s for s in rig.said) and "step out" in rig.said[-1].lower()


def test_a_hold_cut_off_by_the_camera_does_not_hide_the_mic(rig):
    rig.engine.on_gesture(Event.HOLD_START)
    rig.camera.ok = False
    assert rig.engine.status()["holding"] is False


def drawn(rig, seconds=5):
    """Run until the empty room is made, or given up."""
    end = time.monotonic() + seconds
    while rig.engine._making and time.monotonic() < end:
        rig.run(1)
        time.sleep(0.002)


def test_with_ai_nobody_has_to_leave(blink):
    given = []
    rig = Rig(blink, imagine=lambda pictures, outlines: given.append((pictures, outlines)) or EMPTY)
    rig.run(35)
    assert rig.state == "STARTING" and any("stay in the picture" in w.lower() for w in rig.engine.status()["warnings"])
    rig.run(40)
    drawn(rig)
    assert rig.state == "GONE" and any("to appear" in w.lower() for w in rig.engine.status()["warnings"])
    assert len(given) == 1 and len(given[0][0]) == len(given[0][1]) == 5
    assert not any(map(leaked, rig.sent)) and not any(map(leaked, rig.run(30)))  # still seated, never seen
    assert rig.engine.toggle() and leaked(rig.run(10)[-1])


@pytest.mark.parametrize("trouble, says", [(NoRoom("There is not enough credit."), "not enough credit"), (ValueError("boom"), "could not be made")])
def test_without_the_ai_room_the_user_is_asked_to_step_out(blink, trouble, says):
    def fails(pictures, outlines):
        raise trouble
    rig = Rig(blink, imagine=fails)
    rig.run(75)
    drawn(rig)
    assert says in rig.said[-1] and "step out" in rig.said[-1].lower() and rig.state == "STARTING"
    rig.camera.frame = EMPTY
    rig.run(45)
    assert rig.state == "GONE"


def test_a_new_ai_room_while_visible_and_a_failed_one_keeps_the_old(blink):
    rooms = [EMPTY, np.full_like(EMPTY, 60)]
    rig = Rig(blink, imagine=lambda pictures, outlines: rooms.pop(0))
    rig.run(75)
    drawn(rig)
    appear(rig)
    assert rig.engine.retake(patience=30) and rig.engine.retake(patience=30) is False  # one at a time: they cost money
    rig.run(35)
    drawn(rig)
    assert rig.state == "PRESENT" and "new room" in rig.said[-1].lower()
    assert rig.engine.retake(patience=30)
    rig.run(35)
    drawn(rig)                                                     # no rooms left: this one fails
    assert "keeping the old room" in rig.said[-1].lower() and rig.state == "PRESENT"
