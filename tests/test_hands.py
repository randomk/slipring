import threading
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pytest

from slipring.gesture import Event
from slipring.hands import HandTracker, HandWatcher

BLANK = np.zeros((1080, 1920, 3), np.uint8)


def test_nobody_in_frame_is_not_a_pose():
    t = HandTracker()
    assert [t.pose(BLANK, i / 30) for i in range(3)] == [False] * 3
    t.close()


CLIP = Path(__file__).resolve().parent.parent / "docs/media/slipring-demo.mp4"
ROOM, SITTING = (1.8, 2.2), (15.3, 15.7)
GESTURES = {"left hand": (6.1, 6.5), "right hand": (12.0, 12.4), "turned away": (16.05, 16.45)}


@lru_cache
def footage(start, end):
    """15 pictures a second from the camera's part of the Meet window in the demo clip."""
    video, pictures = cv2.VideoCapture(str(CLIP)), []
    video.set(cv2.CAP_PROP_POS_FRAMES, round(start * 60))
    for i in range(round((end - start) * 60)):
        ok, picture = video.read()
        assert ok
        if i % 4 == 0:
            pictures.append(cv2.resize(picture[8:495, 208:1074], (1920, 1080), interpolation=cv2.INTER_CUBIC))
    return pictures


def moved(zoom, x):
    """The same scene from another seat: zoom, and where the head ends up across the picture."""
    m = np.float32([[zoom, 0, (x - zoom * 0.42) * 1920], [0, zoom, (0.4 - zoom * 0.3) * 1080]])
    return lambda picture: cv2.warpAffine(picture, m, (1920, 1080), borderMode=cv2.BORDER_REPLICATE)


@pytest.mark.parametrize("gesture", GESTURES)
@pytest.mark.parametrize("seen_as", ["is", "mirror image", "at the left edge", "close to a laptop", "in the dark"])
def test_the_gesture_in_real_footage(gesture, seen_as):
    """An empty room first, as at every start: things on the shelf there look enough like a face to be followed."""
    change = {"is": lambda p: p, "mirror image": lambda p: p[:, ::-1], "at the left edge": moved(1, 0.25),
              "close to a laptop": moved(2.2, 0.5), "in the dark": lambda p: (p * 0.3).astype(np.uint8)}[seen_as]
    tracker, t = HandTracker(), 0.0

    def watch(pictures):
        nonlocal t
        poses = []
        for picture in pictures:
            t += 1 / 15
            poses.append(tracker.pose(change(picture), t))
        return poses
    assert not any(watch(footage(*ROOM)) + watch(footage(*SITTING)))
    held = watch(footage(*GESTURES[gesture]) * 2)
    tracker.close()
    assert np.mean(held[len(held) // 2:]) >= 0.75


class SlowTracker:
    face_t = -1e9

    def __init__(self):
        self.seen = []

    def pose(self, frame, t):
        self.seen.append(t)
        time.sleep(0.05)
        return True

    def close(self):
        pass


def test_submit_never_waits_and_keeps_only_the_newest():
    tracker, events, fired = SlowTracker(), [], threading.Event()

    def on_event(e):
        events.append(e)
        if e is Event.FIRE:
            fired.set()

    w = HandWatcher(on_event, tracker=tracker)
    for i in range(30):
        start = time.perf_counter()
        w.submit(BLANK, i / 30)
        assert time.perf_counter() - start < 0.02
        time.sleep(1 / 60)
    assert fired.wait(1)
    w.close()
    assert len(tracker.seen) < 20 and tracker.seen == sorted(tracker.seen)
    assert events == [Event.HOLD_START, Event.FIRE]


def test_tracker_crash_is_reported_not_raised():
    class Broken(SlowTracker):
        def pose(self, frame, t):
            raise RuntimeError("boom")

    w = HandWatcher(lambda e: None, tracker=Broken())
    w.submit(BLANK, 0.0)
    time.sleep(0.2)
    assert w.healthy is False
    w.close()


def test_coloured_light_is_neutralised_for_tracking():
    from slipring.hands import neutral
    teal = np.full((64, 64, 3), (200, 180, 90), np.uint8)
    b, g, r = neutral(teal).reshape(-1, 3).mean(axis=0)
    assert max(b, g, r) - min(b, g, r) < 4


def test_neutralising_survives_a_black_frame():
    from slipring.hands import neutral
    assert neutral(np.zeros((64, 64, 3), np.uint8)).max() == 0


def test_a_dark_picture_is_lifted_for_tracking():
    from slipring.hands import BRIGHT, neutral
    assert abs(neutral(np.full((64, 64, 3), 40, np.uint8)).mean() - BRIGHT) < 5
    bright = np.full((64, 64, 3), 180, np.uint8)
    assert abs(neutral(bright).astype(int) - bright).max() <= 1


def test_knows_whether_someone_faces_the_camera():
    tracker = SlowTracker()
    w = HandWatcher(lambda e: None, tracker=tracker)
    assert not w.sees_face(10.0)
    tracker.face_t = 9.5
    assert w.sees_face(10.0)
    tracker.face_t, w.healthy = -1e9, False
    assert w.sees_face(10.0)  # nothing is known, so it may not be claimed that nobody is there
    w.close()
