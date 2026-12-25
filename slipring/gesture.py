"""The gesture, as pure logic: is this the pose, and has it been held long enough?"""
from collections import deque
from enum import Enum, auto
from typing import NamedTuple

import numpy as np

WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_KNUCKLE, MIDDLE_TIP, RING_TIP, LITTLE_TIP = 0, 4, 8, 9, 12, 16, 20
GAP = 0.5      # seconds without any picture after which a hold starts over
DROPOUT = 0.2  # seconds a detection may flicker without ending the hold
MOSTLY = 0.75  # share of the pictures of a hold that must show the pose
CLEARER = 1.6  # how much clearer another face must be before it is followed instead
SPEED = 3.0    # face widths a second that the user may have moved while their face was not found
EPS = 1e-6


class Box(NamedTuple):
    x: float
    y: float
    w: float
    h: float
    score: float = 1.0  # how sure the face detector is

    @property
    def centre(self):
        return np.array([self.x + self.w / 2, self.y + self.h / 2])

    @property
    def clarity(self) -> float:
        """Lamps, posters and people further back look like faces too, but less surely or smaller than the user."""
        return self.score ** 2 * self.w


class Event(Enum):
    HOLD_START = auto()
    FIRE = auto()
    ABANDON = auto()


def is_pose(hand: np.ndarray, face: Box) -> bool:
    """Index and middle fingertips together at the forehead or temple, other fingers folded away.

    Limits were tuned on recordings of real gestures against glasses, headphones and face touching.
    """
    palm = np.linalg.norm(hand[MIDDLE_KNUCKLE] - hand[WRIST]) + EPS
    apart = lambda a, b: np.linalg.norm(hand[a] - hand[b]) / palm
    tip = (hand[INDEX_TIP] + hand[MIDDLE_TIP]) / 2
    near = (face.x - 0.25 * face.w < tip[0] < face.x + 1.25 * face.w  # the same on both sides: either hand will do
            and face.y - 0.5 * face.h < tip[1] < face.y + 0.45 * face.h)
    life_size = 0.33 < palm / face.w < 1.2  # the model sometimes imagines a tiny hand on a bare face
    together = apart(INDEX_TIP, MIDDLE_TIP) < 0.45
    extended = min(apart(INDEX_TIP, WRIST), apart(MIDDLE_TIP, WRIST)) > 1.3
    folded = min(apart(RING_TIP, MIDDLE_TIP), apart(LITTLE_TIP, MIDDLE_TIP)) > 0.55
    not_pinching = apart(THUMB_TIP, INDEX_TIP) > 0.36  # a hand seen from its edge comes down to 0.42
    upright = hand[WRIST][1] > tip[1]
    return bool(near and life_size and together and extended and folded and not_pinching and upright)


def pick_face(faces: list[Box], previous: Box | None, unseen: float = 0.0) -> Box | None:
    """Stay with the person already being followed, unless another face is far clearer. None: not seen this time.

    Stepping out for the room photo leaves only things that look a little like a face. Coming back must win over them.
    unseen is how long ago the previous face was found, in seconds.
    """
    clearest = lambda found: max(found, key=lambda f: f.clarity, default=None)
    best = clearest(faces)
    if best is None or previous is None:
        return best
    away = lambda f: np.linalg.norm(f.centre - previous.centre) / previous.w
    same = clearest([f for f in faces if (away(f) < 0.7 and 0.6 < f.w / previous.w < 1.7)
                     or (away(f) < 0.7 + SPEED * unseen and f.clarity > previous.clarity / CLEARER)])
    return best if best.clarity > CLEARER * (same or previous).clarity else same


class HoldDetector:
    """A hold survives short flickers of the detection, but most of its pictures must show the pose."""
    def __init__(self, hold: float = 0.4, rearm: float = 0.5):
        self.hold, self.rearm = hold, rearm
        self._start = self._last = None
        self._fired = False
        self._recent = deque()  # (time, pose) of the pictures during the last `hold` seconds

    def update(self, pose: bool, t: float) -> Event | None:
        self._recent.append((t, pose))
        while self._recent[0][0] < t - self.hold - EPS:
            self._recent.popleft()
        steady = sum(p for _, p in self._recent) >= MOSTLY * len(self._recent)
        if pose:
            if self._start is not None and not self._fired and t - self._last > GAP:
                self._start = t
            self._last = t
            if self._start is None:
                self._start = t
                return Event.HOLD_START
            if not self._fired and t - self._start >= self.hold - EPS and steady:
                self._fired = True
                return Event.FIRE
        elif self._start is not None:
            away = t - self._last
            if self._fired and away >= self.rearm - EPS:
                self._start, self._fired = None, False
            elif not self._fired and away > DROPOUT + EPS:
                self._start = None
                return Event.ABANDON
        return None
