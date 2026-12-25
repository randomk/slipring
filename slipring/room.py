"""The empty-room photo: taking it, matching it to the current light, and noticing when it is out of date."""
import cv2
import numpy as np

STILL = 1.0           # seconds the room must be empty and unmoving
LIFELESS = 5.0        # the same if something in it is shaped like a person: people move and have faces, chairs do not
PERSON = 0.001        # share of the outline that may be set before someone counts as visible
MOVED = 9             # brightness change, of 255, that counts as movement in a tile
RESTLESS = 10         # moving tiles, of 1296, to put up with: car lights in a window, a blinking lamp
GAIN = (0.8, 1.25)
DRIFT = 2.0           # seconds over which the light match follows
CHANGED, CHANGED_FOR = 0.08, 3.0
SMALL = (480, 270)


def _outside(matte):
    """Where the person clearly is not, with a wide margin. At SMALL size."""
    small = cv2.resize(matte, SMALL, interpolation=cv2.INTER_AREA)
    return cv2.dilate(small, np.ones((17, 17), np.uint8)) < 0.05


def _shrink(picture):
    return cv2.resize(picture, SMALL, interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def _median5(p):
    """Per-pixel median of five pictures, by comparisons only: about 50 times faster than np.median."""
    low, high = cv2.min, cv2.max
    a, b, c, d, e = p
    a, b = low(a, b), high(a, b)
    c, d = low(c, d), high(c, d)
    a, c = low(a, c), high(a, c)     # a is the smallest of four: not the median
    b, d = low(b, d), high(b, d)     # d is the largest of four: not the median
    b, c = low(b, c), high(b, c)
    return high(b, low(c, e))


def _where(spots: np.ndarray) -> str:
    """The part of the picture that most of these points are in."""
    ys, xs = np.nonzero(spots)
    y, x = np.median(ys) / spots.shape[0], np.median(xs) / spots.shape[1]
    row = "top" if y < 1 / 3 else "bottom" if y > 2 / 3 else ""
    column = "left" if x < 1 / 3 else "right" if x > 2 / 3 else ""
    return " ".join(filter(None, (row, column))) or "middle"


class _Stillness:
    """Collects pictures for as long as nothing moves, until there is enough for a photo."""
    def __init__(self, seconds: float):
        self.seconds, self.since, self._first, self._kept = seconds, None, None, []

    def moving(self, tiles):
        """Which tiles differ from the first picture."""
        return np.zeros(tiles.shape[:2], bool) if self._first is None else abs(tiles - self._first).max(2) > MOVED

    def update(self, good: bool, frame, tiles, t: float) -> np.ndarray | None:
        if not good or self._first is None or self.moving(tiles).sum() > RESTLESS:
            self.since, self._first, self._kept = (t if good else None), (tiles if good else None), []
            return None
        if t - self.since >= len(self._kept) * self.seconds / 5:
            self._kept.append(frame.copy())
        if t - self.since < self.seconds - 1e-6 or len(self._kept) < 5:
            return None
        return _median5(self._kept[:5])


class RoomCapture:
    def __init__(self):
        self.blocked = ""  # what the last picture had against it, for the user
        self._empty, self._lifeless = _Stillness(STILL), _Stillness(LIFELESS)

    def update(self, frame: np.ndarray, matte: np.ndarray, t: float, face: bool = True) -> np.ndarray | None:
        """Feed every frame. Returns the photo once the room has been empty and still for a second.

        A chair with a jacket on it can look like a person to the outline, and would block the photo for ever. So a room
        without a face in it will do too, if nothing at all moves for longer than a person can manage.
        """
        tiles = cv2.resize(frame, (48, 27), interpolation=cv2.INTER_AREA).astype(np.int16)
        someone = matte > 0.5
        empty = someone.mean() <= PERSON
        moving = self._empty.moving(tiles)
        if not empty:
            self.blocked = f"I still see someone, or something shaped like a person, at the {_where(someone)} of the picture."
        elif moving.mean() > 0.5:
            self.blocked = "The whole picture keeps changing: the camera is moving, or the light is."
        elif moving.sum() > RESTLESS:
            self.blocked = f"Something keeps moving at the {_where(moving)} of the picture."
        elif self._empty.since is not None and t - self._empty.since >= STILL / 2:
            self.blocked = ""
        photo = self._empty.update(empty, frame, tiles, t)
        if photo is None:
            photo = self._lifeless.update(not face, frame, tiles, t)
        if photo is not None:
            self.__init__()
        return photo


def _gain(live, room, outside):
    use = outside & (live.max(2) < 0.93) & (room.max(2) < 0.93) & (room.min(2) > 0.04)
    if use.sum() < 500:
        return np.ones(3)
    return np.clip(np.median(live[use] / room[use], axis=0), *GAIN).astype(float)


def match_gain(live: np.ndarray, room: np.ndarray, matte: np.ndarray) -> np.ndarray:
    """How much brighter each colour (blue, green, red) is now than in the photo, judged beside the person."""
    return _gain(_shrink(live), _shrink(room), _outside(matte))


class RoomMatch:
    """The photo, following slow changes in the light."""
    def __init__(self, room: np.ndarray):
        self.room, self._small, self._gain, self._t = room, _shrink(room), None, 0.0

    def update(self, live: np.ndarray, matte: np.ndarray, t: float):
        now = _gain(_shrink(live), self._small, _outside(matte))
        follow = 1 if self._gain is None else 1 - np.exp(-(t - self._t) / DRIFT)
        self._gain = now if self._gain is None else self._gain + (now - self._gain) * follow
        self._t = t

    def photo(self) -> np.ndarray:
        if self._gain is None:
            return self.room
        table = np.clip(np.arange(256)[:, None] * self._gain + 0.5, 0, 255).astype(np.uint8)
        return cv2.LUT(self.room, table.reshape(256, 1, 3))


class ChangeWatch:
    """Says when the room no longer looks like the photo, for example after moving furniture."""
    def __init__(self):
        self._since = None

    def update(self, live: np.ndarray, room: np.ndarray, matte: np.ndarray, t: float) -> bool:
        outside = _outside(matte)
        different = outside.sum() >= 500 and np.abs(_shrink(live) - _shrink(room))[outside].mean() > CHANGED
        if not different:
            self._since = None
        elif self._since is None:
            self._since = t
        return bool(different and t - self._since >= CHANGED_FOR)
