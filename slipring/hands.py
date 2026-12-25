"""Finds the user's face and hand, and watches for the gesture on its own thread."""
import logging
import os
import threading
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as tasks
from mediapipe.tasks.python import vision

from .gesture import DROPOUT, Box, HoldDetector, is_pose, pick_face

MODELS = Path(__file__).resolve().parent.parent / "models"
CROP = 3.0          # half-width of the hand crop, in face widths; tighter crops lose the hand when the head turns
CROP_SIZE = 512     # and its size in pixels
FACE_MEMORY = 2.0   # seconds to keep the last face while a hand hides it
CLEAR_FACE = 0.7    # score of a real face; lamps and boxes on a shelf reach 0.65
BRIGHT = 110        # of 255; the hand model loses hands in pictures darker than this
log = logging.getLogger(__name__)


def _image(bgr):
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))


def neutral(bgr: np.ndarray) -> np.ndarray:
    """Cancel coloured light and lift a dark picture. The models barely see skin that looks teal, or a hand in the dark.
    Tracking only, never shown."""
    middle = np.median(bgr[::4, ::4].reshape(-1, 3), axis=0) + 1
    level = np.clip(BRIGHT, middle.mean(), 4 * middle.mean())
    table = np.clip(np.arange(256)[:, None] * level / middle, 0, 255).astype(np.uint8)
    return cv2.LUT(bgr, table.reshape(256, 1, 3))


def _face_detector(models: Path):
    return vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
        base_options=tasks.BaseOptions(model_asset_path=str(models / "face.tflite")), running_mode=vision.RunningMode.IMAGE,
        min_detection_confidence=0.4))


def _find_faces(detector, frame, lefts) -> list[Box]:
    """Everything that looks like a face in the squares that start at these places, each as high as the picture."""
    found, h = [], frame.shape[0]
    k = h / 540
    for left in lefts:
        square = neutral(cv2.resize(frame[:, left:left + h], (540, 540)))
        for d in detector.detect(_image(square)).detections:
            b = d.bounding_box
            found.append(Box(b.origin_x * k + left, b.origin_y * k, b.width * k, b.height * k, d.categories[0].score))
    return found


def clear_face_in(picture: np.ndarray, models: Path = MODELS) -> bool:
    h, w = picture.shape[:2]
    with _face_detector(models) as detector:
        return any(f.score >= CLEAR_FACE for f in _find_faces(detector, picture, [(w - h) * i // 2 for i in range(3)]))


class HandTracker:
    def __init__(self, models: Path = MODELS):
        options = lambda name: tasks.BaseOptions(model_asset_path=str(models / name))
        hands = lambda: vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=options("hand.task"), running_mode=vision.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=0.2, min_hand_presence_confidence=0.2, min_tracking_confidence=0.2))
        self._hands = hands(), hands()  # the second one sees the mirror image: often only one of them finds the hand
        self._faces = _face_detector(models)
        self._face, self._face_t, self._ms, self._third = None, 0.0, -1, 0
        self._mirror, self._posed_t = False, -1e9
        self.face_t = -1e9  # when a clear face was last in the picture

    def _find_face(self, frame, t):
        """Look around the face being followed, and in a different third of the picture each time for a clearer one."""
        h, w = frame.shape[:2]
        if self._face and t - self._face_t > FACE_MEMORY:
            self._face = None
        self._third = (self._third + 1) % 3
        lefts = [(w - h) * self._third // 2]
        if self._face:
            lefts.append(int(np.clip(self._face.centre[0] - h / 2, 0, w - h)))
        found = _find_faces(self._faces, frame, lefts)
        if any(f.score >= CLEAR_FACE for f in found):
            self.face_t = t
        face, old = pick_face(found, self._face, t - self._face_t), self._face
        if face:
            if old and np.linalg.norm(face.centre - old.centre) < old.w:
                face = Box(*(0.5 * a + 0.5 * b for a, b in zip(old, face)))
            self._face, self._face_t = face, t
        return self._face

    def _find_hands(self, crop, mirror):
        """The hands in this square picture, as 21x2 points from 0 to 1."""
        result = self._hands[mirror].detect_for_video(_image(crop[:, ::-1] if mirror else crop), self._ms)
        return [np.array([[1 - p.x if mirror else p.x, p.y] for p in hand]) for hand in result.hand_landmarks]

    def pose(self, frame: np.ndarray, t: float) -> bool:
        face = self._find_face(frame, t)
        if face is None:
            return False
        h, w = frame.shape[:2]
        r = int(min(max(face.w, face.h) * CROP, h))
        cx, cy = face.centre
        x0, y0 = int(cx - r), int(cy - r * 0.75)
        xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + 2 * r, w), min(y0 + 2 * r, h)
        if xb <= xa or yb <= ya:
            return False
        k = CROP_SIZE / (2 * r)
        seen = neutral(cv2.resize(frame[ya:yb, xa:xb], None, fx=k, fy=k, interpolation=cv2.INTER_AREA))
        crop = np.zeros((CROP_SIZE, CROP_SIZE, 3), np.uint8)  # black where the crop reaches outside the picture
        inside = crop[int((ya - y0) * k):, int((xa - x0) * k):][:seen.shape[0], :seen.shape[1]]
        inside[:] = seen[:inside.shape[0], :inside.shape[1]]
        self._ms = max(self._ms + 1, int(t * 1000))  # MediaPipe needs strictly increasing times
        for _ in range(2 if t - self._posed_t <= DROPOUT else 1):  # during a hold, one miss is not enough to say no
            if any(is_pose(hand * 2 * r + (x0, y0), face) for hand in self._find_hands(crop, self._mirror)):
                self._posed_t = t
                return True
            self._mirror = not self._mirror
        return False

    def close(self):
        for part in (*self._hands, self._faces):
            part.close()


class HandWatcher:
    def __init__(self, on_event, tracker=None, hold: float = 0.4):
        self._on_event, self._tracker, self._detector = on_event, tracker or HandTracker(), HoldDetector(hold)
        self._newest, self._wake, self._closing, self.healthy = None, threading.Condition(), False, True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, frame: np.ndarray, t: float):
        with self._wake:
            self._newest = (frame, t)
            self._wake.notify()

    def sees_face(self, t: float) -> bool:
        """Is anyone looking at the camera, as far as is known? Yes if tracking has failed: then nothing is known."""
        return not self.healthy or t - self._tracker.face_t < 1

    def _run(self):
        while True:
            with self._wake:
                self._wake.wait_for(lambda: self._newest or self._closing)
                if self._closing:
                    return
                (frame, t), self._newest = self._newest, None
            try:
                event = self._detector.update(self._tracker.pose(frame, t), t)
                self.healthy = True
            except Exception:
                if self.healthy:
                    log.exception("Gesture tracking failed; the hotkey still works")
                self.healthy = False
                continue
            if event:
                self._on_event(event)

    def close(self):
        with self._wake:
            self._closing = True
            self._wake.notify()
        self._thread.join(timeout=2)
        self._tracker.close()
