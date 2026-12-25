"""Makes the photo of the empty room with an image model on OpenRouter, so that nobody has to leave the picture.

The user is cut out, with a wide margin, before a picture is sent. What was behind them is invented by the model, and only
that part of its answer is used: everything else in the photo is the real room.
"""
import base64
import http.client
import json
import os
import subprocess
import urllib.error
import urllib.request

import cv2
import numpy as np

from .config import ROOM_MODEL as MODEL  # the most natural room in our test, at a provider that keeps nothing
from .host import DARWIN
from .room import _median5

URL = "https://openrouter.ai/api/v1/images"
KEYCHAIN = "slipring-openrouter"
SAVE_KEY = f'security add-generic-password -U -a "$USER" -s {KEYCHAIN} -w'
W, H = 1920, 1080
CUT = 48         # pixels around the outline that are never sent: hair and moving fingers reach past it
BLEND = 24       # the outer part of that margin, in which the answer fades into the real picture
GAIN = (0.8, 1.25)
OTHER_ROOM = 25  # average difference, of 255, beside the person at which the answer is not this room
PATIENCE = 120   # seconds
PROMPT = ("A photo from a webcam of a room with nobody in it. The smooth, blurred area in the middle is missing: replace it with "
          "what would be behind it. Continue the walls, windows, furniture and desk around it, with an empty chair if one "
          "belongs there. No person, no body part, no silhouette, no mannequin, no text. Match the light, colours, focus and "
          "grain of the rest of the photo, and leave the rest exactly as it is.")


class NoRoom(RuntimeError):
    """There is no photo of the empty room. The message says why, for the user."""


def api_key() -> str:
    """From OPENROUTER_API_KEY, or the Mac's keychain. Never from the settings file, and never shown."""
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key and DARWIN:
        key = subprocess.run(["security", "find-generic-password", "-s", KEYCHAIN, "-w"], capture_output=True, text=True).stdout
    if not key.strip():
        raise NoRoom("There is no OpenRouter key. " + (f"Save one with: {SAVE_KEY}" if DARWIN else "Set OPENROUTER_API_KEY."))
    return key.strip()


def distance(outlines: list[np.ndarray]) -> np.ndarray:
    """How far every pixel of a 1080p picture is from the person, wherever they were in these outlines."""
    body = cv2.resize(np.max(outlines, axis=0), (W, H), interpolation=cv2.INTER_LINEAR) > 0.05
    if not body.any():
        raise NoRoom("Nobody was found in the picture.")
    return cv2.distanceTransform((~body).astype(np.uint8), cv2.DIST_L2, 5)


def cut_out(picture: np.ndarray, away: np.ndarray) -> np.ndarray:
    """The picture with the person replaced by a smooth fill, made only of what is around them."""
    small, hole = (W // 8, H // 8), away <= CUT
    gap = cv2.dilate(cv2.resize(hole.astype(np.uint8), small, interpolation=cv2.INTER_AREA), np.ones((3, 3), np.uint8))
    around = cv2.resize(np.where(hole[..., None], 0, picture).astype(np.uint8), small, interpolation=cv2.INTER_AREA)
    fill = cv2.GaussianBlur(cv2.inpaint(around, gap, 5, cv2.INPAINT_TELEA), (0, 0), 3)
    return np.where(hole[..., None], cv2.resize(fill, (W, H), interpolation=cv2.INTER_CUBIC), picture)


def _data(picture, kind="jpeg") -> str:
    done, coded = cv2.imencode(f".{kind}", picture, [cv2.IMWRITE_JPEG_QUALITY, 95] if kind == "jpeg" else [])
    return f"data:image/{kind};base64,{base64.b64encode(coded).decode()}"


def ask(picture: np.ndarray, away: np.ndarray, key: str, model: str = MODEL, url: str = URL) -> tuple[np.ndarray, float]:
    """The model's answer, and what it cost in dollars. Sends nothing but the picture, the hole and the prompt."""
    provider = {"data_collection": "deny"} | ({"zdr": True} if model.startswith("google/") else {})  # not trained on, not kept
    body = {"model": model, "prompt": PROMPT, "aspect_ratio": "16:9", "resolution": "2K", "provider": provider,
            "input_references": [{"type": "image_url", "image_url": {"url": _data(picture)}}]}
    if model.startswith("black-forest-labs/flux-3-1"):  # white may change, black stays the same to the pixel
        body |= {"quality": "high", "output_format": "png"}
        provider["options"] = {"black-forest-labs": {"mask": _data((away <= CUT).astype(np.uint8) * 255, "png")}}
    request = urllib.request.Request(url, json.dumps(body).encode(), {
        "Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "python"})
    try:
        with urllib.request.urlopen(request, timeout=PATIENCE) as reply:
            answer = json.load(reply)
        coded = answer["data"][0]["b64_json"]
        drawn = cv2.imdecode(np.frombuffer(base64.b64decode(coded.split(",")[-1]), np.uint8), cv2.IMREAD_COLOR)
        cost = float((answer.get("usage") or {}).get("cost") or 0)
    except urllib.error.HTTPError as e:
        try:
            why = json.load(e)["error"]["message"]
        except (ValueError, KeyError, TypeError):
            why = e.reason
        known = {401: "OpenRouter did not accept the key.", 402: "There is not enough credit on OpenRouter."}
        raise NoRoom(known.get(e.code, f"OpenRouter answered {e.code}: {str(why)[:160]}")) from None
    except (OSError, http.client.HTTPException) as e:
        raise NoRoom(f"OpenRouter could not be reached: {getattr(e, 'reason', None) or e}") from None
    except (ValueError, KeyError, IndexError, TypeError):
        raise NoRoom("OpenRouter's answer had no picture in it.") from None
    if drawn is None:
        raise NoRoom("OpenRouter's answer was not a picture that can be read.")
    return drawn, cost


def fit(answer: np.ndarray, picture: np.ndarray, away: np.ndarray) -> np.ndarray:
    """The real picture, with the answer only where the person was.

    Some models redraw everything, a little moved and in slightly other colours. The real room beside the person shows by how much.
    """
    answer = cv2.resize(answer, (W, H), interpolation=cv2.INTER_AREA)
    small = (W // 4, H // 4)
    grey = lambda p: cv2.GaussianBlur(cv2.cvtColor(cv2.resize(p, small, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY), (0, 0), 1.5)
    beside = cv2.resize((away > CUT).astype(np.uint8) * 255, small, interpolation=cv2.INTER_NEAREST)
    off = lambda p: float(cv2.absdiff(grey(p), grey(picture))[beside > 0].mean())
    try:
        steps = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5)
        _, move = cv2.findTransformECC(grey(picture), grey(answer), np.eye(2, 3, dtype=np.float32), cv2.MOTION_AFFINE, steps, beside, 1)
        move[:, 2] *= 4
        moved = cv2.warpAffine(answer, move, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        answer = moved if off(moved) < 0.9 * off(answer) else answer
    except cv2.error:
        pass  # nothing to hold on to, such as a bare wall
    near = (away > CUT) & (away < 4 * CUT)
    if near.sum() > 500:
        gain = np.median(picture[near].astype(np.float32) + 1, axis=0) / np.median(answer[near].astype(np.float32) + 1, axis=0)
        answer = np.clip(answer * np.clip(gain, *GAIN), 0, 255)
    if off(answer.astype(np.uint8)) > OTHER_ROOM:
        raise NoRoom("The model drew a different room.")
    share = np.clip((CUT - away) / BLEND, 0, 1)[..., None]  # all of the answer until well past the outline
    return (answer * share + picture * (1 - share) + 0.5).astype(np.uint8)


class Imagine:
    """Turns pictures of the seated user into a photo of the empty room. Takes some 20 seconds: call it on its own thread."""
    def __init__(self, model: str = MODEL, someone=lambda photo: False, key=api_key, ask=ask):
        """someone says whether there is a person in a picture: a hole shaped like one may tempt a model to draw one."""
        self._model, self._someone, self._key, self._ask = model, someone, key, ask
        self.cost = 0.0  # dollars, so far

    def __call__(self, pictures: list[np.ndarray], outlines: list[np.ndarray]) -> np.ndarray:
        key, away = self._key(), distance(outlines)
        real = _median5(pictures) if len(pictures) == 5 else pictures[-1]
        sent = cut_out(real, away)
        for _ in range(2):
            answer, cost = self._ask(sent, away, key, self._model)
            self.cost += cost
            photo = fit(answer, real, away)
            if not self._someone(np.where((away <= CUT)[..., None], photo, 0).astype(np.uint8)):  # a portrait on the wall is fine
                return photo
        raise NoRoom("The model kept drawing a person in the room.")
