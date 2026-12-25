"""Runs everything: 30 pictures a second out, whatever the camera, the outline or the gesture tracking do.

run() must be called on the thread that created the Blink. Outline tracking, the light match and the room photo
happen on a second thread, gesture tracking on a third.
"""
import collections
import logging
import queue
import threading
import time

import numpy as np

from . import sounds
from .audio import MicState
from .blink import H, W
from .gesture import Event
from .imagine import NoRoom
from .room import PERSON, ChangeWatch, RoomCapture, RoomMatch
from .state import Kind, Machine, Shot, State

FPS = 30
OUTLINE_FRESH = 0.15  # seconds; an older outline would not fit the body, so fade instead
MATCH_EVERY, WATCH_EVERY = 0.2, 0.5
MIC_EVERY = 2.0
SETTLED = 1.5         # seconds in which the gesture cannot undo the hotkey, or the other way round
HINT_AFTER, HINT_EVERY = 12.0, 10.0  # seconds of waiting for an empty room before saying what is in the way
NOTICE = 8.0          # seconds a message stays on the label
SITTINGS = 5          # pictures of the seated user from which the empty room is made, 0.2 s apart
SEATED_SHARE, SEATED_FOR = 0.03, 1.0
CARD = (46, 38, 32)
log = logging.getLogger(__name__)


class Clock:
    now = staticmethod(time.monotonic)


class Engine:
    def __init__(self, camera, matte, watcher, blink, player, sink, clock=Clock(), *, mic=None, hold: float = 0.4,
                 vanish=None, arrive=None, say=print, imagine=None):
        """watcher is called with the function that receives gesture events, and returns the running watcher.

        imagine makes the empty room from pictures of the seated user and their outlines. Without it the user has to step out.
        """
        self._camera, self._matte, self._blink, self._player, self._sink = camera, matte, blink, player, sink
        self._clock, self._mic, self._say = clock, mic, say
        self._sounds = {"vanish": sounds.vanish() if vanish is None else vanish,
                        "arrive": sounds.arrive() if arrive is None else arrive,
                        "hum": sounds.hum(hold), "ready": sounds.ready()}
        self._machine, self._lock = Machine(), threading.Lock()
        self._card = np.full((H, W, 3), CARD, np.uint8)
        self._photo = None                 # the matched room; None until the start is finished
        self._match, self._changed, self._watch = None, False, ChangeWatch()
        self._pair = (None, None, -1e9)    # a frame, its own outline, and when it was taken
        self._visible, self._seated_since, self._locked = True, None, False
        self._capture, self._give_up, self._hint_at = None, float("inf"), float("inf")
        self._imagine, self._sittings, self._made = imagine, None, queue.SimpleQueue()
        self._making = False               # from asking for an empty room until it is there, or is not going to be
        self._matched = self._watched = -1e9
        self._hum = None
        self._sent_t, self._effect_failed = -1e9, False
        self._mic_state = mic.state() if mic else MicState(False, False, "")
        self._toggled_by, self._toggled_at = None, -1e9
        self._notice, self._notice_until = "", -1e9
        self._todo, self._wake, self._stopping = None, threading.Condition(), threading.Event()
        self._sends = collections.deque(maxlen=FPS * 3)
        self.sent = self.late = 0
        self.delays = collections.deque(maxlen=FPS * 60)  # seconds from camera to output, while visible
        self._watcher = watcher(self.on_gesture)
        self._say("Sit in your normal spot and look at the screen.")

    @property
    def draws_room(self) -> bool:
        return self._imagine is not None

    # Controls: safe from any thread

    def toggle(self, by: str = "hotkey") -> bool:
        """Vanish or appear. False if that is not possible right now.

        Someone who presses the hotkey because the gesture seems slow means one toggle, not two.
        """
        with self._lock:
            now = self._clock.now()
            if self._photo is None or (by != self._toggled_by and now - self._toggled_at < SETTLED):
                return False
            fresh = now - self._pair[2] < OUTLINE_FRESH
            accepted = self._machine.toggle(self._matte.healthy and fresh, self._camera.ok)
            if accepted:
                self._toggled_by, self._toggled_at = by, now
                self._notice_until = -1e9  # whatever it said, the user has moved on
            return accepted

    def retake(self, patience: float = 0.0) -> bool:
        """Take a new room photo. Refused while someone is visible, unless given seconds to wait for them to leave."""
        if self._photo is None or not self._matte.healthy or self._making or (self._visible and not patience):
            return False
        if self._imagine:
            self._draw_room()
            return True
        self._give_up = self._clock.now() + (patience or 5)
        self._hint_at = self._clock.now() + HINT_AFTER
        self._capture = RoomCapture()
        self._tell("Step out of the picture for a new room photo. Wait for the beep.", max(patience, NOTICE))
        return True

    def mute(self, muted: bool):
        """Mute the voice in the call. The effects are still heard."""
        self._mic.mute_voice(muted)
        self._mic_state = self._mic_state._replace(muted=muted)

    def check_mic(self):
        self._mic_state = self._mic.state()

    def _tell(self, text: str, seconds: float = NOTICE):
        """Say something in the terminal and on the label."""
        self._notice, self._notice_until = text, self._clock.now() + seconds
        self._say(text)

    def status(self) -> dict:
        mic, warnings = self._mic_state, []
        if self._clock.now() < self._notice_until:
            warnings.append(self._notice)
        if mic.problem:
            warnings.append(mic.problem)
        if not self._player.healthy:
            warnings.append("The sound effects have stopped. Restart Slipring to get them back.")
        if not self._camera.ok:
            warnings.append("Camera stopped. Trying again every second.")
        if not self._watcher.healthy:
            warnings.append("Gesture tracking failed. Use the hotkey.")
        if not self._matte.healthy:
            warnings.append("Outline tracking failed. Fading instead of blinking.")
        if self._effect_failed:
            warnings.append("The effect failed. Cutting straight to the room.")
        if self._changed:
            warnings.append("The room has changed since the photo. Retake it.")
        holding = self._hum is not None and self._camera.ok and self._watcher.healthy
        times = self._sends
        fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0.0
        return {"state": "STARTING" if self._photo is None else self._machine.state.name, "mic_muted": mic.muted,
                "mic_lost": mic.lost, "holding": holding, "warnings": warnings, "fps": round(fps, 1)}

    def on_gesture(self, event: Event):
        if self._photo is None:
            if event is Event.FIRE:  # silence would look like a gesture that does not work
                self._tell("Gesture seen, but there is no photo of the empty room yet. " +
                           ("Step out of the picture and wait for the beep." if self._capture else "Stay a little longer."))
            return
        if self._hum is not None:
            self._player.stop(self._hum)
            self._hum = None
        if event is Event.HOLD_START:
            self._hum = self._player.play(self._sounds["hum"])
        elif event is Event.FIRE:
            self.toggle(by="gesture")

    # Output thread

    def step(self) -> np.ndarray:
        """The next output picture."""
        newest = self._camera.latest()
        if newest and newest[1] > self._sent_t:
            self._sent_t = newest[1]
            self._watcher.submit(*newest)
            with self._wake:
                self._todo = newest
                self._wake.notify()
        if self._capture and self._photo is not None and self._clock.now() > self._give_up:
            self._capture = None
            self._tell("No new photo: the picture was never empty and still. Keeping the old one.")
        with self._lock:
            photo = self._photo
            if photo is None:
                return self._card
            leaving = self._machine.state is State.VANISHING
            shot = self._machine.tick()
        if shot in (Shot(Kind.BLINK, 1), Shot(Kind.FADE, 2)):
            self._player.play(self._sounds["vanish" if leaving else "arrive"])
        live = person = None
        if shot.kind is Kind.BLINK:
            live, person, _ = self._pair   # the outline must belong to the very frame it is drawn on
        elif shot.needs_live:
            live = newest[0]
            self.delays.append(self._clock.now() - newest[1])
        try:
            return self._blink.render(shot, photo, live if shot.needs_live else None, person)
        except Exception:
            if not self._effect_failed:
                log.exception("Drawing the effect failed")
            self._effect_failed = True
            return photo  # never the camera: it may be the wrong moment to be seen

    def run(self):
        """Send pictures until stop()."""
        worker = threading.Thread(target=self._work, daemon=True)
        worker.start()
        if self._mic:
            threading.Thread(target=self._listen, daemon=True).start()
        due = self._clock.now()
        try:
            while not self._stopping.is_set():
                self._sink.send(self.step())
                now = self._clock.now()
                self._sends.append(now)
                self.sent += 1
                due += 1 / FPS
                if now > due:
                    self.late += 1
                    due = max(due, now - 1 / FPS)  # catch up by one picture at most, never in a burst
                self._stopping.wait(max(0, due - now))
        finally:
            self.stop()
            worker.join(timeout=3)
            self._watcher.close()

    def stop(self):
        self._stopping.set()
        with self._wake:
            self._wake.notify()

    def _listen(self):
        while not self._stopping.wait(MIC_EVERY):
            self.check_mic()

    # Tracking thread

    def _work(self):
        while True:
            with self._wake:
                self._wake.wait_for(lambda: self._todo or self._stopping.is_set())
                if self._stopping.is_set():
                    return
                (frame, t), self._todo = self._todo, None
            try:
                self.track(frame, t)
            except Exception:
                if self._stopping.is_set():
                    return
                log.exception("Tracking a picture failed")

    def track(self, frame: np.ndarray, t: float):
        """Everything that needs the outline of this frame."""
        person = self._matte.update(frame)
        if not self._matte.healthy:  # an empty outline would mean "nobody here", which is not known
            self._visible, self._seated_since = True, None
            return
        self._pair = (frame, person, t)
        share = float((person > 0.5).mean())
        self._visible = share > PERSON
        if not self._made.empty():
            self._take_made(self._made.get())
        if not self._locked:
            self._settle(person, share, t)
        elif self._sittings is not None:
            self._sit(frame, person, share, t)
        elif capture := self._capture:  # the output thread may give up on it at any moment
            self._try_photo(capture, frame, person, t)
        if self._match and t - self._matched >= MATCH_EVERY:
            self._matched = t
            self._match.update(frame, person, t)
            self._photo = self._match.photo()
        if self._match and t - self._watched >= WATCH_EVERY:
            self._watched = t
            self._changed = self._watch.update(frame, self._photo, person, t)

    def _settle(self, person, share, t):
        """Wait for someone to sit down, then lock the camera on them."""
        if share < SEATED_SHARE:
            self._seated_since = None
            return
        self._seated_since = self._seated_since or t
        if t - self._seated_since < SEATED_FOR:
            return
        if self._camera.lockable:
            self._say("Settling the camera, about 25 seconds. Stay seated and keep still.")
        rows = np.flatnonzero((person > 0.5).any(1))
        top = 2 * int(rows[0])
        columns = np.flatnonzero((person[rows[0]:rows[0] + 90] > 0.5).any(0))  # the head
        if self._camera.lock((2 * int(columns.mean()) - 140, top + 60, 280, 300)) is False:
            self._say("This camera's settings cannot be locked, so the room may change brightness a little when you vanish.")
        self._locked = True
        if self._imagine:
            self._draw_room()
        else:
            self._wait_for_room("Now step")

    def _wait_for_room(self, start: str):
        self._hint_at = self._clock.now() + HINT_AFTER
        self._capture = RoomCapture()
        self._tell(f"{start} out of the picture and put the chair back. Wait for the beep.", HINT_AFTER)

    def _draw_room(self):
        self._sittings, self._making = [], True
        self._tell("Making the empty room with AI, about 20 seconds. Stay in the picture.", 60)

    def _sit(self, frame, person, share, t):
        """Collect the pictures for the empty room, then have it made on a thread of its own."""
        if share < SEATED_SHARE or (self._sittings and t - self._sittings[-1][2] < 0.2 - 1e-6):
            return
        self._sittings.append((frame.copy(), person, t))
        if len(self._sittings) == SITTINGS:
            pictures, outlines, _ = zip(*self._sittings)
            self._sittings = None
            threading.Thread(target=self._make, args=(list(pictures), list(outlines)), daemon=True).start()

    def _make(self, pictures, outlines):
        try:
            self._made.put(self._imagine(pictures, outlines))
        except NoRoom as e:
            self._made.put(str(e))
        except Exception:
            log.exception("Making the empty room failed")
            self._made.put("The empty room could not be made.")

    def _take_made(self, made):
        """The finished room, or the reason why there is none."""
        self._making = False
        if not isinstance(made, str):
            self._take_photo(made, "The empty room is ready.")
        elif self._photo is None:
            self._wait_for_room(f"{made} Please step")
        else:
            self._tell(f"{made} Keeping the old room.")

    def _try_photo(self, capture, frame, person, t):
        photo = capture.update(frame, person, t, self._watcher.sees_face(t))
        if photo is None:
            if capture.blocked and self._clock.now() >= self._hint_at:
                self._hint_at = self._clock.now() + HINT_EVERY
                self._tell(f"No room photo yet. {capture.blocked}")
            return
        self._take_photo(photo, "Room photo taken.")

    def _take_photo(self, photo, said: str):
        first = self._photo is None
        self._capture, self._match, self._watch, self._changed = None, RoomMatch(photo), ChangeWatch(), False
        self._matched = -1e9
        self._photo = photo
        self._player.play(self._sounds["ready"], local=True)
        if first:
            self._tell(f"{said} You are INVISIBLE and your mic is {'MUTED' if self._mic_state.muted else 'LIVE'}. "
                       "To appear, hold two fingers together at your forehead.")
        else:
            self._tell("New room photo taken.")
