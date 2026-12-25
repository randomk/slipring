"""Virtual microphone and effect player for macOS.

BlackHole is the loopback device. Slipring reads the real microphone, mixes in the vanish and arrive
sounds, and writes the result to BlackHole. Google Meet then selects BlackHole as its microphone.
Unlike the Linux PipeWire path, this mixer lives in this process: quitting Slipring takes the virtual
mic with it.
"""
import logging
import queue
import threading
from typing import NamedTuple

import numpy as np

from .sounds import RATE

BUS = "BlackHole"
MIC = "BlackHole 2ch"
BLOCK = RATE // 100
BLACKHOLE = "blackhole"
log = logging.getLogger(__name__)

LOST = "The call cannot hear you: the voice link is down. Pick your real mic in the call, or restart Slipring."

_active = None  # the VirtualMic currently feeding BlackHole, so Player can mix effects into the call


class MicMissing(RuntimeError):
    pass


class MicState(NamedTuple):
    muted: bool
    lost: bool     # the call cannot hear the user at all
    problem: str   # for the user; empty when all is well


class Mixer:
    """Sums whatever is playing into 10 ms blocks."""

    def __init__(self):
        self._voices, self._lock = {}, threading.Lock()

    def add(self, key, samples):
        with self._lock:
            self._voices[key] = samples

    def remove(self, key):
        with self._lock:
            self._voices.pop(key, None)

    def next_block(self) -> np.ndarray:
        block = np.zeros(BLOCK, np.float32)
        with self._lock:
            for key, samples in list(self._voices.items()):
                head = samples[:BLOCK]
                block[:len(head)] += head
                if len(samples) > BLOCK:
                    self._voices[key] = samples[BLOCK:]
                else:
                    del self._voices[key]
        return np.clip(block, -1, 1)


def _sd():
    try:
        import sounddevice as sd
    except ImportError as e:
        raise MicMissing("sounddevice is missing. From this folder run: uv sync") from e
    return sd


def devices():
    """PortAudio devices as a list of dicts. Empty if the sound system cannot be asked."""
    try:
        return list(_sd().query_devices())
    except Exception:
        return []


def find_device(needles, *, inputs=False, outputs=False, devices_=None) -> int | None:
    """First device whose name contains one of the needles, ignoring case."""
    rows = devices() if devices_ is None else devices_
    wanted = [n.lower() for n in needles]
    for index, device in enumerate(rows):
        name = str(device.get("name", "")).lower()
        if not any(n in name for n in wanted):
            continue
        if inputs and int(device.get("max_input_channels") or 0) < 1:
            continue
        if outputs and int(device.get("max_output_channels") or 0) < 1:
            continue
        return index
    return None


def find_blackhole(devices_=None) -> int:
    index = find_device((BLACKHOLE,), outputs=True, devices_=devices_)
    if index is None:
        raise MicMissing("BlackHole is missing. Install it with: brew install blackhole-2ch  "
                         "then restart the Mac. See docs/setup-macos.md.")
    return index


def find_input(name: str, devices_=None) -> int | None:
    """A named microphone, or None for the computer's default input."""
    if not name:
        return None
    index = find_device((name,), inputs=True, devices_=devices_)
    if index is None:
        raise MicMissing(f"Microphone not found: {name}. Plug it in, or set `mic` in the config. "
                         "Run: uv run python tools/list_devices.py")
    lowered = name.lower()
    if BLACKHOLE in lowered or lowered in (MIC.lower(), BUS.lower()):
        raise MicMissing("The virtual mic cannot be its own source. Leave `mic` empty, or name a real microphone.")
    return index


def _channels(sd, device, kind: str) -> int:
    info = sd.query_devices(device, kind)
    key = "max_input_channels" if kind == "input" else "max_output_channels"
    return 2 if int(info.get(key) or 1) >= 2 else 1


def _mono(block: np.ndarray) -> np.ndarray:
    data = np.asarray(block, np.float32)
    if data.ndim == 2:
        data = data.mean(axis=1)
    if len(data) < BLOCK:
        data = np.pad(data, (0, BLOCK - len(data)))
    return data[:BLOCK]


def _stereo(mono: np.ndarray, channels: int) -> np.ndarray:
    if channels == 1:
        return mono.reshape(-1, 1)
    return np.column_stack((mono, mono))


class VirtualMic:
    def __init__(self, source: str = ""):
        """source is a CoreAudio device name. Empty means the computer's default microphone."""
        self.source = source
        self._muted = False
        self._effects = Mixer()
        self._voice = queue.Queue(maxsize=8)
        self._streams = []
        self._in_name = source or "the default microphone"
        self._lost = True

    def add_effect(self, key, samples):
        self._effects.add(key, samples)

    def remove_effect(self, key):
        self._effects.remove(key)

    def up(self):
        global _active
        sd = _sd()
        blackhole = find_blackhole()
        mic = find_input(self.source)
        try:
            info = sd.query_devices(mic if mic is not None else sd.default.device[0], "input")
            self._in_name = info["name"]
        except Exception as e:
            raise MicMissing(f"No default microphone found. Set `mic` in the config. ({e})") from e
        if BLACKHOLE in self._in_name.lower():
            raise MicMissing("The default microphone is BlackHole. Choose the MacBook microphone in "
                             "System Settings → Sound → Input, or set `mic` in the config.")
        in_ch, out_ch = _channels(sd, mic, "input"), _channels(sd, blackhole, "output")

        def heard(indata, frames, time, status):
            try:
                self._voice.put_nowait(_mono(indata))
            except queue.Full:
                try:
                    self._voice.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._voice.put_nowait(_mono(indata))
                except queue.Full:
                    pass

        def speak(outdata, frames, time, status):
            try:
                voice = self._voice.get_nowait()
            except queue.Empty:
                voice = np.zeros(BLOCK, np.float32)
            if self._muted:
                voice = np.zeros(BLOCK, np.float32)
            mixed = np.clip(voice + self._effects.next_block(), -1, 1)
            if len(mixed) < frames:
                mixed = np.pad(mixed, (0, frames - len(mixed)))
            outdata[:] = _stereo(mixed[:frames], out_ch)

        try:
            capture = sd.InputStream(device=mic, channels=in_ch, samplerate=RATE, blocksize=BLOCK,
                                     dtype="float32", callback=heard)
            playback = sd.OutputStream(device=blackhole, channels=out_ch, samplerate=RATE, blocksize=BLOCK,
                                       dtype="float32", callback=speak)
            capture.start()
            playback.start()
        except Exception as e:
            self.down()
            raise MicMissing(f"The sound system did not answer: {e}. Grant Microphone access in "
                             "System Settings → Privacy & Security → Microphone.") from e
        self._streams = [capture, playback]
        self._lost = False
        _active = self

    def down(self):
        global _active
        for stream in self._streams:
            try:
                stream.stop()
                stream.close()
            except Exception:
                log.exception("Closing a sound stream failed")
        self._streams, self._lost = [], True
        if _active is self:
            _active = None

    def state(self) -> MicState:
        if self._lost or not self._streams or any(not getattr(s, "active", True) for s in self._streams):
            return MicState(self._muted, True, LOST)
        problem = ""
        try:
            sd = _sd()
            output = sd.query_devices(sd.default.device[1], "output")["name"]
            if BLACKHOLE in str(output).lower():
                problem = "The speakers are set to BlackHole. Set the speaker to your headphones."
        except Exception:
            return MicState(self._muted, True, LOST)
        return MicState(self._muted, False, problem)

    def mute_voice(self, muted: bool):
        if self._lost:
            raise RuntimeError("The voice link is not running, so it cannot be muted.")
        self._muted = bool(muted)


class _Output:
    """Plays effect blocks to one CoreAudio device."""

    def __init__(self, device):
        self.mixer = Mixer()
        self._alive = False
        sd = _sd()
        channels = _channels(sd, device, "output")

        def play(outdata, frames, time, status):
            block = self.mixer.next_block()
            if len(block) < frames:
                block = np.pad(block, (0, frames - len(block)))
            outdata[:] = _stereo(block[:frames], channels)

        self._stream = sd.OutputStream(device=device, channels=channels, samplerate=RATE, blocksize=BLOCK,
                                       dtype="float32", callback=play)
        self._stream.start()
        self._alive = True

    @property
    def alive(self) -> bool:
        return self._alive and getattr(self._stream, "active", True)

    def close(self):
        self._alive = False
        try:
            self._stream.stop()
            self._stream.close()
        except Exception:
            pass


class Player:
    """Plays effects into the call (through the virtual mic) and into the headphones."""

    def __init__(self, targets=(BUS, None)):
        self._ids = iter(range(1, 1 << 30))
        self._local = _Output(None) if None in targets or not targets else None
        self._to_call = BUS in targets or MIC in targets or any(
            isinstance(t, str) and BLACKHOLE in t.lower() for t in targets)

    @property
    def healthy(self) -> bool:
        return self._local is None or self._local.alive

    def play(self, samples: np.ndarray, local: bool = False) -> int:
        """Start a sound. local keeps it out of the call."""
        key = next(self._ids)
        samples = np.asarray(samples, np.float32)
        if self._local:
            self._local.mixer.add(key, samples)
        if not local and self._to_call and _active is not None:
            _active.add_effect(key, samples.copy())
        return key

    def stop(self, key: int):
        if self._local:
            self._local.mixer.remove(key)
        if _active is not None:
            _active.remove_effect(key)

    def close(self):
        if self._local:
            self._local.close()
