"""Settings and sound files in ~/.config/slipring.   python -m slipring.config creates them."""
import subprocess
import tomllib
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import sounds
from .host import DARWIN, config_home, default_camera

HOME = config_home()
CORNERS = ("top-left", "top-right", "bottom-left", "bottom-right")
LONGEST = 5  # seconds of a sound file that are used
_CAMERA_HELP = ("# Camera index from `uv run python tools/list_devices.py`. 0 is usually the built-in FaceTime camera."
                if DARWIN else
                "# Camera device path.")
_MIC_HELP = ("# Your microphone: a name from `uv run python tools/list_devices.py`. Empty means the computer's default one."
             if DARWIN else
             "# Your microphone: a name from `pactl list short sources`. Empty means the computer's default one.")
_MONITOR_HELP = ('# Which screen shows it: "all" uses the main display on a Mac'
                 if DARWIN else
                 '# Which screen shows it: "all", or one name from `hyprctl monitors`, such as the one you never share')
DEFAULT = f'''# Slipring settings. Restart Slipring after a change.

# Sounds: mp3, wav, ogg, flac or m4a. Replace the files, or point to others here.
# Use sounds you have the rights to: your audience hears them.
vanish_sound = "sounds/vanish.wav"
arrive_sound = "sounds/arrive.wav"

# Seconds to hold the gesture, 0.4 to 0.8. Raise it if it ever fires by accident.
hold = 0.4

# Where the INVISIBLE label sits: {", ".join(CORNERS)}
indicator_corner = "top-right"
{_MONITOR_HELP}
indicator_monitor = "all"

{_CAMERA_HELP}
camera = "{default_camera()}"
{_MIC_HELP}
mic = ""
'''


class ConfigError(ValueError):
    pass


class SetupError(RuntimeError):
    """Something on this machine is missing or broken. The message says what to do."""


@dataclass
class Config:
    vanish: np.ndarray
    arrive: np.ndarray
    hold: float = 0.4
    indicator_corner: str = "top-right"
    indicator_monitor: str = "all"
    camera: str = default_camera()
    mic: str = ""


def _sound(key: str, path: Path) -> np.ndarray:
    """Any audio file as a mono effect: starting at once, at the usual loudness, not too long."""
    if not path.is_file():
        raise ConfigError(f"{key}: there is no file {path}")
    done = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(sounds.RATE), "-f", "f32le", "-"],
                          capture_output=True)
    samples = np.frombuffer(done.stdout[:len(done.stdout) // 4 * 4], np.float32)
    if done.returncode or not len(samples):
        raise ConfigError(f"{key}: {path} is not a sound file that can be read")
    peak = np.abs(samples).max()
    if peak < 0.001:
        raise ConfigError(f"{key}: {path} is silent")
    start = int(np.argmax(np.abs(samples) > 0.01 * peak))
    samples = samples[start if start > sounds.RATE // 50 else 0:] / peak * sounds.EFFECT_PEAK
    if len(samples) > LONGEST * sounds.RATE:
        samples = samples[:LONGEST * sounds.RATE]
        fade = sounds.RATE // 2
        samples[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    return samples.astype(np.float32)


def create(home: Path = HOME):
    """Write the default settings and sound files. Existing files are left alone."""
    (home / "sounds").mkdir(parents=True, exist_ok=True)
    if not (home / "config.toml").exists():
        (home / "config.toml").write_text(DEFAULT)
    for name, make in (("vanish", sounds.vanish), ("arrive", sounds.arrive)):
        path = home / "sounds" / f"{name}.wav"
        if not path.exists():
            with wave.open(str(path), "wb") as w:
                w.setnchannels(1), w.setsampwidth(2), w.setframerate(sounds.RATE)
                w.writeframes((make() * 32767).round().astype("<i2").tobytes())


def load(home: Path = HOME) -> Config:
    path, given = home / "config.toml", {}
    if path.exists():
        try:
            given = tomllib.loads(path.read_text())
        except (tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
            raise ConfigError(f"{path} cannot be read: {e}") from None
    known = ("vanish_sound", "arrive_sound", "hold", "indicator_corner", "indicator_monitor", "camera", "mic")
    for key, value in given.items():
        if key not in known:
            raise ConfigError(f"{key}: unknown setting. Known: {', '.join(known)}")
        if key == "hold":
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.4 <= value <= 0.8:
                raise ConfigError(f"hold: must be a number from 0.4 to 0.8, not {value!r}")
        elif not isinstance(value, str):
            raise ConfigError(f"{key}: must be text in quotes, not {value!r}")
    if given.get("indicator_corner", CORNERS[0]) not in CORNERS:
        raise ConfigError(f"indicator_corner: must be one of {', '.join(CORNERS)}")
    effects = {}
    for name, make in (("vanish", sounds.vanish), ("arrive", sounds.arrive)):
        file = given.pop(f"{name}_sound", None)
        effects[name] = _sound(f"{name}_sound", home / Path(file).expanduser()) if file else make()
    return Config(**effects, **given)


if __name__ == "__main__":
    create()
    load()
    print(f"Settings: {HOME / 'config.toml'}\nSounds:   {HOME / 'sounds'}")
