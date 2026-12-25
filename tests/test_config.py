import subprocess
import wave

import numpy as np
import pytest

from slipring import config, host, sounds


@pytest.fixture
def home(tmp_path):
    config.create(tmp_path)
    return tmp_path


def write(home, text):
    (home / "config.toml").write_text(text)
    return config.load(home)


def tone(path, seconds=0.5, silence=0.0, level=0.1, rate=44100, channels=2):
    t = np.arange(int(seconds * rate)) / rate
    wave_ = np.concatenate([np.zeros(int(silence * rate)), level * np.sin(2 * np.pi * 600 * t)])
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes((np.repeat(wave_, channels) * 32767).astype("<i2").tobytes())


def test_created_files_give_the_built_in_sounds(home):
    c = config.load(home)
    assert c.hold == 0.4 and c.camera == host.default_camera() and c.room == "photo"  # nothing is sent unless asked for
    assert c.vanish == pytest.approx(sounds.vanish(), abs=0.01)
    assert c.arrive == pytest.approx(sounds.arrive(), abs=0.01)


def test_create_never_overwrites(home):
    tone(home / "sounds/vanish.wav")
    mine = (home / "sounds/vanish.wav").read_bytes()
    (home / "config.toml").write_text("hold = 0.6")
    config.create(home)
    assert (home / "sounds/vanish.wav").read_bytes() == mine and config.load(home).hold == 0.6


def test_no_config_at_all_uses_the_built_in_sounds(tmp_path):
    assert (config.load(tmp_path).vanish == sounds.vanish()).all()


def test_an_mp3_is_converted_levelled_and_starts_at_once(home):
    tone(home / "raw.wav", silence=0.4)
    subprocess.run(["ffmpeg", "-v", "error", "-i", home / "raw.wav", home / "sounds/mine.mp3"], check=True)
    got = write(home, 'vanish_sound = "sounds/mine.mp3"').vanish
    assert got.dtype == np.float32 and got.ndim == 1
    assert abs(got).max() == pytest.approx(sounds.EFFECT_PEAK, abs=0.01)
    assert len(got) / sounds.RATE == pytest.approx(0.5, abs=0.06)     # leading silence gone, so it lands on the flash
    assert abs(got[:sounds.RATE // 20]).max() > 0.3


def test_long_sounds_are_cut_with_a_fade(home):
    tone(home / "sounds/long.wav", seconds=12)
    got = write(home, 'arrive_sound = "sounds/long.wav"').arrive
    assert len(got) == config.LONGEST * sounds.RATE and abs(got[-100:]).max() < 0.02


@pytest.mark.parametrize("text, key", [
    ("hold = 2", "hold"), ('hold = "long"', "hold"), ("hold = true", "hold"), ('indicator_corner = "middle"', "indicator_corner"),
    ("camera = 3", "camera"), ('room = "castle"', "room"), ("room_model = 3", "room_model"), ('vanish_sound = "sounds/nope.mp3"', "vanish_sound"),
    ('arrive_sound = "config.toml"', "arrive_sound"), ("volume = 3", "volume"), ("hold = = 3", "config.toml"),
])
def test_bad_value_names_the_key(home, text, key):
    with pytest.raises(config.ConfigError, match=key):
        write(home, text)


def test_a_silent_file_is_refused(home):
    tone(home / "sounds/quiet.wav", level=0)
    with pytest.raises(config.ConfigError, match="vanish_sound.*silent"):
        write(home, 'vanish_sound = "sounds/quiet.wav"')


def test_nobody_elses_microphone_by_default(home):
    assert config.load(home).mic == ""
