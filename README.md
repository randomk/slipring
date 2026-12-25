# Slipring

**Teleport out of your video calls.** Touch two fingers to your forehead, hold for 0.4 seconds, and you vanish in a flash.
Your chair is empty, but everyone can still hear you. Do it again to come back.

[![Someone in a Google Meet call touches two fingers to their forehead, turns into a white flash and is gone, then comes back the same way](docs/media/slipring-demo.webp)](docs/media/slipring-demo.mp4)

*Recorded live in Google Meet. [Watch the full clip with sound](docs/media/slipring-demo.mp4) (24 seconds, with bright flashes).*

Slipring sits between your webcam and Google Meet as a virtual camera and microphone. Everything runs on your own computer,
unless you choose to have the [empty room drawn by AI](#the-empty-room-without-leaving-your-chair).

- **Gesture or hotkey** to vanish and appear
- **Your outline, not a box:** a body-shaped flash, tracked live
- **Your voice stays live** while you are gone, and a label on your own screen keeps reminding you
- **Works in OBS too**, for recording

## Will it work for me?

| Needed | Linux | MacBook |
|---|---|---|
| System | Linux with PipeWire | macOS on Apple Silicon or Intel |
| Graphics | NVIDIA is fastest; the processor works, slowly | Apple Silicon uses CoreML; Intel Macs are slower |
| Camera | 1080p webcam | Built-in FaceTime camera; 720p is scaled to 1080p |
| Virtual camera | v4l2loopback device **Slipring** | **OBS Virtual Camera** (install OBS once) |
| Virtual mic | PipeWire **Slipring-Mic** | **BlackHole 2ch** |
| Headphones | Yes, otherwise the call hears the sounds twice | Same |
| On-screen label | Hyprland, Sway, KDE or another layer-shell desktop | A small always-on-top label |

The original Linux desk was Arch, Hyprland, an RTX 2070 Super, an OBSBOT Tiny 3 Lite and Google Meet in Chrome.
This fork also runs on a MacBook. Use Meet in Chrome.

## Install on a MacBook

The recommended path is the installer. It works on Apple Silicon and Intel, and it is safe to run again.

    git clone https://github.com/randomk/slipring && cd slipring
    ./scripts/install-macos.sh

The script installs Homebrew if needed, then `uv`, `git`, `ffmpeg`, OBS Studio, BlackHole 2ch and Slipring's Python packages. After it finishes:

1. Open OBS, allow the permissions it asks for, click **Start Virtual Camera**, then **Stop Virtual Camera**, and quit OBS.
2. Allow **Camera** and **Microphone** for Terminal when asked.
3. Test with `uv run python tools/test_card.py 20`, then run `uv run slipring run`.
4. In Meet, choose camera **OBS Virtual Camera**, mic **BlackHole 2ch**, and your headphones as speaker.

Restart the Mac if BlackHole was just installed. Full detail is in [docs/setup-macos.md](docs/setup-macos.md).

## Install on Linux

On Arch:

    sudo pacman -S --needed uv git ffmpeg v4l-utils psmisc v4l2loopback-dkms linux-headers gtk4-layer-shell python-gobject
    git clone https://github.com/randomk/slipring && cd slipring
    uv sync                                  # large: it includes NVIDIA's CUDA libraries
    uv run python tools/fetch_models.py      # 23 MB, checked against known checksums
    uv run python -m slipring.config         # creates ~/.config/slipring

`linux-headers` must match your kernel (`linux-lts-headers` for `linux-lts`, and so on).
Then follow [docs/setup.md](docs/setup.md) for the virtual camera, the `slipring` command and the hotkeys.

## Before a meeting (about a minute)
1. Set your lights and chair. Turn off any tracking the camera does itself. Put your headphones on.
2. Close whatever is using the webcam, then run `slipring run`.
3. Sit still while the camera settles, step out when told, and come back after the beep. The label on your screen leads you
   through this. The gesture works from the beep on.
4. In the call choose the virtual camera and mic, and **your headphones as speaker**. Never pick a speaker with
   Slipring or BlackHole in its name: the call would hear itself. If the camera is not listed, reload the page.

| | Linux | MacBook |
|---|---|---|
| Camera in Meet | **Slipring** | **OBS Virtual Camera** |
| Microphone in Meet | **Slipring-Mic** | **BlackHole 2ch** |

You start invisible. **Your mic is live the whole time.**

## The empty room without leaving your chair
Slipring needs a picture of the room without you. Normally you step out for a moment. An image model can draw it instead:

1. Get a key at [openrouter.ai](https://openrouter.ai) and give it a small credit limit. Each start costs about US$ 0.06.
2. On a Mac, save it in the keychain. It is not shown while you paste it:

       security add-generic-password -U -a "$USER" -s slipring-openrouter -w

   On Linux, set `OPENROUTER_API_KEY`.
3. In `~/.config/slipring/config.toml`, set `room = "ai"`. Then start Slipring and stay seated for about 20 seconds.

**What is sent:** one picture of your room, with you cut out of it before it leaves the computer. Nothing is sent after that, and
never any sound. With the default model it goes to a provider that does not keep it.
**What you get:** your real room, except for the part that was behind you. That part is invented: believable, but not what is there.
If it does not work, you are asked to step out as usual. `slipring retake` draws a new one, and costs the same again. On a laptop
you need one whenever the lid has been moved: the camera then sees the room from another angle.

## Controls
| | |
|---|---|
| Tips of index and middle finger together at the forehead or temple, the others folded, held 0.4 s. Either hand | Vanish or appear |
| `slipring toggle` | The same, even if the gesture is not seen |
| `slipring retake` | New room photo; 30 seconds to step out, or none with `room = "ai"` |
| `slipring mute` | Mute or unmute your voice; the effects are still heard. On Linux this still works after Slipring has stopped |
| `slipring status` | What is happening now |
| `slipring quit`, Ctrl+C | Stop, and put the camera's settings back |

`toggle`, `retake` and `mute` make good hotkeys. The label shows on your own screens; sharing a whole screen shows it to others.

On a Mac, bind those commands in Shortcuts or Karabiner. See [docs/setup-macos.md](docs/setup-macos.md).

## If something goes wrong
- **The gesture does nothing:** the label says **GESTURE SEEN, KEEP HOLDING** as soon as it sees you do it. If it never does, get
  your face and the whole hand into the picture, keep the thumb off the two fingers, and turn on a light. If it goes away
  again, hold a little longer. `slipring toggle` always works.
- **Slipring stops during a call:** the call keeps your voice on Linux. On a Mac, choose your real camera and mic, or run `slipring run` again.
- **No voice after quitting:** on Linux a mute outlives Slipring. Run `slipring mute`, or choose your real mic in the call. On a Mac the virtual mic stops with Slipring.
- **No beep after stepping out:** after 12 seconds, the terminal and the label say what is in the way and where in the picture:
  something shaped like a person, or something moving. An empty chair that looks like a person only delays the beep by a few seconds.
- **"The camera is in use":** the message names the program. Close it there.
- **You moved something, or the light changed a lot:** take a new room photo.
- **The virtual camera is missing after a kernel update:** restart the computer.
- **Mac camera permission:** allow Camera for Terminal, then start Slipring again.

## Settings
`~/.config/slipring/config.toml`: sounds, hold time, where the label sits, camera, mic and where the empty room comes from. The mic is your default one unless you
name another. Any audio file you have the rights to can be a sound. Test a new one in a real call first
(`uv run python tools/ping_test.py pings`): Meet's noise cancellation removes sounds that are unlike speech.

On a Mac, `camera = "0"` is the built-in camera. `uv run python tools/list_devices.py` prints the others.

## How it works
MediaPipe finds the face and hand, Robust Video Matting cuts out the person, a small shader draws the flash, and a photo of the
empty room takes over. While you are gone, live camera pictures are never
sent. If the drawing fails, the call sees the empty room.

The [design](docs/superpowers/specs/2026-12-23-slipring-design.md), [plan](docs/superpowers/plans/2026-12-23-slipring.md) and
[measurements](docs/proofs.md) are all here. Tests: `uv run pytest -q -n 4`. Built with [Claude Code](https://claude.com/claude-code).

## Licence
Slipring is free software under the [GNU General Public License, version 3 or later](LICENSE): use it, change it and share it. If
you pass on a version, changed or not, it must come with its source under the same licence. It comes with no warranty.

Not included in this repository, and under their own terms:
- [Robust Video Matting](https://github.com/PeterL1n/RobustVideoMatting) model, GPL-3.0, downloaded by `fetch_models.py`
- [MediaPipe](https://github.com/google-ai-edge/mediapipe) and its hand and face models, Apache-2.0
- NVIDIA's CUDA libraries, proprietary, installed by `uv sync` on Linux
- [OBS Studio](https://obsproject.com) and [BlackHole](https://existential.audio/blackhole/), installed separately on a Mac
