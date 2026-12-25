# MacBook setup

These steps are for Apple Silicon and Intel MacBooks. Linux stays on [setup.md](setup.md).

Slipring on a Mac uses:

- the built-in camera, or another camera macOS already knows
- **OBS Virtual Camera** so Google Meet can see the processed picture
- **BlackHole 2ch** so Meet can hear your voice plus the vanish and arrive sounds

## 1. One-command install

From a clone of this repository:

    ./scripts/install-macos.sh

The script checks that it is running on macOS, detects Apple Silicon or Intel, puts Homebrew on `PATH` (`/opt/homebrew/bin` or `/usr/local/bin`), and installs anything that is missing: Homebrew itself if needed, `uv`, `git`, `ffmpeg`, OBS Studio, BlackHole 2ch, Python 3.12, the Python packages, the tracking models and the default settings. It finishes with a short doctor check.

Run it again whenever you want to repair or update the install.

If you prefer to install the pieces yourself:

    brew install uv git ffmpeg
    brew install --cask obs
    brew install blackhole-2ch
    uv sync
    uv run python tools/fetch_models.py
    uv run python -m slipring.config
    mkdir -p ~/.local/bin && ln -sf "$PWD/.venv/bin/slipring" ~/.local/bin/slipring

Restart the Mac after BlackHole so the new audio device appears.

Intel Macs also need Apple's command-line tools, because one graphics library is built from source:

    xcode-select --install

## 2. One-time OBS and privacy setup

1. Open **OBS**. If macOS asks, allow camera, microphone and screen recording.
2. Click **Start Virtual Camera**, then **Stop Virtual Camera**. This registers **OBS Virtual Camera**.
3. Quit OBS. Slipring talks to the virtual camera directly; OBS does not need to stay open.
4. Open **System Settings → Privacy & Security** and allow:
   - **Camera** for Terminal (or iTerm, or whichever app you start Slipring from)
   - **Microphone** for the same app
5. Allow the **OBS** camera extension. On recent macOS (Sequoia, Tahoe) the toggle is in **System Settings → General → Login Items & Extensions → Camera Extensions**. On older macOS it is under **Privacy & Security**.

Use Google Meet in **Chrome**. Safari often hides virtual cameras.

## 3. After the installer

`uv sync` picks Apple Silicon packages on an M-series Mac, and the last Intel-compatible MediaPipe and ONNX Runtime wheels on an Intel Mac.

If `slipring` is not found, add `~/.local/bin` to your PATH, or run `uv run slipring …` from this folder.

List cameras and microphones:

    uv run python tools/list_devices.py

The built-in camera is usually index `0`. Leave `camera = "0"` in `~/.config/slipring/config.toml` unless you want another camera. Leave `mic = ""` to use the MacBook microphone, or set it to a name from that list.

## 4. Check the virtual camera

    uv run python tools/test_card.py 20

In Chrome, open Meet, start a test call, and choose camera **OBS Virtual Camera**. You should see a moving test card. Then:

    uv run python tools/ping_test.py pings

Choose mic **BlackHole 2ch** and speakers **your headphones**. You should hear the vanish and arrive sounds. If Meet's noise cancellation eats them, try another sound you have the rights to.

## 5. Run before a meeting

    slipring run

Sit still, step out when asked, and come back after the beep. Then in Meet:

| Meet setting | Choose |
|---|---|
| Camera | OBS Virtual Camera |
| Microphone | BlackHole 2ch |
| Speaker | your headphones |

Never choose BlackHole as the speaker.

You start invisible. Your mic is live the whole time.

## Hotkeys

The gesture still works. For keys, bind these commands in **Shortcuts**, **Karabiner**, or any launcher. Use full paths.

    ~/.local/bin/slipring toggle
    ~/.local/bin/slipring retake
    ~/.local/bin/slipring mute

A simple Shortcuts recipe: create a shortcut that runs a shell script with one of those commands, then give it a keyboard shortcut in Shortcuts settings.

## If something goes wrong

- **Camera permission:** System Settings → Privacy & Security → Camera. Restart Terminal after allowing it. Start Slipring from Terminal so macOS can show the prompt.
- **The gesture does nothing:** watch the label in the corner of your screen. Until the beep it says what Slipring is waiting for; after that it says **GESTURE SEEN, KEEP HOLDING** as soon as it sees the gesture. See the README for what helps.
- **OBS Virtual Camera missing:** open OBS, start and stop the virtual camera once, approve the extension, then reload Meet. On Sequoia and Tahoe the extension toggle is in **System Settings → General → Login Items & Extensions → Camera Extensions**. On older macOS look under **Privacy & Security**.
- **BlackHole missing:** restart after `brew install blackhole-2ch`, then look for **BlackHole 2ch** in Audio MIDI Setup.
- **The call cannot hear you after quitting:** on a Mac the virtual mic stops with Slipring. Choose the MacBook microphone in Meet, or run `slipring run` again.
- **720p camera:** Slipring scales the picture to 1080p. The effect still runs at 1080p.
- **Intel Mac is slow:** outline tracking runs on the processor or CoreML, not CUDA. Prefer an Apple Silicon MacBook if the flash stutters.

## Removing the Mac extras

    brew uninstall blackhole-2ch
    brew uninstall --cask obs

OBS and BlackHole can stay installed; they do nothing until an app uses them.
