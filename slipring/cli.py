"""The slipring command: run | toggle | retake | mute | status | quit"""
import json
import signal
import subprocess
import sys
import threading
from pathlib import Path

from .control import SOCKET, AlreadyRunning, NotRunning, Server, send
from .host import DARWIN, label_python, notify

RETAKE_PATIENCE = 30  # seconds to step out after pressing the key
REMINDER = """Slipring. Before you start:
  - Wear headphones, or the call will hear the sounds twice.
  - Turn the camera's own AI tracking off.
  - In the call, choose camera "Slipring", mic "Slipring-Mic", and your headphones as speaker.
  - The gesture: tips of index and middle finger together at your forehead or temple, the others folded. Either hand.
"""
MAC_REMINDER = """Slipring. Before you start:
  - Wear headphones, or the call will hear the sounds twice.
  - Close Photo Booth, FaceTime, Zoom and any other app using the camera.
  - In the call, choose camera "OBS Virtual Camera", mic "BlackHole 2ch", and your headphones as speaker.
  - Never pick BlackHole as the speaker: the call would hear itself.
  - The gesture: tips of index and middle finger together at your forehead or temple, the others folded. Either hand.
"""


def commands(engine) -> dict:
    def toggle():
        ok = engine.toggle()
        return {"ok": ok, "message": "" if ok else "Not now: still starting, mid-blink, or the camera has stopped."}

    def retake():
        ok = engine.retake(patience=RETAKE_PATIENCE)
        how = "Making a new empty room. Stay in the picture." if engine.draws_room else f"Step out within {RETAKE_PATIENCE} seconds."
        return {"ok": ok, "message": how if ok else "Not now: still starting."}

    def mute():
        muted = not engine.status()["mic_muted"]
        engine.mute(muted)
        return {"ok": True, "message": "Mic muted." if muted else "Mic live."}

    def quit():
        engine.stop()
        return {"ok": True, "message": "Stopping."}
    return {"toggle": toggle, "retake": retake, "mute": mute, "status": lambda: {"ok": True} | engine.status(), "quit": quit}


def _assemble():
    from .app import assemble
    return assemble


def _start_label(settings):
    """The label runs under the system Python on Linux, which has GTK. On a Mac it uses Tk."""
    try:
        return subprocess.Popen([label_python(), str(Path(__file__).with_name("indicator.py")),
                                 settings.indicator_corner, settings.indicator_monitor],
                                stdin=subprocess.PIPE, text=True)
    except OSError as e:
        print(f"No on-screen label: {e}", file=sys.stderr)


def _feed_label(engine, label, done, clean):
    """Keeps the label up to date. Closing it without "quit" makes it say that Slipring has stopped."""
    try:
        while not done.wait(0.1):
            label.stdin.write(json.dumps(engine.status()) + "\n")
            label.stdin.flush()
        if clean.is_set():
            label.stdin.write(json.dumps({"quit": True}) + "\n")
        label.stdin.close()
    except OSError:
        print("The on-screen label has stopped. Your mic may still be live while you are invisible.", file=sys.stderr)


def _end(label):
    try:
        label.wait(timeout=3)
    except subprocess.TimeoutExpired:
        label.kill()


def _mute_without_slipring() -> int:
    """The virtual mic outlives Slipring, so its mute key must too."""
    from . import audio, config
    try:
        mic = audio.VirtualMic(config.load(config.HOME).mic)
        state = mic.state()
        if state.lost:
            raise NotRunning
        mic.mute_voice(not state.muted)
    except (NotRunning, config.ConfigError, RuntimeError) as e:
        print(e, file=sys.stderr)
        return 1
    text = f"Slipring is not running. Slipring-Mic is now {'LIVE' if state.muted else 'MUTED'}."
    print(text)
    if not sys.stdout.isatty():  # pressed as a hotkey: there is no label to look at
        notify("Slipring", text)
    return 0


def run() -> int:
    from . import config
    from .audio import MicMissing
    from .camera import CameraBusy, CameraMissing

    try:
        config.create(config.HOME)
        settings = config.load(config.HOME)
        print(MAC_REMINDER if DARWIN else REMINDER, flush=True)
        running = {}
        server = Server(running, SOCKET)  # first, so a second start never touches the camera
    except (config.ConfigError, AlreadyRunning) as e:
        print(e, file=sys.stderr)
        return 1
    try:
        with _assemble()(settings, say=lambda text: print(text, flush=True)) as engine:
            for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                signal.signal(number, lambda *_: engine.stop())
            running.update(commands(engine))
            label, done, clean = _start_label(settings), threading.Event(), threading.Event()
            if label:
                feeder = threading.Thread(target=_feed_label, args=(engine, label, done, clean), daemon=True)
                feeder.start()
            try:
                engine.run()
                clean.set()
            finally:
                done.set()
                if label:
                    feeder.join(timeout=2)
                    if clean.is_set():
                        _end(label)
            muted = engine.status()["mic_muted"]
    except (CameraBusy, CameraMissing, MicMissing, config.SetupError) as e:
        print(e, file=sys.stderr)
        return 1
    finally:
        server.close()
    if DARWIN:
        print("Stopped. The camera is free again. On a Mac the virtual mic stops with Slipring: pick your real mic in the call.")
    else:
        print(f"Stopped. The camera's settings are back to normal. Slipring-Mic is still {'MUTED' if muted else 'LIVE'}.")
    return 0


def main(arguments=None) -> int:
    arguments = sys.argv[1:] if arguments is None else arguments
    if arguments in (["-h"], ["--help"]):
        print(__doc__)
        return 0
    if arguments == ["run"]:
        return run()
    if len(arguments) != 1 or arguments[0] not in ("toggle", "retake", "mute", "status", "quit"):
        print(__doc__, file=sys.stderr)
        return 2
    try:
        answer = send(arguments[0], SOCKET)
    except NotRunning as e:
        if arguments[0] == "mute":
            return _mute_without_slipring()
        print(e, file=sys.stderr)
        return 1
    if arguments[0] == "status" and answer["ok"]:
        print(f"{answer['state']}, mic {'muted' if answer['mic_muted'] else 'live'}, {answer['fps']} pictures a second")
        print(*answer["warnings"], sep="\n", end="\n" if answer["warnings"] else "")
    elif answer.get("message"):
        print(answer["message"], file=sys.stdout if answer["ok"] else sys.stderr)
    return 0 if answer["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
