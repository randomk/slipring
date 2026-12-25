"""Puts the real parts together, and takes them apart in the right order."""
import logging
import subprocess
from contextlib import contextmanager
from pathlib import Path

from .audio import Player, VirtualMic
from .blink import H, W, Blink
from .camera import Camera
from .config import Config, SetupError, load
from .engine import Engine
from .hands import MODELS, HandWatcher, clear_face_in
from .host import DARWIN, default_output
from .imagine import Imagine
from .matte import Matte
from .output import open_virtual_camera

OUTPUT = default_output()
NEEDED = ("rvm.onnx", "hand.task", "face.tflite")
log = logging.getLogger(__name__)


class Sink:
    def __init__(self, device: str = OUTPUT):
        self._camera = open_virtual_camera(device)
        self.send, self.close = self._camera.send, self._camera.close


def _output_name() -> str | None:
    try:
        return Path(f"/sys/class/video4linux/{Path(OUTPUT).name}/name").read_text().strip()
    except OSError:
        return None


def _obs_app() -> Path | None:
    for path in (Path("/Applications/OBS.app"), Path.home() / "Applications/OBS.app"):
        if path.exists():
            return path
    return None


def _check():
    """Find missing pieces before touching the camera."""
    if DARWIN:
        if _obs_app() is None:
            raise SetupError("OBS Studio is missing. Install it with: brew install --cask obs\n"
                             "Then open OBS once, click Start Virtual Camera, Stop Virtual Camera, and quit OBS. "
                             "See docs/setup-macos.md.")
        try:
            import pyvirtualcam  # noqa: F401
        except ImportError as e:
            raise SetupError("pyvirtualcam is missing. From this folder run: uv sync") from e
    elif _output_name() != "Slipring":
        raise SetupError(f"The Slipring virtual camera ({OUTPUT}) is missing. This can happen after a kernel update: restart the "
                         "computer, then see docs/setup.md if it is still missing.")
    missing = [name for name in NEEDED if not (MODELS / name).exists()]
    if missing:
        raise SetupError(f"Missing models: {', '.join(missing)}. Run: uv run python tools/fetch_models.py")


@contextmanager
def assemble(settings: Config | None = None, say=print):
    """A ready Engine. Call its run() on this same thread. The virtual mic stays up afterwards, so a call keeps its voice."""
    settings = settings or load()
    _check()
    undo = []
    try:
        cam = Camera(settings.camera)
        undo.append(cam.close)
        height, width = cam.latest()[0].shape[:2]
        if (width, height) != (W, H):
            raise SetupError(f"Slipring needs a camera that gives {W}x{H}. {settings.camera} gives {width}x{height}.")
        try:
            voice = VirtualMic(settings.mic)
            voice.up()  # leaves an existing mute alone: opening the mic must be the user's own doing
            if DARWIN:
                undo.append(voice.down)  # on a Mac the mixer lives in this process
            player = Player()
        except (subprocess.CalledProcessError, OSError) as e:
            hint = "Grant Microphone access in System Settings, and check that BlackHole is installed." if DARWIN \
                else "Is PipeWire running?"
            raise SetupError(f"The sound system did not answer: {e}. {hint}") from e
        undo.append(player.close)
        blink = Blink()
        undo.append(blink.close)
        try:
            sink = Sink()
        except OSError as e:
            raise SetupError(str(e)) from e
        undo.append(sink.close)
        imagine = Imagine(settings.room_model, someone=clear_face_in) if settings.room == "ai" else None
        yield Engine(cam, Matte(), lambda on_event: HandWatcher(on_event, hold=settings.hold), blink, player, sink,
                     mic=voice, hold=settings.hold, vanish=settings.vanish, arrive=settings.arrive, say=say, imagine=imagine)
    finally:
        for close in undo:  # the camera first: its settings matter most
            try:
                close()
            except Exception:
                log.exception("Closing a part failed")
