"""Sends 1080p pictures to the OBS Virtual Camera on macOS."""
import numpy as np

W, H, FPS = 1920, 1080, 30


class VirtualCamera:
    def __init__(self, device: str | None = None):
        try:
            import pyvirtualcam
        except ImportError as e:
            raise OSError("pyvirtualcam is missing. From this folder run: uv sync") from e
        try:
            kwargs = dict(width=W, height=H, fps=FPS, fmt=pyvirtualcam.PixelFormat.BGR, print_fps=False)
            if device and device not in ("OBS Virtual Camera", "/dev/video43"):
                kwargs["device"] = device
            self._cam = pyvirtualcam.Camera(**kwargs)
        except Exception as e:
            raise OSError(
                "The OBS Virtual Camera could not be opened. Install OBS Studio 30 or later, open it once, "
                "click Start Virtual Camera, then Stop Virtual Camera, quit OBS, and allow the camera "
                "extension in System Settings → General → Login Items & Extensions → Camera Extensions "
                f"(or Privacy & Security on older macOS). ({e})"
            ) from e

    def send(self, frame: np.ndarray):
        """Show a 1080p BGR picture."""
        if frame.shape != (H, W, 3):
            raise ValueError(f"The picture must be {W}x{H}, not {frame.shape[1]}x{frame.shape[0]}")
        self._cam.send(np.ascontiguousarray(frame))

    def close(self):
        self._cam.close()
