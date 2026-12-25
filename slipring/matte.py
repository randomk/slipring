"""Finds the person's outline with Robust Video Matting on the GPU."""
import ctypes
import logging
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

MODEL = Path(__file__).resolve().parent.parent / "models/rvm.onnx"
SIZE = (960, 540)
log = logging.getLogger(__name__)


def _providers() -> list:
    """CUDA on Linux, CoreML on a Mac, CPU everywhere as the fallback."""
    if sys.platform == "darwin":
        # CoreML's default format draws this model wrongly: heads and raised arms go missing. This one matches the CPU exactly.
        # Its GPU and Neural Engine cannot take the model's flexible sizes, and only slow it down by trying.
        coreml = ("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUOnly"})
        return [coreml, "CPUExecutionProvider"] if coreml[0] in ort.get_available_providers() else ["CPUExecutionProvider"]
    return ["CUDAExecutionProvider", "CPUExecutionProvider"]


def _options() -> ort.SessionOptions:
    options = ort.SessionOptions()
    if sys.platform == "darwin":
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")  # waiting threads kept three cores busy
        options.log_severity_level = 3
    return options


@contextmanager
def _without_chatter():
    """CoreML prints pages about the flexible sizes to the terminal, and then runs the model correctly."""
    if sys.platform != "darwin":
        yield
        return
    flush, terminal, nowhere = ctypes.CDLL(None).fflush, os.dup(1), os.open(os.devnull, os.O_WRONLY)
    flush(None)
    os.dup2(nowhere, 1)
    try:
        yield
    finally:
        flush(None)  # or it would still come out when Slipring ends
        os.dup2(terminal, 1)
        os.close(terminal), os.close(nowhere)


class Matte:
    def __init__(self, model: Path = MODEL):
        if sys.platform != "darwin" and hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        with _without_chatter():
            self._net = ort.InferenceSession(str(model), _options(), providers=_providers())
        self.on_gpu = self._net.get_providers()[0] == "CUDAExecutionProvider"
        self.healthy = True
        self.reset()

    def reset(self):
        """Forget the previous frames."""
        self._memory = [np.zeros((1, 1, 1, 1), np.float32)] * 4

    def update(self, frame: np.ndarray) -> np.ndarray:
        """The outline of the person in this frame, 540x960, 0 to 1. All zero, and not healthy, if tracking failed."""
        try:
            small = cv2.cvtColor(cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            feed = {f"r{i + 1}i": m for i, m in enumerate(self._memory)}
            feed |= {"src": small.astype(np.float32).transpose(2, 0, 1)[None] / 255,
                     "downsample_ratio": np.array([0.4], np.float32)}
            _, outline, *self._memory = self._net.run(None, feed)
            self.healthy = True
            return np.clip(outline[0, 0], 0, 1)
        except Exception:
            if self.healthy:
                log.exception("Outline tracking failed; using a fade instead of the blink")
            self.healthy = False
            self.reset()
            return np.zeros(SIZE[::-1], np.float32)
