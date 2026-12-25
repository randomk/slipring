"""Finds the person's outline with Robust Video Matting on the GPU."""
import logging
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

MODEL = Path(__file__).resolve().parent.parent / "models/rvm.onnx"
SIZE = (960, 540)
log = logging.getLogger(__name__)


def _providers() -> list[str]:
    """CUDA on Linux, CoreML on a Mac, CPU everywhere as the fallback."""
    if sys.platform == "darwin":
        available = set(ort.get_available_providers())
        return [name for name in ("CoreMLExecutionProvider", "CPUExecutionProvider") if name in available] or ["CPUExecutionProvider"]
    return ["CUDAExecutionProvider", "CPUExecutionProvider"]


class Matte:
    def __init__(self, model: Path = MODEL):
        if sys.platform != "darwin" and hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        self._net = ort.InferenceSession(str(model), providers=_providers())
        self.on_gpu = self._net.get_providers()[0] != "CPUExecutionProvider"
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
