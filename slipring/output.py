"""Writes pictures to a v4l2loopback device, using only the kernel's own interface (linux/videodev2.h)."""
import fcntl
import os
import struct

import cv2
import numpy as np

W, H = 1920, 1080
S_FMT = 0xC0D05605          # VIDIOC_S_FMT: read and write a 208-byte struct v4l2_format
FORMAT = "=I4xIIIIIII"      # type, then width, height, pixelformat, field, bytesperline, sizeimage, colorspace
VIDEO_OUTPUT, PROGRESSIVE, SRGB = 2, 1, 8
YU12 = int.from_bytes(b"YU12", "little")


class VirtualCamera:
    def __init__(self, device: str):
        self._fd = os.open(device, os.O_RDWR)
        try:
            wanted = struct.pack(FORMAT, VIDEO_OUTPUT, W, H, YU12, PROGRESSIVE, W, W * H * 3 // 2, SRGB)
            given = fcntl.ioctl(self._fd, S_FMT, wanted.ljust(208, b"\0"))
            if struct.unpack_from(FORMAT, given)[1:4] != (W, H, YU12):
                raise OSError(f"{device} did not accept the picture format. Is another program sending to it?")
        except BaseException:
            os.close(self._fd)
            raise

    def send(self, frame: np.ndarray):
        """Show a 1080p BGR picture."""
        if frame.shape != (H, W, 3):
            raise ValueError(f"The picture must be {W}x{H}, not {frame.shape[1]}x{frame.shape[0]}")
        os.write(self._fd, cv2.cvtColor(frame, cv2.COLOR_BGR2YUV_I420).data)

    def close(self):
        os.close(self._fd)


def open_virtual_camera(device: str | None = None):
    """Linux writes to v4l2loopback. A Mac writes to the OBS Virtual Camera."""
    import sys
    if sys.platform == "darwin":
        from .output_darwin import VirtualCamera as MacCamera
        return MacCamera(device)
    return VirtualCamera(device or "/dev/video43")
