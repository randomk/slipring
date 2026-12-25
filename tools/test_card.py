"""Send a moving test card with a millisecond clock to the Slipring camera.   [seconds]"""
import sys
import time

import cv2
import numpy as np

W, H, FPS = 1920, 1080, 30


def card(n: int, t: float) -> np.ndarray:
    frame = np.full((H, W, 3), (46, 38, 32), np.uint8)
    cv2.rectangle(frame, (60, 60), (W - 60, H - 60), (120, 110, 235), 6)
    x = 120 + int((W - 240) * (0.5 + 0.5 * np.sin(n / FPS * 2)))
    cv2.circle(frame, (x, 820), 50, (235, 230, 225), -1, cv2.LINE_AA)
    clock = time.strftime("%H:%M:%S", time.localtime(t)) + f".{int(t * 1000) % 1000:03d}"
    cv2.putText(frame, "SLIPRING TEST CARD", (420, 330), cv2.FONT_HERSHEY_SIMPLEX, 3, (235, 230, 225), 6, cv2.LINE_AA)
    cv2.putText(frame, clock, (480, 580), cv2.FONT_HERSHEY_SIMPLEX, 4.5, (120, 110, 235), 9, cv2.LINE_AA)
    return frame


if __name__ == "__main__":
    from slipring.host import default_output
    from slipring.output import open_virtual_camera

    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 120
    target = default_output()
    cam, start = open_virtual_camera(target), time.monotonic()
    print(f"Sending to {target} for {seconds:.0f}s. Ctrl+C to stop.", flush=True)
    try:
        for n in range(int(seconds * FPS)):
            cam.send(card(n, time.time()))
            time.sleep(max(0, start + (n + 1) / FPS - time.monotonic()))
    except KeyboardInterrupt:
        pass
    finally:
        cam.close()
    print(f"Done at {(n + 1) / (time.monotonic() - start):.1f} fps.")
