"""Ask macOS for Camera permission on the main thread, before OpenCV opens the camera.

OpenCV's AVFoundation backend requests access itself, but it can only show the prompt on the
main thread, and even then it waits 0.1 seconds and gives up. Slipring reads the camera on a
worker thread, so permission has to be settled here first.
"""
import ctypes
import sys
import threading
import time

NOT_DETERMINED, RESTRICTED, DENIED, AUTHORIZED = 0, 1, 2, 3
WAIT = 120.0  # seconds for the user to answer the Camera prompt

DENIED_MESSAGE = (
    "Camera access is denied or restricted. Allow Camera for Terminal "
    "(or whichever app started Slipring) in System Settings → Privacy & Security → Camera, "
    "then start Slipring again."
)
TIMEOUT_MESSAGE = (
    "Camera permission was not granted. If macOS asked, click Allow. "
    "You can also allow Camera in System Settings → Privacy & Security → Camera, "
    "then start Slipring again."
)
MAIN_THREAD_MESSAGE = (
    "macOS can only ask for Camera permission on the main thread. "
    "Start Slipring from Terminal with: slipring run"
)

_objc = None
_avfoundation = None


class CameraDenied(RuntimeError):
    pass


def _load_macos():
    """libobjc, Foundation and AVFoundation. Loaded once, and only on a Mac."""
    global _objc, _avfoundation
    if _objc is not None:
        return _objc, _avfoundation
    objc = ctypes.cdll.LoadLibrary("/usr/lib/libobjc.A.dylib")
    ctypes.cdll.LoadLibrary("/System/Library/Frameworks/Foundation.framework/Foundation")
    avfoundation = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/AVFoundation.framework/AVFoundation")
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.objc_getClass.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    _objc, _avfoundation = objc, avfoundation
    return _objc, _avfoundation


def camera_status() -> int | None:
    """AVAuthorizationStatus for the camera, or None if it cannot be read."""
    if sys.platform != "darwin":
        return None
    try:
        objc, avfoundation = _load_macos()
        send = objc.objc_msgSend
        send.restype = ctypes.c_long
        send.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        device = objc.objc_getClass(b"AVCaptureDevice")
        selector = objc.sel_registerName(b"authorizationStatusForMediaType:")
        media = ctypes.c_void_p.in_dll(avfoundation, "AVMediaTypeVideo")
        return int(send(device, selector, media))
    except (OSError, ValueError, AttributeError):
        return None


def spin_run_loop(seconds: float = 0.1):
    """Let AppKit show the Camera prompt. time.sleep does not run the main loop."""
    try:
        objc, _ = _load_macos()
        send = objc.objc_msgSend
        send.restype = ctypes.c_void_p
        send.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        loop = send(objc.objc_getClass(b"NSRunLoop"), objc.sel_registerName(b"mainRunLoop"))
        date_with = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_double)(
            ("objc_msgSend", objc))
        date = date_with(objc.objc_getClass(b"NSDate"), objc.sel_registerName(b"dateWithTimeIntervalSinceNow:"),
                         float(seconds))
        run_until = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        run_until(loop, objc.sel_registerName(b"runUntilDate:"), date)
    except (OSError, ValueError, AttributeError):
        time.sleep(seconds)


def _device_id(device):
    text = str(device)
    return int(text) if text.isdigit() else device


def probe_camera(device) -> bool:
    """Open the camera on this thread so OpenCV can request permission, then release it."""
    import cv2
    cap = cv2.VideoCapture(_device_id(device), cv2.CAP_AVFOUNDATION)
    opened = bool(cap.isOpened())
    cap.release()
    return opened


def authorize_camera(device="0", *, probe=None, status=None, spin=None, wait=WAIT, on_main=None, say=print):
    """Block until Camera permission is granted, or raise CameraDenied with a Settings hint.

    Tests inject probe, status, spin and on_main. On Linux this returns at once unless those are given.
    """
    if status is None and sys.platform != "darwin":
        return
    probe = probe_camera if probe is None else probe
    status = camera_status if status is None else status
    spin = spin_run_loop if spin is None else spin
    on_main = (lambda: threading.current_thread() is threading.main_thread()) if on_main is None else on_main

    if not on_main():
        raise CameraDenied(MAIN_THREAD_MESSAGE)

    current = status()
    if current == AUTHORIZED:
        return
    if current in (RESTRICTED, DENIED):
        raise CameraDenied(DENIED_MESSAGE)

    say("Waiting for Camera permission. If macOS asks, click Allow.")
    opened = probe(device)  # first open on the main thread is what makes the prompt appear
    current = status()
    if current == AUTHORIZED or (current is None and opened):
        return
    if current in (RESTRICTED, DENIED):
        raise CameraDenied(DENIED_MESSAGE)

    end = time.monotonic() + wait
    while time.monotonic() < end:
        spin(0.1)
        current = status()
        if current == AUTHORIZED:
            return
        if current in (RESTRICTED, DENIED):
            raise CameraDenied(DENIED_MESSAGE)
        if current is None and probe(device):
            return
    raise CameraDenied(TIMEOUT_MESSAGE)
