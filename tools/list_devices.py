"""Print cameras and microphones Slipring can use. Useful on a MacBook."""
import sys

print("Cameras")
try:
    import cv2
    if sys.platform == "darwin":
        from slipring.camera_darwin import CameraDenied, authorize_camera
        try:
            authorize_camera("0")
        except CameraDenied as e:
            raise SystemExit(str(e)) from e
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_V4L2
    found = False
    for index in range(6):
        cap = cv2.VideoCapture(index, backend)
        ok = cap.isOpened()
        cap.release()
        if ok:
            found = True
            print(f"  {index}")
    if not found:
        print("  none opened. On a Mac, grant Camera access and close other camera apps.")
except Exception as e:
    print(f"  could not list cameras: {e}")

print("Sound devices")
try:
    import sounddevice as sd
    for index, device in enumerate(sd.query_devices()):
        roles = []
        if device["max_input_channels"]:
            roles.append("in")
        if device["max_output_channels"]:
            roles.append("out")
        print(f"  {index}: {device['name']} ({', '.join(roles) or 'none'})")
except Exception as e:
    print(f"  could not list sound devices: {e}")
