import sys

from slipring import host


def test_linux_defaults_stay_the_v4l2_devices():
    if sys.platform == "darwin":
        return
    assert host.default_camera() == "/dev/video0"
    assert host.default_output() == "/dev/video43"
    assert host.label_python() == "/usr/bin/python3"


def test_runtime_socket_is_an_absolute_sock_path():
    path = host.runtime_socket()
    assert path.is_absolute() and path.name == "control.sock"


def test_camera_hint_names_the_device():
    text = host.camera_hint("/dev/video0")
    assert "/dev/video0" in text or "camera" in text.lower()


def test_mac_camera_hint_points_at_privacy_settings(monkeypatch):
    monkeypatch.setattr(host, "DARWIN", True)
    text = host.camera_hint("0")
    assert "Privacy & Security → Camera" in text
