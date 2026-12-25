"""One JSON line each way over a local socket, so hotkeys can reach the running program."""
import json
import logging
import socket
import threading
from pathlib import Path

from .host import runtime_socket

SOCKET = runtime_socket()
log = logging.getLogger(__name__)


class NotRunning(RuntimeError):
    def __init__(self):
        super().__init__("Slipring is not running. Start it with: slipring run")


class AlreadyRunning(RuntimeError):
    def __init__(self):
        super().__init__("Slipring is already running. Stop it with: slipring quit")


def send(command: str, path: Path = SOCKET) -> dict:
    with socket.socket(socket.AF_UNIX) as s:
        s.settimeout(5)
        try:
            s.connect(str(path))
        except (FileNotFoundError, ConnectionRefusedError):
            raise NotRunning from None
        s.sendall(json.dumps({"command": command}).encode() + b"\n")
        return json.loads(s.makefile().readline())


class Server:
    """Answers commands on its own thread. commands maps a name to a function that returns the answer."""

    def __init__(self, commands: dict, path: Path = SOCKET):
        self._commands, self._path = commands, path
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if path.exists():
            try:
                with socket.socket(socket.AF_UNIX) as probe:
                    probe.connect(str(path))
                raise AlreadyRunning
            except ConnectionRefusedError:  # left behind by a killed Slipring
                path.unlink()
        self._socket = socket.socket(socket.AF_UNIX)
        self._socket.bind(str(path))
        self._socket.listen()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self):
        while True:
            try:
                connection, _ = self._socket.accept()
            except OSError:
                return
            with connection:
                connection.settimeout(2)
                try:
                    line = connection.makefile("rb").readline(4096)
                    if line:
                        connection.sendall(json.dumps(self._answer(line)).encode() + b"\n")
                except OSError:
                    pass

    def _answer(self, line):
        try:
            command = json.loads(line)["command"]
            act = self._commands[command]
        except (ValueError, KeyError, TypeError):
            return {"ok": False, "message": f"Unknown command. Known: {', '.join(self._commands)}"}
        try:
            return act()
        except Exception as e:
            log.exception("The %s command failed", command)
            return {"ok": False, "message": f"{command} failed: {e}"}

    def close(self):
        try:
            self._socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass  # a listening Unix socket is not connected; macOS and BSD raise ENOTCONN
        try:
            self._socket.close()
        except OSError:
            pass
        self._thread.join(timeout=3)
        self._path.unlink(missing_ok=True)
