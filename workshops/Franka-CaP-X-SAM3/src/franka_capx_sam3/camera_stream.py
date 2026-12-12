"""Reader of the demo server's camera stream: the simulation's camera, live.

scripts/capx_demo_server_in_ryzers.py serves the camera of CaP-X's simulation
at GET /demo/camera as one endless answer of JPEG pictures
(``multipart/x-mixed-replace``): the newest frame at once, then every newer
one; each part carries the frame's running number (``X-Frame-Number``). The
server holds only the newest frame, so a slow reader misses frames and holds
none back.

``CameraStream`` reads that answer on one thread and keeps the newest picture,
decoded, with its number. Nothing here polls or sleeps: the thread blocks on
the connection until the next part arrives, ``start`` waits once, with a
bound, for the first frame, and ``close`` ends the read by shutting the
connection down. When the stream ends without ``close`` (the server stopped),
``error`` says so; the reader does not connect again.

The boundary between the parts is read from the answer's own Content-Type
header: the server is the one place that names it.
"""

from __future__ import annotations

import http.client
import io
import socket
import threading
from typing import Callable, Iterator
from urllib.parse import urlsplit

from PIL import Image


class CameraStreamError(RuntimeError):
    """The camera stream could not be read, or ended."""


def boundary_of(content_type: str) -> bytes:
    """The boundary named in a ``multipart/x-mixed-replace; boundary=...`` header."""
    kind, _, rest = content_type.partition(";")
    name, _, value = rest.strip().partition("=")
    if kind.strip().lower() != "multipart/x-mixed-replace" or name.strip().lower() != "boundary" or not value:
        raise CameraStreamError(f"the camera address did not answer with a picture stream: Content-Type {content_type!r}")
    return value.strip().strip('"').encode("ascii")


def read_parts(stream, boundary: bytes) -> Iterator[tuple[int, bytes]]:
    """(frame number, JPEG bytes) of each part, as the parts arrive. Ends when the stream ends;
    a part that is not what the server writes raises CameraStreamError."""
    while True:
        line = stream.readline()
        if not line:
            return
        if not line.strip():
            continue  # the empty line that ends the part before
        if line.strip() != b"--" + boundary:
            raise CameraStreamError(f"the camera stream holds {line[:60]!r} where a part should begin")
        headers = {}
        while True:
            line = stream.readline()
            if not line:
                return
            if not line.strip():
                break
            name, _, value = line.decode("ascii", "replace").partition(":")
            headers[name.strip().lower()] = value.strip()
        try:
            length, number = int(headers["content-length"]), int(headers["x-frame-number"])
        except (KeyError, ValueError) as error:
            raise CameraStreamError(f"a part of the camera stream has no length or no frame number: {headers}") from error
        data = stream.read(length)
        if len(data) < length:
            return
        yield number, data


class CameraStream:
    """The newest frame of one camera address. ``newest`` is (number, picture) or None."""

    def __init__(self, url: str, on_frame: Callable[[], None] | None = None) -> None:
        """``on_frame()`` is called, without arguments, on the reader's thread, after every new
        frame and once when the stream has ended. It is a signal only: whoever acts on it reads
        ``newest`` and ``error``."""
        self.url = url
        self.error: str | None = None  # why no more frames come, once none will
        self._on_frame = on_frame or (lambda: None)
        self._newest: tuple[int, Image.Image] | None = None
        self._changed = threading.Condition()
        self._closed = False
        self._socket: socket.socket | None = None
        self._thread = threading.Thread(target=self._read, daemon=True, name="demo-camera")

    @property
    def newest(self) -> tuple[int, Image.Image] | None:
        return self._newest

    def start(self, first_frame_limit_s: float) -> "CameraStream":
        """Starts the reader and returns when the first frame is there. One bounded wait; when
        no frame came within it, or the stream failed, the reader is closed and that is raised."""
        self._thread.start()
        with self._changed:
            self._changed.wait_for(lambda: self._newest is not None or self.error is not None, first_frame_limit_s)
            newest, error = self._newest, self.error
        if newest is None:
            self.close()
            raise CameraStreamError(error or f"no camera frame from {self.url} within {first_frame_limit_s} s")
        return self

    def _read(self) -> None:
        parts = urlsplit(self.url)
        connection = http.client.HTTPConnection(parts.hostname, parts.port)  # no time limit: the read blocks until a frame comes
        try:
            connection.connect()
            with self._changed:
                if self._closed:
                    return
                self._socket = connection.sock  # what close() shuts down to end the read
            connection.request("GET", parts.path or "/")
            answer = connection.getresponse()
            if answer.status != 200:
                raise CameraStreamError(f"{self.url} answered with status {answer.status}")
            for number, data in read_parts(answer, boundary_of(answer.getheader("Content-Type", ""))):
                picture = Image.open(io.BytesIO(data)).convert("RGB")
                with self._changed:
                    self._newest = (number, picture)
                    self._changed.notify_all()
                self._on_frame()
            raise CameraStreamError("the server ended the camera stream")
        except (OSError, http.client.HTTPException, ValueError, CameraStreamError) as error:
            with self._changed:
                closed = self._closed
                if not closed:
                    self.error = str(error) or type(error).__name__
                self._changed.notify_all()
            if not closed:
                self._on_frame()
        finally:
            connection.close()

    def close(self) -> None:
        """Ends the reader. The newest frame stays; a second close does nothing."""
        with self._changed:
            if self._closed:
                return
            self._closed = True
            sock = self._socket
            self._changed.notify_all()
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)  # the blocked read returns at once
            except OSError:
                pass  # the connection was gone already
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=5)
