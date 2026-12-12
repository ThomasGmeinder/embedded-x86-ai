"""Tests of src/franka_capx_sam3/camera_stream.py, the reader of the demo
server's camera stream. The reader talks here to a stand-in on this computer's
own address that writes the parts as scripts/capx_demo_server_in_ryzers.py
writes them (boundary demo-camera-frame, Content-Length, X-Frame-Number).
That proves the reader's side; that the real server writes this is proved by
the notebook's live check, which reads the real stream.

They prove:
- the boundary is taken from the answer's own Content-Type, and an answer
  that is no picture stream is refused;
- the parts come out as (frame number, picture bytes); a part without its
  length or number is an error; a stream cut in the middle of a part ends;
- the reader holds the newest frame, signals each new one, and says why no
  more come when the server ends the stream;
- close ends a read that is blocked on the next frame;
- no frame within the bound, an answer of another kind and an address
  nobody listens on are errors of the start.

Run: python3 -m unittest discover -s workshops/Franka-CaP-X-SAM3/tests -v
"""

import io
import queue
import socket
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image

WORKSHOP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSHOP / "src"))

from franka_capx_sam3.camera_stream import CameraStream, CameraStreamError, boundary_of, read_parts  # noqa: E402

STREAM = "multipart/x-mixed-replace; boundary=demo-camera-frame"
LIMIT_S = 10  # the bound of each wait of these tests


def jpeg_of(colour: tuple) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (64, 64), colour).save(out, format="JPEG")
    return out.getvalue()


def part(number: int, data: bytes) -> bytes:
    """One part as the demo's server writes it."""
    return (f"--demo-camera-frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(data)}\r\n"
            f"X-Frame-Number: {number}\r\n\r\n").encode() + data + b"\r\n"


class StandInCamera:
    """Answers every GET with ``content_type`` and then writes what the test puts into
    ``to_send``: (number, picture bytes) for a part, None to end the stream."""

    def __init__(self, content_type: str = STREAM) -> None:
        self.to_send: queue.Queue = queue.Queue()
        stand_in = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.end_headers()
                if content_type != STREAM:
                    self.wfile.write(b"{}")
                    return
                while (item := stand_in.to_send.get()) is not None:  # blocks until the test gives the next one
                    try:
                        self.wfile.write(part(*item))
                        self.wfile.flush()
                    except OSError:
                        return  # the reader went away

            def log_message(self, format: str, *args) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/demo/camera"

    def close(self) -> None:
        self.to_send.put(None)
        self.server.shutdown()
        self.server.server_close()


class TheParts(unittest.TestCase):
    def test_the_boundary_is_the_one_the_answer_names(self):
        self.assertEqual(boundary_of(STREAM), b"demo-camera-frame")
        self.assertEqual(boundary_of('Multipart/X-Mixed-Replace; boundary="frame"'), b"frame")
        for other in ("application/json", "multipart/x-mixed-replace", "multipart/x-mixed-replace; charset=utf-8"):
            with self.assertRaises(CameraStreamError):
                boundary_of(other)

    def test_parts_come_out_with_their_number_and_bytes(self):
        stream = io.BytesIO(part(4, b"four") + part(5, b"five!"))
        self.assertEqual(list(read_parts(stream, b"demo-camera-frame")), [(4, b"four"), (5, b"five!")])

    def test_a_stream_cut_inside_a_part_ends_after_the_whole_parts(self):
        stream = io.BytesIO(part(4, b"four") + part(5, b"five!")[:-4])
        self.assertEqual(list(read_parts(stream, b"demo-camera-frame")), [(4, b"four")])

    def test_what_is_no_part_of_this_server_is_an_error(self):
        with self.assertRaises(CameraStreamError):
            list(read_parts(io.BytesIO(b"<html>not a stream</html>\r\n"), b"demo-camera-frame"))
        no_number = b"--demo-camera-frame\r\nContent-Length: 4\r\n\r\nfour\r\n"
        with self.assertRaises(CameraStreamError):
            list(read_parts(io.BytesIO(no_number), b"demo-camera-frame"))


class TheReader(unittest.TestCase):
    def setUp(self):
        self.camera = StandInCamera()
        self.addCleanup(self.camera.close)
        self.signals: queue.Queue = queue.Queue()

    def reader(self) -> CameraStream:
        stream = CameraStream(self.camera.url, on_frame=lambda: self.signals.put("signal"))
        self.addCleanup(stream.close)
        return stream

    def test_it_holds_the_newest_frame_signals_each_and_says_when_the_server_ended_the_stream(self):
        self.camera.to_send.put((7, jpeg_of((220, 20, 20))))
        stream = self.reader().start(LIMIT_S)
        self.signals.get(timeout=LIMIT_S)
        number, picture = stream.newest
        self.assertEqual((number, picture.size, picture.mode), (7, (64, 64), "RGB"))
        self.camera.to_send.put((8, jpeg_of((20, 220, 20))))
        self.signals.get(timeout=LIMIT_S)
        number, picture = stream.newest
        red, green, _ = picture.getpixel((32, 32))
        self.assertEqual(number, 8)
        self.assertTrue(green > 180 and red < 80, (red, green))
        self.assertIsNone(stream.error)
        self.camera.to_send.put(None)  # the server ends the stream
        self.signals.get(timeout=LIMIT_S)
        self.assertEqual(stream.error, "the server ended the camera stream")
        self.assertEqual(stream.newest[0], 8)  # the last frame stays

    def test_close_ends_a_read_that_waits_for_the_next_frame(self):
        self.camera.to_send.put((1, jpeg_of((0, 0, 0))))
        stream = self.reader().start(LIMIT_S)
        stream.close()
        self.assertFalse(stream._thread.is_alive())
        self.assertIsNone(stream.error)  # closed on request: no error
        self.assertEqual(stream.newest[0], 1)
        stream.close()  # a second close does nothing

    def test_no_frame_within_the_bound_is_an_error_of_the_start(self):
        with self.assertRaises(CameraStreamError) as failed:
            self.reader().start(0.2)
        self.assertIn("no camera frame", str(failed.exception))

    def test_an_answer_that_is_no_picture_stream_is_an_error_of_the_start(self):
        other = StandInCamera("application/json")
        self.addCleanup(other.close)
        with self.assertRaises(CameraStreamError) as failed:
            CameraStream(other.url).start(LIMIT_S)
        self.assertIn("application/json", str(failed.exception))

    def test_an_address_nobody_listens_on_is_an_error_of_the_start(self):
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        with self.assertRaises(CameraStreamError):
            CameraStream(f"http://127.0.0.1:{port}/demo/camera").start(LIMIT_S)


if __name__ == "__main__":
    unittest.main()
