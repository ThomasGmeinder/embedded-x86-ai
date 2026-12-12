"""Tests of src/franka_capx_sam3/demo_page.py, the local server that gives the
notebook's output its picture and takes its actions. The tests ask it over
HTTP on this computer's own address, as the notebook's page does.

They prove:
- a connection to the picture's address gets the newest picture at once and
  each newer one when it is shown, and the stream ends when the page closes;
- asking for an action runs the call registered for it, with the text sent,
  and is answered with the one-pixel image;
- an address without the page's token, an action nobody registered and an
  action that fails are answered with 404, 404 and 500.

Run: python3 -m unittest discover -s workshops/Franka-CaP-X-SAM3/tests -v
"""

import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path

WORKSHOP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSHOP / "src"))

from franka_capx_sam3.demo_page import PIXEL, DemoPage  # noqa: E402

LIMIT_S = 10  # the bound of each request of these tests


def next_part(stream) -> bytes:
    """The picture of the stream's next part, read the way a page's image reads it."""
    line = stream.readline()
    assert line == b"--frame\r\n", line
    length = 0
    while header := stream.readline().strip():
        if header.lower().startswith(b"content-length"):
            length = int(header.split(b":")[1])
    data = stream.read(length)
    stream.readline()  # the line end after the picture
    return data


class ThePage(unittest.TestCase):
    def setUp(self):
        self.page = DemoPage()
        self.addCleanup(self.page.close)

    def status_of(self, address: str) -> int:
        with self.assertRaises(urllib.error.HTTPError) as refused:
            urllib.request.urlopen(address, timeout=LIMIT_S)
        return refused.exception.code

    def test_a_connection_gets_the_newest_picture_then_each_newer_one_and_ends_when_the_page_closes(self):
        self.page.show(b"the first picture")
        self.page.show(b"the second picture")
        with urllib.request.urlopen(self.page.base + "/picture", timeout=LIMIT_S) as stream:
            self.assertIn("multipart/x-mixed-replace", stream.headers["Content-Type"])
            self.assertEqual(next_part(stream), b"the second picture")
            self.page.show(b"the third picture")
            self.assertEqual(next_part(stream), b"the third picture")
            self.assertEqual(self.page.streams, 1)
            self.page.close()
            self.assertEqual(stream.readline(), b"")  # the server ended the stream
        self.page.close()  # a second close does nothing

    def test_an_action_runs_its_call_with_the_text_sent(self):
        got = []
        self.page.on("command", got.append)
        with urllib.request.urlopen(self.page.url("command") + "&text=put%20the%20red%20cube&n=1", timeout=LIMIT_S) as answer:
            self.assertEqual(answer.read(), PIXEL)
        self.page.on("stop", lambda text: got.append(("stop", text)))
        urllib.request.urlopen(self.page.url("stop") + "&n=2", timeout=LIMIT_S).read()
        self.assertEqual(got, ["put the red cube", ("stop", "")])

    def test_wrong_token_unknown_action_and_a_failing_action_are_refused(self):
        self.page.show(b"a picture")
        wrong = self.page.base.rsplit("/", 1)[0] + "/not-the-token"
        self.assertEqual(self.status_of(wrong + "/picture"), 404)
        self.assertEqual(self.status_of(self.page.url("nobody-registered-this")), 404)

        def fails(text):
            raise RuntimeError("the action failed")

        self.page.on("fails", fails)
        with self.assertLogs("franka_capx_sam3.demo_page", level="ERROR"):
            self.assertEqual(self.status_of(self.page.url("fails")), 500)


if __name__ == "__main__":
    unittest.main()
