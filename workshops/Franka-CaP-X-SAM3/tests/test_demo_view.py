"""Tests of src/franka_capx_sam3/demo_view.py: the view that draws the demo's
picture and gives the notebook its controls. The view runs here on a session
that was never started, so no server and no model is asked; the controls are
asked over HTTP on this computer's own address, as the notebook's output asks
them.

They prove:
- showing a view puts the first picture on the session's page, and a change
  of the session's state is drawn (one bounded wait on the view's own event);
- the cell's output is an image at the page's picture address, a text box and
  the buttons "new scene" and "stop", and it holds no notebook widget;
- a typed sentence, "new scene" and "stop" reach the session; an empty
  sentence does not;
- while a stage of a trial is under way the picture is drawn again by itself
  (its seconds count); at rest without a microphone no redraw is armed;
- a second view of the session takes the drawing over and keeps the page;
- a closed view puts a last picture on the page and takes no more commands;
- the stop control stops nothing when shown and runs its stop once, on the
  first press; its button keeps the answer to its press and changes its text
  on it; the page gives that answer when the stop has ended, also when the
  stop closes the page itself, and answers a stop that fails with an error,
  whose reason the control keeps.

Run: python3 -m unittest discover -s workshops/Franka-CaP-X-SAM3/tests -v
"""

import sys
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

WORKSHOP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSHOP / "src"))

from franka_capx_sam3 import demo_view  # noqa: E402
from franka_capx_sam3.demo import DemoSession  # noqa: E402
from franka_capx_sam3.demo_console import PROGRAM, CameraView, Snapshot  # noqa: E402
from franka_capx_sam3.demo_page import PIXEL  # noqa: E402
from franka_capx_sam3.demo_view import DemoView, StopControl, camera_view  # noqa: E402

LIMIT_S = 10  # the bound of each wait of these tests


def ask_page(address: str) -> bytes:
    with urllib.request.urlopen(address, timeout=LIMIT_S) as answer:
        return answer.read()


class ViewCase(unittest.TestCase):
    def setUp(self):
        # Never started: its worker does not run and its server is never asked.
        self.session = DemoSession(client=None, settings={}, ask=lambda sentence: ("unknown", "", ""))
        self.got = []
        self.session.submit = lambda text: self.got.append(("typed", text))
        self.session.new_scene = lambda: self.got.append(("new scene",))
        self.session.stop = lambda: self.got.append(("stop",))

    def view(self) -> DemoView:
        view = DemoView(self.session).start()
        self.addCleanup(lambda: self.session.page.close())
        self.addCleanup(view.close)
        return view


class TheView(ViewCase):
    def test_the_first_picture_is_on_the_page_and_a_change_is_drawn(self):
        view = self.view()
        self.assertEqual(view.page.number, 1)
        self.assertEqual(view.page.frame[:2], b"\xff\xd8")
        view.drawn.clear()
        self.session.say("a line for the transcript")
        self.assertTrue(view.drawn.wait(LIMIT_S), "the change was not drawn")
        self.assertGreaterEqual(view.page.number, 2)

    def test_the_output_is_a_picture_a_text_box_and_two_buttons_and_no_widget(self):
        view = self.view()
        html = view.html()
        self.assertIn(f'<img src="{view.page.base}/picture"', html)
        self.assertIn('<input type="text"', html)
        self.assertIn(f"{view.page.base}/do?action=command&text='+encodeURIComponent(this.value)", html)
        self.assertEqual(html.count("<button"), 2)
        self.assertIn(view.page.url("new_scene"), html)
        self.assertIn(view.page.url("stop"), html)
        self.assertNotIn("widget", html)

    def test_a_typed_sentence_and_the_two_buttons_reach_the_session(self):
        view = self.view()
        typed = urllib.parse.quote("put the green cube on the red cube")
        self.assertEqual(ask_page(view.page.url("command") + f"&text={typed}&n=1"), PIXEL)
        ask_page(view.page.url("command") + "&text=%20%20&n=2")  # an empty sentence
        ask_page(view.page.url("new_scene") + "&n=3")
        ask_page(view.page.url("stop") + "&n=4")
        self.assertEqual(self.got, [("typed", "put the green cube on the red cube"), ("new scene",), ("stop",)])

    def test_a_stage_under_way_is_drawn_again_by_itself_and_at_rest_nothing_is_armed(self):
        view = self.view()
        view.drawn.clear()
        self.session.say("first")
        self.assertTrue(view.drawn.wait(LIMIT_S))
        self.assertIsNone(view._watchdog)  # at rest, without a microphone: nothing will change the picture
        view.drawn.clear()
        self.session._set(Snapshot(status="the program writer writes", stage=PROGRAM, began=time.monotonic(),
                                   order=("red", "green")))
        self.assertTrue(view.drawn.wait(LIMIT_S))
        view.drawn.clear()  # from here on nothing changes the session
        self.assertTrue(view.drawn.wait(2 * demo_view.TICK_S), "the counting stage was not drawn again")

    def test_a_second_view_takes_the_drawing_over_and_keeps_the_page(self):
        first = self.view()
        second = self.view()
        self.assertIs(second.page, first.page)
        self.assertIs(self.session.view, second)
        self.assertTrue(first._closing.is_set())
        self.assertFalse(first._thread.is_alive())
        second.drawn.clear()
        self.session.say("drawn by the second view")
        self.assertTrue(second.drawn.wait(LIMIT_S))
        ask_page(second.page.url("new_scene") + "&n=1")  # the controls of the first output still work
        self.assertEqual(self.got, [("new scene",)])

    def test_a_closed_view_puts_a_last_picture_on_the_page_and_takes_no_command(self):
        view = self.view()
        before = view.page.number
        view.close()
        self.assertEqual(view.page.number, before + 1)
        self.assertFalse(view._thread.is_alive())
        for action in ("command&text=stack", "new_scene", "stop"):
            ask_page(f"{view.page.base}/do?action={action}&n=1")
        self.assertEqual(self.got, [])
        view.close()  # a second close does nothing
        self.assertEqual(view.page.number, before + 1)

    def test_the_cameras_newest_frame_as_the_picture_takes_it(self):
        self.assertEqual(camera_view(None), CameraView())
        picture = Image.new("RGB", (8, 8))
        self.assertEqual(camera_view(SimpleNamespace(newest=(3, picture), error=None)), CameraView(3, picture, None))
        self.assertEqual(camera_view(SimpleNamespace(newest=None, error="ended")), CameraView(0, None, "ended"))


class TheStopControl(ViewCase):
    def test_it_stops_nothing_when_made_and_runs_its_stop_once_on_the_first_press(self):
        view = self.view()
        ran = []

        def stop_everything():
            ran.append("stopped")
            return ["Gemma's server stopped", "the demo's server stopped"]

        control = StopControl(view, stop_everything)
        self.assertEqual((ran, control.pressed, control.done.is_set()), ([], False, False))
        self.assertEqual(control.url, view.page.url("stop_everything"))
        ask_page(control.url + "&n=1")
        ask_page(control.url + "&n=2")
        self.assertEqual(ran, ["stopped"])
        self.assertTrue(control.done.is_set())
        self.assertEqual(control.said, "Gemma's server stopped\nthe demo's server stopped")

    def test_the_button_keeps_the_answer_to_its_press_and_says_stopped_or_failed_on_it(self):
        control = StopControl(self.view(), lambda: [])
        html = control.html()
        self.assertEqual(html.count("<button"), 1)
        self.assertIn(f"answer.src='{control.url}&n='+Date.now()", html)
        self.assertIn(f"button.disabled=true;button.textContent='{StopControl.STOPPING}'", html)
        self.assertIn(f"answer.onload=function(){{button.textContent='{StopControl.STOPPED}'}}", html)
        self.assertIn(f"answer.onerror=function(){{button.textContent='{StopControl.FAILED}'}}", html)
        # The three texts stand inside one attribute in double quotes, each in single quotes.
        for text in (StopControl.STOPPING, StopControl.STOPPED, StopControl.FAILED):
            self.assertFalse(set("'\"<>") & set(text), text)

    def test_the_press_is_answered_when_the_stop_has_ended_also_when_the_stop_closes_the_page(self):
        view = self.view()
        ended = []

        def stop_everything():
            # As the notebook's stop: the view first, then the session's page with everything else.
            view.close()
            self.session.page.close()
            ended.append("ended")
            return ["Gemma's server stopped"]

        control = StopControl(view, stop_everything)
        self.assertEqual(ask_page(control.url + "&n=1"), PIXEL)
        # The answer came after the stop's end: that end is what the button reports.
        self.assertEqual((ended, control.done.is_set()), (["ended"], True))

    def test_a_stop_that_fails_is_answered_with_an_error_and_keeps_its_reason(self):
        def stop_everything():
            raise RuntimeError("scripts/capx_demo_server.sh stop ended with status 4")

        control = StopControl(self.view(), stop_everything)
        with self.assertLogs("franka_capx_sam3.demo_page", "ERROR"), self.assertRaises(urllib.error.HTTPError) as refused:
            ask_page(control.url + "&n=1")
        self.assertEqual(refused.exception.code, 500)
        self.assertEqual(control.said, "the stop failed: scripts/capx_demo_server.sh stop ended with status 4")
        self.assertTrue(control.done.is_set())


if __name__ == "__main__":
    unittest.main()
