"""The demo in a notebook: one picture, a text box, two buttons, one render thread.

After demo_view.py of the workshop SO-101_SmolVLA_SAM3 (this repository,
branch SO-101_SmolVLA_SAM3, commit a155311). The same: the render thread, the
frame-rate cap that a command ends at once, the HTML output without notebook
widgets, the take-over by a second view, the last "stopped" frame and
``StopControl``. This demo's own: the picture is ``demo_console.compose`` of
the cube-stacking session with the simulation's live camera; the buttons are
"new scene" and "stop" (the robot's stop, the same as saying "stop"); and the
one-shot redraw timer also ticks once a second while a stage of a trial is
under way, so that its seconds count on a quiet picture.

The render thread blocks on the session's ``changed`` event, draws the picture
once and hands it to the session's page (``demo_page.DemoPage``); it never
draws when nothing changed. Drawing is capped at ``fps`` frames a second:
after a draw the thread waits out the rest of the frame time before it blocks
on the event again (a rate cap, not a wait for a condition). A command ends
that pause through the session's ``urgent`` event.

What the cell shows is an ordinary HTML output: an image whose address is the
page's stream, a text box and two buttons that ask the page for an action. So
the picture and the controls are still there, and live, after the notebook
was moved into another window (``demo_page`` says why no widgets). The cell
that shows the view returns at once. So does the notebook's stop cell: it
shows a button (``StopControl``) and stops nothing until that is pressed, so
running every cell in a row leaves the demo running.

A session has one page and one view. Showing a second view of a session, as
running the live cell again does, ends the first one's drawing and goes on
with the same page, so an output shown earlier keeps working.
"""

from __future__ import annotations

import threading
import time

from franka_capx_sam3.demo import DemoSession
from franka_capx_sam3.demo_console import FRAME_SIZE, SILENT_AFTER_S, CameraView, compose, jpeg
from franka_capx_sam3.demo_page import DemoPage

# While a stage of a trial is under way its seconds are drawn; with nothing else changing the
# picture is drawn again after this long.
TICK_S = 1.0


def _asks(url: str) -> str:
    """Script for an HTML attribute: ask the page for ``url`` as an image (the one request the
    notebook page's policy lets an output make to a local server). The number makes each ask new."""
    return f"new Image().src='{url}&n='+Date.now()"


# The controls in the editor's own colours (the variables a VS Code or Cursor page defines), with
# values for a page that defines none, such as JupyterLab's.
_BOX = (
    "background:var(--vscode-input-background,#2b2b2b);color:var(--vscode-input-foreground,#e6e6e6);"
    "border:1px solid var(--vscode-input-border,#666);border-radius:4px;padding:4px 8px;font:inherit"
)
_BUTTON = (
    "background:var(--vscode-button-secondaryBackground,#3a3d41);color:var(--vscode-button-secondaryForeground,#e6e6e6);"
    "border:1px solid var(--vscode-input-border,#666);border-radius:4px;padding:4px 12px;font:inherit;cursor:pointer"
)


def camera_view(camera) -> CameraView:
    """The camera reader's newest frame as the picture takes it; an empty one without a reader."""
    if camera is None:
        return CameraView()
    number, picture = camera.newest or (0, None)
    return CameraView(number=number, picture=picture, error=camera.error)


class DemoView:
    def __init__(self, session: DemoSession, *, fps: float = 10.0) -> None:
        self.session = session
        self.fps = fps
        self._closing = threading.Event()
        self._watchdog: threading.Timer | None = None
        # The session's one page: made by its first view, used by every later one.
        if session.page is None:
            session.page = DemoPage()
        self.page: DemoPage = session.page
        self._thread = threading.Thread(target=self._render, daemon=True, name="demo-render")
        self.frames = 0
        self.drawn = threading.Event()  # set after every draw; a test clears and waits on it

    def _picture(self, stopped: bool = False) -> bytes:
        session = self.session
        return jpeg(compose(session.snapshot, session.transcript, session.voice, time.monotonic(),
                            camera_view(session.camera), stopped=stopped))

    def html(self) -> str:
        """The cell's output: the picture, the text box, "new scene" and "stop"."""
        base = self.page.base
        typed = (
            "if(event.key==='Enter'&&this.value.trim()){"
            f"new Image().src='{base}/do?action=command&text='+encodeURIComponent(this.value)+'&n='+Date.now();"
            "this.value=''}"
        )
        return (
            '<div style="font-family:sans-serif">'
            f'<img src="{base}/picture" width="{FRAME_SIZE[0]}" style="max-width:100%;display:block" '
            'alt="The picture is not being served: run the live cell again.">'
            '<div style="margin-top:6px">'
            f'<input type="text" placeholder="type a command, then Enter" style="width:420px;{_BOX}" onkeydown="{typed}"> '
            f'<button style="{_BUTTON}" onclick="{_asks(self.page.url("new_scene"))}">new scene</button> '
            f'<button style="{_BUTTON}" onclick="{_asks(self.page.url("stop"))}">stop</button>'
            "</div></div>"
        )

    def start(self) -> "DemoView":
        """Takes the drawing over, registers the page's actions and draws the first picture."""
        # One view draws a session: this one takes over from the one before it.
        previous = self.session.view
        if previous is not None and previous is not self:
            previous.close()
        self.session.view = self
        self.page.on("command", self._typed)
        self.page.on("new_scene", lambda _: self._closing.is_set() or self.session.new_scene())
        self.page.on("stop", lambda _: self._closing.is_set() or self.session.stop())
        self.page.show(self._picture())
        self._thread.start()
        return self

    def show(self) -> "DemoView":
        from IPython.display import HTML, display

        self.start()
        display(HTML(self.html()))
        return self

    def _typed(self, text: str) -> None:
        text = text.strip()
        if text and not self._closing.is_set():
            self.session.submit(text)

    def _render(self) -> None:
        session, changed = self.session, self.session.changed
        while not self._closing.is_set():
            changed.wait()  # blocks until something changed or the view closes
            if self._closing.is_set():
                return
            # Cleared before the state is read: an event that arrives from here on is either in
            # this draw or starts the next one at once.
            session.urgent.clear()
            changed.clear()
            began = time.monotonic()
            self.page.show(self._picture())
            self.frames += 1
            self.drawn.set()
            self._arm_watchdog()
            rest = 1.0 / self.fps - (time.monotonic() - began)
            if rest > 0:
                # The frame-rate cap for the camera pictures and the voice meter. A command ends
                # it at once: that is drawn when it happens.
                session.urgent.wait(rest)

    def _arm_watchdog(self) -> None:
        """One redraw later when nothing else will cause one: after a second while a trial's stage
        counts its seconds, after the voice meter's silence time so a stopped microphone shows."""
        if self._watchdog is not None:
            self._watchdog.cancel()
            self._watchdog = None
        snapshot = self.session.snapshot
        if snapshot.order is not None and not snapshot.over:
            wait = TICK_S
        elif self.session.voice.available:
            wait = SILENT_AFTER_S + 0.1
        else:
            return
        self._watchdog = threading.Timer(wait, self.session.changed.set)
        self._watchdog.daemon = True
        self._watchdog.start()

    def close(self) -> None:
        """End the render thread; the session, its page and the stack live on. The picture's last
        frame says that it is stopped: a frame from before would otherwise stand there as if it
        were current. A command typed after this is not taken."""
        if self._closing.is_set():
            return
        self._closing.set()
        if self._watchdog is not None:
            self._watchdog.cancel()
        self.session.changed.set()  # wakes the render thread so it sees the flag
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=5)
        self.page.show(self._picture(stopped=True))


class StopControl:
    """A button that stops the demo when it is pressed. Showing it stops nothing.

    The notebook's stop cell shows this instead of stopping: "Run All" runs that cell right after
    the live cell, and a cell that stopped everything would end the demo a second after it began.
    ``stop`` does the stopping and returns the lines it has to say; it runs once, on the first
    press. The button is an ordinary HTML output that asks the session's page for the action,
    like the view's controls, so it is still there after the notebook was moved into another window.

    The button says what its press did. The page answers the request when the stop has run to
    its end (with the image every action is answered with), or with an error when the stop
    raised; the button's text changes on that answer. (Until 12 December 2026 the text became
    "stopping everything" at the press and stayed so after everything was stopped: the user saw
    a button that "does not react".)
    """

    STOPPING = "stopping everything ..."
    STOPPED = "everything is stopped"
    FAILED = "the stop failed: print(stop.said) says why"

    def __init__(self, view: DemoView, stop) -> None:
        self._stop = stop
        self._pressing = threading.Lock()
        self.done = threading.Event()  # set when the stop has run to its end
        self.pressed = False
        self.said = ""  # what the stop reported, once pressed
        self.url = view.page.url("stop_everything")
        view.page.on("stop_everything", self._pressed)

    def show(self) -> "StopControl":
        from IPython.display import HTML, display

        display(HTML(self.html()))
        return self

    def html(self) -> str:
        """The button. Its press asks the page for the stop as an image, like every action, and
        keeps that image: its arrival is the stop's end, its failure the stop's failure."""
        pressed = (
            "var button=this,answer=new Image();"
            f"button.disabled=true;button.textContent='{self.STOPPING}';"
            f"answer.onload=function(){{button.textContent='{self.STOPPED}'}};"
            f"answer.onerror=function(){{button.textContent='{self.FAILED}'}};"
            f"answer.src='{self.url}&n='+Date.now()"
        )
        return f'<button style="{_BUTTON}" onclick="{pressed}">stop everything</button>'

    def _pressed(self, _: str = "") -> None:
        with self._pressing:
            if self.pressed:
                return
            self.pressed = True
        try:
            self.said = "\n".join(self._stop())
        except Exception as error:
            self.said = f"the stop failed: {error}"
            raise  # the page answers the request with an error, and the button says so
        finally:
            self.done.set()
