"""The live demo's web server: CaP-X's own web application with the cube scene
built and its first layout drawn BEFORE any trial is asked for, and with
three addresses of the demo's own. It runs INSIDE the Ryzers image, started
by capx_cubes_gemini_writer_in_ryzers.sh (word "serve") from /ryzers/cap-x.

    python3 /root/.cache/capx_demo_server_in_ryzers.py <port>

CaP-X (github.com/capgym/cap-x, commit 53e9966, built into the image by AMD's
Ryzers package capx) is not edited. What is used of it:

- create_app() (capx/web/server.py:70) returns CaP-X's web application with
  all its addresses (start a trial, stop it, the events of a trial). CaP-X's
  own start (server.py, main) does nothing more than hand that application to
  uvicorn; this file does the same, on 127.0.0.1 only.
- CaP-X keeps one simulation per process: get_env is cached
  (capx/envs/base.py:87-91), by the form of the call. A trial asks for it as
  get_env(name, privileged=..., enable_render=..., viser_debug=...)
  (capx/envs/tasks/base.py:224), with privileged from the settings file
  (false) and the two others forced to True by CaP-X's web server
  (capx/web/async_trial_runner.py:131-134). build_scene() makes exactly that
  call first, so every trial gets the scene that was built here. Were a trial
  to ask in another form, the scene class refuses to be built a second time
  (capx_demo_scene.py) and the trial fails with that message.
- Whether a trial runs is CaP-X's session manager's to say
  (get_active_session, capx/web/session_manager.py:281-290).

The demo's own addresses, all under /demo:

- POST /demo/new-scene draws a new random layout of the two cubes and answers
  when it is drawn. It is refused with status 409 while CaP-X's session
  manager has a running trial. The layout is drawn in the server's own
  thread, between asking the session manager and answering, with nothing
  awaited in between: no trial can start in that time, so a trial runs either
  on the layout before or on the new one, never on one that is being drawn.
  The server answers nothing else for the time of one draw (printed at the
  start and in every answer, "seconds").
  Right after a trial was stopped on request, CaP-X itself lets the next
  trial reset the simulation at once (it did so in the run
  demo-20261212-114607, trial 4 after the stop of trial 3); a new scene at
  that moment does the same reset and no more.
- GET /demo/scene says whether a drawn layout waits for a trial, whether a
  trial runs, and the number of the newest camera frame.
- GET /demo/camera is the scene's live picture as a stream of JPEG pictures
  (multipart/x-mixed-replace, the form a browser's <img> shows as a moving
  picture). It is the picture for the person who watches, from a camera
  that shows the whole arm; it is not the camera the program and SAM 3 get
  (capx_demo_scene.py, 2.). The newest frame at once, then every newer
  frame when the scene puts it (a frame at every drawn layout, at every
  reset and after every step of the simulation; the steps are held back to
  the clock, so that the arm moves at the real robot's speed and a motion
  gives 20 frames per second: capx_demo_scene.py, 5.). The stream's reader blocks
  until a newer frame exists; a frame nobody fetched in time is replaced,
  not queued. Each part carries the frame's number in the header
  X-Frame-Number.

CaP-X's 3D viewer is not started (the scene class answers CaP-X's hook for
it); this file checks that and refuses to start if the scene has one.

On the stop signal the camera streams are ended first (uvicorn waits for
open answers before it ends; a stream would otherwise keep it up).
"""

import asyncio
import io
import sys
import time

import numpy as np
import uvicorn
from fastapi import HTTPException
from fastapi.responses import StreamingResponse
from PIL import Image

from capx.envs.base import get_env
from capx.web.server import create_app
from capx.web.session_manager import get_session_manager

import capx_demo_scene as demo_scene  # registers the scene with CaP-X
import capx_stack_check_config as check

HOST = "127.0.0.1"
BOUNDARY = "demo-camera-frame"
JPEG_QUALITY = 85


def build_scene():
    """The process's one cube scene, asked for in the form in which CaP-X's
    trials ask for it (see the text at the top)."""
    scene = get_env(check.DEMO_SCENE, privileged=False, enable_render=True, viser_debug=True)
    if not isinstance(scene, demo_scene.DemoCubesScene):
        raise RuntimeError(f"CaP-X built {type(scene).__name__} under the name {check.DEMO_SCENE}, not the demo's scene")
    if hasattr(scene, "viser_server"):
        raise RuntimeError("CaP-X's 3D viewer was started with the scene; it listens on all network interfaces "
                           "without a login, and the demo does not run with it")
    return scene


def jpeg(frame) -> bytes:
    """The camera frame (rows x columns x 3 colour values, as CaP-X renders
    it) as a JPEG picture."""
    out = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(frame)).save(out, format="JPEG", quality=JPEG_QUALITY)
    return out.getvalue()


def camera_part(frames, number):
    """Blocks until the scene holds a frame newer than `number`. Returns its
    number and its part of the stream, or None when no frame will come any
    more."""
    newer = frames.after(number, None)
    if newer is None:
        return None
    number, frame = newer
    picture = jpeg(frame)
    head = (f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(picture)}\r\n"
            f"X-Frame-Number: {number}\r\n\r\n")
    return number, head.encode("ascii") + picture + b"\r\n"


async def camera_parts(frames):
    """The parts of one camera stream: the newest frame first, then each
    newer one. Each wait is one blocking read of the scene's frame holder in
    a worker thread; it ends with a frame or with the holder's close."""
    loop = asyncio.get_running_loop()
    number = 0
    while True:
        part = await loop.run_in_executor(None, camera_part, frames, number)
        if part is None:
            return
        number, data = part
        yield data


def add_demo_addresses(app, scene):
    """Adds the demo's three addresses to CaP-X's application, ahead of
    CaP-X's own: when CaP-X's browser front end is built, the application
    ends with an address that takes every GET path (server.py:556)."""

    async def new_scene():
        if get_session_manager().get_active_session() is not None:
            raise HTTPException(status_code=409, detail="a trial is running; a new scene can be drawn when it has ended")
        # Not awaited and not handed to another thread, on purpose: see the text at the top.
        started = time.monotonic()
        scene.draw_scene()
        return {"status": "drawn", "frame": scene.frames.number, "seconds": round(time.monotonic() - started, 3)}

    async def scene_state():
        return {
            "scene_waits": scene.scene_waits(),
            "trial_runs": get_session_manager().get_active_session() is not None,
            "frame": scene.frames.number,
        }

    async def camera():
        return StreamingResponse(camera_parts(scene.frames),
                                 media_type=f"multipart/x-mixed-replace; boundary={BOUNDARY}")

    routes = app.router.routes
    capx_routes = len(routes)
    app.add_api_route("/demo/new-scene", new_scene, methods=["POST"])
    app.add_api_route("/demo/scene", scene_state, methods=["GET"])
    app.add_api_route("/demo/camera", camera, methods=["GET"], response_model=None)
    added = routes[capx_routes:]
    del routes[capx_routes:]
    routes[0:0] = added


class DemoServer(uvicorn.Server):
    """uvicorn's server; on the stop signal it first ends the camera streams."""

    def __init__(self, config, frames):
        super().__init__(config)
        self._frames = frames

    def handle_exit(self, sig, frame):
        self._frames.close()
        super().handle_exit(sig, frame)


def main(argv):
    if len(argv) != 2 or not argv[1].isdigit():
        print(f"usage: {argv[0]} <port>")
        return 2
    scene = build_scene()
    started = time.monotonic()
    scene.draw_scene()
    print(f"DEMO SCENE READY: the first layout is drawn ({time.monotonic() - started:.2f} s for the draw); "
          "CaP-X's 3D viewer is not started", flush=True)
    app = create_app()
    add_demo_addresses(app, scene)
    DemoServer(uvicorn.Config(app, host=HOST, port=int(argv[1])), scene.frames).run()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
