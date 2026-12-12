"""Tests of the live demo's web server launcher
(scripts/capx_demo_server_in_ryzers.py), which runs inside the Ryzers image.

This computer has no CaP-X, no FastAPI and no uvicorn, so the launcher is
loaded with stand-ins: for CaP-X's get_env, create_app and session manager,
for FastAPI's HTTPException and StreamingResponse, and for uvicorn's Server
and Config. The scene is the real scene class on the stand-in simulation of
tests/test_capx_demo_scene.py. JPEG pictures are made and read with the real
PIL. That the server really starts, draws and streams is proved by starting
it (README, "Live demo").

They prove:
- the scene is asked of CaP-X in the form in which CaP-X's trials ask for it
  (name, then privileged, enable_render and viser_debug by name, with the
  values CaP-X's web server uses), and anything but the demo's scene, or a
  scene with CaP-X's 3D viewer, is refused;
- a camera frame becomes a JPEG picture of the same size, also when it is a
  flipped view as CaP-X hands it out;
- a part of the camera stream holds the boundary, the picture's length, the
  frame's number and the picture; the stream gives the newest frame at once,
  then waits for a newer one, and ends when the frame holder is closed;
- the demo's three addresses stand ahead of CaP-X's;
- "new scene" draws and answers with the new frame's number while no trial
  runs, and is refused with status 409, drawing nothing, while one runs;
- the scene's state names whether a layout waits, whether a trial runs and
  the newest frame's number;
- on the stop signal the camera streams are closed before uvicorn's own
  handling;
- the program builds the scene and draws the first layout before CaP-X's
  application exists, serves on 127.0.0.1 at the port given, and with a
  wrong command builds nothing.

Run: python3 -m unittest discover -s workshops/Franka-CaP-X-SAM3/tests -v
"""

import asyncio
import contextlib
import importlib
import io
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import capx_stack_check_config as check  # noqa: E402
import test_capx_demo_scene as scene_test  # noqa: E402


class HTTPException(Exception):
    def __init__(self, status_code, detail):
        super().__init__(detail)
        self.status_code, self.detail = status_code, detail


class StreamingResponse:
    def __init__(self, content, media_type):
        self.content, self.media_type = content, media_type


class Capx:
    """What the stand-ins for CaP-X and uvicorn hand out and note."""

    def __init__(self):
        self.scene = None
        self.active_session = None
        self.happened = []
        self.asked = []
        self.app = None

    def get_env(self, *args, **kwargs):
        self.asked.append((args, kwargs))
        self.happened.append("get_env")
        return self.scene

    def get_active_session(self):
        return self.active_session

    def create_app(self):
        self.happened.append(("create_app", "layouts drawn", self.scene.draws))
        self.app = App()
        return self.app


class App:
    """Stand-in for CaP-X's application: it has two addresses of CaP-X."""

    def __init__(self):
        self.router = types.SimpleNamespace(routes=["capx start-trial", "capx every GET path"])

    def add_api_route(self, path, endpoint, methods, **options):
        self.router.routes.append((path, endpoint, tuple(methods), options))


CAPX = Capx()


class Config:
    def __init__(self, app, host, port):
        self.app, self.host, self.port = app, host, port


class Server:
    def __init__(self, config):
        self.config = config

    def handle_exit(self, sig, frame):
        CAPX.happened.append(("uvicorn handle_exit", sig))

    def run(self):
        CAPX.happened.append(("run", self.config.host, self.config.port, self.config.app is CAPX.app))


def loaded():
    def module(name, **names):
        made = types.ModuleType(name)
        for key, value in names.items():
            setattr(made, key, value)
        return made

    stand_ins = {
        "uvicorn": module("uvicorn", Server=Server, Config=Config),
        "fastapi": module("fastapi", HTTPException=HTTPException),
        "fastapi.responses": module("fastapi.responses", StreamingResponse=StreamingResponse),
        "capx": module("capx"),
        "capx.envs": module("capx.envs"),
        "capx.envs.base": module("capx.envs.base", get_env=CAPX.get_env),
        "capx.web": module("capx.web"),
        "capx.web.server": module("capx.web.server", create_app=CAPX.create_app),
        "capx.web.session_manager": module("capx.web.session_manager", get_session_manager=lambda: CAPX),
        "capx_demo_scene": scene_test.SCENE,
    }
    with mock.patch.dict(sys.modules, stand_ins):
        sys.modules.pop("capx_demo_server_in_ryzers", None)
        return importlib.import_module("capx_demo_server_in_ryzers")


LAUNCHER = loaded()


def fresh(**settings):
    """A new scene on the stand-in simulation, as CaP-X's web server asks for it, and nothing noted."""
    CAPX.scene = scene_test.new_scene(viser_debug=True, enable_render=True, **settings)
    CAPX.active_session = None
    CAPX.happened.clear()
    CAPX.asked.clear()
    CAPX.app = None
    return CAPX.scene


def picture(rows=4, columns=6):
    return (np.arange(rows * columns * 3) % 256).astype(np.uint8).reshape(rows, columns, 3)


class BuildSceneTest(unittest.TestCase):
    def test_the_scene_is_asked_of_capx_in_the_form_of_capx_trials(self):
        scene = fresh()
        self.assertIs(LAUNCHER.build_scene(), scene)
        # capx/envs/tasks/base.py:224; the two True are forced by capx/web/async_trial_runner.py:131-134.
        self.assertEqual(CAPX.asked, [(("franka_demo_cubes_low_level",),
                                       {"privileged": False, "enable_render": True, "viser_debug": True})])
        self.assertEqual(check.DEMO_SCENE, "franka_demo_cubes_low_level")

    def test_another_simulation_and_a_scene_with_the_viewer_are_refused(self):
        fresh()
        CAPX.scene = scene_test.CapxCubes()
        with self.assertRaises(RuntimeError):
            LAUNCHER.build_scene()
        scene = fresh()
        scene.viser_server = object()
        with self.assertRaisesRegex(RuntimeError, "3D viewer"):
            LAUNCHER.build_scene()


class CameraTest(unittest.TestCase):
    def test_a_frame_becomes_a_jpeg_picture_of_the_same_size_also_as_a_flipped_view(self):
        frame = picture()
        for given in (frame, frame[::-1]):
            data = LAUNCHER.jpeg(given)
            self.assertEqual(data[:2], b"\xff\xd8")
            with Image.open(io.BytesIO(data)) as read:
                self.assertEqual((read.size, read.mode), ((6, 4), "RGB"))

    def test_a_part_holds_the_boundary_the_length_the_frames_number_and_the_picture(self):
        frames = scene_test.SCENE.NewestFrame()
        frames.put(picture())
        frames.put(picture(8, 8))
        number, part = LAUNCHER.camera_part(frames, 0)
        self.assertEqual(number, 2)
        head, _, rest = part.partition(b"\r\n\r\n")
        data = LAUNCHER.jpeg(picture(8, 8))
        self.assertEqual(head.decode("ascii").split("\r\n"), [
            "--demo-camera-frame", "Content-Type: image/jpeg", f"Content-Length: {len(data)}", "X-Frame-Number: 2"])
        self.assertEqual(rest, data + b"\r\n")
        frames.close()
        self.assertIsNone(LAUNCHER.camera_part(frames, 0))

    def test_the_stream_gives_the_newest_frame_at_once_waits_for_a_newer_one_and_ends_at_the_close(self):
        frames = scene_test.SCENE.NewestFrame()
        frames.put(picture())

        async def read():
            loop = asyncio.get_running_loop()
            parts = LAUNCHER.camera_parts(frames)
            first = await asyncio.wait_for(parts.__anext__(), 10)
            waiting = asyncio.ensure_future(parts.__anext__())
            await loop.run_in_executor(None, frames.put, picture(8, 8))
            second = await asyncio.wait_for(waiting, 10)
            ended = asyncio.ensure_future(parts.__anext__())
            await loop.run_in_executor(None, frames.close)
            with self.assertRaises(StopAsyncIteration):
                await asyncio.wait_for(ended, 10)
            return first, second

        first, second = asyncio.run(read())
        self.assertIn(b"X-Frame-Number: 1\r\n", first)
        self.assertIn(b"X-Frame-Number: 2\r\n", second)
        self.assertTrue(second.endswith(LAUNCHER.jpeg(picture(8, 8)) + b"\r\n"))


class AddressesTest(unittest.TestCase):
    def setUp(self):
        self.scene = fresh()
        self.app = App()
        LAUNCHER.add_demo_addresses(self.app, self.scene)
        self.routes = self.app.router.routes
        self.new_scene, self.scene_state, self.camera = (route[1] for route in self.routes[:3])

    def test_the_demos_three_addresses_stand_ahead_of_capx_own(self):
        self.assertEqual([(route[0], route[2]) for route in self.routes[:3]],
                         [("/demo/new-scene", ("POST",)), ("/demo/scene", ("GET",)), ("/demo/camera", ("GET",))])
        self.assertEqual(self.routes[3:], ["capx start-trial", "capx every GET path"])

    def test_new_scene_draws_and_answers_with_the_new_frames_number_while_no_trial_runs(self):
        answer = asyncio.run(self.new_scene())
        self.assertEqual((answer["status"], answer["frame"]), ("drawn", 1))
        self.assertGreaterEqual(answer["seconds"], 0)
        self.assertEqual(self.scene.draws, 1)
        self.assertTrue(self.scene.scene_waits())
        self.assertEqual(asyncio.run(self.new_scene())["frame"], 2)
        # The trial's reset places the cubes where the layout drawn last has them.
        shown = dict(self.scene.robosuite_env.placed)
        self.assertEqual(self.scene.reset()[0]["cubes"], shown)
        self.assertFalse(self.scene.scene_waits())

    def test_new_scene_is_refused_with_409_and_draws_nothing_while_a_trial_runs(self):
        CAPX.active_session = object()
        with self.assertRaises(HTTPException) as refused:
            asyncio.run(self.new_scene())
        self.assertEqual(refused.exception.status_code, 409)
        self.assertEqual(self.scene.draws, 0)
        self.assertFalse(self.scene.scene_waits())

    def test_the_scenes_state_names_the_waiting_layout_the_trial_and_the_newest_frame(self):
        self.assertEqual(asyncio.run(self.scene_state()), {"scene_waits": False, "trial_runs": False, "frame": 0})
        asyncio.run(self.new_scene())
        CAPX.active_session = object()
        self.assertEqual(asyncio.run(self.scene_state()), {"scene_waits": True, "trial_runs": True, "frame": 1})

    def test_the_camera_address_answers_with_a_stream_of_this_scenes_frames(self):
        answer = asyncio.run(self.camera())
        self.assertIsInstance(answer, StreamingResponse)
        self.assertEqual(answer.media_type, "multipart/x-mixed-replace; boundary=demo-camera-frame")
        self.scene.frames.close()

        async def all_parts():
            return [part async for part in answer.content]

        self.assertEqual(asyncio.run(all_parts()), [])


class ServerTest(unittest.TestCase):
    def test_on_the_stop_signal_the_camera_streams_are_closed_before_uvicorns_own_handling(self):
        scene = fresh()
        scene.frames.put("shown")
        server = LAUNCHER.DemoServer(Config(App(), "127.0.0.1", 8200), scene.frames)
        closed_when_uvicorn_handled = []
        with mock.patch.object(Server, "handle_exit",
                               lambda self, sig, frame: closed_when_uvicorn_handled.append(scene.frames.after(0, 0))):
            server.handle_exit(15, None)
        self.assertEqual(closed_when_uvicorn_handled, [None])

    def run_main(self, *words):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = LAUNCHER.main(["capx_demo_server_in_ryzers.py", *words])
        return status, output.getvalue()

    def test_the_program_draws_the_first_layout_before_capx_application_exists_and_serves_on_this_computer_only(self):
        scene = fresh()
        status, printed = self.run_main("8200")
        self.assertEqual(status, 0)
        self.assertEqual(CAPX.happened, ["get_env", ("create_app", "layouts drawn", 1), ("run", "127.0.0.1", 8200, True)])
        self.assertTrue(scene.scene_waits())
        self.assertTrue(printed.startswith("DEMO SCENE READY: the first layout is drawn ("))
        self.assertEqual([route[0] for route in CAPX.app.router.routes[:3]],
                         ["/demo/new-scene", "/demo/scene", "/demo/camera"])
        self.assertEqual(LAUNCHER.HOST, "127.0.0.1")

    def test_a_wrong_command_builds_nothing(self):
        fresh()
        for words in ((), ("8200", "more"), ("port",)):
            status, printed = self.run_main(*words)
            self.assertEqual(status, 2)
            self.assertTrue(printed.startswith("usage: "))
        self.assertEqual(CAPX.happened, [])


if __name__ == "__main__":
    unittest.main()
