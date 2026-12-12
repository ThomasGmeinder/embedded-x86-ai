"""Tests of the live demo's cube scene (scripts/capx_demo_scene.py), its two
tasks (scripts/capx_demo_tasks.py) and their two kinds of settings
(demo-red-on-green and demo-green-on-red in scripts/capx_stack_check_config.py).

This computer has no CaP-X and no robosuite, so the two modules are loaded
with stand-ins, as tests/test_capx_franka_api_with_fixes.py does:
- CapxCubes for CaP-X's cube simulation (FrankaRobosuiteCubesLowLevel,
  capx/envs/simulators/robosuite_cubes.py at CaP-X commit 53e9966): it calls
  the viewer hook as its last step (:117), its reset resets the simulator
  and returns an observation and an info (:119-154), its _record_frame adds
  a frame only while a trial records (robosuite_base.py:354-364), every
  step goes through _do_robosuite_step, which hands the action to
  robosuite's step (:131-138), _step_once records a frame at every fifth
  step while a trial records (:140-156), and its
  reward and check ask the simulator (robosuite_cubes.py:191-197). Its
  render() gives a picture only in the thread of the last reset: robosuite
  builds a new render context at every reset and makes it current in that
  thread alone (robosuite/environments/base.py:338-340,
  robosuite/utils/binding_utils.py:83-84);
- Sim for robosuite's simulator object, of which the scene uses render()
  (binding_utils.py:1106): the picture of the camera named, bottom row
  first as MuJoCo gives it, only in the thread of the last reset, and it
  notes what was asked;
- World for robosuite's Stack: staged_rewards with the three conditions of
  robosuite/environments/manipulation/stack.py:283-316 (the cube called
  cubeA is not in the gripper, its center is more than 0.04 m above the
  table, it touches cubeB), the reward of :261-270 and the check of
  :496-497; its reset makes new cube objects, registers them with the
  sampler and places them where the sampler says (:377-379 and :420-427);
  its step notes what it was given, and it names the time one step
  simulates (control_timestep, robosuite/environments/base.py:207);
- Clock for the clock and for the wait that holds a step back: a number
  that moves on only when a test or a wait moves it, so no test waits for
  real time;
- Sampler for the sampler CaP-X gives robosuite's Stack
  (robosuite_cubes.py:103-114; robosuite/utils/placement_samplers.py:56-72
  and :221-309), with another layout at every call;
- CapxTask for CaP-X's task class, a register_env that notes what is
  registered, and an empty module in place of the interface with the fixes
  (it has its own tests).

They prove:
- the scene is registered under the name the settings files use;
- CaP-X's viewer hook is answered with "no viewer" also when a viewer is
  asked for, so no viewer object exists;
- for a layout drawn ahead the next reset is CaP-X's reset again, with the
  cubes placed where that layout has them and no new random layout asked of
  CaP-X's sampler; the layout is used once; a reset without one places the
  cubes at random as CaP-X's does; every reset and every drawn layout puts
  one live picture into the holder of the newest frame;
- the live picture is the one of the observer camera (robosuite's camera
  in front of the robot), asked for in CaP-X's picture size without depth and
  turned upright; CaP-X's own render() and its recorded frames are not used
  for it and not changed by it;
- the scene registers one change of the model text with the simulator, in
  the place robosuite has for it (set_xml_processor, robosuite/environments/
  base.py:209-216); it turns the observer camera 45 degrees to the camera's
  own right (the direction in which it looks turns to its right) and carries
  it by the same angle around the vertical line through the table's centre,
  so that the camera itself travels to its left and stands at the same
  distance and height, facing that line as before; it changes no other
  camera; an angle of the other sign turns it to its left; robosuite's front
  camera looks at the robot from the front, and the turned one stands in
  front of the robot's right side; the same change gives that camera, and
  no other, an opening angle of 39.5 degrees, which enlarges the picture
  1.154 times against the 45 degrees it has; a model text without that
  camera, or with two of them, is refused;
- a trial that resets in its own thread can render there although the
  layout was drawn in another thread (the fault of the run
  demo-20261212-125027, trial 1), and a new layout can be drawn in the
  first thread afterwards;
- the class in front of CaP-X's sampler passes everything on to it, keeps
  the places handed out last by the cubes' names, hands a kept layout out
  once with the cube objects of that reset, and fails on a layout that does
  not name a cube;
- every step of CaP-X's simulation is CaP-X's own step as CaP-X asks
  robosuite for it, then a wait until the clock has caught up with the time
  robosuite says the step simulated, then one live picture of that moment;
  a drawn layout and a reset are not held back; CaP-X's recording of its
  own frames is CaP-X's own function, records what it recorded before and
  puts no live picture;
- the pace: a motion of n steps takes n steps' time on the clock, with the
  program's work between two steps and a late return from a wait made up
  for; a pause is not made up for by moving faster afterwards; a step that
  takes longer to compute than it simulates does not wait, a delay shorter
  than one step is caught up and a longer one is not;
- the holder gives a reader the newest frame once it is newer than the one
  the reader has, wakes a reader that waits, and answers None at its limit;
  it names the number of its newest frame, and a close wakes a reader that
  waits without a limit and answers every later reader with None; asked
  whether it is closed it says so at once when it is and at its limit when
  it is not, and a close ends that wait;
- for red on green the simulator is asked as it stands; for green on red it
  is asked with the two cubes' names and body numbers exchanged, and has its
  own again afterwards, also when the question fails; a green cube standing
  on the red one is "completed" with reward 1.0 for green on red and not for
  red on green, and the other way round;
- a second scene in the same process and an unknown order are refused;
- each task sets its order on the scene before CaP-X's reset runs and hands
  back what that returns; another simulation is refused; the green-on-red
  task's prompt and reference program are CaP-X's with the colours
  exchanged, the red-on-green task's are CaP-X's own;
- the colour exchange changes colour words only, turns CaP-X's reference
  program into one that grasps the green cube and sets it on the red one at
  the height both cubes' sizes give, and refuses a text with one colour or
  with a capital colour word;
- the settings of each demo kind are those of gpt-oss-fixes with the
  simulation, the task class and the results folder changed, and for green
  on red the prompt; the command writes them and names their results
  folders, with and without the solver patch.

Run: python3 -m unittest discover -s workshops/Franka-CaP-X-SAM3/tests -v
"""

import contextlib
import importlib
import io
import math
import os
import re
import shutil
import sys
import tempfile
import threading
import types
import unittest
import xml.etree.ElementTree as ElementTree
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import capx_stack_check_config as check  # noqa: E402
import test_capx_stack_check_config as config_test  # noqa: E402

RED, GREEN = 11, 12  # the made-up world's body numbers of the two cubes


class Cube:
    """Stand-in for one of robosuite's cube objects: its name."""

    def __init__(self, name):
        self.name = name


class Sampler:
    """Stand-in for the sampler CaP-X gives robosuite's Stack (see the text
    at the top): reset() forgets the cubes, add_objects() takes the new
    ones, sample() gives each a place, another one at every call."""

    def __init__(self):
        self.mujoco_objects = []
        self.samples = 0

    def reset(self):
        self.mujoco_objects = []

    def add_objects(self, cubes):
        self.mujoco_objects.extend(cubes)

    def sample(self):
        self.samples += 1
        return {cube.name: ((0.1 * self.samples, 0.01 * index, 0.83), (1.0, 0.0, 0.0, 0.0), cube)
                for index, cube in enumerate(self.mujoco_objects)}


class Sim:
    """Stand-in for robosuite's simulator object (see the text at the top)."""

    def __init__(self, world):
        self.world = world
        self.asked = []

    def render(self, width=None, height=None, *, camera_name=None, depth=False):
        if threading.get_ident() != self.world.render_thread:
            raise AssertionError("a picture was asked for in another thread than the one of the last reset")
        self.asked.append((camera_name, width, height, depth))
        return [("bottom row", camera_name, self.world.resets), ("top row", camera_name, self.world.resets)]


class World:
    """Stand-in for robosuite's Stack (see the text at the top)."""

    def __init__(self):
        self.sim = Sim(self)
        self.resets = 0
        self.cubeA, self.cubeB = "red", "green"
        self.cubeA_body_id, self.cubeB_body_id = RED, GREEN
        # Each cube's center above the table as it lies there (half sides 0.02 and 0.025, stack.py:179-180).
        self.height = {RED: 0.02, GREEN: 0.025}
        self.held = None
        self.touching = False
        self.fails = False
        self.asked_as = []
        self.placement_initializer = Sampler()
        self.cubes = []
        self.placed = None
        self.placed_cubes = None
        self.render_thread = None
        # The table top's centre, robosuite's value for Stack (printed by the real simulation:
        # runs/camera-probe-1/job.log, "table top centre at [0. 0. 0.8]").
        self.table_offset = np.array([0.0, 0.0, 0.8])
        self.model_text_changes = []
        # The time one step simulates: 1 / the control rate of 20 per second (robosuite/environments/base.py:100 and :207).
        self.control_timestep = 0.05
        self.steps = []
        self.on_step = None

    def step(self, action, skip_render_images=False):
        self.steps.append((action, skip_render_images))
        if self.on_step is not None:
            self.on_step()

    def set_xml_processor(self, processor):
        # robosuite keeps them in a list and gives each the model text before a simulation is
        # built from it (robosuite/environments/base.py:209-216 and :249-250).
        self.model_text_changes.append(processor)

    def reset(self):
        self.resets += 1
        self.cubes = [Cube("cubeA"), Cube("cubeB")]
        self.placement_initializer.reset()
        self.placement_initializer.add_objects(self.cubes)
        placements = self.placement_initializer.sample()
        self.placed = {name: (position, quaternion) for name, (position, quaternion, _) in placements.items()}
        self.placed_cubes = [cube for _, _, cube in placements.values()]
        self.render_thread = threading.get_ident()

    def staged_rewards(self):
        self.asked_as.append((self.cubeA, self.cubeB, self.cubeA_body_id, self.cubeB_body_id))
        if self.fails:
            raise RuntimeError("the simulator failed")
        grasping = self.held == self.cubeA
        r_lift = 1.0 if self.height[self.cubeA_body_id] > 0.04 else 0.0
        r_stack = 2.0 if not grasping and r_lift > 0 and self.touching else 0
        return (0.25 if grasping else 0.0), r_lift, r_stack

    def reward(self, action=None):
        return max(self.staged_rewards()) * 1.0 / 2.0

    def _check_success(self):
        return self.staged_rewards()[2] > 0

    def names(self):
        return self.cubeA, self.cubeB, self.cubeA_body_id, self.cubeB_body_id


class CapxCubes:
    """Stand-in for CaP-X's cube simulation (see the text at the top)."""

    def __init__(self, controller_cfg="panda_joint_ctrl.json", max_steps=1500, seed=None, viser_debug=False,
                 privileged=False, enable_render=False):
        self.built_with = {"viser_debug": viser_debug, "privileged": privileged, "enable_render": enable_render}
        self._render_width, self._render_height = 512, 512  # robosuite_base.py:57-58
        self._frame_buffer = []
        self._record_frames = False
        self._sim_step_count = 0
        self._subsample_rate = 5  # robosuite_base.py:38 and :71
        self.draws = 0
        self.robosuite_env = World()
        self.viewer_asked = []
        self._init_viser_debug(viser_debug)

    def _init_viser_debug(self, viser_debug):
        self.viewer_asked.append(viser_debug)
        if viser_debug:
            self.viser_server = object()

    def reset(self, *, seed=None, options=None):
        self.draws += 1
        self.robosuite_env.reset()
        return ({"layout": self.draws, "cubes": dict(self.robosuite_env.placed)},
                {"task_prompt": "Place the primary cube on top of the secondary cube."})

    def render(self):
        if threading.get_ident() != self.robosuite_env.render_thread:
            raise AssertionError("a picture was asked for in another thread than the one of the last reset")
        return ("picture", self.draws, len(self._frame_buffer))

    def _record_frame(self):
        if not self._record_frames:
            return
        self._frame_buffer.append(("recorded", len(self._frame_buffer)))

    def _do_robosuite_step(self, action):
        # robosuite_base.py:131-138, without a viewer: robosuite renders its own camera pictures
        # only for a step whose frame CaP-X records.
        if self._record_frames and self._sim_step_count % self._subsample_rate == 0:
            self.robosuite_env.step(action)
        else:
            self.robosuite_env.step(action, skip_render_images=True)

    def _step_once(self):
        # robosuite_base.py:140-156, without a viewer.
        self._do_robosuite_step("action")
        if self._record_frames and self._sim_step_count % self._subsample_rate == 0:
            self._record_frame()
        self._sim_step_count += 1

    def compute_reward(self):
        return self.robosuite_env.reward(action=None)

    def task_completed(self):
        return self.robosuite_env._check_success()


class CapxTask:
    """Stand-in for CaP-X's task class FrankaPickPlaceCodeEnv."""

    prompt = config_test.PROMPT
    oracle_code = config_test.ORACLE

    def __init__(self, low_level_env):
        self.low_level_env = low_level_env
        self.capx_resets = []

    def reset(self, *, seed=None, options=None):
        self.capx_resets.append((getattr(self.low_level_env, "order", None), seed, options))
        return {"observation": 1}, {"task_prompt": self.prompt}


def loaded():
    """The scene module, the tasks module, what was registered with CaP-X and
    the stand-in for the interface module, loaded with the stand-ins and
    taken out of Python's list of loaded modules again."""
    registered = {}

    def module(name, **names):
        made = types.ModuleType(name)
        for key, value in names.items():
            setattr(made, key, value)
        return made

    fixes = module(check.FIXES_MODULE)
    stand_ins = {
        "capx": module("capx"),
        "capx.envs": module("capx.envs"),
        "capx.envs.base": module("capx.envs.base", register_env=registered.__setitem__),
        "capx.envs.simulators": module("capx.envs.simulators"),
        "capx.envs.simulators.robosuite_cubes": module("capx.envs.simulators.robosuite_cubes",
                                                       FrankaRobosuiteCubesLowLevel=CapxCubes),
        "capx.envs.tasks": module("capx.envs.tasks"),
        "capx.envs.tasks.franka": module("capx.envs.tasks.franka"),
        "capx.envs.tasks.franka.franka_pick_place": module(
            "capx.envs.tasks.franka.franka_pick_place", PROMPT=config_test.PROMPT, ORACLE_CODE=config_test.ORACLE,
            FrankaPickPlaceCodeEnv=CapxTask),
        check.FIXES_MODULE: fixes,
    }
    with mock.patch.dict(sys.modules, stand_ins):
        for name in ("capx_demo_scene", check.DEMO_TASKS_MODULE):
            sys.modules.pop(name, None)
        scene = importlib.import_module("capx_demo_scene")
        tasks = importlib.import_module(check.DEMO_TASKS_MODULE)
    return scene, tasks, registered, fixes


SCENE, TASKS, REGISTERED, FIXES = loaded()
RED_ON_GREEN, GREEN_ON_RED = check.DEMO_ORDERS


def new_scene(**settings):
    SCENE.DemoCubesScene._built = False
    return SCENE.DemoCubesScene(**settings)


def live(resets):
    """The live picture after so many resets of the stand-in simulator: the
    observer camera's picture, turned upright (top row first)."""
    return [("top row", SCENE.OBSERVER_CAMERA, resets), ("bottom row", SCENE.OBSERVER_CAMERA, resets)]


class Clock:
    """Stand-in for the clock and for the wait that holds a step back (see
    the text at the top). wait() notes how long it was asked to wait, moves
    the time on by that and by `late_s` (a wait that returns late), and
    answers "not closed"."""

    def __init__(self):
        self.now_s = 1000.0
        self.waits = []
        self.late_s = 0.0
        self.at_wait = None

    def now(self):
        return self.now_s

    def passes(self, seconds):
        self.now_s += seconds

    def wait(self, seconds):
        if self.at_wait is not None:
            self.at_wait()
        self.waits.append(round(seconds, 6))
        self.now_s += seconds + self.late_s
        return False


def paced_scene(step_takes_s=0.004):
    """A scene whose pace runs on a Clock, and that clock; computing one
    step of the stand-in simulator takes `step_takes_s` seconds on it."""
    scene, clock = new_scene(), Clock()
    scene.pace = SCENE.StepPace(clock.now, clock.wait)
    scene.robosuite_env.on_step = lambda: clock.passes(step_takes_s)
    return scene, clock


class RegistrationTest(unittest.TestCase):
    def test_the_scene_is_registered_under_the_name_the_settings_use(self):
        self.assertEqual(REGISTERED, {check.DEMO_SCENE: SCENE.DemoCubesScene})
        self.assertEqual(check.DEMO_SCENE, "franka_demo_cubes_low_level")
        self.assertTrue(issubclass(SCENE.DemoCubesScene, CapxCubes))

    def test_a_second_scene_in_the_same_process_is_refused(self):
        new_scene()
        with self.assertRaises(RuntimeError):
            SCENE.DemoCubesScene()


class ViewerTest(unittest.TestCase):
    def test_capx_hook_is_answered_with_no_viewer_whatever_is_asked(self):
        # CaP-X's web server asks for the viewer with every trial (capx/web/async_trial_runner.py:131-134).
        for asked in (True, False):
            scene = new_scene(viser_debug=asked, enable_render=True)
            self.assertEqual(scene.built_with["viser_debug"], asked)
            self.assertEqual(scene.viewer_asked, [False])
            # What CaP-X looks for before every use of the viewer (robosuite_base.py:134, :151, :166, :201).
            self.assertFalse(hasattr(scene, "viser_server"))


class LayoutTest(unittest.TestCase):
    def test_a_layout_drawn_ahead_is_placed_again_by_capx_reset_when_the_trial_starts(self):
        scene = new_scene()
        world = scene.robosuite_env
        self.assertIsInstance(world.placement_initializer, SCENE.LayoutSampler)
        self.assertFalse(scene.scene_waits())
        scene.draw_scene()
        shown, shown_cubes = dict(world.placed), world.cubes
        self.assertTrue(scene.scene_waits())
        # .samples is CaP-X's sampler's count of the layouts it drew.
        self.assertEqual((scene.draws, world.placement_initializer.samples), (1, 1))
        self.assertEqual(scene.frames.after(0, 0), (1, live(1)))
        observation, info = scene.reset(seed=5)
        # CaP-X's reset ran again: a new simulation with new cube objects, placed where the layout
        # shown has them, and CaP-X's sampler was not asked for a new layout.
        self.assertEqual((scene.draws, world.placement_initializer.samples), (2, 1))
        self.assertEqual(observation, {"layout": 2, "cubes": shown})
        self.assertEqual(world.placed, shown)
        self.assertEqual(world.placed_cubes, world.cubes)
        self.assertIsNot(world.cubes[0], shown_cubes[0])
        self.assertEqual(info, {"task_prompt": "Place the primary cube on top of the secondary cube."})
        self.assertFalse(scene.scene_waits())
        self.assertEqual(scene.frames.after(1, 0), (2, live(2)))
        # The layout is used once: the reset after it places the cubes at random again.
        observation, _ = scene.reset()
        self.assertEqual((scene.draws, world.placement_initializer.samples), (3, 2))
        self.assertNotEqual(observation["cubes"], shown)

    def test_a_trial_that_resets_in_its_own_thread_can_render_there(self):
        # The fault of the run demo-20261212-125027, trial 1: the layout was drawn in the web
        # server's thread and handed to the trial without a reset in the trial's thread.
        scene = new_scene()
        scene.draw_scene()
        shown = dict(scene.robosuite_env.placed)
        got = []

        def trial():
            observation, _ = scene.reset()
            got.append((observation["cubes"], scene.render(), scene.observer_picture()))

        thread = threading.Thread(target=trial)
        thread.start()
        thread.join(10)
        self.assertEqual(got, [(shown, ("picture", 2, 0), live(2))])
        # The trial's reset put its live picture, taken in the trial's thread.
        self.assertEqual(scene.frames.after(1, 0), (2, live(2)))
        # The stand-ins do refuse a picture in this thread now, as robosuite's renderer would give none.
        for picture in (scene.render, scene.observer_picture):
            with self.assertRaises(AssertionError):
                picture()
        # A new layout after the trial, drawn in this thread again.
        scene.draw_scene()
        self.assertEqual(scene.frames.after(2, 0), (3, live(3)))

    def test_a_reset_without_a_waiting_layout_places_the_cubes_at_random_as_capx_does_and_shows_it(self):
        scene = new_scene()
        observation, _ = scene.reset(seed=3)
        self.assertEqual((observation["layout"], scene.draws, scene.robosuite_env.placement_initializer.samples), (1, 1, 1))
        self.assertEqual(observation["cubes"], scene.robosuite_env.placed)
        self.assertEqual(scene.frames.after(0, 0), (1, live(1)))
        self.assertFalse(scene.scene_waits())

    def test_drawing_twice_keeps_the_last_layout(self):
        scene = new_scene()
        scene.draw_scene()
        first = dict(scene.robosuite_env.placed)
        scene.draw_scene()
        second = dict(scene.robosuite_env.placed)
        self.assertNotEqual(first, second)
        self.assertEqual(scene.reset()[0]["cubes"], second)


class LayoutSamplerTest(unittest.TestCase):
    def setUp(self):
        self.capx = Sampler()
        self.sampler = SCENE.LayoutSampler(self.capx)

    def test_everything_goes_on_to_capx_sampler_and_the_places_handed_out_last_are_kept(self):
        self.assertIsNone(self.sampler.drawn)
        cubes = [Cube("cubeA"), Cube("cubeB")]
        self.sampler.add_objects(cubes)
        self.assertEqual(self.capx.mujoco_objects, cubes)
        placements = self.sampler.sample()
        self.assertEqual(self.capx.samples, 1)
        self.assertEqual([place[2] for place in placements.values()], cubes)
        self.assertEqual(self.sampler.drawn, {name: place[:2] for name, place in placements.items()})
        self.sampler.reset()
        self.assertEqual(self.capx.mujoco_objects, [])
        with self.assertRaises(AttributeError):
            self.sampler.no_such_thing

    def test_a_kept_layout_is_handed_out_once_with_the_cubes_of_that_reset(self):
        self.sampler.add_objects([Cube("cubeA"), Cube("cubeB")])
        self.sampler.sample()
        layout = self.sampler.drawn
        self.sampler.reset()
        new = [Cube("cubeA"), Cube("cubeB")]
        self.sampler.add_objects(new)
        self.sampler.repeat(layout)
        self.assertEqual(self.sampler.sample(), {"cubeA": (*layout["cubeA"], new[0]), "cubeB": (*layout["cubeB"], new[1])})
        self.assertEqual(self.capx.samples, 1)
        self.assertEqual(self.sampler.drawn, layout)
        # Once: the next places are CaP-X's sampler's again.
        self.assertNotEqual({name: place[:2] for name, place in self.sampler.sample().items()}, layout)
        self.assertEqual(self.capx.samples, 2)

    def test_a_layout_that_does_not_name_a_cube_fails(self):
        self.sampler.add_objects([Cube("cubeA"), Cube("cubeC")])
        self.sampler.repeat({"cubeA": ((0.1, 0.0, 0.83), (1.0, 0.0, 0.0, 0.0))})
        with self.assertRaises(KeyError):
            self.sampler.sample()


class StepTest(unittest.TestCase):
    def test_every_step_is_capx_own_then_held_back_to_the_clock_and_then_shown(self):
        scene, clock = paced_scene()
        world = scene.robosuite_env
        scene.draw_scene()
        scene.reset()  # the live pictures 1 and 2
        # A drawn layout and a reset are not held back.
        self.assertEqual(clock.waits, [])
        shown_at_wait = []
        clock.at_wait = lambda: shown_at_wait.append(scene.frames.number)
        began = clock.now_s
        for _ in range(3):
            scene._step_once()
        # CaP-X's own step ran each time, asked of robosuite as CaP-X asks when it records no frame.
        self.assertEqual(world.steps, [("action", True)] * 3)
        # Computing a step took 0.004 s of the 0.05 s it simulates: each waited for the rest ...
        self.assertEqual(clock.waits, [0.046, 0.046, 0.046])
        self.assertAlmostEqual(clock.now_s - began, 3 * 0.05, places=9)
        # ... and put its live picture after the wait, not before: one picture per step.
        self.assertEqual(shown_at_wait, [2, 3, 4])
        self.assertEqual(scene.frames.after(4, 0), (5, live(2)))

    def test_the_time_one_step_simulates_is_the_one_robosuite_names(self):
        scene, clock = paced_scene()
        scene.reset()
        scene.robosuite_env.control_timestep = 0.1
        scene._step_once()
        self.assertEqual(clock.waits, [0.096])

    def test_capx_recording_of_its_own_frames_is_capx_own_and_puts_no_live_picture(self):
        self.assertIs(SCENE.DemoCubesScene._record_frame, CapxCubes._record_frame)
        scene, clock = paced_scene()
        scene.reset()  # the live picture 1
        scene._record_frames = True
        scene._record_frame()
        self.assertEqual(scene.frames.number, 1)
        for _ in range(6):
            scene._step_once()
        # CaP-X recorded its frames as before: the one asked for, and one at the first and the sixth step ...
        self.assertEqual(scene._frame_buffer, [("recorded", 0), ("recorded", 1), ("recorded", 2)])
        # ... with robosuite's own pictures rendered for those two steps alone ...
        self.assertEqual([skipped for _, skipped in scene.robosuite_env.steps], [False, True, True, True, True, False])
        # ... and the live pictures are one per step, six.
        self.assertEqual(scene.frames.number, 7)
        self.assertEqual(len(clock.waits), 6)


class PaceTest(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.pace = SCENE.StepPace(self.clock.now, self.clock.wait)

    def step(self, takes_s, simulates_s=0.05):
        self.pace.step_begins(simulates_s)
        self.clock.passes(takes_s)
        self.pace.step_ended(simulates_s)

    def test_a_motion_of_n_steps_takes_n_steps_time_on_the_clock(self):
        began = self.clock.now_s
        for _ in range(20):
            self.step(0.004)
            self.clock.passes(0.001)  # the program's own work before its next step
        # The first step waits for the rest of its time, each later one also makes up for that work.
        self.assertEqual(self.clock.waits, [0.046] + [0.045] * 19)
        self.assertAlmostEqual(self.clock.now_s - began, 20 * 0.05 + 0.001, places=9)

    def test_a_wait_that_returns_late_is_made_up_for_by_the_next_one(self):
        self.clock.late_s = 0.002
        began = self.clock.now_s
        for _ in range(10):
            self.step(0.004)
        self.assertEqual(self.clock.waits, [0.046] + [0.044] * 9)
        self.assertAlmostEqual(self.clock.now_s - began, 10 * 0.05 + 0.002, places=9)

    def test_a_pause_is_not_made_up_for_by_moving_faster_afterwards(self):
        self.step(0.004)
        self.clock.passes(2.0)  # the program writes, asks SAM 3 or plans a path
        began = self.clock.now_s
        for _ in range(3):
            self.step(0.004)
        # The motion after the pause takes its full time again, from its first step on.
        self.assertEqual(self.clock.waits, [0.046] * 4)
        self.assertAlmostEqual(self.clock.now_s - began, 3 * 0.05, places=9)

    def test_a_step_slower_than_the_clock_does_not_wait_and_only_a_short_delay_is_caught_up(self):
        self.step(0.07)  # 0.02 s longer than it simulates
        self.assertEqual(self.clock.waits, [])
        self.step(0.004)  # catches the 0.02 s up
        self.assertEqual(self.clock.waits, [0.026])
        self.step(0.2)  # 0.15 s longer than it simulates: more than one step
        self.step(0.004)  # not caught up: this step takes its own full time
        self.assertEqual(self.clock.waits, [0.026, 0.046])

    def test_the_time_a_step_simulates_is_the_one_given(self):
        self.step(0.004, simulates_s=0.25)
        self.assertEqual(self.clock.waits, [0.246])


class FrameTest(unittest.TestCase):
    def test_the_scenes_pace_runs_on_the_clock_and_waits_on_the_close_of_its_frame_holder(self):
        scene = new_scene()
        self.assertIsInstance(scene.pace, SCENE.StepPace)
        self.assertIs(scene.pace._clock, SCENE.time.monotonic)
        self.assertEqual(scene.pace._closed_within, scene.frames.closed_within)

    def test_the_holder_says_whether_it_is_closed_at_its_limit_and_at_once_when_it_is(self):
        frames = SCENE.NewestFrame()
        self.assertFalse(frames.closed_within(0))
        frames.close()
        # At once, whatever the limit: a stopping server is not held up by a step's wait.
        self.assertTrue(frames.closed_within(1000.0))

    def test_a_close_ends_the_wait_of_a_step_that_is_held_back(self):
        frames = SCENE.NewestFrame()
        waiting, got = threading.Event(), []

        def held_back():
            waiting.set()
            got.append(frames.closed_within(10))

        thread = threading.Thread(target=held_back)
        thread.start()
        self.assertTrue(waiting.wait(10))
        frames.close()
        thread.join(10)
        self.assertFalse(thread.is_alive())
        self.assertEqual(got, [True])

    def test_the_live_picture_is_the_observer_cameras_in_capx_picture_size_and_upright(self):
        scene = new_scene()
        scene.draw_scene()
        asked = scene.robosuite_env.sim.asked
        # robosuite's name for the camera in front of the robot (models/assets/arenas/table_arena.xml:43).
        self.assertEqual(SCENE.OBSERVER_CAMERA, "frontview")
        self.assertEqual(asked, [("frontview", 512, 512, False)])
        self.assertEqual(scene.observer_picture(), [("top row", "frontview", 1), ("bottom row", "frontview", 1)])
        # CaP-X's own picture, of its own camera, is not what the live picture is made of.
        self.assertEqual(scene.render(), ("picture", 1, 0))
        self.assertEqual(len(asked), 2)

    def test_the_holder_keeps_the_newest_frame_only(self):
        frames = SCENE.NewestFrame()
        self.assertIsNone(frames.after(0, 0))
        for picture in ("first", "second", "third"):
            frames.put(picture)
        self.assertEqual(frames.after(0, 0), (3, "third"))
        self.assertEqual(frames.after(2, 0), (3, "third"))
        self.assertIsNone(frames.after(3, 0))

    def test_a_reader_that_waits_gets_the_frame_put_afterwards(self):
        frames = SCENE.NewestFrame()
        frames.put("shown")
        waiting, got = threading.Event(), []

        def reader():
            waiting.set()
            got.append(frames.after(1, 10))

        thread = threading.Thread(target=reader)
        thread.start()
        self.assertTrue(waiting.wait(10))
        frames.put("next")
        thread.join(10)
        self.assertFalse(thread.is_alive())
        self.assertEqual(got, [(2, "next")])

    def test_the_holder_names_the_number_of_its_newest_frame(self):
        frames = SCENE.NewestFrame()
        self.assertEqual(frames.number, 0)
        frames.put("first")
        frames.put("second")
        self.assertEqual(frames.number, 2)

    def test_a_close_wakes_a_reader_that_waits_without_a_limit_and_answers_later_readers_at_once(self):
        frames = SCENE.NewestFrame()
        frames.put("shown")
        waiting, got = threading.Event(), []

        def reader():
            waiting.set()
            got.append(frames.after(1, None))

        thread = threading.Thread(target=reader)
        thread.start()
        self.assertTrue(waiting.wait(10))
        frames.close()
        thread.join(10)
        self.assertFalse(thread.is_alive())
        self.assertEqual(got, [None])
        # Closed: no frame is handed out any more, not even one that is there.
        self.assertIsNone(frames.after(0, None))


# The four cameras of robosuite's table scene, as its file has them (models/assets/arenas/
# table_arena.xml:43-49 of robosuite 1.5.1), and a camera on the robot, in a model text.
MODEL_TEXT = """<mujoco model="base">
  <worldbody>
    <camera mode="fixed" name="frontview" pos="1.6 0 1.45" quat="0.56 0.43 0.43 0.56"/>
    <camera mode="fixed" name="birdview" pos="-0.2 0 3.0" quat="0.7071 0 0 0.7071"/>
    <camera mode="fixed" name="agentview" pos="0.5 0 1.35" quat="0.653 0.271 0.271 0.653"/>
    <camera mode="fixed" name="sideview" pos="-0.05651774593317116 1.2761224129427358 1.4879572214102434" quat="0.009905065491771751 0.006877963156909582 0.5912228352893879 0.806418094001364" />
    <body name="robot0_base" pos="-0.56 0 0.912">
      <camera mode="fixed" name="robot0_robotview" pos="1.0 0 0.4" quat="0.653 0.271 0.271 0.653"/>
    </body>
  </worldbody>
</mujoco>
"""


def cameras(model_text):
    """{name: (place, quaternion w x y z)} of every camera in a model text."""
    return {camera.get("name"): (np.array(camera.get("pos").split(), dtype=float),
                                 np.array(camera.get("quat").split(), dtype=float))
            for camera in ElementTree.fromstring(model_text).iter("camera")}


def turned(quaternion, vector):
    """The vector turned by the quaternion (w, x, y, z)."""
    w, axis = quaternion[0], quaternion[1:]
    return vector + 2.0 * w * np.cross(axis, vector) + 2.0 * np.cross(axis, np.cross(axis, vector))


def looks_and_right(quaternion):
    """Where a MuJoCo camera looks (along minus its own z) and where its right-hand side is (its own x)."""
    return turned(quaternion, np.array([0.0, 0.0, -1.0])), turned(quaternion, np.array([1.0, 0.0, 0.0]))


def angle_seen_from_above(first, second):
    """The angle in degrees from the first direction to the second, both laid flat; counter-clockwise is positive."""
    return math.degrees(math.atan2(first[0] * second[1] - first[1] * second[0], first[0] * second[0] + first[1] * second[1]))


class ObserverCameraTest(unittest.TestCase):
    def test_the_scene_registers_one_change_of_the_model_text_and_it_moves_the_observer_camera_only(self):
        world = new_scene().robosuite_env
        self.assertEqual(len(world.model_text_changes), 1)
        before, after = cameras(MODEL_TEXT), cameras(world.model_text_changes[0](MODEL_TEXT))
        self.assertEqual(list(after), list(before))  # no camera more or fewer, in the same order: the same numbers
        for name in before:
            same = all(np.array_equal(was, now) for was, now in zip(before[name], after[name]))
            self.assertEqual(same, name != SCENE.OBSERVER_CAMERA, name)
        # What the scene registered is the module's function with robosuite's table centre and the module's angle.
        ours = cameras(SCENE.observer_moved(MODEL_TEXT, (0.0, 0.0)))[SCENE.OBSERVER_CAMERA]
        for was, now in zip(ours, after[SCENE.OBSERVER_CAMERA]):
            np.testing.assert_array_equal(was, now)

    def test_the_cameras_view_turns_45_degrees_to_its_own_right_and_it_faces_the_tables_centre_as_before(self):
        self.assertEqual(SCENE.OBSERVER_LEFT_DEG, -45.0)  # 45 degrees to the right
        # Around robosuite's table centre, and around another point, so that the point is used;
        # to the right as the demo has it, and to the left.
        for centre in ((0.0, 0.0), (0.3, -0.2)):
            for left in (SCENE.OBSERVER_LEFT_DEG, 30.0):
                with self.subTest(centre=centre, left=left):
                    place, quaternion = cameras(MODEL_TEXT)[SCENE.OBSERVER_CAMERA]
                    new_place, new_quaternion = cameras(SCENE.observer_moved(MODEL_TEXT, centre, left))[SCENE.OBSERVER_CAMERA]
                    out, new_out = place[:2] - centre, new_place[:2] - centre
                    # The same distance from the vertical line through the centre, and the same height.
                    self.assertAlmostEqual(float(np.linalg.norm(new_out)), float(np.linalg.norm(out)), places=12)
                    self.assertEqual(new_place[2], place[2])
                    looks, right = looks_and_right(quaternion)
                    new_looks, new_right = looks_and_right(new_quaternion)
                    # The direction in which it looks turned by that angle, counter-clockwise seen from
                    # above, and that is to the camera's own left: away from its right-hand side.
                    self.assertAlmostEqual(angle_seen_from_above(looks, new_looks), left, places=9)
                    self.assertEqual(float(np.dot(new_looks, right)) < 0, left > 0)
                    # It was carried around the line by the same angle, and so travelled to its own right.
                    self.assertAlmostEqual(angle_seen_from_above(out, new_out), left, places=9)
                    self.assertEqual(float(np.dot(new_place - place, right)) > 0, left > 0)
                    # It faces the line as before and tilts down as much.
                    self.assertAlmostEqual(float(new_looks[2]), float(looks[2]), places=12)
                    self.assertAlmostEqual(angle_seen_from_above(looks, -out), angle_seen_from_above(new_looks, -new_out),
                                           places=9)
                    # Still upright: its right-hand side stays as level as it was.
                    self.assertAlmostEqual(float(new_right[2]), float(right[2]), places=12)
                    self.assertAlmostEqual(float(np.linalg.norm(new_quaternion)), float(np.linalg.norm(quaternion)), places=12)

    def test_robosuites_front_camera_looks_at_the_robot_from_the_front_and_the_turned_one_from_its_front_right(self):
        # In numbers, for the real scene: the robot's base stands at x = -0.56 and faces +x, so
        # its right-hand side is -y (runs/camera-probe-1/job.log). robosuite's front camera stands
        # at x = +1.6 on the line through the robot and the table's centre and looks back along it.
        place, quaternion = cameras(MODEL_TEXT)[SCENE.OBSERVER_CAMERA]
        looks, right = looks_and_right(quaternion)
        np.testing.assert_array_equal(place, [1.6, 0.0, 1.45])
        self.assertLess(float(looks[0]), -0.8)
        self.assertAlmostEqual(float(looks[1]), 0.0, places=2)
        self.assertGreater(float(right[1]), 0.99)  # its right-hand side is +y
        # Turned 45 degrees to its right: it looks half towards +y, its old right-hand side, and
        # stands in front of the robot (+x) on the robot's right (-y), as far from the centre as before.
        new_place, new_quaternion = cameras(SCENE.observer_moved(MODEL_TEXT, (0.0, 0.0)))[SCENE.OBSERVER_CAMERA]
        new_looks, _ = looks_and_right(new_quaternion)
        np.testing.assert_allclose(new_place, [1.1314, -1.1314, 1.45], atol=0.0001)
        self.assertGreater(float(new_looks[1]), 0.5)
        self.assertLess(float(new_looks[0]), -0.5)

    def test_the_picture_is_enlarged_slightly_by_a_narrower_opening_angle_of_the_observer_camera_alone(self):
        def opening_angles(model_text):
            return {camera.get("name"): camera.get("fovy") for camera in ElementTree.fromstring(model_text).iter("camera")}

        # robosuite's table cameras name no opening angle: they have MuJoCo's 45 degrees
        # (runs/camera-probe-1/job.log, "frontview: ... vertical field of view 45.0 degrees").
        self.assertEqual(set(opening_angles(MODEL_TEXT).values()), {None})
        self.assertEqual(SCENE.OBSERVER_FOVY_DEG, 39.5)
        after = opening_angles(SCENE.observer_moved(MODEL_TEXT, (0.0, 0.0)))
        self.assertEqual(after.pop(SCENE.OBSERVER_CAMERA), "39.5")
        self.assertEqual(set(after.values()), {None})
        # What the scene registered gives the same angle.
        registered = opening_angles(new_scene().robosuite_env.model_text_changes[0](MODEL_TEXT))
        self.assertEqual(registered[SCENE.OBSERVER_CAMERA], "39.5")
        # A narrower angle enlarges the picture about its centre by the ratio of the half angles' tangents.
        enlarged = math.tan(math.radians(45.0 / 2)) / math.tan(math.radians(SCENE.OBSERVER_FOVY_DEG / 2))
        self.assertAlmostEqual(enlarged, 1.154, places=3)
        # Another angle asked for is the one written, as a number MuJoCo reads.
        self.assertEqual(opening_angles(SCENE.observer_moved(MODEL_TEXT, (0.0, 0.0), fovy_deg=30))[SCENE.OBSERVER_CAMERA], "30.0")

    def test_a_model_text_without_that_camera_or_with_two_of_them_is_refused(self):
        line = MODEL_TEXT.splitlines()[2]
        self.assertIn('name="frontview"', line)
        for text in (MODEL_TEXT.replace(line, ""), MODEL_TEXT.replace(line, line + "\n" + line)):
            with self.assertRaisesRegex(RuntimeError, "cameras named 'frontview'"):
                SCENE.observer_moved(text, (0.0, 0.0))


class OrderTest(unittest.TestCase):
    def setUp(self):
        self.scene = new_scene()
        self.world = self.scene.robosuite_env

    def answers(self, order):
        self.scene.set_order(order)
        return self.scene.task_completed(), self.scene.compute_reward()

    def test_red_on_green_asks_the_simulator_as_it_stands(self):
        self.assertEqual(self.scene.order, RED_ON_GREEN)
        self.world.height[RED], self.world.touching = 0.07, True
        self.assertEqual(self.answers(RED_ON_GREEN), (True, 1.0))
        self.assertEqual(self.world.asked_as, [("red", "green", RED, GREEN)] * 2)

    def test_green_on_red_asks_with_the_roles_exchanged_and_puts_them_back(self):
        self.world.height[GREEN], self.world.touching = 0.065, True
        self.assertEqual(self.answers(GREEN_ON_RED), (True, 1.0))
        self.assertEqual(self.world.asked_as, [("green", "red", GREEN, RED)] * 2)
        self.assertEqual(self.world.names(), ("red", "green", RED, GREEN))

    def test_a_stack_in_the_other_order_is_not_completed(self):
        # The green cube stands on the red one.
        self.world.height[GREEN], self.world.touching = 0.065, True
        self.assertEqual(self.answers(RED_ON_GREEN), (False, 0.0))
        # The red cube stands on the green one.
        self.world.height = {RED: 0.07, GREEN: 0.025}
        self.assertEqual(self.answers(GREEN_ON_RED), (False, 0.0))
        self.assertEqual(self.answers(RED_ON_GREEN), (True, 1.0))

    def test_green_on_red_has_robosuites_three_conditions(self):
        self.scene.set_order(GREEN_ON_RED)
        # Lying on the table and touching the red cube: not lifted.
        self.world.touching = True
        self.assertFalse(self.scene.task_completed())
        # Above the red cube and touching it, but still in the gripper.
        self.world.height[GREEN], self.world.held = 0.065, "green"
        self.assertFalse(self.scene.task_completed())
        # Let go, but not touching the red cube.
        self.world.held, self.world.touching = None, False
        self.assertFalse(self.scene.task_completed())
        self.world.touching = True
        self.assertTrue(self.scene.task_completed())
        # The gripper holding the red cube does not count as holding the green one.
        self.world.held = "red"
        self.assertTrue(self.scene.task_completed())

    def test_the_roles_are_put_back_when_the_question_fails(self):
        self.scene.set_order(GREEN_ON_RED)
        self.world.fails = True
        for question in (self.scene.task_completed, self.scene.compute_reward):
            with self.assertRaises(RuntimeError):
                question()
            self.assertEqual(self.world.names(), ("red", "green", RED, GREEN))

    def test_an_unknown_order_is_refused_and_the_order_stays(self):
        self.scene.set_order(GREEN_ON_RED)
        with self.assertRaises(ValueError):
            self.scene.set_order("blue-on-red")
        self.assertEqual(self.scene.order, GREEN_ON_RED)


class TasksTest(unittest.TestCase):
    def test_each_task_sets_its_order_before_capx_reset_and_returns_what_that_returns(self):
        scene = new_scene()
        for task_class, order in ((TASKS.StackGreenOnRed, GREEN_ON_RED), (TASKS.StackRedOnGreen, RED_ON_GREEN)):
            task = task_class(scene)
            self.assertEqual(task.reset(seed=5, options={"a": 1}),
                             ({"observation": 1}, {"task_prompt": task_class.prompt}))
            self.assertEqual(task.capx_resets, [(order, 5, {"a": 1})])
            self.assertEqual(scene.order, order)

    def test_another_simulation_is_refused_before_capx_reset(self):
        task = TASKS.StackGreenOnRed(CapxCubes())
        with self.assertRaises(RuntimeError):
            task.reset()
        self.assertEqual(task.capx_resets, [])

    def test_the_classes_are_the_ones_the_settings_name_and_carry_the_texts_of_their_order(self):
        for kind, (order, class_name) in check.DEMO_KINDS.items():
            task_class = getattr(TASKS, class_name)
            self.assertTrue(issubclass(task_class, CapxTask))
            self.assertEqual(task_class.ORDER, order)
        self.assertIs(TASKS.StackRedOnGreen.prompt, config_test.PROMPT)
        self.assertIs(TASKS.StackRedOnGreen.oracle_code, config_test.ORACLE)
        self.assertEqual(TASKS.StackGreenOnRed.prompt, check.colours_exchanged(config_test.PROMPT))
        self.assertEqual(TASKS.StackGreenOnRed.oracle_code, check.colours_exchanged(config_test.ORACLE))
        # Loading the tasks loads the interface with the fixes, which registers itself with CaP-X.
        self.assertIs(TASKS.capx_franka_api_with_fixes, FIXES)
        self.assertTrue((Path(check.__file__).parent / (check.DEMO_TASKS_MODULE + ".py")).is_file())


def run_program(program):
    """Runs a program in the form of CaP-X's reference program with made-up
    functions; returns what it asked for and where it sent the hand."""
    cubes = {"red cube": (np.array([0.5, 0.1, 0.02]), np.array([0.04, 0.04, 0.04])),
             "green cube": (np.array([0.6, -0.1, 0.025]), np.array([0.05, 0.05, 0.05]))}
    calls = []

    def get_object_pose(name, return_bbox_extent=False):
        calls.append(("get_object_pose", name))
        position, sides = cubes[name]
        return position.copy(), np.array([1.0, 0.0, 0.0, 0.0]), (sides.copy() if return_bbox_extent else None)

    def sample_grasp_pose(name):
        calls.append(("sample_grasp_pose", name))
        return cubes[name][0].copy(), np.array([0.0, 0.0, 1.0, 0.0])

    names = {"get_object_pose": get_object_pose, "sample_grasp_pose": sample_grasp_pose,
             "goto_pose": lambda position, quaternion, z_approach=0.0: calls.append(
                 ("goto_pose", [round(float(value), 4) for value in position], z_approach)),
             "close_gripper": lambda: calls.append(("close_gripper",)),
             "open_gripper": lambda: calls.append(("open_gripper",))}
    exec(compile(program, "program", "exec"), names, names)
    return calls


class ColoursExchangedTest(unittest.TestCase):
    def test_only_colour_words_change_and_twice_is_the_text_itself(self):
        for text in (config_test.PROMPT, config_test.ORACLE):
            exchanged = check.colours_exchanged(text)
            self.assertNotEqual(exchanged, text)
            self.assertEqual(check.colours_exchanged(exchanged), text)
            self.assertEqual(check.COLOUR_WORD.sub("?", exchanged), check.COLOUR_WORD.sub("?", text))
            self.assertEqual(len(check.COLOUR_WORD.findall(exchanged)), len(check.COLOUR_WORD.findall(text)))

    def test_the_prompt_asks_for_green_on_red_with_the_height_of_that_order(self):
        prompt = check.colours_exchanged(config_test.PROMPT)
        self.assertIn("Goal: Pick up the green cube and gently stack it on top of the red cube, then release it.", prompt)
        self.assertIn("place_z = red_center_z + red_extent[2]/2 + green_extent[2]/2", prompt)
        # A word that only holds the letters of a colour is left alone.
        self.assertIn("API described below", prompt)

    def test_the_reference_program_grasps_the_green_cube_and_sets_it_on_the_red_one(self):
        capx = run_program(config_test.ORACLE)
        self.assertIn(("sample_grasp_pose", "red cube"), capx)
        # CaP-X's program places at the green cube's center plus half of each cube: 0.025 + 0.025 + 0.02.
        self.assertIn(("goto_pose", [0.6, -0.1, 0.07], 0.1), capx)
        ours = run_program(check.colours_exchanged(config_test.ORACLE))
        self.assertEqual([call for call in ours if call[0] == "sample_grasp_pose"], [("sample_grasp_pose", "green cube")])
        self.assertEqual(ours[ours.index(("sample_grasp_pose", "green cube")) + 1], ("goto_pose", [0.6, -0.1, 0.025], 0.1))
        # On the red cube: its center plus half of each cube: 0.02 + 0.02 + 0.025.
        self.assertIn(("goto_pose", [0.5, 0.1, 0.065], 0.1), ours)
        self.assertEqual(len(ours), len(capx))

    def test_a_text_the_exchange_does_not_fit_is_refused(self):
        for text in ("pick up the red cube", "no colour here", "the Red cube on the green cube and the red one",
                     "GREEN and red and green"):
            with self.assertRaises(ValueError):
                check.colours_exchanged(text)


class DemoConfigTest(unittest.TestCase):
    def test_the_settings_are_those_of_gpt_oss_fixes_with_the_scene_the_task_and_the_folder_changed(self):
        before = yaml.safe_dump(config_test.SINGLE_BASE)
        fixes = check.local_writer_fixes_config(config_test.SINGLE_BASE, config_test.PROMPT, config_test.ORACLE)
        for kind, (order, class_name) in check.DEMO_KINDS.items():
            config = check.demo_config(config_test.SINGLE_BASE, config_test.PROMPT, config_test.ORACLE, kind)
            self.assertEqual(config["env"]["_target_"], "capx_demo_tasks." + class_name)
            self.assertEqual(config["env"]["cfg"]["low_level"], "franka_demo_cubes_low_level")
            self.assertEqual(config["output_dir"], "./outputs/" + check.RESULTS_NAME[kind])
            if order == RED_ON_GREEN:
                self.assertEqual(config["env"]["cfg"]["prompt"], fixes["env"]["cfg"]["prompt"])
            else:
                self.assertEqual(config["env"]["cfg"]["prompt"], check.prompt_with_retract_rule(
                    check.colours_exchanged(config_test.PROMPT), config_test.ORACLE))
                self.assertEqual(config["env"]["cfg"]["prompt"].count(check.RETRACT_RULE), 1)
            # With those values set back, the settings are the ones of gpt-oss-fixes.
            config["env"]["_target_"] = fixes["env"]["_target_"]
            config["env"]["cfg"]["low_level"] = fixes["env"]["cfg"]["low_level"]
            config["env"]["cfg"]["prompt"] = fixes["env"]["cfg"]["prompt"]
            config["output_dir"] = fixes["output_dir"]
            self.assertEqual(config, fixes)
        self.assertEqual(yaml.safe_dump(config_test.SINGLE_BASE), before)

    def test_the_names_are_the_ones_capx_and_the_modules_use(self):
        self.assertEqual(check.CAPX_CUBES_SCENE, config_test.SINGLE_BASE["env"]["cfg"]["low_level"])
        self.assertEqual(sorted(check.DEMO_KINDS), ["demo-green-on-red", "demo-red-on-green"])
        self.assertEqual([order for order, _ in check.DEMO_KINDS.values()], list(check.DEMO_ORDERS))
        for kind in check.DEMO_KINDS:
            self.assertIn(kind, check.SOLVER_PATCH_KINDS)
            self.assertNotIn(kind, check.WRITER_KINDS + check.TRUTH_KINDS)

    def test_other_settings_are_refused(self):
        other_scene = yaml.safe_load(yaml.safe_dump(config_test.SINGLE_BASE))
        other_scene["env"]["cfg"]["low_level"] = "franka_robosuite_cubes_restack_low_level"
        for base in (other_scene, config_test.BASE):
            for kind in check.DEMO_KINDS:
                with self.assertRaises(ValueError):
                    check.demo_config(base, config_test.PROMPT, config_test.ORACLE, kind)


class DemoCommandTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder, True)
        self.base = os.path.join(self.folder, "single.yaml")
        self.task = os.path.join(self.folder, "task.py")
        self.out = os.path.join(self.folder, "out.yaml")
        with open(self.base, "w") as file:
            yaml.safe_dump(config_test.SINGLE_BASE, file, sort_keys=False)
        Path(self.task).write_text(config_test.TASK_FILE)

    def _run(self, *words):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = check.main(["capx_stack_check_config.py", *words])
        return status, output.getvalue()

    def test_the_written_files_load_and_name_their_results_folders(self):
        for kind in check.DEMO_KINDS:
            for change, folder in (((), check.RESULTS_NAME[kind]),
                                   ((check.SOLVER_PATCH,), check.RESULTS_NAME[kind] + "_solver_patch")):
                self.assertEqual(self._run(kind, self.base, self.task, self.out, *change)[0], 0)
                text = Path(self.out).read_text()
                expected = check.demo_config(config_test.SINGLE_BASE, config_test.PROMPT, config_test.ORACLE, kind)
                expected["output_dir"] = "./outputs/" + folder
                self.assertEqual(yaml.safe_load(text), expected)
                # The container script reads the name with: sed -n 's|^output_dir: \./outputs/||p'
                self.assertEqual(re.findall(r"^output_dir: \./outputs/(.*)$", text, re.MULTILINE), [folder])
                self.assertNotRegex(text, re.compile(
                    r"^use_img_differencing: *true|^use_visual_feedback: *true|multi_turn_prompt:", re.MULTILINE))
                self.assertNotIn("${", text)
                self.assertEqual(self._run("results-name", kind, *change), (0, folder + "\n"))

    def test_the_results_folders_are_the_demos_own(self):
        self.assertEqual(self._run("results-name", "demo-red-on-green"), (0, "franka_cube_stack_demo_red_on_green\n"))
        self.assertEqual(self._run("results-name", "demo-green-on-red"), (0, "franka_cube_stack_demo_green_on_red\n"))
        self.assertEqual(len(set(check.RESULTS_NAME.values())), len(check.RESULTS_NAME))


if __name__ == "__main__":
    unittest.main()
