"""The cube scene of the live demo: CaP-X's simulation of the two cubes with
five things of its own. It is loaded INSIDE the Ryzers image, by CaP-X.

CaP-X (github.com/capgym/cap-x, commit 53e9966, built into the image by AMD's
Ryzers package capx) keeps one simulation per process and uses it for every
trial (get_env is cached, capx/envs/base.py:87-91), and a trial's reset goes
to that simulation's own reset() (capx/envs/tasks/base.py:255). So what the
demo needs from the simulation is put where CaP-X itself provides the place:
a subclass of CaP-X's cube simulation (FrankaRobosuiteCubesLowLevel,
capx/envs/simulators/robosuite_cubes.py), registered under a name of its own
with CaP-X's register_env and named in the settings file as low_level.
Nothing of CaP-X is edited.

1. The layout is drawn before the command. draw_scene() runs CaP-X's reset()
   (a new random layout of the two cubes) and keeps where the two cubes were
   placed. The next reset(), the one CaP-X makes when a trial starts, is
   CaP-X's reset() again, with the cubes placed at those same places: the
   trial runs on the layout that was shown. When no layout waits, reset()
   places them at random as CaP-X's does.
   The trial's reset must be a full one, in the trial's own thread: every
   reset of robosuite builds a new simulation and a new render context
   (robosuite/environments/base.py:274-279 and :338-340), and that context
   can render only in the thread that built it (robosuite/utils/
   binding_utils.py:83-84 makes the graphics context current there, and
   render(), :129, does not do it again). CaP-X runs each trial in a thread
   of its own for that reason (capx/web/async_trial_runner.py:136-143). A
   layout handed to a trial without a reset in the trial's thread gave depth
   pictures that robosuite refused (run demo-20261212-125027, trial 1).
   The places are kept where robosuite takes them from: at every reset its
   Stack asks its placement_initializer for them (robosuite/environments/
   manipulation/stack.py:377-379 and :420-427), and CaP-X puts its own
   sampler there (robosuite_cubes.py:103-114). LayoutSampler stands in front
   of that sampler: CaP-X's sampler stays the one place that draws a layout.

2. The newest live picture, for the person who watches. It is NOT the
   program's camera. CaP-X has one camera, robot0_robotview, for what its
   program gets (and so for what SAM 3 gets) and for its trial video
   (capx/envs/simulators/robosuite_base.py:53-54). robosuite 1.5.1 puts
   that camera 1.0 m in front of the robot's base and 0.4 m above it,
   looking back down on the table (models/assets/robots/panda/robot.xml:135).
   At the arm's start pose it shows the table and the cubes and not the arm,
   which stands above the picture's upper edge; it shows the arm once the
   arm is over the table (pictures in runs/camera-probe-1, 12 December 2026).
   The live picture is taken with OBSERVER_CAMERA instead, a camera
   robosuite's table scene already has (models/assets/arenas/
   table_arena.xml:43), which looks at the robot from the front, 1.6 m from
   the table's centre. The demo turns that camera 45 degrees to its own
   right (OBSERVER_LEFT_DEG, a negative value; the user's wish of
   12 December 2026: "look at the robot from the front and then rotate 45
   deg to the right from the virtual cam pov") and carries it around the
   table by the same angle, so that it keeps facing the table from the same
   distance and height. What the camera sees turns to its right; the camera
   itself travels to its left, to a place in front of the robot's right
   side. (Two earlier versions used robosuite's camera beside the table,
   first carried to its left, then turned to its left; the user rejected
   both.) The picture is enlarged a little by a narrower opening angle of
   that camera, OBSERVER_FOVY_DEG degrees in place of the 45 it has, so
   that the table top and the whole arm just fit into it (the user's wish
   of 12 December 2026: "zoom in slightly so that full table and full arm
   are just visible (at the edge of the image)"; measured in
   runs/zoom-check-1). Where a camera
   stands and how wide it opens is held by robosuite's model text;
   robosuite hands that text to
   whoever registered with set_xml_processor before it builds a simulation
   from it (robosuite/environments/base.py:209-216 and :249-250), which it
   does at every reset (:274-279). observer_moved() is registered there. It
   changes the place, the direction and the opening angle of that one
   camera and nothing else:
   no camera is added, so no camera's number changes. The simulation that
   exists before the first reset still has the camera where robosuite put
   it; every live picture is taken after a reset.
   The picture is rendered with the call CaP-X renders its own pictures with
   (robosuite_base.py:358-364), in the same thread. A render names its
   camera at every call (robosuite/utils/binding_utils.py:141-146), so the
   next picture of CaP-X's camera is what it would have been: CaP-X's
   camera, its video frames and what SAM 3 gets are not changed. One such
   picture took 0.8 to 0.9 ms (runs/camera-probe-1/job.log).
   A live picture is made at every drawn layout, at every reset and after
   every step of the simulation (5. below), and put into `frames`, which
   holds only the newest one. A reader blocks there until a newer picture
   exists; a picture nobody fetched is replaced, never queued.

3. The check and the reward for the order asked. robosuite's Stack has one
   function for both, staged_rewards() (robosuite/environments/manipulation/
   stack.py:272-316): the cube it calls cubeA (the red one) must not be in
   the gripper, its center must be more than 0.04 m above the table, and it
   must touch cubeB (the green one). Its success check and its reward read
   that function (stack.py:261-270 and :489-497), and CaP-X counts a trial as
   completed when task_completed() says so or when the reward is 1.0
   (capx/web/async_trial_runner.py:893; capx/envs/tasks/base.py:275-280).
   For "green on red" both are therefore asked of robosuite's own function
   with the two cubes' roles exchanged: for the length of that one question
   the simulator's four names (cubeA, cubeB and their body numbers) are
   exchanged, and put back before anything else runs. No condition is written
   a second time. The 0.04 m separates lying from stacked for the green cube
   too: its center is 0.025 m above the table when it lies there and 0.065 m
   when it stands on the red cube (the cubes' half sides are 0.02 and 0.025,
   stack.py:179-183).
   The order is set by the task (capx_demo_tasks.py) at each trial's reset.

4. CaP-X's 3D viewer is not started. CaP-X's web server forces the viewer on
   for every trial (capx/web/async_trial_runner.py:131-134), and CaP-X
   creates it without a host (robosuite_base.py:100), so it listens on all
   network interfaces, port 8080, without a login (the viewer package viser
   1.1.1 has no setting for the host outside that call). CaP-X's simulation
   class has its own hook for the viewer, _init_viser_debug, "Call at end of
   subclass __init__" (robosuite_base.py:97-110; called at
   robosuite_cubes.py:117). This class answers the hook with "no viewer".
   The demo shows a camera of the simulation instead (2. above). Every place in
   CaP-X that uses the viewer asks first whether there is one
   (robosuite_base.py:134, :151, :166 and :201).

5. The arm moves at the real robot's speed (the user's word of 12 December
   2026: "i want to see it move like the real robot. that is why it is
   called digital twin"). One step asked of robosuite simulates 0.05 s
   (robosuite/environments/base.py:207, with its control rate of 20 per
   second, :100) and took 3.3 to 5.9 ms to compute on this machine, so the
   simulation ran 10.7 and 14.8 times as fast as the clock in two
   measurements (runs/speed-check-1/check.log, runs/zoom-check-1/check.log),
   and the arm in the live picture with it.
   Every step of CaP-X's simulation goes through one function,
   _do_robosuite_step (robosuite_base.py:131-138; its only callers are
   CaP-X's three ways to move, :143, :164 and :199). This class adds to it,
   after CaP-X's own: the step's end is held back until the clock has
   caught up with the simulated time (StepPace), and then the live picture
   of that moment is put. That is 20 pictures per second of motion, each
   shown when the real arm would be there. How much time one step simulates
   is read from robosuite at every step (control_timestep). A reset is not
   held back: it does not go through that function
   (robosuite_cubes.py:125-136).
   What the simulation computes is not changed (the same steps in the same
   order), so a trial ends as it would have and takes as long as the real
   robot would. The wait is one bounded wait per step, for the close of
   `frames` (the server is stopping) with the time until the step is due as
   its limit; the user agreed to this one timed wait. CaP-X stops a trial
   by raising an exception in the trial's thread
   (capx/web/session_manager.py:52 and :225); it is raised there when the
   wait of at most one step's time has ended. CaP-X's limit for one
   program's run is 180 s on the clock
   (capx/web/async_trial_runner.py:500-505).
   Measured on 12 December 2026 (runs/pace-check-1): on the real simulation
   four test moves of 5.00 s of simulated time took 5.001 s on the clock,
   with one live picture per step. In a real trial through the server the
   pictures of nine moves showed 17.55 s of simulated time in 17.55 s on
   the clock, all 371 pictures reached the notebook's reader, the trial
   took 53.9 s and the longest wait between two of its events was 16.6 s.
   A trial stopped at the tenth picture of a move put no further picture.

One process holds one scene. A second one would mean that CaP-X asked for the
scene with other settings than whoever built the first (get_env keeps one
object per set of settings), and the layout shown would not be the one the
trial runs on; building a second one is refused.
"""

import math
import threading
import time
import xml.etree.ElementTree as ElementTree

from capx.envs.base import register_env
from capx.envs.simulators.robosuite_cubes import FrankaRobosuiteCubesLowLevel

import capx_stack_check_config as check

# robosuite's names for the cube that is stacked and the cube below, and the
# numbers of their bodies (stack.py:284-285, :294 and :312).
ROLE_NAMES = (("cubeA", "cubeB"), ("cubeA_body_id", "cubeB_body_id"))

# The camera of the live picture (see 2. in the text at the top): robosuite's
# name for the camera in front of the robot. The one place that names it.
OBSERVER_CAMERA = "frontview"
# How far that camera is turned from where robosuite has it, in degrees to the
# camera's own left: the direction in which it looks turns to its left, and it
# is carried around the table by the same angle so that it keeps facing the
# table. The one place that says it; a negative value turns it to its right,
# and the demo's is 45 degrees to the right.
OBSERVER_LEFT_DEG = -45.0
# That camera's opening angle from the picture's lower to its upper edge, in
# degrees (MuJoCo's "fovy"). robosuite's front camera has MuJoCo's 45 degrees
# (runs/camera-probe-1/job.log); a narrower angle enlarges the picture about
# its centre, 39.5 degrees by tan(22.5)/tan(19.75) = 1.154 times. With 45
# degrees the arm's top in its start pose stood 214.5 pixels above the centre
# of the 512 pixel picture. With this value, measured on the real simulation
# (runs/zoom-check-1, 12 December 2026): the arm's top stands 4 to 9 pixels
# below the upper edge over three resets (the start pose differs a little
# from reset to reset), the table top's side corners 22 pixels from the left
# and right edges, its near corner's lower edge about 9 pixels above the
# lower edge, and in one whole trial nothing that moved came nearer than 4
# pixels to an edge. The one place that says it.
OBSERVER_FOVY_DEG = 39.5


def observer_moved(model_text, around_xy, left_deg=OBSERVER_LEFT_DEG, fovy_deg=OBSERVER_FOVY_DEG):
    """robosuite's model text with OBSERVER_CAMERA turned `left_deg` degrees
    to its own left and carried by the same angle around the vertical line
    through `around_xy` (the table's centre), so that it faces that line as
    before from the same distance and height, and with its opening angle set
    to `fovy_deg` degrees (the attribute robosuite's own model files use for
    it, models/assets/robots/panda/robot.xml:224).

    A direction turns to its own left by a counter-clockwise turn (seen from
    above), so the turn about the upward axis is plus that angle; on its way
    around the line the camera itself travels to its right. The place and
    the direction are read from the camera's own line (world coordinates;
    quaternion w, x, y, z, as robosuite writes them,
    models/arenas/arena.py:104-111). Fails when the text does not hold
    exactly one camera of that name."""
    root = ElementTree.fromstring(model_text)
    cameras = [camera for camera in root.iter("camera") if camera.get("name") == OBSERVER_CAMERA]
    if len(cameras) != 1:
        raise RuntimeError(f"the simulation's model holds {len(cameras)} cameras named '{OBSERVER_CAMERA}'; "
                           "the live picture needs exactly one")
    camera = cameras[0]
    x, y, z = (float(value) for value in camera.get("pos").split())
    w, qx, qy, qz = (float(value) for value in camera.get("quat").split())
    turn = math.radians(left_deg)
    cos, sin = math.cos(turn), math.sin(turn)
    out_x, out_y = x - around_xy[0], y - around_xy[1]
    place = (around_xy[0] + cos * out_x - sin * out_y, around_xy[1] + sin * out_x + cos * out_y, z)
    # The turn about the upward axis, (c, 0, 0, s), times the camera's own quaternion.
    c, s = math.cos(turn / 2), math.sin(turn / 2)
    direction = (c * w - s * qz, c * qx - s * qy, c * qy + s * qx, c * qz + s * w)
    camera.set("pos", " ".join(repr(value) for value in place))
    camera.set("quat", " ".join(repr(value) for value in direction))
    camera.set("fovy", repr(float(fovy_deg)))
    return ElementTree.tostring(root, encoding="unicode")


class NewestFrame:
    """The newest camera frame and its running number. put() is called from
    the simulation's thread; after() blocks a reader until a frame newer than
    the one it has exists, until its limit, or until close() says that no
    frame will come any more (the server is stopping)."""

    def __init__(self):
        self._changed = threading.Condition()
        self._frame = None
        self._number = 0
        self._closed = False

    @property
    def number(self):
        """The running number of the newest frame; 0 before the first one."""
        with self._changed:
            return self._number

    def put(self, frame):
        with self._changed:
            self._frame = frame
            self._number += 1
            self._changed.notify_all()

    def close(self):
        """Wakes every waiting reader with "no more frames"; later readers
        get that answer at once."""
        with self._changed:
            self._closed = True
            self._changed.notify_all()

    def after(self, number, limit_s):
        """(number, frame) of the newest frame once its number is above
        `number`. None when none came within limit_s seconds (no limit when
        limit_s is None), and None once the holder is closed."""
        with self._changed:
            self._changed.wait_for(lambda: self._closed or self._number > number, timeout=limit_s)
            if self._closed or self._number <= number:
                return None
            return self._number, self._frame

    def closed_within(self, limit_s):
        """Whether the holder is closed; when it is not, waits up to limit_s
        seconds for its close first. One bounded wait: the wait that holds a
        simulation step back to the clock (StepPace), ended early only by
        the close."""
        with self._changed:
            return self._changed.wait_for(lambda: self._closed, timeout=limit_s)


class StepPace:
    """Holds the simulation's steps back to the clock, so that what is shown
    moves as fast as the real robot (see 5. in the text at the top).

    `clock()` gives the time in seconds; `closed_within(seconds)` waits that
    long at most and may return earlier (when the server is stopping). Both
    are handed in: the scene gives time.monotonic and its frame holder's
    closed_within, a test a clock of its own.

    The one thing kept is `_due`: the clock time at which the simulated time
    of the steps so far is over. step_ended() moves it on by what the step
    simulated and waits until then. step_begins() starts a new count from
    now when the last step's time has been over for longer than one step: the
    program paused (it wrote, asked SAM 3, planned a path), and that pause
    is not made up for by moving faster afterwards. A shorter gap is the
    program's own work between two steps of one motion and a late return
    from the wait; it is made up for, so that a motion of n steps takes n
    steps' time and not a little more. When a step takes longer to compute
    than it simulates, nothing waits and the motion is slower than the real
    one."""

    def __init__(self, clock, closed_within):
        self._clock = clock
        self._closed_within = closed_within
        self._due = -math.inf

    def step_begins(self, simulated_s):
        """To be called before a step that simulates `simulated_s` seconds."""
        now = self._clock()
        if now - self._due > simulated_s:
            self._due = now

    def step_ended(self, simulated_s):
        """To be called when that step is computed; returns when its
        simulated time is over on the clock too."""
        self._due += simulated_s
        ahead = self._due - self._clock()
        if ahead > 0:
            self._closed_within(ahead)


class LayoutSampler:
    """Stands where robosuite's Stack takes the cubes' places from at every
    reset, in front of the sampler CaP-X put there (see 1. in the text at
    the top). Everything robosuite asks of a sampler goes on to CaP-X's
    sampler. sample() keeps the places that were handed out last, by the
    cubes' names, and after repeat(layout) the next sample() hands out that
    layout once more in place of a new random one."""

    def __init__(self, sampler):
        self._sampler = sampler
        self._drawn = None
        self._repeat = None

    def __getattr__(self, name):
        # reset() and add_objects(), which Stack calls at every reset (stack.py:377-379).
        if name == "_sampler":
            raise AttributeError(name)
        return getattr(self._sampler, name)

    @property
    def drawn(self):
        """The places handed out last: {cube's name: (position, quaternion)}."""
        return self._drawn

    def repeat(self, layout):
        self._repeat = layout

    def sample(self, *args, **kwargs):
        if self._repeat is None:
            placements = self._sampler.sample(*args, **kwargs)
        else:
            layout, self._repeat = self._repeat, None
            # The form of robosuite's answer (placement_samplers.py:302-309). The cube objects are
            # new at every reset (stack.py:318-379); a cube the layout does not name fails here.
            placements = {cube.name: (*layout[cube.name], cube) for cube in self._sampler.mujoco_objects}
        self._drawn = {name: (position, quaternion) for name, (position, quaternion, _) in placements.items()}
        return placements


class DemoCubesScene(FrankaRobosuiteCubesLowLevel):
    _built = False

    def __init__(self, *args, **kwargs):
        if DemoCubesScene._built:
            raise RuntimeError("this process already holds the demo's cube scene; a second one was asked for with "
                               "other settings, and a trial on it would not run on the layout that was shown")
        self.frames = NewestFrame()
        self.pace = StepPace(time.monotonic, self.frames.closed_within)
        self.order = check.DEMO_ORDERS[0]
        self._layout = None
        super().__init__(*args, **kwargs)
        self._sampler = LayoutSampler(self.robosuite_env.placement_initializer)
        self.robosuite_env.placement_initializer = self._sampler
        # The live picture's camera is moved in every simulation robosuite builds from now on
        # (see 2. in the text at the top). The table's centre is robosuite's own value.
        centre = tuple(float(value) for value in self.robosuite_env.table_offset[:2])
        self.robosuite_env.set_xml_processor(lambda model_text: observer_moved(model_text, centre))
        DemoCubesScene._built = True

    def _init_viser_debug(self, viser_debug):
        """CaP-X's hook for its 3D viewer, answered with "no viewer" whatever
        is asked (see 4. in the text at the top)."""
        super()._init_viser_debug(False)

    # ---- 1. the layout drawn ahead ----

    def draw_scene(self):
        """A new random layout, drawn by CaP-X's reset() and kept for the
        next trial; its live picture goes to `frames`."""
        super().reset()
        self._layout = self._sampler.drawn
        self.frames.put(self.observer_picture())

    def scene_waits(self):
        """Whether a drawn layout waits for a trial."""
        return self._layout is not None

    def reset(self, *, seed=None, options=None):
        """CaP-X's reset(), in the caller's thread, and a live picture of what
        it left. With a layout waiting, the cubes are placed where that layout
        has them; without one, at random as CaP-X does. (CaP-X's reset does
        not use the seed for the layout either: the cubes are placed by
        robosuite's own random numbers, robosuite_cubes.py:113 and :125.)"""
        if self._layout is not None:
            layout, self._layout = self._layout, None
            self._sampler.repeat(layout)
        result = super().reset(seed=seed, options=options)
        self.frames.put(self.observer_picture())
        return result

    # ---- 2. the newest live picture ----

    def observer_picture(self):
        """The scene as OBSERVER_CAMERA sees it now: CaP-X's picture size,
        and upright as CaP-X turns its own pictures (MuJoCo gives the bottom
        row first, robosuite_base.py:364). To be called in the thread of the
        simulation's last reset, like every render (see 1. at the top)."""
        frame = self.robosuite_env.sim.render(camera_name=OBSERVER_CAMERA, width=self._render_width,
                                              height=self._render_height, depth=False)
        return frame[::-1]

    # ---- 5. the arm moves at the real robot's speed ----

    def _do_robosuite_step(self, action):
        """CaP-X's own step, unchanged; its end is held back until the clock
        has caught up with the time it simulated, and then the live picture
        of that moment goes to `frames` (see 5. in the text at the top). The
        picture is rendered before the wait, so that rendering it does not
        add to the step's time."""
        simulated_s = self.robosuite_env.control_timestep
        self.pace.step_begins(simulated_s)
        super()._do_robosuite_step(action)
        picture = self.observer_picture()
        self.pace.step_ended(simulated_s)
        self.frames.put(picture)

    # ---- 3. the check and the reward for the order asked ----

    def set_order(self, order):
        if order not in check.DEMO_ORDERS:
            raise ValueError(f"'{order}' is no order of the two cubes; the orders are " + " and ".join(check.DEMO_ORDERS))
        self.order = order

    def _asked_for_order(self, question):
        """robosuite's answer to the question for the order of the running
        trial (see 3. in the text at the top)."""
        if self.order == check.DEMO_ORDERS[0]:
            return question()
        simulator = self.robosuite_env
        kept = [(name, getattr(simulator, name)) for pair in ROLE_NAMES for name in pair]
        try:
            for stacked, below in ROLE_NAMES:
                was_stacked, was_below = getattr(simulator, stacked), getattr(simulator, below)
                setattr(simulator, stacked, was_below)
                setattr(simulator, below, was_stacked)
            return question()
        finally:
            for name, value in kept:
                setattr(simulator, name, value)

    def compute_reward(self):
        return self._asked_for_order(super().compute_reward)

    def task_completed(self):
        return self._asked_for_order(super().task_completed)


register_env(check.DEMO_SCENE, DemoCubesScene)
