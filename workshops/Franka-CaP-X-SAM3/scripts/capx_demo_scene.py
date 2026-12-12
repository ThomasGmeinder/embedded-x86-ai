"""The cube scene of the live demo: CaP-X's simulation of the two cubes with
four things of its own. It is loaded INSIDE the Ryzers image, by CaP-X.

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

2. The newest camera frame. Every frame CaP-X records for its trial video
   (_record_frame, capx/envs/simulators/robosuite_base.py:354-364, every
   fifth simulator step while a trial records) and one frame at every drawn
   layout is put into `frames`, which holds only the newest one. A reader
   blocks there until a newer frame exists; a frame nobody fetched is
   replaced, never queued.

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
   The demo shows the simulation's camera instead (2. above). Every place in
   CaP-X that uses the viewer asks first whether there is one
   (robosuite_base.py:134, :151, :166 and :201).

One process holds one scene. A second one would mean that CaP-X asked for the
scene with other settings than whoever built the first (get_env keeps one
object per set of settings), and the layout shown would not be the one the
trial runs on; building a second one is refused.
"""

import threading

from capx.envs.base import register_env
from capx.envs.simulators.robosuite_cubes import FrankaRobosuiteCubesLowLevel

import capx_stack_check_config as check

# robosuite's names for the cube that is stacked and the cube below, and the
# numbers of their bodies (stack.py:284-285, :294 and :312).
ROLE_NAMES = (("cubeA", "cubeB"), ("cubeA_body_id", "cubeB_body_id"))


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
        self.order = check.DEMO_ORDERS[0]
        self._layout = None
        super().__init__(*args, **kwargs)
        self._sampler = LayoutSampler(self.robosuite_env.placement_initializer)
        self.robosuite_env.placement_initializer = self._sampler
        DemoCubesScene._built = True

    def _init_viser_debug(self, viser_debug):
        """CaP-X's hook for its 3D viewer, answered with "no viewer" whatever
        is asked (see 4. in the text at the top)."""
        super()._init_viser_debug(False)

    # ---- 1. the layout drawn ahead ----

    def draw_scene(self):
        """A new random layout, drawn by CaP-X's reset() and kept for the
        next trial; its picture goes to `frames`."""
        super().reset()
        self._layout = self._sampler.drawn
        self.frames.put(self.render())

    def scene_waits(self):
        """Whether a drawn layout waits for a trial."""
        return self._layout is not None

    def reset(self, *, seed=None, options=None):
        """CaP-X's reset(), in the caller's thread, and a frame of what it
        left. With a layout waiting, the cubes are placed where that layout
        has them; without one, at random as CaP-X does. (CaP-X's reset does
        not use the seed for the layout either: the cubes are placed by
        robosuite's own random numbers, robosuite_cubes.py:113 and :125.)"""
        if self._layout is not None:
            layout, self._layout = self._layout, None
            self._sampler.repeat(layout)
        result = super().reset(seed=seed, options=options)
        self.frames.put(self.render())
        return result

    # ---- 2. the newest camera frame ----

    def _record_frame(self):
        recorded = len(self._frame_buffer)
        super()._record_frame()
        if len(self._frame_buffer) > recorded:
            self.frames.put(self._frame_buffer[-1])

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
