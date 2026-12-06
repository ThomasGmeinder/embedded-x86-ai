"""CaP-X's Franka functions with this workshop's two fixes, for a program that
a language model writes. It is loaded INSIDE the Ryzers image, by CaP-X.

What a program gets: the six functions of CaP-X's FrankaControlApi
(capx/integrations/franka/control.py:89-101). Two of them answer differently:

- get_object_pose renews the camera picture and returns the center and the
  sides of the box along the robot base's axes around the masked points, in
  place of the box open3d fits (base_box_object_pose in BASE_BOX_HELPER of
  capx_stack_check_config.py; RESULTS.md, "Why CaP-X's cube position is
  off").
- sample_grasp_pose renews the camera picture and returns that center and
  "straight down, fingers square to two faces", in place of the grasp
  planner's highest-scored grasp (top_grasp_pose in TOP_GRASP_HELPER;
  RESULTS.md, "The reference program with a straight-down grasp").

Both are run from those helper texts, the same texts the fixed-program runs
put before CaP-X's reference program, so the logic exists once. The picture
is renewed before the cube position too (the fixed-program runs renewed it
only before the grasp): CaP-X's reference program takes only the cubes' sizes
from its first calls, but a written program may take the place position from
them, and the picture a program starts with shows the cubes 12 mm too high
(capx/envs/simulators/robosuite_cubes.py:112 and :133-136).

The other four (goto_pose, open_gripper, close_gripper, home_pose) do what
CaP-X's do: each calls CaP-X's function with what it was given and changes
nothing. After CaP-X's function has returned, two lines are printed, so that
a lost trial can be read from the run's log (capx_call_report.py):

- a line that starts with ARM (ARM_MARK): the point the hand was sent to (for
  goto_pose), and for each of the arm's seven joints how far it is from where
  CaP-X sent it. CaP-X keeps the joints it sent the arm to as
  env._current_joints (capx/envs/simulators/robosuite_base.py:185). The
  joints as they are come from the simulator's state through the indexes with
  which robosuite itself fills "robot0_joint_pos"
  (robosuite/robots/robot.py:308 and :346-347), the value CaP-X's motion
  compares with its target (robosuite_base.py:188-194). That motion ends when
  the two differ by less than its tolerance or after its number of steps
  (robosuite_base.py:174-208); the line gives the difference and the
  tolerance, read from CaP-X's function, so it shows which of the two ended
  the motion.
- the truth line of the kind measure-truth (TRUTH_HELPER): where the
  simulator has both cubes and the gripper, the gripper's opening and the
  simulator's "task completed".

After goto_pose one more kind of line comes first, one for each time CaP-X's
goto_pose asked its inverse-kinematics solver (IK_MARK). Why: in the ten
trials of 6 December 2026, 12:48, the hand stood 17 to 26 mm beside four far
cubes with all joints within 0.001 rad of where CaP-X had sent them, so the
joint values themselves did not put the hand on the point (RESULTS.md, "One
rule added to CaP-X's prompt"). Read in CaP-X for it:
- goto_pose asks its solver once per target, twice with z_approach (the
  point above, then the point), and in simulation hands it the joint values
  of the solver's previous answer, self.cfg, as prev_cfg
  (capx/integrations/franka/control.py:445-500). home_pose does not renew
  self.cfg (:503-526), and CaP-X builds the interface once per run
  (capx/envs/tasks/base.py:97-98), so the previous answer is carried from
  one trial into the next.
- With a prev_cfg the server uses a solver with one more term, which pushes
  back when a joint is farther from prev_cfg than its speed limit times
  0.2 s (capx/serving/launch_pyroki_server.py:297-314,
  capx/integrations/motion/pyroki_snippets/_solve_ik_vel_cost.py:16-28 and
  :90-96). CaP-X's own planner asks that solver up to 15 times, each time
  with the last answer as prev_cfg, until the answer changes by less than
  0.001 (launch_pyroki_server.py:96-113); the same loop stands commented out
  in goto_pose (control.py:461-471 and :488-498).
- The server also takes 0.15 rad off both ends of every joint's range
  (launch_pyroki_server.py:256-266).
What the line holds, so that these can be told apart:
- asked: the point the hand was asked to (goto_pose's point, or the point
  z_approach above it), taken back from the solver's target with CaP-X's own
  offset (control.py:440 and :448);
- previous, answer: the seven arm joints CaP-X gave as prev_cfg ("-" when it
  gave none) and the seven it got; step: the largest change between the two
  and its joint;
- hand, off: where the simulator's own model of the robot has the gripper
  body (the body of the truth line) with the arm at the answer, and that
  against the point asked, sideways and up in millimeters. It is worked out
  on a scratch copy of the simulator's state (mujoco.MjData of the same
  model, mj_kinematics; robosuite keeps the model and the state as
  sim.model._model and sim.data._data, robosuite/utils/binding_utils.py:280
  and :591); the simulator itself is not touched;
- repeated: the same question asked as CaP-X's planner asks it, until the
  answer no longer changes: how many times, whether it settled, the joints,
  hand and off;
- alone: the same question without a previous answer: joints, hand and off;
- extra: the seconds the two comparison questions took.
CaP-X's own call is passed on as it was made and its answer is returned as
it came; the comparison questions go to the same solver, which keeps nothing
between two questions (launch_pyroki_server.py:297-331), and their answers
are only printed. self.cfg stays CaP-X's.

What the program writer reads about the functions is unchanged. CaP-X
prints, for each function, its signature and its description into the prompt
(capx/integrations/base_api.py:107-119, inspect.signature and
inspect.getdoc). The six functions here are declared as wrappers of CaP-X's
(functools.wraps), so all come out as CaP-X's own; prompt_differences()
checks that when this file is loaded and the load fails if they differ.
(The task's text before the functions is not this file's matter: the
settings file gives CaP-X its own task prompt with one rule added, see
RETRACT_RULE in capx_stack_check_config.py.)

How CaP-X comes to use it, with nothing of CaP-X edited: the settings file
that capx_stack_check_config.py writes for the kind gpt-oss-fixes names the
environment class through this file (<this module>.FrankaPickPlaceCodeEnv,
CaP-X's own class) and the interface FrankaControlApiWithFixes. CaP-X imports
the module to find the class (capx/envs/configs/instantiate.py:185-187), and
importing it registers the interface with CaP-X's own register_api
(capx/integrations/base_api.py:127-128) in the process that then builds the
environment (capx/envs/tasks/base.py:98). The container script puts this
file's folder on Python's search path.
"""

import functools
import inspect
import time

import numpy as np

from capx.envs.tasks.franka.franka_pick_place import FrankaPickPlaceCodeEnv  # noqa: F401  (named by the settings file)
from capx.integrations.base_api import register_api
from capx.integrations.franka.control import FrankaControlApi

import capx_stack_check_config as check

# The two functions that answer differently, and the four that only print
# after CaP-X's own has returned.
REPLACED = ("get_object_pose", "sample_grasp_pose")
MEASURED = ("goto_pose", "open_gripper", "close_gripper", "home_pose")
ARM_JOINTS = 7
# CaP-X's own two numbers for asking its solver again until the answer no
# longer changes: at most this often, and settled when no joint changed by
# more than this (capx/serving/launch_pyroki_server.py:98 and :110).
IK_REPEATS, IK_SETTLED = 15, 1e-3


def _shown(values):
    return " ".join(f"{float(value):.4f}" for value in values)


def _matrix_of(quaternion_wxyz):
    """The rotation of a unit quaternion given as w, x, y, z."""
    w, x, y, z = [float(value) for value in quaternion_wxyz]
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _off_mm(hand, asked):
    """The hand against the point asked: sideways and up, in millimeters."""
    off = 1000 * (np.asarray(hand, dtype=float) - np.asarray(asked, dtype=float))
    return f"{round(float(np.linalg.norm(off[:2])), 1) + 0.0:.1f} {round(float(off[2]), 1) + 0.0:+.1f}"


class FrankaControlApiWithFixes(FrankaControlApi):
    def __init__(self, env, **options):
        super().__init__(env, **options)
        # CaP-X's goto_pose asks self.ik_solve_fn (control.py:86, :450-458 and
        # :477-485). The name is pointed at a function that asks CaP-X's own
        # with what it was given, returns what that returns, and notes both.
        self._capx_ik = self.ik_solve_fn
        self._ik_asked = []
        self.ik_solve_fn = self._noted_ik
        # The helper texts expect the names a program has: get_object_pose is
        # CaP-X's function bound to the API object (they reach the SAM 3
        # client and the observation through it), env is the low-level
        # environment. CaP-X gives a program the same object as env that it
        # gives the API (capx/envs/tasks/base.py:98 and :157).
        names = {"get_object_pose": super().get_object_pose, "env": env}
        text = (check.BASE_BOX_HELPER + check.TOP_GRASP_HELPER + check.TRUTH_HELPER
                + "def renew_picture():\n    " + check.SAM3_PROBE_RENEW + "\n")
        exec(compile(text, "helper texts of capx_stack_check_config.py", "exec"), names, names)
        self._fixes = names

    @functools.wraps(FrankaControlApi.get_object_pose)
    def get_object_pose(self, object_name, return_bbox_extent=False):
        self._fixes["renew_picture"]()
        return self._fixes["base_box_object_pose"](object_name, return_bbox_extent)

    @functools.wraps(FrankaControlApi.sample_grasp_pose)
    def sample_grasp_pose(self, object_name):
        return self._fixes["top_grasp_pose"](object_name)

    def _print_arm_and_truth(self, call, sent=None, z_approach=None):
        """The two lines after one of CaP-X's motion functions (see the text
        at the top). It reads values and prints; it moves nothing."""
        env = self._env
        simulator = env.robosuite_env
        now = np.array([simulator.sim.data.qpos[index] for index in simulator.robots[0]._ref_joint_pos_indexes],
                       dtype=float)
        off = now - np.asarray(env._current_joints, dtype=float)
        tolerance = inspect.signature(env.move_to_joints_blocking).parameters["tolerance"].default
        print(check.ARM_MARK, call,
              "| sent", "-" if sent is None else _shown(np.asarray(sent, dtype=float).reshape(3)),
              "| z_approach", "-" if z_approach is None else f"{float(z_approach):.4f}",
              "| joints off target", _shown(off),
              "| together", f"{float(np.linalg.norm(off)):.4f}",
              "| CaP-X stops moving below", tolerance)
        self._fixes["truth"](call)

    def _noted_ik(self, target_pose_wxyz_xyz, prev_cfg=None):
        """CaP-X's solver, asked as CaP-X's goto_pose asks it; the question
        and the answer are noted for the IK lines."""
        if prev_cfg is None:
            answer = self._capx_ik(target_pose_wxyz_xyz=target_pose_wxyz_xyz)
        else:
            answer = self._capx_ik(target_pose_wxyz_xyz=target_pose_wxyz_xyz, prev_cfg=prev_cfg)
        self._ik_asked.append((np.array(target_pose_wxyz_xyz, dtype=float),
                               None if prev_cfg is None else np.array(prev_cfg, dtype=float),
                               np.array(answer, dtype=float)))
        return answer

    def _hand_for(self, joints):
        """Where the simulator's own model of the robot has the gripper body
        when the arm's seven joints stand at these values, in the frame of
        the robot's base (see the text at the top). Nothing is moved."""
        import mujoco

        env = self._env
        simulator = env.robosuite_env
        model, data = simulator.sim.model._model, simulator.sim.data._data
        scratch = mujoco.MjData(model)
        scratch.qpos[:] = data.qpos
        scratch.qpos[simulator.robots[0]._ref_joint_pos_indexes] = np.asarray(joints, dtype=float)[:ARM_JOINTS]
        mujoco.mj_kinematics(model, scratch)
        base_turn = _matrix_of(scratch.xquat[env.base_link_idx])
        return base_turn.T @ (np.array(scratch.xpos[env.gripper_link_idx]) - np.array(scratch.xpos[env.base_link_idx]))

    def _ik_repeated(self, target, previous):
        """The solver asked as CaP-X's planner asks it
        (capx/serving/launch_pyroki_server.py:96-113): again with the last
        answer as the previous one, until the answer no longer changes.
        Returns the last answer, the number of questions and whether it
        settled."""
        for asked in range(1, IK_REPEATS + 1):
            answer = np.array(self._capx_ik(target_pose_wxyz_xyz=target, prev_cfg=previous), dtype=float)
            if np.allclose(answer, previous, atol=IK_SETTLED):
                return answer, asked, True
            previous = answer
        return answer, IK_REPEATS, False

    def _print_ik(self):
        """One line for each question CaP-X's goto_pose just asked its solver
        (see the text at the top). It asks the solver, reads values and
        prints; it moves nothing and changes nothing CaP-X keeps."""
        asked = list(self._ik_asked)
        self._ik_asked.clear()
        for number, (target, previous, answer) in enumerate(asked, start=1):
            # CaP-X's target is its point plus the offset turned with the hand (control.py:440 and :448).
            point = target[4:] - _matrix_of(target[:4]) @ np.asarray(self._TCP_OFFSET, dtype=float)

            def joints_hand_off(joints):
                return [_shown(joints[:ARM_JOINTS]), "hand " + _shown(self._hand_for(joints)),
                        "off " + _off_mm(self._hand_for(joints), point)]

            fields = [f"{check.IK_MARK} goto_pose {number} of {len(asked)}", "asked " + _shown(point)]
            answer_fields = joints_hand_off(answer)
            if previous is None:
                fields += ["previous -", "answer " + answer_fields[0], "step -"] + answer_fields[1:]
                fields += ["repeated -", "alone -", "extra -"]
            else:
                steps = np.abs(answer[:ARM_JOINTS] - previous[:ARM_JOINTS])
                fields += ["previous " + _shown(previous[:ARM_JOINTS]), "answer " + answer_fields[0],
                           f"step {float(steps.max()):.4f} joint {int(steps.argmax()) + 1}"] + answer_fields[1:]
                start = time.perf_counter()
                again, questions, settled = self._ik_repeated(target, previous)
                alone = np.array(self._capx_ik(target_pose_wxyz_xyz=target), dtype=float)
                seconds = time.perf_counter() - start
                again_fields, alone_fields = joints_hand_off(again), joints_hand_off(alone)
                fields += [f"repeated {questions} {'settled' if settled else 'not-settled'} " + again_fields[0]]
                fields += again_fields[1:] + ["alone " + alone_fields[0]] + alone_fields[1:]
                fields += [f"extra {seconds:.3f} s"]
            print(" | ".join(fields))

    @functools.wraps(FrankaControlApi.goto_pose)
    def goto_pose(self, position, quaternion_wxyz, z_approach=0.0):
        self._ik_asked.clear()
        super().goto_pose(position, quaternion_wxyz, z_approach)
        self._print_ik()
        self._print_arm_and_truth("goto_pose", position, z_approach)

    @functools.wraps(FrankaControlApi.open_gripper)
    def open_gripper(self):
        super().open_gripper()
        self._print_arm_and_truth("open_gripper")

    @functools.wraps(FrankaControlApi.close_gripper)
    def close_gripper(self):
        super().close_gripper()
        self._print_arm_and_truth("close_gripper")

    @functools.wraps(FrankaControlApi.home_pose)
    def home_pose(self):
        super().home_pose()
        self._print_arm_and_truth("home_pose")


def prompt_differences(with_fixes=FrankaControlApiWithFixes, capx=FrankaControlApi):
    """What would make the functions' part of the prompt differ, for the
    class with the fixes, from CaP-X's: an empty list when nothing does."""
    found = []
    for name in ("functions", "combined_doc"):
        if getattr(with_fixes, name) is not getattr(capx, name):
            found.append(f"{name}() is not CaP-X's own")
    for name in REPLACED + MEASURED:
        ours, theirs = getattr(with_fixes, name), getattr(capx, name)
        if ours is theirs:
            found.append(f"{name} is not replaced")
        if str(inspect.signature(ours)) != str(inspect.signature(theirs)):
            found.append(f"{name}: signature {inspect.signature(ours)} instead of {inspect.signature(theirs)}")
        if inspect.getdoc(ours) != inspect.getdoc(theirs):
            found.append(f"{name}: its description is not CaP-X's")
    return found


_differences = prompt_differences()
if _differences:
    raise RuntimeError("what the program writer reads about the functions would differ from CaP-X's: "
                       + "; ".join(_differences))

# As CaP-X registers its own (capx/integrations/__init__.py:28): with SAM 3.
register_api(check.FIXES_API, lambda env: FrankaControlApiWithFixes(env, use_sam3=True))
