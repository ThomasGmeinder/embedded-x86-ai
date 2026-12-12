"""Tests of scripts/capx_franka_api_with_fixes.py, the interface that gives a
program written by a language model this workshop's cube position and grasp
under CaP-X's own function names. This computer has no CaP-X, so the tests
load the module with stand-ins: a FrankaControlApi with CaP-X's six functions,
the signatures and the descriptions of the two replaced ones copied from
capx/integrations/franka/control.py:139-153 and :279-289 (CaP-X commit
53e9966), CaP-X's combined_doc (capx/integrations/base_api.py:96-121), a
register_api that notes what is registered, and the made-up scene of
test_capx_base_box_pose.py in place of the simulator, the camera and SAM 3.
They prove:
- loading the module registers one interface, under the name the settings
  file uses, and its factory builds the class with SAM 3 as CaP-X's own
  registration does;
- the environment class the settings file names through the module is
  CaP-X's class, found by the function CaP-X finds it with;
- the text CaP-X would print into the writer's prompt is the same, character
  for character, for the class with the fixes and for CaP-X's class;
- a program gets CaP-X's six function names, each a wrapper of CaP-X's
  function of that name;
- get_object_pose renews the picture before SAM 3 is asked, asks SAM 3 once
  and returns the box center and sides worked out by hand in
  test_capx_base_box_pose.py; sample_grasp_pose renews the picture, asks
  SAM 3 once and returns that center with the gripper straight down;
  neither calls CaP-X's get_object_pose or its grasp planner;
- goto_pose, open_gripper, close_gripper and home_pose call CaP-X's function
  with what they were given, return what it returns, and print afterwards
  the ARM line (the point sent, each joint's distance from where CaP-X sent
  it, CaP-X's tolerance read from its function) and the truth line of the
  made-up world of test_capx_truth_report.py as it stands after the call;
- when CaP-X's goto_pose asks its inverse-kinematics solver, the question
  reaches CaP-X's solver as it was made and CaP-X gets the solver's answer;
  before the ARM line one IK line is printed per question, with the point
  asked, the previous and the new joint values, where the new ones put the
  hand, and the same for the question repeated until its answer settles and
  for the question without a previous answer (a made-up solver that moves
  each joint at most 0.05 from the previous answer, so that every figure is
  worked out by hand); the comparison questions change neither what CaP-X
  keeps as its last answer nor where the arm is sent, and the made-up
  simulator's own state is never handed to the kinematics;
- before each IK line a STAND line is printed with the arm's joints as the
  simulator has them at CaP-X's first question for that point, where they
  put the hand and how far they are from where CaP-X last sent the arm; it
  asks the solver nothing;
- with a goto_pose that asks again until the answer no longer changes, as
  CaP-X's does after issues/capx-goto-pose-repeat-solver.patch
  (PatchedCapxApi), the questions for one point share one IK line of the
  other form: how many questions, whether the last answer settled, the
  hand against the point for the first five answers and for the last; no
  comparison question is asked, and CaP-X keeps its own last answer;
- prompt_differences names a changed signature, a changed description, a
  function that is not replaced and a changed list of functions;
- with CaP-X's hook for logged steps turned on, as CaP-X's web runner turns
  it on (the stand-in has the hook of capx/integrations/base_api.py:45-90,
  and stand-ins for CaP-X's execution_logger and its
  overlay_segmentation_masks note what they are given), each call of
  get_object_pose or sample_grasp_pose logs the call and then one step
  "SAM3 Segmentation": first that SAM 3 is asked, logged before it is
  asked; then the best score, the number of masks and the camera picture
  with only the kept mask drawn over it; then the position and sides, or
  the grasp. The answers are the same as with the hook off. With the hook
  off nothing is logged and no overlay is drawn. The four motion functions
  add no step of their own. When SAM 3 finds nothing, the error passes
  through and the step stays without a picture.

Run: python3 -m unittest discover -s workshops/Franka-CaP-X-SAM3/tests -v
"""

import contextlib
import importlib
import inspect
import io
import pydoc
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import capx_stack_check_config as check  # noqa: E402
import capx_truth_report as truth_report  # noqa: E402
import test_capx_base_box_pose as base_box  # noqa: E402
import test_capx_stack_check_config as config_test  # noqa: E402
import test_capx_top_grasp_pose as top_grasp  # noqa: E402
import test_capx_truth_report as truth_world  # noqa: E402

FUNCTION_NAMES = ["get_object_pose", "sample_grasp_pose", "goto_pose", "open_gripper", "close_gripper", "home_pose"]


class CapxApi:
    """Stand-in for CaP-X's FrankaControlApi and its base class."""

    def __init__(self, env, tcp_offset=(0.0, 0.0, -0.107), use_sam3=True, real=False, debug=False):
        self._env = env
        self.use_sam3 = use_sam3
        self.sam3_seg_fn = env.sam3_seg_fn
        self.capx_calls = []
        # As CaP-X's (capx/integrations/franka/control.py:63 and :86-87); a
        # made-up world without a solver has none.
        self._TCP_OFFSET = np.array(tcp_offset, dtype=np.float64)
        self.ik_solve_fn = getattr(env, "ik_solve_fn", None)
        self.cfg = None
        self._webui_enabled = False

    # CaP-X's hook for logged steps, as in capx/integrations/base_api.py:45-90: off until it is turned on,
    # and then handed to CaP-X's execution_logger.
    def enable_webui(self, enabled=True):
        self._webui_enabled = enabled

    def _log_step(self, tool_name, text, images=None, highlight=False):
        if not self._webui_enabled:
            return
        from capx.utils.execution_logger import log_step

        log_step(tool_name=tool_name, text=text, images=images, highlight=highlight)

    def _log_step_update(self, text=None, images=None):
        if not self._webui_enabled:
            return
        from capx.utils.execution_logger import log_step_update

        log_step_update(text=text, images=images)

    def functions(self):
        return {name: getattr(self, name) for name in FUNCTION_NAMES}

    def combined_doc(self):
        lines = []
        for name, fn in self.functions().items():
            sig = str(inspect.signature(fn))
            doc = inspect.getdoc(fn) or ""
            lines.append(f"{name}{sig}")
            if doc:
                lines.append("  Doc:")
                lines.extend(f"    {ln}" for ln in doc.splitlines())
            lines.append("")
        return "\n".join(lines).strip()

    def get_object_pose(
        self, object_name: str, return_bbox_extent: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Get the pose of an object in the environment from a natural language description.
        The quaternion from get_object_pose may be unreliable, so disregard it and use the grasp pose quaternion OR (0, 0, 1, 0) wxyz as the gripper down orientation if using this for placement position.

        Args:
            object_name: The name of the object to get the pose of.
            return_bbox_extent:  Whether to return the extent of the oriented bounding box (oriented by quaternion_wxyz). Default is False.

        Returns:
            position: (3,) XYZ in meters.
            quaternion_wxyz: (4,) WXYZ unit quaternion.
            bbox_extent: (3,) XYZ in meters (full side length, not half-length extent). If return_bbox_extent is False, returns None.
        """
        self.capx_calls.append(("get_object_pose", object_name))

    def sample_grasp_pose(self, object_name: str) -> tuple[np.ndarray, np.ndarray]:
        """Sample a grasp pose for an object in the environment from a natural language description.
        Do use the grasp sample quaternion from sample_grasp_pose.

        Args:
            object_name: The name of the object to sample a grasp pose for.

        Returns:
            position: (3,) XYZ in meters.
            quaternion_wxyz: (4,) WXYZ unit quaternion.
        """
        self.capx_calls.append(("sample_grasp_pose", object_name))

    # The four motion functions note the call and, in a made-up world that
    # has the function, let that world move.
    def goto_pose(self, position: np.ndarray, quaternion_wxyz: np.ndarray, z_approach: float = 0.0) -> None:
        """Go to pose using Inverse Kinematics."""
        self.capx_calls.append(("goto_pose", position, quaternion_wxyz, z_approach))
        if hasattr(self._env, "ik_solve_fn"):
            # As CaP-X's in simulation (control.py:433-500): the target is the point plus the offset turned
            # with the hand; with z_approach the point above is asked and moved to first; the solver gets
            # the last answer as prev_cfg once there is one.
            turn = top_grasp.matrix_of(quaternion_wxyz)
            offset_pos = np.asarray(position, dtype=np.float64).reshape(3) + turn @ self._TCP_OFFSET
            targets = [offset_pos + turn @ np.array([0.0, 0.0, -z_approach])] if z_approach != 0.0 else []
            for target in targets + [offset_pos]:
                pose = np.concatenate([np.asarray(quaternion_wxyz, dtype=np.float64), target])
                if self.cfg is None:
                    self.cfg = self.ik_solve_fn(target_pose_wxyz_xyz=pose)
                else:
                    self.cfg = self.ik_solve_fn(target_pose_wxyz_xyz=pose, prev_cfg=self.cfg)
                self._env.move_to_joints_blocking(np.asarray(self.cfg[:-1], dtype=np.float64).reshape(7))
        elif hasattr(self._env, "goto_pose"):
            self._env.goto_pose(position, quaternion_wxyz, z_approach)

    def open_gripper(self) -> None:
        """Open gripper fully."""
        self.capx_calls.append(("open_gripper",))
        if hasattr(self._env, "open_gripper"):
            self._env.open_gripper()

    def close_gripper(self) -> None:
        """Close gripper fully."""
        self.capx_calls.append(("close_gripper",))
        if hasattr(self._env, "close_gripper"):
            self._env.close_gripper()

    def home_pose(self) -> None:
        """Move the robot to a safe home pose."""
        self.capx_calls.append(("home_pose",))
        if hasattr(self._env, "home_pose"):
            self._env.home_pose()


def capx_repeat(ik_solve_fn, target_quat_wxyz, target_offset_pos, prev_cfg, max_iters=5):
    """CaP-X's solve_ik_with_convergence, copied line for line from
    capx/integrations/franka/common.py:66-98 (CaP-X commit 53e9966)."""
    cfg = prev_cfg
    for _ in range(max_iters):
        cfg = ik_solve_fn(
            target_pose_wxyz_xyz=np.concatenate([target_quat_wxyz, target_offset_pos]),
            prev_cfg=cfg,
        )
        if prev_cfg is not None:
            if np.allclose(cfg, prev_cfg, atol=1e-3):
                break
            else:
                prev_cfg = cfg
        else:
            prev_cfg = cfg
    return cfg


class PatchedCapxApi(CapxApi):
    """CapxApi with goto_pose as issues/capx-goto-pose-repeat-solver.patch
    leaves CaP-X's in simulation: each point is asked for with CaP-X's
    repeat function, at most 15 times."""

    def goto_pose(self, position: np.ndarray, quaternion_wxyz: np.ndarray, z_approach: float = 0.0) -> None:
        """Go to pose using Inverse Kinematics."""
        self.capx_calls.append(("goto_pose", position, quaternion_wxyz, z_approach))
        turn = top_grasp.matrix_of(quaternion_wxyz)
        offset_pos = np.asarray(position, dtype=np.float64).reshape(3) + turn @ self._TCP_OFFSET
        targets = [offset_pos + turn @ np.array([0.0, 0.0, -z_approach])] if z_approach != 0.0 else []
        for target in targets + [offset_pos]:
            self.cfg = capx_repeat(self.ik_solve_fn, np.asarray(quaternion_wxyz, dtype=np.float64), target, self.cfg,
                                   max_iters=15)
            self._env.move_to_joints_blocking(np.asarray(self.cfg[:-1], dtype=np.float64).reshape(7))


class CapxEnv:
    """Stand-in for CaP-X's FrankaPickPlaceCodeEnv."""


GRASP_JOINTS, HOME_JOINTS = np.full(7, 0.5), np.full(7, 0.1)


class ArmWorld(truth_world.World):
    """The made-up world of test_capx_truth_report.py as CaP-X's low-level
    environment, with an arm of seven joints: CaP-X's record of where it sent
    the arm (_current_joints), its motion function with its tolerance, and
    the simulator's joint values under the indexes robosuite's robot names.
    After a motion each joint stands `lag` away from where it was sent."""

    sam3_seg_fn = None

    def __init__(self):
        super().__init__()
        self._current_joints, self.arm, self.lag = np.zeros(7), np.zeros(7), np.zeros(7)
        world = self

        class Data(type(self.robosuite_env.sim.data)):
            @property
            def qpos(self):
                return np.concatenate([world.arm, [world.opening * 0.04] * 2])

        self.robosuite_env.sim.data = Data()
        self.robosuite_env.robots[0]._ref_joint_pos_indexes = list(range(7))

    def move_to_joints_blocking(self, joints, *, tolerance=0.02, max_steps=100):
        self._current_joints = np.asarray(joints, dtype=float)
        self.arm = self._current_joints + self.lag

    def goto_pose(self, position, quaternion_wxyz, z_approach=0.0):
        super().goto_pose(position, quaternion_wxyz, z_approach)
        self.move_to_joints_blocking(GRASP_JOINTS)

    def home_pose(self):
        super().home_pose()
        self.move_to_joints_blocking(HOME_JOINTS)


# The made-up arm of IkWorld: its first three joints are the place of the
# link CaP-X's solver is asked for, in the base's frame, and the gripper body
# hangs HAND_BELOW_LINK under that link. With the gripper straight down
# CaP-X's offset of -0.107 along the hand's axis points up, so a point asked
# for is the link's place minus HAND_BELOW_LINK in z.
HAND_BELOW_LINK = np.array([0.0, 0.0, 0.107])
# How far the made-up solver moves a joint from the previous answer it is given.
SOLVER_STEP = 0.05
MODEL = object()


def hand_of(joints):
    return np.asarray(joints, dtype=float)[:3] - HAND_BELOW_LINK


class Scratch:
    """Stand-in for mujoco.MjData: a state of its own, made from the model."""

    def __init__(self, model):
        assert model is MODEL
        self.qpos, self.xpos, self.xquat = np.zeros(9), None, None


def kinematics(model, scratch):
    """Stand-in for mujoco.mj_kinematics: fills the body places of a scratch
    state from its joints, in the simulator's own frame. It refuses anything
    that is not a scratch state, so the simulator's own state cannot be
    handed to it."""
    assert model is MODEL and isinstance(scratch, Scratch)
    scratch.xpos = np.array([truth_world.BASE_AT,
                             truth_world.BASE_AT + truth_world.BASE_TURN @ hand_of(scratch.qpos[:7])])
    scratch.xquat = np.array([truth_world.BASE_QUARTER, truth_world.BASE_QUARTER])


MUJOCO = types.SimpleNamespace(MjData=Scratch, mj_kinematics=kinematics)


class IkWorld(ArmWorld):
    """ArmWorld with a solver and with the gripper body where the made-up
    arm's joints put it. The solver returns eight values as CaP-X's does
    (seven arm joints and one more). Without a previous answer it returns the
    joints of the target; with one it moves each joint at most SOLVER_STEP
    from it toward them."""

    def __init__(self):
        super().__init__()
        self.solver_asked = []
        live = self.robosuite_env.sim.data
        type(live)._data = property(lambda data: data)       # robosuite keeps the state as sim.data._data
        self.robosuite_env.sim.model = types.SimpleNamespace(_model=MODEL)

    def ik_solve_fn(self, target_pose_wxyz_xyz, prev_cfg=None):
        self.solver_asked.append((np.array(target_pose_wxyz_xyz), None if prev_cfg is None else np.array(prev_cfg)))
        wanted = np.concatenate([np.asarray(target_pose_wxyz_xyz, dtype=float)[4:], np.zeros(5)])
        if prev_cfg is None:
            return wanted.astype(np.float32)
        previous = np.asarray(prev_cfg, dtype=float)
        return (previous + np.clip(wanted - previous, -SOLVER_STEP, SOLVER_STEP)).astype(np.float32)

    def move_to_joints_blocking(self, joints, *, tolerance=0.02, max_steps=100):
        super().move_to_joints_blocking(joints, tolerance=tolerance, max_steps=max_steps)
        self.gripper, self.observation_refreshed = hand_of(self.arm), True


LOGGER_MODULE, DRAWING_MODULE = "capx.utils.execution_logger", "capx.utils.visualization_utils"
# The colour the stand-in for CaP-X's overlay gives every pixel under a mask.
OVERLAY_COLOUR = (255, 255, 0)


def logger_stand_in():
    """Stand-in for capx/utils/execution_logger.py: log_step adds a step,
    log_step_update adds text (after an empty line) and pictures to the last
    step, as CaP-X's do (:316-325 and :364-376). `steps` holds the steps as
    they stand, with the pictures as they were handed in; `emitted` holds, for
    each of the two calls in order, what CaP-X would send to the page then:
    the step's name, its text and how many pictures it has."""
    logger = types.ModuleType(LOGGER_MODULE)
    logger.steps, logger.emitted = [], []

    def as_list(images):
        return [] if images is None else list(images) if isinstance(images, list) else [images]

    def log_step(tool_name, text, images=None, highlight=False):
        logger.steps.append({"tool_name": tool_name, "text": text, "images": as_list(images)})
        logger.emitted.append((tool_name, text, len(logger.steps[-1]["images"])))

    def log_step_update(text=None, images=None):
        last = logger.steps[-1]
        if text:
            last["text"] = f"{last['text']}\n\n{text}"
        last["images"] += as_list(images)
        logger.emitted.append((last["tool_name"], last["text"], len(last["images"])))

    logger.log_step, logger.log_step_update = log_step, log_step_update
    return logger


def drawing_stand_in():
    """Stand-in for capx/utils/visualization_utils.py: the overlay notes the
    picture and the masks it is given and returns a copy of the picture with
    every pixel under a mask in OVERLAY_COLOUR."""
    drawing = types.ModuleType(DRAWING_MODULE)
    drawing.calls = []

    def overlay_segmentation_masks(image, masks, opacity=0.5):
        drawing.calls.append((image, masks))
        drawn = image.copy()
        for mask in masks:
            drawn[mask] = OVERLAY_COLOUR
        return drawn

    drawing.overlay_segmentation_masks = overlay_segmentation_masks
    return drawing


def stand_ins(api=CapxApi):
    """The modules the file under test and the helper texts import, and what
    was registered. api is the class that stands for CaP-X's
    FrankaControlApi."""
    registered = {}
    modules, _ = base_box.stand_in_modules()
    for name in ("capx.envs", "capx.envs.tasks", "capx.envs.tasks.franka", "capx.envs.tasks.franka.franka_pick_place",
                 "capx.integrations", "capx.integrations.base_api", "capx.integrations.franka",
                 "capx.integrations.franka.control"):
        modules[name] = types.ModuleType(name)
    modules["capx.envs.tasks.franka.franka_pick_place"].FrankaPickPlaceCodeEnv = CapxEnv
    modules["capx.integrations.base_api"].register_api = registered.__setitem__
    modules["capx.integrations.franka.control"].FrankaControlApi = api
    modules[LOGGER_MODULE], modules[DRAWING_MODULE] = logger_stand_in(), drawing_stand_in()
    modules["mujoco"] = MUJOCO          # this computer has no mujoco; the image has
    return modules, registered


def scene():
    """The made-up scene as CaP-X's low-level environment: it has the
    observation, the SAM 3 client and robosuite's renewal of the picture."""
    made = base_box.ApiScene()
    made.robosuite_env = top_grasp.Renewals(made.asked)
    return made


class WithModule(unittest.TestCase):
    API = CapxApi       # what stands for CaP-X's FrankaControlApi

    def setUp(self):
        modules, self.registered = stand_ins(self.API)
        self.logged, self.drawn = modules[LOGGER_MODULE], modules[DRAWING_MODULE]
        patch = mock.patch.dict(sys.modules, modules)
        patch.start()
        self.addCleanup(patch.stop)
        sys.modules.pop(check.FIXES_MODULE, None)
        self.module = importlib.import_module(check.FIXES_MODULE)
        self.silent = contextlib.redirect_stdout(io.StringIO())


class LoadingTest(WithModule):
    def test_loading_registers_one_interface_under_the_settings_name_built_with_sam3(self):
        self.assertEqual(list(self.registered), [check.FIXES_API])
        self.assertEqual(Path(self.module.__file__).name, check.FIXES_MODULE + ".py")
        api = self.registered[check.FIXES_API](scene())
        self.assertIsInstance(api, self.module.FrankaControlApiWithFixes)
        self.assertIsInstance(api, CapxApi)
        self.assertIs(api.use_sam3, True)        # capx/integrations/__init__.py:28

    def test_the_class_the_settings_name_through_the_module_is_capx_class(self):
        target = check.local_writer_fixes_config(config_test.SINGLE_BASE, config_test.PROMPT,
                                                 config_test.ORACLE)["env"]["_target_"]
        self.assertEqual(target, check.FIXES_MODULE + ".FrankaPickPlaceCodeEnv")
        # CaP-X's locate() asks pydoc.locate first (capx/envs/configs/instantiate.py:54).
        self.assertIs(pydoc.locate(target), CapxEnv)
        self.assertEqual(config_test.SINGLE_BASE["env"]["_target_"].rsplit(".", 1)[1], "FrankaPickPlaceCodeEnv")


class PromptTest(WithModule):
    def test_the_text_for_the_writers_prompt_is_capx_text_character_for_character(self):
        with_fixes = self.module.FrankaControlApiWithFixes(scene()).combined_doc()
        capx = CapxApi(scene()).combined_doc()
        self.assertEqual(with_fixes, capx)
        self.assertIn("get_object_pose(object_name: str, return_bbox_extent: bool = False) -> "
                      "tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray | None]\n", capx)
        self.assertIn("sample_grasp_pose(object_name: str) -> tuple[numpy.ndarray, numpy.ndarray]\n", capx)
        self.assertIn("    Do use the grasp sample quaternion from sample_grasp_pose.\n", capx)
        self.assertEqual(self.module.prompt_differences(), [])

    def test_a_program_gets_capx_six_names_each_a_wrapper_of_capx_function(self):
        api = self.module.FrankaControlApiWithFixes(scene())
        functions = api.functions()
        self.assertEqual(list(functions), FUNCTION_NAMES)
        for name in FUNCTION_NAMES:
            ours = getattr(self.module.FrankaControlApiWithFixes, name)
            self.assertIs(functions[name].__func__, ours)
            self.assertIs(functions[name].__self__, api)
            self.assertIsNot(ours, getattr(CapxApi, name))
            self.assertIs(ours.__wrapped__, getattr(CapxApi, name))
        self.assertEqual(self.module.REPLACED, ("get_object_pose", "sample_grasp_pose"))
        self.assertEqual(self.module.MEASURED, ("goto_pose", "open_gripper", "close_gripper", "home_pose"))
        self.assertEqual(sorted(self.module.REPLACED + self.module.MEASURED), sorted(FUNCTION_NAMES))

    def test_prompt_differences_names_what_would_change_the_prompt(self):
        class OtherSignature(self.module.FrankaControlApiWithFixes):
            def get_object_pose(self, name):
                """Another text."""

            def goto_pose(self, position, quaternion_wxyz, z_approach=0.0):
                """Go to pose using Inverse Kinematics."""

        class OtherFunctions(self.module.FrankaControlApiWithFixes):
            def functions(self):
                return {}

        found = self.module.prompt_differences(OtherSignature, CapxApi)
        self.assertEqual(len(found), 3)
        self.assertTrue(found[0].startswith("get_object_pose: signature (self, name) instead of (self, object_name: str"))
        self.assertEqual(found[1], "get_object_pose: its description is not CaP-X's")
        # The same description, but the signature without CaP-X's annotations.
        self.assertTrue(found[2].startswith("goto_pose: signature (self, position, quaternion_wxyz, z_approach=0.0) instead of "))
        self.assertEqual(self.module.prompt_differences(OtherFunctions, CapxApi), ["functions() is not CaP-X's own"])
        self.assertEqual(self.module.prompt_differences(CapxApi, CapxApi),
                         [name + " is not replaced" for name in ("get_object_pose", "sample_grasp_pose", "goto_pose",
                                                                 "open_gripper", "close_gripper", "home_pose")])


class AnswersTest(WithModule):
    def test_get_object_pose_renews_the_picture_asks_sam3_once_and_returns_the_box_along_the_base(self):
        env = scene()
        api = self.module.FrankaControlApiWithFixes(env)
        with self.silent as printed:
            center, quaternion, sides = api.get_object_pose("red cube", return_bbox_extent=True)
        self.assertEqual(env.robosuite_env.calls, [(True, 0)])     # renewed once, forced, before SAM 3 was asked
        self.assertEqual([name for name, _ in env.asked], ["red cube"])
        self.assertIs(env.asked[0][1], env.rgb)
        # By hand in test_capx_base_box_pose.py.
        np.testing.assert_allclose(center, [0.520625, 0.0, 0.05], atol=1e-12)
        np.testing.assert_allclose(sides, [0.10875, 0.1, 0.1], atol=1e-12)
        np.testing.assert_array_equal(quaternion, [1.0, 0.0, 0.0, 0.0])
        self.assertEqual(api.capx_calls, [])
        self.assertEqual(env.capx_calls, [])
        lines = printed.getvalue().splitlines()
        self.assertTrue(lines[0].startswith(check.BASE_BOX_MARK + " red cube"))
        self.assertTrue(lines[1].startswith("Object position for red cube: "))
        # Without the extent, as CaP-X's function: None for the sides.
        with self.silent:
            self.assertIsNone(api.get_object_pose("red cube")[2])

    def test_sample_grasp_pose_renews_the_picture_and_returns_that_center_straight_down(self):
        env = scene()
        api = self.module.FrankaControlApiWithFixes(env)
        with self.silent as printed:
            position, quaternion = api.sample_grasp_pose("red cube")
        self.assertEqual(env.robosuite_env.calls, [(True, 0)])
        self.assertEqual([name for name, _ in env.asked], ["red cube"])
        np.testing.assert_allclose(position, [0.520625, 0.0, 0.05], atol=1e-12)
        np.testing.assert_allclose(top_grasp.matrix_of(quaternion)[:, 2], [0.0, 0.0, -1.0], atol=1e-12)
        self.assertEqual(api.capx_calls, [])       # CaP-X's grasp planner and its get_object_pose are not asked
        lines = printed.getvalue().splitlines()
        self.assertTrue(lines[0].startswith(check.TOP_GRASP_MARK + " red cube | picture renewed"))
        self.assertTrue(lines[1].startswith("Grasp sample position for red cube: "))

    def test_every_call_of_a_program_measures_on_a_renewed_picture(self):
        env = scene()
        functions = self.module.FrankaControlApiWithFixes(env).functions()
        with self.silent:
            functions["get_object_pose"]("green cube", return_bbox_extent=True)
            functions["get_object_pose"]("red cube", True)
            functions["sample_grasp_pose"]("red cube")
        # Before each of the three SAM 3 calls the picture was renewed.
        self.assertEqual(env.robosuite_env.calls, [(True, 0), (True, 1), (True, 2)])
        self.assertEqual([name for name, _ in env.asked], ["green cube", "red cube", "red cube"])


class PerceptionStepsTest(WithModule):
    """The made-up scene of test_capx_base_box_pose.py: its SAM 3 answers
    with three masks, the best one (score 0.9) the second of the list."""

    CALL = ("get_object_pose", "Detecting object **'red cube'** …", 0)
    RUNNING = "Running SAM3 text-prompt segmentation for 'red cube' …"

    def _api(self, on=True):
        env = scene()
        api = self.module.FrankaControlApiWithFixes(env)
        if on:
            api.enable_webui(True)      # as CaP-X's web runner does (capx/web/async_trial_runner.py:152-154)
        return env, api

    @staticmethod
    def _numbers(values):
        return np.array2string(np.asarray(values, dtype=float), precision=4, suppress_small=True)

    def _scored(self, mask):
        return self.RUNNING + f"\n\nBest detection score: 0.900 (the best of 3 masks is kept, {int(mask.sum())} pixels)"

    def test_with_the_hook_off_nothing_is_logged_and_no_overlay_is_drawn(self):
        _, api = self._api(on=False)
        with self.silent:
            api.get_object_pose("red cube", return_bbox_extent=True)
            api.sample_grasp_pose("red cube")
        self.assertEqual(self.logged.steps, [])
        self.assertEqual(self.drawn.calls, [])

    def test_get_object_pose_logs_the_call_then_sam3_with_the_kept_mask_and_then_the_position(self):
        env, api = self._api()
        capx_sam3, logged_when_asked = api.sam3_seg_fn, []

        def sam3(image, text_prompt):
            logged_when_asked.append(list(self.logged.emitted))
            return capx_sam3(image, text_prompt=text_prompt)

        api.sam3_seg_fn = sam3
        with self.silent:
            center, quaternion, sides = api.get_object_pose("red cube", return_bbox_extent=True)
        # The answer is the one without the hook (by hand in test_capx_base_box_pose.py).
        np.testing.assert_allclose(center, [0.520625, 0.0, 0.05], atol=1e-12)
        np.testing.assert_allclose(sides, [0.10875, 0.1, 0.1], atol=1e-12)
        np.testing.assert_array_equal(quaternion, [1.0, 0.0, 0.0, 0.0])

        kept = base_box.probe.RED_MASK
        scored = self._scored(kept)
        result = scored + f"\n\nPosition: {self._numbers(center)} m; sides: {self._numbers(sides)} m"
        self.assertEqual(self.logged.emitted, [self.CALL, ("SAM3 Segmentation", self.RUNNING, 0),
                                               ("SAM3 Segmentation", scored, 1), ("SAM3 Segmentation", result, 1)])
        self.assertRegex(result, r"Position: \[0\.5206 +0\. +0\.05 *\] m; sides: \[0\.108[78] +0\.1 +0\.1 *\] m$")
        # SAM 3 was asked once, after the step that says so was logged and before its answer was.
        self.assertEqual(logged_when_asked, [self.logged.emitted[:2]])
        # The picture is the camera's with only the kept mask drawn over it: the mask with the highest score,
        # which is not the first of SAM 3's list.
        self.assertEqual(len(self.drawn.calls), 1)
        picture, masks = self.drawn.calls[0]
        self.assertIs(picture, env.rgb)
        self.assertEqual(len(masks), 1)
        np.testing.assert_array_equal(masks[0], kept)
        shown = self.logged.steps[1]["images"][0]
        self.assertTrue((shown[kept] == OVERLAY_COLOUR).all())
        np.testing.assert_array_equal(shown[~kept], env.rgb[~kept])
        self.assertEqual([step["images"] for step in self.logged.steps[:1]], [[]])

    def test_without_the_extent_the_step_ends_with_the_position_alone(self):
        _, api = self._api()
        with self.silent:
            center, _, sides = api.get_object_pose("red cube")
        self.assertIsNone(sides)
        self.assertEqual(self.logged.steps[1]["text"], self._scored(base_box.probe.RED_MASK)
                         + f"\n\nPosition: {self._numbers(center)} m")

    def test_sample_grasp_pose_logs_the_call_then_sam3_with_the_kept_mask_and_then_the_grasp(self):
        env, api = self._api()
        with self.silent:
            position, quaternion = api.sample_grasp_pose("red cube")
        np.testing.assert_allclose(position, [0.520625, 0.0, 0.05], atol=1e-12)
        np.testing.assert_allclose(top_grasp.matrix_of(quaternion)[:, 2], [0.0, 0.0, -1.0], atol=1e-12)
        scored = self._scored(base_box.probe.RED_MASK)
        result = scored + f"\n\nGrasp position: {self._numbers(position)} m; quaternion wxyz: {self._numbers(quaternion)}"
        self.assertRegex(result, r"Grasp position: \[0\.5206 +0\. +0\.05 *\] m; quaternion wxyz: \[.*\]$")
        self.assertEqual(self.logged.emitted, [("sample_grasp_pose", "Planning grasp for **'red cube'** …", 0),
                                               ("SAM3 Segmentation", self.RUNNING, 0),
                                               ("SAM3 Segmentation", scored, 1), ("SAM3 Segmentation", result, 1)])
        self.assertEqual(len(self.drawn.calls), 1)
        self.assertIs(self.drawn.calls[0][0], env.rgb)
        np.testing.assert_array_equal(self.drawn.calls[0][1][0], base_box.probe.RED_MASK)

    def test_every_perception_call_of_a_program_has_one_picture_with_the_mask_of_the_cube_asked_for(self):
        env, api = self._api()
        functions = api.functions()
        with self.silent:
            functions["get_object_pose"]("green cube", return_bbox_extent=True)
            functions["get_object_pose"]("red cube", True)
            functions["sample_grasp_pose"]("red cube")
        self.assertEqual([(step["tool_name"], len(step["images"])) for step in self.logged.steps],
                         [("get_object_pose", 0), ("SAM3 Segmentation", 1), ("get_object_pose", 0),
                          ("SAM3 Segmentation", 1), ("sample_grasp_pose", 0), ("SAM3 Segmentation", 1)])
        self.assertEqual(self.logged.steps[1]["text"].split("\n\n")[0],
                         "Running SAM3 text-prompt segmentation for 'green cube' …")
        for (_, masks), mask in zip(self.drawn.calls, (env.green_seen, base_box.probe.RED_MASK, base_box.probe.RED_MASK)):
            self.assertEqual(len(masks), 1)
            np.testing.assert_array_equal(masks[0], mask)

    def test_when_sam3_finds_nothing_the_error_passes_through_and_the_step_stays_without_a_picture(self):
        _, api = self._api()
        api.sam3_seg_fn = lambda image, text_prompt: []
        with self.silent, self.assertRaisesRegex(ValueError, "No sam3 detections"):
            api.get_object_pose("red cube", return_bbox_extent=True)
        self.assertEqual(self.logged.emitted, [self.CALL, ("SAM3 Segmentation", self.RUNNING, 0)])
        self.assertEqual(self.drawn.calls, [])

    def test_the_four_motion_functions_add_no_step_of_their_own(self):
        # The stand-in for CaP-X's motion functions logs nothing (CaP-X's own log their steps, without a
        # picture, capx/integrations/franka/control.py:431 and :501), so a step here would be this class's.
        api = self.module.FrankaControlApiWithFixes(ArmWorld())
        api.enable_webui(True)
        functions = api.functions()
        with self.silent:
            functions["goto_pose"](np.array([0.498, 0.101, -0.09]), truth_world.DOWN, z_approach=0.1)
            functions["close_gripper"]()
            functions["open_gripper"]()
            functions["home_pose"]()
        self.assertEqual(self.logged.steps, [])
        self.assertEqual(self.drawn.calls, [])


class MotionLinesTest(WithModule):
    """The made-up world: the red cube's center is at (0.50, 0.10, -0.08), the
    green cube's at (0.60, -0.05, -0.075); the gripper carries the red cube
    when it closes within 30 mm of it."""

    GRASP = np.array([0.498, 0.101, -0.09])

    def _lines(self, env, call):
        api = self.module.FrankaControlApiWithFixes(env)
        with self.silent as printed:
            result = call(api.functions())
        return api, result, printed.getvalue().splitlines()

    def test_goto_pose_calls_capx_function_and_prints_the_joints_and_the_truth_after_it(self):
        env = ArmWorld()
        env.lag = np.array([0.0, 0.01, 0.0, 0.0, 0.0, 0.0, -0.03])
        api, result, lines = self._lines(env, lambda f: f["goto_pose"](self.GRASP, truth_world.DOWN, z_approach=0.1))
        self.assertIsNone(result)
        self.assertEqual(len(api.capx_calls), 1)
        name, position, quaternion, z_approach = api.capx_calls[0]
        self.assertEqual((name, z_approach), ("goto_pose", 0.1))
        self.assertIs(position, self.GRASP)
        self.assertIs(quaternion, truth_world.DOWN)
        # The distance over all joints is the root of 0.01 squared plus 0.03 squared, 0.0316; the tolerance is
        # the default of the made-up world's motion function, as CaP-X's is of its own.
        self.assertEqual(lines, [
            "ARM goto_pose | sent 0.4980 0.1010 -0.0900 | z_approach 0.1000 "
            "| joints off target 0.0000 0.0100 0.0000 0.0000 0.0000 0.0000 -0.0300 | together 0.0316 "
            "| CaP-X stops moving below 0.02",
            lines[1]])
        self.assertRegex(lines[1], truth_report.TRUTH_LINE)
        # The truth line is of the world after the move: the gripper body is at the point sent.
        self.assertTrue(lines[1].startswith(
            "TRUTH goto_pose | red 0.5 0.1 -0.08 | green 0.6 -0.05 -0.075 | gripper 0.498 0.101 -0.09 | axis"), lines[1])
        self.assertIn("| opening 1.0 | completed 0 |", lines[1])

    def test_the_gripper_functions_and_home_pose_print_both_lines_without_a_point_sent(self):
        env = ArmWorld()
        env.lag = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.004])
        env.gripper = self.GRASP.copy()

        def calls(functions):
            functions["close_gripper"]()
            functions["open_gripper"]()
            return functions["home_pose"]()

        api, result, lines = self._lines(env, calls)
        self.assertIsNone(result)
        self.assertEqual(api.capx_calls, [("close_gripper",), ("open_gripper",), ("home_pose",)])
        self.assertEqual([line.split(" | ")[0] for line in lines],
                         ["ARM close_gripper", "TRUTH close_gripper", "ARM open_gripper", "TRUTH open_gripper",
                          "ARM home_pose", "TRUTH home_pose"])
        # Before the first motion the arm stands where it was sent (both are the made-up world's start).
        self.assertEqual(lines[0], "ARM close_gripper | sent - | z_approach - "
                                   "| joints off target 0.0000 0.0000 0.0000 0.0000 0.0000 0.0000 0.0000 | together 0.0000 "
                                   "| CaP-X stops moving below 0.02")
        self.assertIn("| opening 0.5 |", lines[1])        # closed on the red cube, 10 mm from its center
        self.assertIn("| opening 1.0 |", lines[3])
        self.assertEqual(lines[4], "ARM home_pose | sent - | z_approach - "
                                   "| joints off target 0.0000 0.0000 0.0000 0.0000 0.0000 0.0000 0.0040 | together 0.0040 "
                                   "| CaP-X stops moving below 0.02")
        for line in lines[1::2]:
            self.assertRegex(line, truth_report.TRUTH_LINE)
        # After home_pose the gripper body is at the made-up world's home.
        at_home = truth_report.numbers(truth_report.TRUTH_LINE.match(lines[5]).group(4), 3)
        np.testing.assert_allclose(at_home, truth_world.HOME, atol=1e-9)

    def test_an_error_of_capx_function_passes_through_and_nothing_is_printed(self):
        env = ArmWorld()
        env.goto_pose = mock.Mock(side_effect=RuntimeError("no solution"))
        api = self.module.FrankaControlApiWithFixes(env)
        with self.silent as printed, self.assertRaisesRegex(RuntimeError, "no solution"):
            api.functions()["goto_pose"](self.GRASP, truth_world.DOWN)
        self.assertEqual(printed.getvalue(), "")


class SolverLinesTest(WithModule):
    """The made-up arm of IkWorld. Its solver moves a joint at most 0.05 from
    the previous answer, and the first three joints are the place of the link
    asked for, so by hand:
    - the first goto_pose, to (0.50, 0.10, 0.05), is asked without a previous
      answer and is answered exactly: link at (0.50, 0.10, 0.157);
    - the second, to (0.62, 0.10, 0.02) with z_approach 0.03, asks twice.
      The point above is (0.62, 0.10, 0.05): from 0.50 the answer comes to
      x 0.55, so the hand is 70 mm beside the point; repeated, the answers
      are 0.55, 0.60, 0.62, 0.62, settled with the fourth question. The
      point itself: from (0.55, 0.10, 0.157) the answer is (0.60, 0.10,
      0.127), 20 mm beside; repeated 0.60, 0.62, 0.62, settled with the
      third;
    - in the last test the second goto_pose is made without z_approach, so
      its one answer is (0.55, 0.10, 0.127); a third, to (1.62, 0.10, 0.02),
      is then answered with x 0.60, 1020 mm beside; fifteen repeats reach
      0.55 + 15 x 0.05 = 1.30, 320 mm beside, not settled."""

    FIRST, SECOND, FAR = np.array([0.50, 0.10, 0.05]), np.array([0.62, 0.10, 0.02]), np.array([1.62, 0.10, 0.02])
    ZEROS = " 0.0000 0.0000 0.0000 0.0000"
    EXTRA = r" \| extra \d+\.\d{3} s$"

    def setUp(self):
        super().setUp()
        self.env = IkWorld()
        self.api = self.module.FrankaControlApiWithFixes(self.env)

    def _lines(self, *arguments, **named):
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            self.api.functions()["goto_pose"](*arguments, **named)
        return printed.getvalue().splitlines()

    def test_the_first_question_has_no_previous_answer_and_nothing_to_compare(self):
        lines = self._lines(self.FIRST, truth_world.DOWN)
        self.assertEqual(lines[1], "IK goto_pose 1 of 1 | asked 0.5000 0.1000 0.0500 | previous - "
                                   "| answer 0.5000 0.1000 0.1570" + self.ZEROS + " | step - "
                                   "| hand 0.5000 0.1000 0.0500 | off 0.0 +0.0 | repeated - | alone - | extra -")
        self.assertEqual([line.split(" | ")[0] for line in lines],
                         ["STAND goto_pose 1 of 1", "IK goto_pose 1 of 1", "ARM goto_pose", "TRUTH goto_pose"])
        # Before the first motion the made-up arm stands with all joints at 0, where the hand is 0.107 below
        # the link, and that is where CaP-X's record has it.
        self.assertEqual(lines[0], "STAND goto_pose 1 of 1 | joints 0.0000 0.0000 0.0000" + self.ZEROS
                                   + " | hand 0.0000 0.0000 -0.1070 | joints off target 0.0000 0.0000 0.0000" + self.ZEROS
                                   + " | together 0.0000 | CaP-X stops moving below 0.02")
        # CaP-X's one question reached its solver as CaP-X made it, and no other question was asked.
        self.assertEqual(len(self.env.solver_asked), 1)
        np.testing.assert_allclose(self.env.solver_asked[0][0], np.concatenate([truth_world.DOWN, [0.50, 0.10, 0.157]]))
        self.assertIsNone(self.env.solver_asked[0][1])

    def test_each_question_of_goto_pose_gets_a_line_with_the_answer_the_repeats_and_the_question_alone(self):
        self._lines(self.FIRST, truth_world.DOWN)
        first_answer = np.array(self.api.cfg)
        self.env.solver_asked.clear()
        lines = self._lines(self.SECOND, truth_world.DOWN, z_approach=0.03)
        self.assertEqual([line.split(" | ")[0] for line in lines],
                         ["STAND goto_pose 1 of 2", "IK goto_pose 1 of 2", "STAND goto_pose 2 of 2", "IK goto_pose 2 of 2",
                          "ARM goto_pose", "TRUTH goto_pose"])
        settled = " 0.6200 0.1000 {}" + self.ZEROS + " | hand 0.6200 0.1000 {} | off 0.0 +0.0"
        above = ("IK goto_pose 1 of 2 | asked 0.6200 0.1000 0.0500 | previous 0.5000 0.1000 0.1570" + self.ZEROS
                 + " | answer 0.5500 0.1000 0.1570" + self.ZEROS + " | step 0.0500 joint 1"
                 + " | hand 0.5500 0.1000 0.0500 | off 70.0 +0.0"
                 + " | repeated 4 settled" + settled.format("0.1570", "0.0500")
                 + " | alone" + settled.format("0.1570", "0.0500"))
        point = ("IK goto_pose 2 of 2 | asked 0.6200 0.1000 0.0200 | previous 0.5500 0.1000 0.1570" + self.ZEROS
                 + " | answer 0.6000 0.1000 0.1270" + self.ZEROS + " | step 0.0500 joint 1"
                 + " | hand 0.6000 0.1000 0.0200 | off 20.0 +0.0"
                 + " | repeated 3 settled" + settled.format("0.1270", "0.0200")
                 + " | alone" + settled.format("0.1270", "0.0200"))
        for line, expected in zip(lines[1::2], (above, point)):
            self.assertRegex(line, "^" + expected.replace("|", r"\|").replace("+", r"\+") + self.EXTRA)
        # The STAND lines: at the first question the arm stood at the answer of the first goto_pose; at the
        # question for the point itself it stood where the motion to the point above had stopped.
        off_target = " | joints off target 0.0000 0.0000 0.0000" + self.ZEROS + " | together 0.0000 | CaP-X stops moving below 0.02"
        self.assertEqual(lines[0], "STAND goto_pose 1 of 2 | joints 0.5000 0.1000 0.1570" + self.ZEROS
                                   + " | hand 0.5000 0.1000 0.0500" + off_target)
        self.assertEqual(lines[2], "STAND goto_pose 2 of 2 | joints 0.5500 0.1000 0.1570" + self.ZEROS
                                   + " | hand 0.5500 0.1000 0.0500" + off_target)

        # CaP-X's two questions reached its solver as CaP-X made them: the point above with the answer of the
        # first goto_pose as the previous one, then the point with the answer to the point above.
        asked = self.env.solver_asked
        np.testing.assert_allclose(asked[0][0], np.concatenate([truth_world.DOWN, [0.62, 0.10, 0.157]]))
        np.testing.assert_array_equal(asked[0][1], first_answer)
        np.testing.assert_allclose(asked[1][0], np.concatenate([truth_world.DOWN, [0.62, 0.10, 0.127]]))
        np.testing.assert_allclose(asked[1][1][:3], [0.55, 0.10, 0.157], atol=1e-6)
        # The comparison questions are asked only after CaP-X's goto_pose has returned: 4 repeats and 1 alone
        # for the point above, 3 and 1 for the point, so 2 + 5 + 4 questions in all.
        self.assertEqual(len(asked), 11)
        # What CaP-X keeps as its last answer, and where it sent the arm, is the answer to its own question,
        # not one of the comparisons.
        np.testing.assert_allclose(self.api.cfg[:3], [0.60, 0.10, 0.127], atol=1e-6)
        self.assertEqual(self.api.cfg.dtype, np.float32)       # as the solver returned it
        np.testing.assert_allclose(self.env._current_joints[:3], [0.60, 0.10, 0.127], atol=1e-6)
        np.testing.assert_allclose(self.env.arm[:3], [0.60, 0.10, 0.127], atol=1e-6)
        # The truth line after it has the gripper body where the line says the answer puts the hand.
        gripper = truth_report.numbers(truth_report.TRUTH_LINE.match(lines[5]).group(4), 3)
        np.testing.assert_allclose(gripper, [0.60, 0.10, 0.02], atol=1e-4)

    def test_the_stand_line_shows_where_the_motion_to_the_point_above_stopped(self):
        self._lines(self.FIRST, truth_world.DOWN)
        # From now on the arm's last joint stops 0.03 short of where it is sent.
        self.env.lag = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.03])
        self.env.solver_asked.clear()
        lines = self._lines(self.SECOND, truth_world.DOWN, z_approach=0.03)
        # At the first question the arm still stands where the first goto_pose left it, on its target.
        self.assertIn("| joints 0.5000 0.1000 0.1570 0.0000 0.0000 0.0000 0.0000 | hand 0.5000 0.1000 0.0500 "
                      "| joints off target 0.0000 0.0000 0.0000 0.0000 0.0000 0.0000 0.0000 | together 0.0000 |", lines[0])
        # At the question for the point itself it stands where the motion to the point above stopped.
        self.assertEqual(lines[2], "STAND goto_pose 2 of 2 | joints 0.5500 0.1000 0.1570 0.0000 0.0000 0.0000 -0.0300 "
                                   "| hand 0.5500 0.1000 0.0500 "
                                   "| joints off target 0.0000 0.0000 0.0000 0.0000 0.0000 0.0000 -0.0300 | together 0.0300 "
                                   "| CaP-X stops moving below 0.02")
        # The line is read from the simulator; it asks the solver nothing (2 of CaP-X, 5 and 4 for comparison).
        self.assertEqual(len(self.env.solver_asked), 11)

    def test_repeats_that_do_not_settle_are_named_so(self):
        self._lines(self.FIRST, truth_world.DOWN)
        self._lines(self.SECOND, truth_world.DOWN)
        self.env.solver_asked.clear()
        lines = self._lines(self.FAR, truth_world.DOWN)
        expected = ("IK goto_pose 1 of 1 | asked 1.6200 0.1000 0.0200 | previous 0.5500 0.1000 0.1270" + self.ZEROS
                    + " | answer 0.6000 0.1000 0.1270" + self.ZEROS + " | step 0.0500 joint 1"
                    + " | hand 0.6000 0.1000 0.0200 | off 1020.0 +0.0"
                    + " | repeated 15 not-settled 1.3000 0.1000 0.1270" + self.ZEROS
                    + " | hand 1.3000 0.1000 0.0200 | off 320.0 +0.0"
                    + " | alone 1.6200 0.1000 0.1270" + self.ZEROS + " | hand 1.6200 0.1000 0.0200 | off 0.0 +0.0")
        self.assertRegex(lines[1], "^" + expected.replace("|", r"\|").replace("+", r"\+") + self.EXTRA)
        self.assertEqual(len(self.env.solver_asked), 1 + 15 + 1)

    def test_an_error_of_the_solver_passes_through_and_nothing_is_printed(self):
        self.env.ik_solve_fn = mock.Mock(side_effect=RuntimeError("server down"))
        api = self.module.FrankaControlApiWithFixes(self.env)
        with self.silent as printed, self.assertRaisesRegex(RuntimeError, "server down"):
            api.functions()["goto_pose"](self.FIRST, truth_world.DOWN)
        self.assertEqual(printed.getvalue(), "")

    def test_the_hand_is_worked_out_on_a_scratch_state_and_the_arm_stays(self):
        self._lines(self.FIRST, truth_world.DOWN)
        before = self.env.arm.copy()
        hand = self.api._hand_for(np.array([0.3, -0.2, 0.4, 9.0, 9.0, 9.0, 9.0, 9.0]))
        # The made-up base stands away from the simulator's origin and is turned a quarter; the answer is in
        # the base's frame: the link's place less 0.107 in z.
        np.testing.assert_allclose(hand, [0.3, -0.2, 0.293], atol=1e-12)
        np.testing.assert_array_equal(self.env.arm, before)


class SolverPatchLinesTest(WithModule):
    """The made-up arm of IkWorld with a goto_pose that asks again until the
    answer no longer changes (PatchedCapxApi). By hand, with the solver that
    moves a joint at most 0.05 from the previous answer:
    - the first goto_pose, to (0.50, 0.10, 0.05): the first question has no
      previous answer and is answered exactly; the second gets that answer
      back, so it is settled with two questions;
    - the second, to (0.62, 0.10, 0.02) with z_approach 0.03. The point
      above, (0.62, 0.10, 0.05): from x 0.50 the answers are 0.55, 0.60,
      0.62, 0.62, settled with the fourth; the hand is 70, 20, 0 and 0 mm
      beside. The point itself: the link goes 0.03 down, within one step, so
      the first answer is exact and the second repeats it;
    - a third, to (1.62, 0.10, 0.02): from x 0.62 fifteen answers reach
      0.62 + 15 x 0.05 = 1.37, 250 mm beside, not settled; the first five
      are 950, 900, 850, 800 and 750 mm beside."""

    API = PatchedCapxApi
    FIRST, SECOND, FAR = SolverLinesTest.FIRST, SolverLinesTest.SECOND, SolverLinesTest.FAR
    ZEROS = SolverLinesTest.ZEROS

    def setUp(self):
        super().setUp()
        self.env = IkWorld()
        self.api = self.module.FrankaControlApiWithFixes(self.env)

    def _lines(self, *arguments, **named):
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            self.api.functions()["goto_pose"](*arguments, **named)
        return printed.getvalue().splitlines()

    def test_the_questions_for_one_point_share_one_line(self):
        lines = self._lines(self.FIRST, truth_world.DOWN)
        self.assertEqual([line.split(" | ")[0] for line in lines],
                         ["STAND goto_pose 1 of 1", "IK goto_pose 1 of 1", "ARM goto_pose", "TRUTH goto_pose"])
        self.assertEqual(lines[1], "IK goto_pose 1 of 1 | asked 0.5000 0.1000 0.0500 | previous - | questions 2 settled "
                                   "| first answers off 0.0 +0.0; 0.0 +0.0 | answer 0.5000 0.1000 0.1570" + self.ZEROS
                                   + " | step - | hand 0.5000 0.1000 0.0500 | off 0.0 +0.0")
        self.assertEqual(len(self.env.solver_asked), 2)
        self.env.solver_asked.clear()

        lines = self._lines(self.SECOND, truth_world.DOWN, z_approach=0.03)
        self.assertEqual([line.split(" | ")[0] for line in lines],
                         ["STAND goto_pose 1 of 2", "IK goto_pose 1 of 2", "STAND goto_pose 2 of 2", "IK goto_pose 2 of 2",
                          "ARM goto_pose", "TRUTH goto_pose"])
        self.assertEqual(lines[1], "IK goto_pose 1 of 2 | asked 0.6200 0.1000 0.0500 | previous 0.5000 0.1000 0.1570"
                                   + self.ZEROS + " | questions 4 settled "
                                   "| first answers off 70.0 +0.0; 20.0 +0.0; 0.0 +0.0; 0.0 +0.0 "
                                   "| answer 0.6200 0.1000 0.1570" + self.ZEROS
                                   + " | step 0.1200 joint 1 | hand 0.6200 0.1000 0.0500 | off 0.0 +0.0")
        self.assertEqual(lines[3], "IK goto_pose 2 of 2 | asked 0.6200 0.1000 0.0200 | previous 0.6200 0.1000 0.1570"
                                   + self.ZEROS + " | questions 2 settled | first answers off 0.0 +0.0; 0.0 +0.0 "
                                   "| answer 0.6200 0.1000 0.1270" + self.ZEROS
                                   + " | step 0.0300 joint 3 | hand 0.6200 0.1000 0.0200 | off 0.0 +0.0")
        # The arm stood on the point above when CaP-X first asked for the point itself.
        self.assertTrue(lines[2].startswith("STAND goto_pose 2 of 2 | joints 0.6200 0.1000 0.1570" + self.ZEROS
                                            + " | hand 0.6200 0.1000 0.0500 | joints off target 0.0000"), lines[2])
        # Only CaP-X's own questions reached the solver: 4 and 2. No comparison question was asked.
        self.assertEqual(len(self.env.solver_asked), 6)
        # CaP-X keeps its own last answer and sent the arm there.
        np.testing.assert_allclose(self.api.cfg[:3], [0.62, 0.10, 0.127], atol=1e-6)
        self.assertEqual(self.api.cfg.dtype, np.float32)
        np.testing.assert_allclose(self.env.arm[:3], [0.62, 0.10, 0.127], atol=1e-6)

    def test_a_point_whose_answer_still_changes_after_fifteen_questions_is_named_so(self):
        self._lines(self.FIRST, truth_world.DOWN)
        self._lines(self.SECOND, truth_world.DOWN, z_approach=0.03)
        self.env.solver_asked.clear()
        lines = self._lines(self.FAR, truth_world.DOWN)
        self.assertEqual(lines[1], "IK goto_pose 1 of 1 | asked 1.6200 0.1000 0.0200 | previous 0.6200 0.1000 0.1270"
                                   + self.ZEROS + " | questions 15 not-settled "
                                   "| first answers off 950.0 +0.0; 900.0 +0.0; 850.0 +0.0; 800.0 +0.0; 750.0 +0.0 "
                                   "| answer 1.3700 0.1000 0.1270" + self.ZEROS
                                   + " | step 0.7500 joint 1 | hand 1.3700 0.1000 0.0200 | off 250.0 +0.0")
        self.assertEqual(len(self.env.solver_asked), 15)

    def test_a_point_asked_for_again_takes_one_question_and_is_shown_in_the_form_for_one(self):
        self._lines(self.FIRST, truth_world.DOWN)
        self.env.solver_asked.clear()
        # The same point again: CaP-X's repeat function stops after its first question, whose answer is the
        # previous one. The line is then the one for one question, with its two comparisons.
        lines = self._lines(self.FIRST, truth_world.DOWN)
        self.assertRegex(lines[1], r"^IK goto_pose 1 of 1 \| asked 0.5000 0.1000 0.0500 \| previous 0.5000 0.1000 0.1570"
                                   r".* \| step 0.0000 joint 1 \| .* \| repeated 1 settled .* \| alone .* \| extra ")
        self.assertEqual(len(self.env.solver_asked), 1 + 1 + 1)


if __name__ == "__main__":
    unittest.main()
