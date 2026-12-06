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
- prompt_differences names a changed signature, a changed description, a
  function that is not replaced and a changed list of functions.

Run: python3 -m unittest discover -s workshops/franka-capx-gap/tests -v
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
        if hasattr(self._env, "goto_pose"):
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


def stand_ins():
    """The modules the file under test and the helper texts import, and what
    was registered."""
    registered = {}
    modules, _ = base_box.stand_in_modules()
    for name in ("capx.envs", "capx.envs.tasks", "capx.envs.tasks.franka", "capx.envs.tasks.franka.franka_pick_place",
                 "capx.integrations", "capx.integrations.base_api", "capx.integrations.franka",
                 "capx.integrations.franka.control"):
        modules[name] = types.ModuleType(name)
    modules["capx.envs.tasks.franka.franka_pick_place"].FrankaPickPlaceCodeEnv = CapxEnv
    modules["capx.integrations.base_api"].register_api = registered.__setitem__
    modules["capx.integrations.franka.control"].FrankaControlApi = CapxApi
    return modules, registered


def scene():
    """The made-up scene as CaP-X's low-level environment: it has the
    observation, the SAM 3 client and robosuite's renewal of the picture."""
    made = base_box.ApiScene()
    made.robosuite_env = top_grasp.Renewals(made.asked)
    return made


class WithModule(unittest.TestCase):
    def setUp(self):
        modules, self.registered = stand_ins()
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


if __name__ == "__main__":
    unittest.main()
