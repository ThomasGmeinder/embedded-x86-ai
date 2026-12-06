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
- a program gets CaP-X's six function names; the two replaced ones are this
  workshop's, the other four are CaP-X's;
- get_object_pose renews the picture before SAM 3 is asked, asks SAM 3 once
  and returns the box center and sides worked out by hand in
  test_capx_base_box_pose.py; sample_grasp_pose renews the picture, asks
  SAM 3 once and returns that center with the gripper straight down;
  neither calls CaP-X's get_object_pose or its grasp planner;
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
import test_capx_base_box_pose as base_box  # noqa: E402
import test_capx_stack_check_config as config_test  # noqa: E402
import test_capx_top_grasp_pose as top_grasp  # noqa: E402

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

    def goto_pose(self, position: np.ndarray, quaternion_wxyz: np.ndarray, z_approach: float = 0.0) -> None:
        """Go to pose using Inverse Kinematics."""

    def open_gripper(self) -> None:
        """Open gripper fully."""

    def close_gripper(self) -> None:
        """Close gripper fully."""

    def home_pose(self) -> None:
        """Move the robot to a safe home pose."""


class CapxEnv:
    """Stand-in for CaP-X's FrankaPickPlaceCodeEnv."""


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
        target = check.local_writer_fixes_config(config_test.SINGLE_BASE)["env"]["_target_"]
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

    def test_a_program_gets_capx_six_names_two_of_them_this_workshops(self):
        api = self.module.FrankaControlApiWithFixes(scene())
        functions = api.functions()
        self.assertEqual(list(functions), FUNCTION_NAMES)
        for name in FUNCTION_NAMES:
            ours = getattr(self.module.FrankaControlApiWithFixes, name)
            self.assertIs(functions[name].__func__, ours)
            self.assertIs(functions[name].__self__, api)
            if name in self.module.REPLACED:
                self.assertIsNot(ours, getattr(CapxApi, name))
            else:
                self.assertIs(ours, getattr(CapxApi, name))
        self.assertEqual(self.module.REPLACED, ("get_object_pose", "sample_grasp_pose"))

    def test_prompt_differences_names_what_would_change_the_prompt(self):
        class OtherSignature(CapxApi):
            def get_object_pose(self, name):
                """Another text."""

            sample_grasp_pose = self.module.FrankaControlApiWithFixes.sample_grasp_pose

        class OtherFunctions(self.module.FrankaControlApiWithFixes):
            def functions(self):
                return {}

        found = self.module.prompt_differences(OtherSignature, CapxApi)
        self.assertEqual(len(found), 2)
        self.assertTrue(found[0].startswith("get_object_pose: signature (self, name) instead of (self, object_name: str"))
        self.assertEqual(found[1], "get_object_pose: its description is not CaP-X's")
        self.assertEqual(self.module.prompt_differences(OtherFunctions, CapxApi), ["functions() is not CaP-X's own"])
        self.assertEqual(self.module.prompt_differences(CapxApi, CapxApi),
                         ["get_object_pose is not replaced", "sample_grasp_pose is not replaced"])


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


if __name__ == "__main__":
    unittest.main()
