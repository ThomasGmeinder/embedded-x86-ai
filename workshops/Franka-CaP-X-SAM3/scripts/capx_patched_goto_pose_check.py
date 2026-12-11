"""Tests of CaP-X's own goto_pose after this workshop's patch
(issues/capx-goto-pose-repeat-solver.patch). They run INSIDE the Ryzers
image, on CaP-X's real module, after capx_solver_patch_in_ryzers.sh has
applied the patch in the container:

  bash /root/.cache/capx_solver_patch_in_ryzers.sh test

No simulator and no server is needed. CaP-X's FrankaControlApi is built with
stand-ins for the three things its __init__ connects to (the grasp planner,
SAM 3, the solver), a made-up solver and a made-up environment.

The made-up environment holds what CaP-X's simulator environments hold
(capx/envs/simulators/robosuite_base.py:74-79, :185): the seven joints the
arm is told to hold, set anew by every move; how far the gripper is open, as
a fraction; and the finger's travel in meters. It notes where the arm is
sent.

The made-up solver, as in tests/test_capx_franka_api_with_fixes.py: it returns
eight values as CaP-X's does (seven arm joints and one more); the first three
are the place of the link asked for. Without a previous answer it returns the
joints of the target; with one it moves each joint at most 0.05 from it toward
them, as CaP-X's solver limits a joint's step from prev_cfg.

With the gripper straight down, quaternion (0, 0, 1, 0), CaP-X asks for the
link 0.107 above the point (control.py:56 and :440), and with z_approach
first for the link that much higher (control.py:448). The arm of the made-up
environment holds (0.42, 0.10, 0.157) with the gripper open. So by hand:
- goto_pose to (0.50, 0.10, 0.05) as the first call: no question is asked
  without a previous answer. The first is given the joints the arm holds and
  the finger at 0.04 m; the answers are x 0.47, 0.50, 0.50, so three
  questions, and the arm is sent to (0.50, 0.10, 0.157);
- then goto_pose to (0.62, 0.10, 0.02) with z_approach 0.03. The point above
  is asked 4 times (x 0.55, 0.60, 0.62, 0.62), every time for the link at
  (0.62, 0.10, 0.157), and the arm is sent there. The point itself is asked
  twice and the arm is sent to (0.62, 0.10, 0.127). CaP-X as released sent
  the arm to x 0.55 and then 0.60.
"""

import inspect
import unittest
from unittest import mock

import numpy as np

import capx.integrations.franka.common as common
import capx.integrations.franka.control as control

DOWN = np.array([0.0, 0.0, 1.0, 0.0])
STEP = 0.05
FIRST, SECOND = np.array([0.50, 0.10, 0.05]), np.array([0.62, 0.10, 0.02])
ARM_HOLDS = (0.42, 0.10, 0.157, 0.0, 0.0, 0.0, 0.0)
FINGER_TRAVEL_M = 0.04


class Solver:
    def __init__(self, drift=0.0):
        self.asked, self.drift = [], drift

    def __call__(self, target_pose_wxyz_xyz, prev_cfg=None):
        self.asked.append((np.array(target_pose_wxyz_xyz, dtype=float),
                           None if prev_cfg is None else np.array(prev_cfg, dtype=float)))
        wanted = np.concatenate([np.asarray(target_pose_wxyz_xyz, dtype=float)[4:], np.zeros(5)])
        if prev_cfg is None:
            return wanted.astype(np.float32)
        previous = np.asarray(prev_cfg, dtype=float)
        answer = previous + np.clip(wanted - previous, -STEP, STEP)
        # With a drift the last value grows with every question: an answer that never settles.
        answer[7] = self.drift * len(self.asked)
        return answer.astype(np.float32)


class Env:
    """What CaP-X's simulator environments hold of the arm; nothing of it for
    the real robot's stand-in, whose questions must not read it."""

    def __init__(self, simulated=True, gripper_open=1.0):
        self.sent = []
        if simulated:
            self._current_joints = np.array(ARM_HOLDS)
            self._gripper_fraction = gripper_open
            self.gripper_metric_length = FINGER_TRAVEL_M

    def move_to_joints_blocking(self, joints):
        self.sent.append(np.array(joints, dtype=float))
        if hasattr(self, "_current_joints"):
            self._current_joints = np.array(joints, dtype=float)


def api_with(solver, real=False, gripper_open=1.0):
    with mock.patch.object(control, "init_contact_graspnet", lambda: None), \
            mock.patch.object(control, "init_sam3", lambda: None), \
            mock.patch.object(control, "init_pyroki", lambda: solver):
        return control.FrankaControlApi(Env(simulated=not real, gripper_open=gripper_open), real=real)


class PatchedGotoPoseTest(unittest.TestCase):
    def test_the_module_under_test_is_capx_own_and_holds_the_patch(self):
        self.assertEqual(control.__file__, "/ryzers/cap-x/capx/integrations/franka/control.py")
        self.assertIs(control.solve_ik_with_convergence, common.solve_ik_with_convergence)
        source = inspect.getsource(control.FrankaControlApi.goto_pose)
        self.assertEqual(source.count("solve_ik_with_convergence("), 2)
        self.assertEqual(source.count("max_iters=15"), 2)
        self.assertNotIn("# for i in range(15)", source)
        self.assertEqual(source.count("if self.cfg is None and not self.real:"), 1)
        self.assertEqual(source.count("self._env._current_joints"), 1)
        # What the writer reads about the function is unchanged.
        self.assertTrue(inspect.getdoc(control.FrankaControlApi.goto_pose).startswith("Go to pose using Inverse Kinematics."))
        self.assertEqual(str(inspect.signature(control.FrankaControlApi.goto_pose)),
                         "(self, position: numpy.ndarray, quaternion_wxyz: numpy.ndarray, z_approach: float = 0.0) -> None")

    def test_the_first_question_is_given_the_joints_the_arm_holds(self):
        solver = Solver()
        api = api_with(solver)
        self.assertIsNone(api.cfg)  # nothing is read when the interface is built, before any reset
        api.goto_pose(FIRST, DOWN)
        # No question without a previous answer; the first is given the arm's joints and the open finger.
        self.assertEqual(len(solver.asked), 3)
        np.testing.assert_allclose(solver.asked[0][1], [*ARM_HOLDS, FINGER_TRAVEL_M], atol=1e-12)
        np.testing.assert_allclose([previous[0] for _, previous in solver.asked], [0.42, 0.47, 0.50], atol=1e-6)
        for target, _ in solver.asked:
            np.testing.assert_allclose(target, np.concatenate([DOWN, [0.50, 0.10, 0.157]]), atol=1e-12)
        self.assertEqual(len(api._env.sent), 1)
        np.testing.assert_allclose(api._env.sent[0], [0.50, 0.10, 0.157, 0, 0, 0, 0], atol=1e-6)
        np.testing.assert_allclose(api.cfg[:3], [0.50, 0.10, 0.157], atol=1e-6)

    def test_with_the_gripper_closed_the_finger_is_given_as_closed(self):
        solver = Solver()
        api = api_with(solver, gripper_open=0.0)
        api.goto_pose(FIRST, DOWN)
        np.testing.assert_allclose(solver.asked[0][1], [*ARM_HOLDS, 0.0], atol=1e-12)

    def test_the_arms_joints_are_read_only_when_there_is_no_previous_answer(self):
        solver = Solver()
        api = api_with(solver)
        api.goto_pose(FIRST, DOWN)
        answer = np.array(api.cfg, dtype=float)
        # The arm is moved without goto_pose, as home_pose does; CaP-X keeps its previous answer.
        api._env.move_to_joints_blocking(np.array([0.30, 0.0, 0.40, 0, 0, 0, 0]))
        solver.asked.clear()
        api.goto_pose(FIRST, DOWN)
        np.testing.assert_array_equal(solver.asked[0][1], answer)

    def test_the_point_above_is_repeated_with_its_own_target_and_then_the_point(self):
        solver = Solver()
        api = api_with(solver)
        api.goto_pose(FIRST, DOWN)
        first_answer = np.array(api.cfg, dtype=float)
        solver.asked.clear()
        api._env.sent.clear()
        api.goto_pose(SECOND, DOWN, z_approach=0.03)
        above, point = solver.asked[:4], solver.asked[4:]
        self.assertEqual(len(point), 2)
        # Every question for the point above asks for the point above, not for the point itself.
        for target, _ in above:
            np.testing.assert_allclose(target, np.concatenate([DOWN, [0.62, 0.10, 0.157]]), atol=1e-12)
        for target, _ in point:
            np.testing.assert_allclose(target, np.concatenate([DOWN, [0.62, 0.10, 0.127]]), atol=1e-12)
        # Each question is given the answer before it; the first one the answer of the call before.
        np.testing.assert_array_equal(above[0][1], first_answer)
        np.testing.assert_allclose([previous[0] for _, previous in above], [0.50, 0.55, 0.60, 0.62], atol=1e-6)
        np.testing.assert_allclose([previous[2] for _, previous in point], [0.157, 0.127], atol=1e-6)
        # The arm is sent to the settled answers: on the point above, then on the point.
        self.assertEqual(len(api._env.sent), 2)
        np.testing.assert_allclose(api._env.sent[0], [0.62, 0.10, 0.157, 0, 0, 0, 0], atol=1e-6)
        np.testing.assert_allclose(api._env.sent[1], [0.62, 0.10, 0.127, 0, 0, 0, 0], atol=1e-6)

    def test_an_answer_that_never_settles_is_asked_for_fifteen_times(self):
        solver = Solver(drift=0.01)
        api = api_with(solver)
        api.goto_pose(FIRST, DOWN)
        self.assertEqual(len(solver.asked), 15)
        self.assertEqual(len(api._env.sent), 1)
        solver.asked.clear()
        api.goto_pose(SECOND, DOWN, z_approach=0.03)
        self.assertEqual(len(solver.asked), 30)
        self.assertEqual(len(api._env.sent), 3)

    def test_on_the_real_robot_each_point_is_asked_for_once_without_a_previous_answer(self):
        solver = Solver()
        api = api_with(solver, real=True)
        # The real robot's stand-in holds no joints: a question that read them would fail here.
        self.assertFalse(hasattr(api._env, "_current_joints"))
        api.goto_pose(FIRST, DOWN)
        api.goto_pose(SECOND, DOWN, z_approach=0.03)
        self.assertEqual([previous is None for _, previous in solver.asked], [True, True, True])
        np.testing.assert_allclose([target[4:] for target, _ in solver.asked],
                                   [[0.50, 0.10, 0.157], [0.62, 0.10, 0.157], [0.62, 0.10, 0.127]], atol=1e-12)
        self.assertEqual(len(api._env.sent), 3)

    def test_an_error_of_the_solver_passes_through_and_the_arm_is_not_sent(self):
        solver = mock.Mock(side_effect=RuntimeError("server down"))
        api = api_with(solver)
        with self.assertRaisesRegex(RuntimeError, "server down"):
            api.goto_pose(FIRST, DOWN)
        self.assertEqual(api._env.sent, [])
        # No answer was taken: what is kept is the joints the arm holds, which the next call starts from.
        self.assertEqual(solver.call_count, 1)
        np.testing.assert_allclose(api.cfg, [*ARM_HOLDS, FINGER_TRAVEL_M], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
