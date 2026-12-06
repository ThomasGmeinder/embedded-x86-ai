"""Tests of CaP-X's own goto_pose after this workshop's patch
(issues/capx-goto-pose-repeat-solver.patch). They run INSIDE the Ryzers
image, on CaP-X's real module, after capx_solver_patch_in_ryzers.sh has
applied the patch in the container:

  bash /root/.cache/capx_solver_patch_in_ryzers.sh test

No simulator and no server is needed. CaP-X's FrankaControlApi is built with
stand-ins for the three things its __init__ connects to (the grasp planner,
SAM 3, the solver), a made-up solver and a made-up environment that notes
where the arm is sent.

The made-up solver, as in tests/test_capx_franka_api_with_fixes.py: it returns
eight values as CaP-X's does (seven arm joints and one more); the first three
are the place of the link asked for. Without a previous answer it returns the
joints of the target; with one it moves each joint at most 0.05 from it toward
them, as CaP-X's solver limits a joint's step from prev_cfg.

With the gripper straight down, quaternion (0, 0, 1, 0), CaP-X asks for the
link 0.107 above the point (control.py:56 and :440), and with z_approach
first for the link that much higher (control.py:448). So by hand:
- goto_pose to (0.50, 0.10, 0.05) as the first call: the first question has
  no previous answer and is answered exactly, the second gets the same
  answer; the arm is sent to (0.50, 0.10, 0.157);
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
    def __init__(self):
        self.sent = []

    def move_to_joints_blocking(self, joints):
        self.sent.append(np.array(joints, dtype=float))


def api_with(solver, real=False):
    with mock.patch.object(control, "init_contact_graspnet", lambda: None), \
            mock.patch.object(control, "init_sam3", lambda: None), \
            mock.patch.object(control, "init_pyroki", lambda: solver):
        return control.FrankaControlApi(Env(), real=real)


class PatchedGotoPoseTest(unittest.TestCase):
    def test_the_module_under_test_is_capx_own_and_holds_the_patch(self):
        self.assertEqual(control.__file__, "/ryzers/cap-x/capx/integrations/franka/control.py")
        self.assertIs(control.solve_ik_with_convergence, common.solve_ik_with_convergence)
        source = inspect.getsource(control.FrankaControlApi.goto_pose)
        self.assertEqual(source.count("solve_ik_with_convergence("), 2)
        self.assertEqual(source.count("max_iters=15"), 2)
        self.assertNotIn("# for i in range(15)", source)
        # What the writer reads about the function is unchanged.
        self.assertTrue(inspect.getdoc(control.FrankaControlApi.goto_pose).startswith("Go to pose using Inverse Kinematics."))
        self.assertEqual(str(inspect.signature(control.FrankaControlApi.goto_pose)),
                         "(self, position: numpy.ndarray, quaternion_wxyz: numpy.ndarray, z_approach: float = 0.0) -> None")

    def test_the_first_question_without_a_previous_answer_works_and_is_asked_again(self):
        solver = Solver()
        api = api_with(solver)
        api.goto_pose(FIRST, DOWN)
        self.assertEqual([previous is None for _, previous in solver.asked], [True, False])
        for target, _ in solver.asked:
            np.testing.assert_allclose(target, np.concatenate([DOWN, [0.50, 0.10, 0.157]]), atol=1e-12)
        self.assertEqual(len(api._env.sent), 1)
        np.testing.assert_allclose(api._env.sent[0], [0.50, 0.10, 0.157, 0, 0, 0, 0], atol=1e-6)
        np.testing.assert_allclose(api.cfg[:3], [0.50, 0.10, 0.157], atol=1e-6)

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
        self.assertIsNone(api.cfg)


if __name__ == "__main__":
    unittest.main()
