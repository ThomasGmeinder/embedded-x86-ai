# Issue for capgym/cap-x: `goto_pose` asks the joint solver once and never tells it where the arm stands

Status: filed on 6 December 2026, 17:30, on the user's word, as
https://github.com/capgym/cap-x/issues/41 by `ThomasGmeinder`. The text
below the line is the text as filed (read back from GitHub and compared). No
pull request was opened, on the user's word; the issue carries the whole
change as a diff.

The proposed change is the file next to this one,
`capx-goto-pose-repeat-solver.patch` (one file of CaP-X,
`capx/integrations/franka/control.py`).

Checked before writing, on 6 December 2026:

- The patch applies cleanly (`git apply --check`) to CaP-X's `main`
  (`acac62f`) and to `53e9966`, the commit in the image the runs used. None
  of the nine files named below differs between the two commits
  (`git diff --stat 53e9966 acac62f` on them prints nothing).
- The runs with the change applied exactly this patch
  (`tests/test_capx_solver_patch.py` keeps the patch's text; every such run
  prints the patch's checksum).
- No issue or pull request of capgym/cap-x names this in its title (lists of
  all issues and pull requests, open and closed, read on 6 December). The
  nearest is a comment on issue 29, see "Related" below.
- The figures below are from the run folders' reports, read again on 6
  December; they are also in `RESULTS.md`, sections "Why the hand misses a
  point" and "The repair in CaP-X itself".

What is below the line is the text of the issue.

---

## Title

`FrankaControlApi.goto_pose` asks the IK solver once per target and never gives it the arm's joints: the hand stops millimeters to centimeters beside the target

## Summary

In simulation, `goto_pose` of `FrankaControlApi` sends the arm to joint
values that do not put the hand on the requested pose. With all seven joints
at the values CaP-X sent, the hand was 1 to 58 mm beside the target for 15 of
60 targets in one run of ten cube stacking trials. Two things in `goto_pose`
cause it:

1. It asks the IK server once per target. With a previous solution the
   server uses the solver with a velocity cost, which moves a joint only a
   limited step from the previous solution per call. The repeat loop that
   CaP-X's own planner uses stands in `goto_pose`, commented out.
2. It never gives the solver the arm's joints. The first call of a run has
   no previous solution, and for some targets the solver without one ends
   with the wrist joints at the ends of their ranges and the hand off the
   target. Every later call starts from that posture.

A change to `goto_pose` alone repairs both in our runs (patch at the end).

## Where this is in the code

All paths and lines at `main` (`acac62f`); the same at `53e9966`.

- `capx/integrations/franka/control.py:87`: `self.cfg = None`. Nothing sets
  it from the arm.
- `control.py:450-458` (the point above, with `z_approach`) and `:477-485`
  (the point itself): one call of `self.ik_solve_fn`, with
  `prev_cfg=self.cfg` when there is one.
- `control.py:459-471` and `:486-498`: the loop "run w/ multiple iterations
  when using vel_cost ik solver", commented out. In the first of the two it
  asks for `offset_pos`, not `z_offset_pos` (line 463), so putting it back
  as it stands would not repeat the question for the point above.
- `capx/serving/launch_pyroki_server.py:297-314`: without `prev_cfg` the
  server calls `solve_ik`, with it `solve_ik_vel_cost`. The latter pushes
  back when a joint is farther from `prev_cfg` than its velocity limit times
  0.2 s (`capx/integrations/motion/pyroki_snippets/_solve_ik_vel_cost.py:16-28`
  and `:90-96`): 0.435 rad for joints 1 to 4 and 0.522 rad for joints 5 to 7
  with the limits of the robot description the server loads.
- `launch_pyroki_server.py:96-113`: the planner asks `solve_ik_vel_cost` up
  to 15 times, until the solution changes by less than 0.001.
- `capx/integrations/franka/common.py:66-98`: `solve_ik_with_convergence`
  does the same repeat for any solve function. The reduced function set's
  `solve_ik` calls it (`control_reduced.py:483`); `goto_pose` does not.
- `capx/envs/simulators/robosuite_base.py:74-79`, `:120` and `:185`: the
  environment holds the arm's joints (`_current_joints`) and the gripper's
  opening (`_gripper_fraction`, `gripper_metric_length`) and renews them
  when it moves the arm or the gripper.
  `capx/envs/simulators/robosuite_cubes.py:138-141` sets `_current_joints` at
  a reset.
- `capx/integrations/franka/libero_privileged.py:29`:
  `FrankaLiberoPrivilegedApi` starts with
  `self.cfg = self._env.get_observation()["robot_joint_pos"]`.
- The paper's appendix G prints an IK function that asks the solver up to 15
  times.

## What we measured

Setup: robosuite `Stack`, CaP-X at `53e9966` as built by the
AMDResearch/Ryzers package. That build differs from `53e9966` in four places,
none of them in the files named above (a longer wait in
`capx/envs/runner.py`, one added registration in
`capx/integrations/__init__.py`, an added Molmo server launcher, one added
settings file). GPT-OSS-20B writes one program per trial. To keep other
causes out, the cube position and the grasp are ours (the center of the
points under the SAM 3 mask, grasped straight down), and the task prompt has
one added line that does not concern the solver. The four motion functions
are CaP-X's.

For every question `goto_pose` asked, we worked out where the simulator's
own model of the robot has the gripper with the arm at the solution's joint
values. Millimeters; "off" is 1 mm or more.

### As released: one question per target (ten trials, 60 questions)

| CaP-X's one solution | Questions | Hand from the target |
|---|---|---|
| Every joint's step from `prev_cfg` below its limit | 27 | 0.0 beside in all 27 |
| Largest step at the limit (within 0.0005 rad) | 16 | 0.0 beside in all 16 |
| A step over the limit (by 0.009 to 0.371 rad) | 16 | 0.9 to 57.6 beside, up to 16.4 above or below; off in 15 |

Asked again the way the planner repeats it, the same 59 questions with a
previous solution all ended on the target.

| Target | Off |
|---|---|
| Point above the grasp (`z_approach`) | 7 of 10 (3.4 to 57.6 beside) |
| Grasp point | 1 of 10 (12.7 beside, 5.4 above) |
| Lift after the grasp | 4 of 10 (1.3 to 10.6 beside, 1.3 to 14.9 below) |
| Point above the place | 3 of 10 (2.9 to 27.7 beside) |
| Place point | 0 of 10 |
| Move up after the release | 0 of 10 |

A trial's first target is hit most often (7 of 10): its `prev_cfg` is the
last solution of the trial before. All ten trials still completed the task;
in the one trial whose grasp point was off, the gripper closed 12 mm beside
the cube's center. An earlier run of ten, which did not yet print the
solver's solutions, lost one trial at the grasp with the same picture: all
joints at the values sent, the hand 27 mm beside and 18 mm above the target,
and the cube stayed on the table.

### Repeating alone is not enough

With only the repeat in place (`solve_ik_with_convergence`, up to 15
questions), one trial: 5 of 6 solutions were off, 1.4 to 6.5 beside and 2.9
to 11.5 below. Every solution had settled after 2 or 3 questions. The first
question of the run had no `prev_cfg`; its solution had joint 5 and joint 6
at the ends of the ranges the server allows, and the repeats that followed
stayed in that posture.

The solver alone, without a simulator: 490 targets a cube task can need
(hand straight down; x 0.40 to 0.70 m, y -0.20 to 0.20 m, two heights, the
hand turned -45 to 45 degrees about the vertical). A target counts as missed
at 1 mm or 1 degree. All 490 were reached by at least one way of asking.

| How the first question of a run is asked | Missed |
|---|---|
| As released: no `prev_cfg`, asked once | 38 of 490 (joints 5 and 6 at the ends of their ranges in 32), up to 70.7 beside |
| No `prev_cfg`, asked again | 38 of 490 |
| `prev_cfg` = the arm's joints after the cube tasks' reset, asked again | 6 of 490, up to 14.7 beside |
| `prev_cfg` = the joints of `home_pose`, asked again | 66 of 490 |

The six that are left all have the hand turned 45 degrees at x 0.60 to
0.70 m, with joint 7 at the end of its range.

### With the patch (two runs of ten trials, 122 questions)

| Target | As released | With the patch, run 1 | With the patch, run 2 |
|---|---|---|---|
| Point above the grasp | 7 of 10 off | 0 of 11 | 0 of 10 |
| Grasp point | 1 of 10 | 0 of 10 | 0 of 10 |
| Lift after the grasp | 4 of 10 | 0 of 10 | 0 of 10 |
| Point above the place | 3 of 10 | 0 of 11 | 0 of 10 |
| Place point | 0 of 10 | 0 of 10 | 0 of 10 |
| Move up after the release | 0 of 10 | 0 of 10 | 0 of 10 |
| Each trial's first target | 7 of 10 | 0 of 10 | 0 of 10 |

- CaP-X asked 1 to 15 times per target. For 30 of the 122 targets it used
  all 15 questions and the solution was still changing by more than 0.001;
  the hand was on the target in all of them.
- No motion to a target ended by the simulator's 100 steps (0 of 122). The
  hand stood 2 mm or more beside the grasp point when the motion ended in 1
  of 20 grasps (as released: 1 of 10) and beside the point of the lift in 0
  of 20 (as released: 4 of 10).
- Completed trials: 10 of 10 in both runs (as released, same setup: 9 and 10
  of 10). The reference program with the patch: 10 of 10. We claim no gain
  in completed trials from these counts.

## Proposed change

In `goto_pose`, simulation only: when there is no previous solution, start
from the joints the environment holds for the arm; then ask through
`solve_ik_with_convergence` with 15 iterations, the planner's number. The
branch for the real robot is unchanged. The two commented-out loops go.

```diff
diff --git a/capx/integrations/franka/control.py b/capx/integrations/franka/control.py
index 5b23012..8b5d5f9 100644
--- a/capx/integrations/franka/control.py
+++ b/capx/integrations/franka/control.py
@@ -31,6 +31,7 @@ from capx.integrations.franka.common import (
     open_gripper as _open_gripper,
     save_segmentation_debug,
     select_instance_from_box,
+    solve_ik_with_convergence,
 )
 from capx.utils.visualization_utils import (
     draw_oriented_bounding_box,
@@ -442,60 +443,45 @@ class FrankaControlApi(ApiBase):
         if self.real:
             quat_wxyz = (vtf.SO3(wxyz=quat_wxyz) @ vtf.SO3.from_rpy_radians(0.0, 0.0, np.pi/4+np.pi/2)).wxyz
 
+        if self.cfg is None and not self.real:
+            # No previous answer yet: begin with the joints the arm holds, as
+            # FrankaLiberoPrivilegedApi does at its start. Without one the ik
+            # solver starts its search from the middle of every joint's range and
+            # for some targets ends in a posture that misses them. The 8th value
+            # is the finger joint in meters.
+            self.cfg = np.append(
+                self._env._current_joints,
+                self._env._gripper_fraction * self._env.gripper_metric_length,
+            )
+
         if (
             z_approach != 0.0
         ):  # If z_approach is not 0.0, approach the object from above by z_approach meters
             z_offset_pos = offset_pos + rot.apply(np.array([0, 0, -z_approach]))
 
-            if self.cfg is None or self.real:
+            if self.real:
                 self.cfg = self.ik_solve_fn(
                     target_pose_wxyz_xyz=np.concatenate([quat_wxyz, z_offset_pos]),
                 )
             else:
-                self.cfg = self.ik_solve_fn(
-                    target_pose_wxyz_xyz=np.concatenate([quat_wxyz, z_offset_pos]),
-                    prev_cfg=self.cfg,
+                # The vel_cost ik solver moves a joint only a limited step from prev_cfg
+                # per call, so ask again until the answer no longer changes.
+                self.cfg = solve_ik_with_convergence(
+                    self.ik_solve_fn, quat_wxyz, z_offset_pos, self.cfg, max_iters=15
                 )
-                # prev_cfg = self.cfg
-
-                # for i in range(15): # run w/ multiple iterations when using vel_cost ik solver
-                #     self.cfg = self.ik_solve_fn(
-                #         target_pose_wxyz_xyz=np.concatenate([quat_wxyz, offset_pos]),
-                #         prev_cfg = prev_cfg,
-                #     )
-                #     if prev_cfg is not None:
-                #         # print(f"Error: {np.linalg.norm(self.cfg - prev_cfg)}", np.allclose(self.cfg, prev_cfg, atol=1e-3))
-                #         if np.allclose(self.cfg, prev_cfg, atol=1e-3):
-                #             break
-                #         else:
-                #             prev_cfg = self.cfg
 
             joints_z_offset = np.asarray(self.cfg[:-1], dtype=np.float64).reshape(7)
 
             self._env.move_to_joints_blocking(joints_z_offset)
 
-        if self.cfg is None or self.real:
+        if self.real:
             self.cfg = self.ik_solve_fn(
                 target_pose_wxyz_xyz=np.concatenate([quat_wxyz, offset_pos]),
             )
         else:
-            self.cfg = self.ik_solve_fn(
-                target_pose_wxyz_xyz=np.concatenate([quat_wxyz, offset_pos]),
-                prev_cfg=self.cfg,
+            self.cfg = solve_ik_with_convergence(
+                self.ik_solve_fn, quat_wxyz, offset_pos, self.cfg, max_iters=15
             )
-            # prev_cfg = self.cfg
-
-            # for i in range(15): # run w/ multiple iterations when using vel_cost ik solver
-            #     self.cfg = self.ik_solve_fn(
-            #         target_pose_wxyz_xyz=np.concatenate([quat_wxyz, offset_pos]),
-            #         prev_cfg = prev_cfg,
-            #     )
-            #     if prev_cfg is not None:
-            #         # print(f"Error: {np.linalg.norm(self.cfg - prev_cfg)}", np.allclose(self.cfg, prev_cfg, atol=1e-3))
-            #         if np.allclose(self.cfg, prev_cfg, atol=1e-3):
-            #             break
-            #         else:
-            #             prev_cfg = self.cfg
         joints = np.asarray(self.cfg[:-1], dtype=np.float64).reshape(7)
         self._env.move_to_joints_blocking(joints)
         self._log_step_update(text="Motion complete.")
```

It applies cleanly (`git apply --check`) to `main` at `acac62f` and to
`53e9966`.

Why the environment's `_current_joints` and not the observation, as
`FrankaLiberoPrivilegedApi` uses: the cube tasks' reset turns the arm's last
joint by half a turn after robosuite's reset and corrects `_current_joints`
by hand, with the comment "for some reason modifying qpos does not update
robot0_joint_pos" (`robosuite_cubes.py:127` and `:138-141`).

## Related

A comment on #29 reports that the API objects keep the last IK solution
across trials (`capx/envs/tasks/base.py:98`) and that clearing it at every
reset took Peg Insertion with the simulator's positions from 31 to 100 of
100. That is the same stored solution seen from the other side: with one
question per target, a solution far from the next target is what makes the
single step too short. This patch does not clear the solution between
trials; with the question repeated, each trial's first target was on the
point in 20 of 20.

## What this does not show

- Two runs of ten trials with one model and one task. No other task was run
  with the patch.
- The patch was measured with our cube position and grasp in place, not on
  CaP-X as released, where those two also lose trials.
- 6 of 490 solver-only targets are still missed (hand turned 45 degrees, far
  from the base). None occurred in the robot runs.
- For 30 of 122 targets the solution had not settled after 15 questions.
  The hand was on the target; whether more questions or another stop rule is
  better is not measured.
- The real robot's branch is unchanged and was not run.
- With viser debugging the environment sets `gripper_metric_length` to
  0.0584 (`robosuite_base.py:106`). Whether the eighth value then still fits
  the solver's finger joint was not checked.
- Other function sets have a `goto_pose` of their own
  (`control_privileged.py:113`, and the nut assembly, two-arm, handover,
  spill-wipe and LIBERO sets). They were not read for this report.
