"""Tests of issues/capx-goto-pose-repeat-solver.patch, this workshop's one
change to CaP-X itself, and of the word solver-patch with which a run is made
with it. This computer has no CaP-X, so the patch is tested here as a text;
whether it applies to CaP-X and what the patched goto_pose then does is
tested inside the Ryzers image (scripts/capx_solver_patch_check.sh, which
runs scripts/capx_patched_goto_pose_check.py on CaP-X's real module). They
prove:
- the patch changes one file, CaP-X's Franka control module, in two places:
  the import from CaP-X's common module gains the repeat function, and
  goto_pose; nothing else;
- in simulation, when CaP-X has no previous answer, goto_pose begins with
  the joints its environment holds for the arm and the finger's opening in
  meters, before either question, and does not read the observation;
- the lines it adds ask for the point above with the point above's own
  target and for the point with the point's (CaP-X's commented-out loop,
  which the patch removes, asked for the point itself in both places), each
  with CaP-X's repeat function, 15 questions at most, the number of that
  commented-out loop and of CaP-X's planner; on the real robot the one
  question without a previous answer stays;
- the generator names a results folder of its own for a run with the word,
  changes nothing else in the settings, and accepts the word only for the
  kinds of run whose programs get this workshop's cube position and grasp
  (gpt-oss-fixes, measure-truth-top-grasp and the live demo's two kinds);
- the files a run with the word needs are where the run scripts take them
  from.

Run: python3 -m unittest discover -s workshops/Franka-CaP-X-SAM3/tests -v
"""

import contextlib
import io
import os
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

WORKSHOP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSHOP / "scripts"))

import capx_stack_check_config as check  # noqa: E402
from test_capx_stack_check_config import BASE, SINGLE_BASE, TASK_FILE  # noqa: E402

PATCH = WORKSHOP / "issues" / "capx-goto-pose-repeat-solver.patch"
CONTROL = "capx/integrations/franka/control.py"


def hunks(text: str) -> list[list[str]]:
    """The patch's hunks, each as its lines without the hunk's head."""
    out: list[list[str]] = []
    for line in text.splitlines():
        if line.startswith("@@"):
            out.append([])
        elif out:
            out[-1].append(line)
    return out


def added(lines: list[str]) -> list[str]:
    return [line[1:] for line in lines if line.startswith("+")]


def removed(lines: list[str]) -> list[str]:
    return [line[1:] for line in lines if line.startswith("-")]


class PatchFileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = PATCH.read_text()
        cls.hunks = hunks(cls.text)

    def test_the_patch_changes_one_file_in_two_places(self):
        heads = [line for line in self.text.splitlines() if line.startswith(("diff --git", "--- ", "+++ "))]
        self.assertEqual(heads, [f"diff --git a/{CONTROL} b/{CONTROL}", f"--- a/{CONTROL}", f"+++ b/{CONTROL}"])
        self.assertEqual(len(self.hunks), 2)
        heads = [line for line in self.text.splitlines() if line.startswith("@@")]
        self.assertIn("from capx.integrations.franka.common import (", heads[0])
        self.assertIn("class FrankaControlApi(ApiBase):", heads[1])

    def test_the_first_place_adds_the_repeat_function_to_the_import_and_nothing_else(self):
        self.assertEqual(added(self.hunks[0]), ["    solve_ik_with_convergence,"])
        self.assertEqual(removed(self.hunks[0]), [])

    def test_the_second_place_is_goto_pose_between_the_approach_and_the_motion(self):
        lines = self.hunks[1]
        kept = [line[1:] for line in lines if line.startswith(" ")]
        self.assertIn("            z_offset_pos = offset_pos + rot.apply(np.array([0, 0, -z_approach]))", kept)
        self.assertIn("            self._env.move_to_joints_blocking(joints_z_offset)", kept)
        self.assertEqual(kept[-3:], ["        joints = np.asarray(self.cfg[:-1], dtype=np.float64).reshape(7)",
                                     "        self._env.move_to_joints_blocking(joints)",
                                     '        self._log_step_update(text="Motion complete.")'])

    def test_without_a_previous_answer_the_solver_is_given_the_joints_the_arm_holds(self):
        code = [line.strip() for line in added(self.hunks[1]) if line.strip() and not line.strip().startswith("#")]
        self.assertEqual(code[:5], [
            "if self.cfg is None and not self.real:",
            "self.cfg = np.append(",
            "self._env._current_joints,",
            "self._env._gripper_fraction * self._env.gripper_metric_length,",
            ")",
        ])
        # It stands before both questions: before the branch of the point above.
        lines = self.hunks[1]
        self.assertLess(lines.index("+        if self.cfg is None and not self.real:"), lines.index("         if ("))
        # The three names are the simulator environments' own (robosuite_base.py:74-79); the
        # observation, which the cube tasks' reset leaves out of date, is not read.
        self.assertEqual(sum("get_observation" in line for line in added(self.hunks[1])), 0)

    def test_each_point_is_asked_for_with_capx_repeat_function_and_its_own_target(self):
        code = [line.strip() for line in added(self.hunks[1]) if line.strip() and not line.strip().startswith("#")]
        self.assertEqual(code[5:], [
            "if self.real:",
            "self.cfg = solve_ik_with_convergence(",
            "self.ik_solve_fn, quat_wxyz, z_offset_pos, self.cfg, max_iters=15",
            "if self.real:",
            "self.cfg = solve_ik_with_convergence(",
            "self.ik_solve_fn, quat_wxyz, offset_pos, self.cfg, max_iters=15",
        ])
        # The patch adds no number of its own: 15 is the commented-out loop's, which it removes.
        self.assertEqual(sum("# for i in range(15)" in line for line in removed(self.hunks[1])), 2)
        self.assertEqual(sum("for i in range" in line for line in added(self.hunks[1])), 0)

    def test_what_is_removed_is_the_one_question_with_a_previous_answer_and_the_commented_out_loops(self):
        gone = [line.strip() for line in removed(self.hunks[1])]
        live = [line for line in gone if line and not line.startswith("#")]
        self.assertEqual(live, [
            "if self.cfg is None or self.real:",
            "self.cfg = self.ik_solve_fn(",
            "target_pose_wxyz_xyz=np.concatenate([quat_wxyz, z_offset_pos]),",
            "prev_cfg=self.cfg,",
            "if self.cfg is None or self.real:",
            "self.cfg = self.ik_solve_fn(",
            "target_pose_wxyz_xyz=np.concatenate([quat_wxyz, offset_pos]),",
            "prev_cfg=self.cfg,",
        ])
        # The loop CaP-X left commented out asked for the point itself in the branch of the point above.
        commented = [line for line in gone if line.startswith("#")]
        self.assertEqual(sum("np.concatenate([quat_wxyz, offset_pos])" in line for line in commented), 2)
        self.assertEqual(sum("z_offset_pos" in line for line in commented), 0)
        # On the real robot the one question without a previous answer stays as it is.
        kept = [line[1:].strip() for line in self.hunks[1] if line.startswith(" ")]
        self.assertEqual(sum(line == "self.cfg = self.ik_solve_fn(" for line in kept), 2)
        self.assertEqual(sum(line == "target_pose_wxyz_xyz=np.concatenate([quat_wxyz, z_offset_pos])," for line in kept), 1)
        self.assertEqual(sum(line == "target_pose_wxyz_xyz=np.concatenate([quat_wxyz, offset_pos])," for line in kept), 1)

    def test_the_files_a_run_with_the_word_needs_are_where_the_run_scripts_take_them_from(self):
        host = (WORKSHOP / "scripts" / "capx_cubes_gemini_writer_gemma_pictures.sh").read_text()
        inside = (WORKSHOP / "scripts" / "capx_solver_patch_in_ryzers.sh").read_text()
        self.assertIn('solver_patch="$here/../issues/' + PATCH.name + '"', host)
        self.assertIn("patch=/root/.cache/" + PATCH.name, inside)
        for name in ("capx_solver_patch_in_ryzers.sh", "capx_patched_goto_pose_check.py", "capx_solver_patch_check.sh"):
            self.assertTrue((WORKSHOP / "scripts" / name).is_file(), name)


class SolverPatchWordTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder, True)
        self.task = os.path.join(self.folder, "task.py")
        self.out = os.path.join(self.folder, "out.yaml")
        Path(self.task).write_text(TASK_FILE)

    def _base(self, settings):
        path = os.path.join(self.folder, "base.yaml")
        with open(path, "w") as file:
            yaml.safe_dump(settings, file, sort_keys=False)
        return path

    def _run(self, *words):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = check.main(["capx_stack_check_config.py", *words])
        return status, output.getvalue()

    def test_the_word_is_for_the_kinds_with_this_workshops_position_and_grasp(self):
        self.assertEqual(check.SOLVER_PATCH, "solver-patch")
        # The two measured kinds and the live demo's two, which are gpt-oss-fixes for one order each.
        self.assertEqual(check.SOLVER_PATCH_KINDS, ("gpt-oss-fixes", "measure-truth-top-grasp",
                                                    "demo-red-on-green", "demo-green-on-red"))
        self.assertEqual(self._run("results-name", "gpt-oss-fixes", "solver-patch"),
                         (0, "franka_cube_stack_gpt_oss_fixes_solver_patch\n"))
        self.assertEqual(self._run("results-name", "measure-truth-top-grasp", "solver-patch"),
                         (0, "franka_cube_stack_position_measure_truth_top_grasp_solver_patch\n"))
        self.assertEqual(self._run("results-name", "demo-red-on-green", "solver-patch"),
                         (0, "franka_cube_stack_demo_red_on_green_solver_patch\n"))
        self.assertEqual(self._run("results-name", "demo-green-on-red", "solver-patch"),
                         (0, "franka_cube_stack_demo_green_on_red_solver_patch\n"))
        # Without the word the names are as they were.
        self.assertEqual(self._run("results-name", "gpt-oss-fixes"), (0, "franka_cube_stack_gpt_oss_fixes\n"))
        for kind in check.RESULTS_NAME:
            if kind not in check.SOLVER_PATCH_KINDS:
                self.assertEqual(self._run("results-name", kind, "solver-patch")[0], 2, kind)
                with self.assertRaises(ValueError):
                    check.results_name(kind, "solver-patch")
        self.assertEqual(self._run("results-name", "gpt-oss-fixes", "another-word")[0], 2)
        with self.assertRaises(ValueError):
            check.results_name("gpt-oss-fixes", "another-word")
        # No results folder of a run with the word is one of a run without it.
        self.assertFalse({check.results_name(kind, "solver-patch") for kind in check.SOLVER_PATCH_KINDS}
                         & set(check.RESULTS_NAME.values()))

    def test_the_settings_of_a_run_with_the_word_differ_only_in_the_results_folder(self):
        for kind, settings in (("gpt-oss-fixes", SINGLE_BASE), ("measure-truth-top-grasp", BASE)):
            base = self._base(settings)
            self.assertEqual(self._run(kind, base, self.task, self.out)[0], 0)
            plain = yaml.safe_load(Path(self.out).read_text())
            status, printed = self._run(kind, base, self.task, self.out, "solver-patch")
            self.assertEqual(status, 0)
            self.assertIn("for a run with the solver patch", printed)
            text = Path(self.out).read_text()
            # The container script reads the name with: sed -n 's|^output_dir: \./outputs/||p'
            self.assertEqual(re.findall(r"^output_dir: \./outputs/(.*)$", text, re.MULTILINE),
                             [check.RESULTS_NAME[kind] + "_solver_patch"])
            with_word = yaml.safe_load(text)
            self.assertEqual(plain.pop("output_dir"), "./outputs/" + check.RESULTS_NAME[kind])
            with_word.pop("output_dir")
            self.assertEqual(with_word, plain)

    def test_the_word_with_another_kind_writes_nothing(self):
        base = self._base(BASE)
        self.assertEqual(self._run("measure-truth", base, self.task, self.out, "solver-patch")[0], 2)
        self.assertEqual(self._run("position-check", base, self.task, self.out, "solver-patch")[0], 2)
        self.assertFalse(os.path.exists(self.out))


if __name__ == "__main__":
    unittest.main()
