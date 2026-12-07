"""Tests of issues/capx-task-prompt-retract-after-release.patch, the change to
CaP-X's own task file that this workshop proposes to CaP-X.

The runs of this workshop do not apply the patch: they edit nothing of CaP-X
and send the same prompt through CaP-X's settings (RETRACT_RULE and
prompt_with_retract_rule in scripts/capx_stack_check_config.py). These tests
prove that the patch and those runs cannot drift apart:
- the patch changes one file, CaP-X's task file for cube stacking, adds one
  line and removes none;
- the added line is RETRACT_RULE, character for character;
- it stands directly after a rule and before the empty line that ends the
  "Key rules", so it is the last of them;
- applied to CaP-X's prompt, the patch gives the prompt the measured runs
  sent.

(That the patch applies to CaP-X itself was checked with `git apply` on
CaP-X's commits 53e9966 and acac62f on 6 December 2026; CaP-X is not part of
this repository, so that check is not repeated here.)

Run: python3 -m unittest discover -s workshops/franka-CaP-X-SAM3/tests -v
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import capx_stack_check_config as check  # noqa: E402
from test_capx_stack_check_config import ORACLE, PROMPT  # noqa: E402  (CaP-X's texts, character for character)

PATCH = Path(__file__).resolve().parents[1] / "issues" / "capx-task-prompt-retract-after-release.patch"
TASK_FILE = "capx/envs/tasks/franka/franka_pick_place.py"


class PromptPatchTest(unittest.TestCase):
    def setUp(self):
        lines = PATCH.read_text().split("\n")
        self.head = [line for line in lines if line.startswith(("--- ", "+++ "))]
        starts = [at for at, line in enumerate(lines) if line.startswith("@@")]
        self.assertEqual(len(starts), 1, "the patch has one changed place")
        self.hunk = lines[starts[0] + 1:]
        while self.hunk and self.hunk[-1] == "":       # the file's last line break
            self.hunk.pop()

    def test_it_changes_only_the_task_file_of_cube_stacking(self):
        self.assertEqual(self.head, ["--- a/" + TASK_FILE, "+++ b/" + TASK_FILE])

    def test_it_adds_the_rule_of_the_measured_runs_and_removes_nothing(self):
        self.assertEqual([line for line in self.hunk if line.startswith("-")], [])
        self.assertEqual([line for line in self.hunk if line.startswith("+")], ["+" + check.RETRACT_RULE])

    def test_the_rule_is_the_last_of_the_key_rules(self):
        at = self.hunk.index("+" + check.RETRACT_RULE)
        self.assertTrue(self.hunk[at - 1].startswith(" - "), "the line before it is a rule")
        self.assertEqual(self.hunk[at + 1], " ", "the line after it is the empty line that ends the rules")

    def test_applied_to_capx_prompt_it_gives_the_prompt_the_runs_sent(self):
        # The last line the patch shows is the one that closes the PROMPT
        # string in the task file; it is not part of the prompt's text.
        self.assertEqual(self.hunk[-1], ' """')
        shown = self.hunk[:-1]
        before = "\n".join(line[1:] for line in shown if not line.startswith("+"))
        after = "\n".join(line[1:] for line in shown if not line.startswith("-"))
        self.assertEqual(PROMPT.count(before), 1, "the patch's surrounding lines are in CaP-X's prompt once")
        self.assertEqual(PROMPT.replace(before, after), check.prompt_with_retract_rule(PROMPT, ORACLE))


if __name__ == "__main__":
    unittest.main()
