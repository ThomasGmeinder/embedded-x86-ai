"""The words and the cells of notebooks/cube_stacking.ipynb that other files
depend on, and its launcher. No server, no model and no kernel is started.

They prove:
- every mention of the README is a link by web address to a section the
  README has (a relative link opens the README as text in an editor);
- the sections are numbered 1, 2, 3 in a row: the live check
  (tests/notebook_live/notebook_live_check.py) finds the cells by them;
- the notebook has one table, the five stages, and its stages are the ones
  the live view's strip shows (demo_console.STAGE_TEXT), in the same order;
- the notebook names the kernel the launcher registers;
- every code cell is Python that parses and holds no output; the live cell
  shows the view and starts the microphone; the stop cell shows the button
  and stops nothing by itself;
- the launcher parses, refuses an option it does not know, and with
  --kernel-only registers the kernel as the workshop's own Python with the
  workshop's package on its path (into a folder of the test, not the
  user's);
- the launcher, run in a copy of the workshop's layout with a stand-in for
  scripts/setup.sh: it runs the setup once when the environment is missing
  and then registers the kernel; it leaves a complete environment alone; the
  environment decides and not the setup's exit status (the real setup ends
  with 1 when FastFlowLM is missing, with the Python side set up); and it
  fails, registering nothing, when the setup leaves no environment behind;
- the repository's task for opening the folder (.vscode/tasks.json) runs
  this launcher with --kernel-only and holds no setup step of its own.

Run: python3 -m unittest discover -s workshops/Franka-CaP-X-SAM3/tests -v
"""

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

WORKSHOP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSHOP / "src"))

from franka_capx_sam3.demo_console import STAGE_TEXT, STAGES  # noqa: E402

NOTEBOOK = WORKSHOP / "notebooks" / "cube_stacking.ipynb"
LAUNCHER = WORKSHOP / "notebooks" / "run_notebooks.sh"
README = WORKSHOP / "README.md"
README_ADDRESS = "/workshops/Franka-CaP-X-SAM3/README.md"
REPOSITORY = WORKSHOP.parents[1]
TASKS = REPOSITORY / ".vscode" / "tasks.json"


def notebook() -> dict:
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def markdown() -> list:
    return ["".join(cell["source"]) for cell in notebook()["cells"] if cell["cell_type"] == "markdown"]


def code_after(heading: str) -> str:
    """The code cell that follows the text cell beginning with ``heading``."""
    cells = notebook()["cells"]
    for place, cell in enumerate(cells):
        if cell["cell_type"] == "markdown" and "".join(cell["source"]).startswith(heading):
            assert cells[place + 1]["cell_type"] == "code", heading
            return "".join(cells[place + 1]["source"])
    raise AssertionError(f"the notebook has no section {heading!r}")


def readme_targets() -> set:
    """The README's headings as GitHub names them in a link: lower case, punctuation dropped,
    a hyphen for every space."""
    prose = re.sub(r"```.*?```", "", README.read_text(encoding="utf-8"), flags=re.DOTALL)  # no "#" line of a code block
    return {re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")
            for heading in re.findall(r"^#{1,6} (.+)$", prose, flags=re.MULTILINE)}


def launcher_value(name: str) -> str:
    return re.search(rf'^{name}="([^"]+)"$', LAUNCHER.read_text(encoding="utf-8"), flags=re.MULTILINE).group(1)


class TheWords(unittest.TestCase):
    def test_every_mention_of_the_readme_is_a_link_to_a_section_the_readme_has(self):
        text = "\n".join(markdown())
        self.assertNotIn("../README.md", text)
        links = [link for link in re.findall(r"\]\(([^)\s]+)\)", text) if "README.md" in link]
        self.assertTrue(links)
        targets, named = readme_targets(), set()
        for link in links:
            address, _, name = link.partition("#")
            self.assertTrue(address.startswith("https://github.com/") and address.endswith(README_ADDRESS), link)
            self.assertIn(name, targets, f"{link}: the README has no such section")
            named.add(name)
        self.assertLessEqual({"flow-diagram", "compute-placement", "connecting-a-real-franka-arm"}, named)

    def test_the_sections_are_numbered_in_a_row(self):
        numbers = [number for cell in markdown() for number in re.findall(r"^## (\d+)\. ", cell, flags=re.MULTILINE)]
        self.assertEqual(numbers, ["1", "2", "3"])

    def test_the_one_table_lists_the_stages_of_the_live_views_strip(self):
        cells = markdown()
        # A Markdown table has one line of dashes between bars under its header.
        rules = [line for cell in cells for line in cell.splitlines() if re.fullmatch(r"\|(-+\|)+", line.replace(" ", ""))]
        self.assertEqual(len(rules), 1)
        lines = cells[0].splitlines()
        self.assertEqual(lines[lines.index(rules[0]) - 1], "| Stage | What happens | Model or program | Runs on |")
        in_notebook = re.findall(r"^\| (\d+)\. ([^|]+?) \|", cells[0], flags=re.MULTILINE)
        in_strip = [tuple(STAGE_TEXT[stage][0].split()) for stage in STAGES]  # "1  SCENE" -> ("1", "SCENE")
        self.assertEqual([(number, name.upper()) for number, name in in_notebook], in_strip)


class TheCells(unittest.TestCase):
    def test_the_notebook_names_the_kernel_the_launcher_registers(self):
        kernel = notebook()["metadata"]["kernelspec"]
        self.assertEqual(kernel["name"], launcher_value("KERNEL_NAME"))
        self.assertEqual(kernel["display_name"], launcher_value("KERNEL_DISPLAY"))
        self.assertIn(f'"{kernel["display_name"]}"', "\n".join(markdown()))  # the text names it too
        self.assertIn(kernel["display_name"], code_after("## 1."))

    def test_every_code_cell_parses_and_holds_no_output(self):
        cells = notebook()["cells"]
        self.assertEqual([cell["cell_type"] for cell in cells],
                         ["markdown", "markdown", "code", "markdown", "code", "markdown", "code"])
        for cell in cells:
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]))
                self.assertEqual((cell["outputs"], cell["execution_count"]), ([], None))

    def test_the_start_cell_starts_nothing_a_second_time_and_the_live_cell_shows_the_view_and_listens(self):
        start = code_after("## 1.")
        self.assertIn("stack = DemoStack(log_dir='logs').start()", start)
        self.assertIn("stack.session is not None", start)  # the stack's own field decides whether it is started
        live = code_after("## 2.")
        self.assertIn("view = DemoView(stack.session).show()", live)
        self.assertIn("stack.listen()", live)

    def test_the_stop_cell_shows_the_button_and_calls_no_stop_itself(self):
        tree = ast.parse(code_after("## 3."))
        self.assertIn("StopControl(view, stop_everything).show()", ast.unparse(tree))
        at_top = [node for node in tree.body if not isinstance(node, ast.FunctionDef)]
        called = {ast.unparse(call.func) for node in at_top for call in ast.walk(node) if isinstance(call, ast.Call)}
        self.assertEqual(called, {"StopControl", "StopControl(view, stop_everything).show", "print"})
        inside = ast.unparse(next(node for node in tree.body if isinstance(node, ast.FunctionDef)))
        self.assertIn("view.close()", inside)
        self.assertIn("stack.close()", inside)


class TheLauncher(unittest.TestCase):
    def test_it_parses_and_refuses_an_option_it_does_not_know(self):
        self.assertEqual(subprocess.run(["bash", "-n", str(LAUNCHER)], stdin=subprocess.DEVNULL).returncode, 0)
        refused = subprocess.run(["bash", str(LAUNCHER), "--no-such-option"], stdin=subprocess.DEVNULL,
                                 capture_output=True, text=True)
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("unknown option", refused.stderr)

    def test_kernel_only_registers_the_workshops_python_with_the_package_on_its_path(self):
        python = WORKSHOP / ".venv" / "bin" / "python"
        if not python.is_file():
            self.skipTest("the workshop's .venv is not set up: run scripts/setup.sh")
        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder, True)
        ran = subprocess.run(["bash", str(LAUNCHER), "--kernel-only"], stdin=subprocess.DEVNULL, capture_output=True,
                             text=True, env={**os.environ, "JUPYTER_DATA_DIR": folder})
        self.assertEqual(ran.returncode, 0, ran.stdout + ran.stderr)
        spec = json.loads((Path(folder) / "kernels" / launcher_value("KERNEL_NAME") / "kernel.json").read_text())
        self.assertEqual(spec["argv"][:3], [str(python), "-m", "ipykernel_launcher"])
        self.assertEqual(spec["env"], {"PYTHONPATH": str(WORKSHOP / "src")})
        self.assertEqual(spec["display_name"], launcher_value("KERNEL_DISPLAY"))


class TheLaunchersSetup(unittest.TestCase):
    """The launcher in a copy of the workshop's layout in a folder of the test: notebooks/ with a
    copy of the launcher, scripts/setup.sh as a stand-in. The stand-in notes that it ran and then
    does what a test gives it; "the environment" it makes is a link to the workshop's real .venv,
    so the launcher's own checks and its registration run for real. The kernel goes into the
    test's folder, not the user's."""

    def setUp(self):
        self.real = WORKSHOP / ".venv"
        if not (self.real / "bin" / "python").is_file():
            self.skipTest("the workshop's .venv is not set up: run scripts/setup.sh")
        self.folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.folder, True)
        (self.folder / "notebooks").mkdir()
        (self.folder / "scripts").mkdir()
        shutil.copy(LAUNCHER, self.folder / "notebooks")
        self.ran = self.folder / "setup-ran"
        self.makes_the_environment = f'ln -s "{self.real}" "{self.folder / ".venv"}"'
        self.spec = self.folder / "jupyter" / "kernels" / launcher_value("KERNEL_NAME") / "kernel.json"

    def launch(self, setup_does):
        (self.folder / "scripts" / "setup.sh").write_text(f'echo ran >> "{self.ran}"\n{setup_does}\n')
        return subprocess.run(["bash", str(self.folder / "notebooks" / "run_notebooks.sh"), "--kernel-only"],
                              stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              env={**os.environ, "JUPYTER_DATA_DIR": str(self.folder / "jupyter")})

    def test_a_missing_environment_makes_the_launcher_run_the_setup_once_and_then_register(self):
        done = self.launch(self.makes_the_environment)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(self.ran.read_text(), "ran\n")
        self.assertIn("Running scripts/setup.sh", done.stdout)
        # The kernel is the environment of the folder the launcher lies in, with that folder's package.
        spec = json.loads(self.spec.read_text())
        self.assertEqual(spec["argv"][0], str(self.folder / ".venv" / "bin" / "python"))
        self.assertEqual(spec["env"], {"PYTHONPATH": str(self.folder / "src")})

    def test_a_complete_environment_is_left_alone(self):
        os.symlink(self.real, self.folder / ".venv")
        done = self.launch("exit 9")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertFalse(self.ran.exists())
        self.assertNotIn("Running scripts/setup.sh", done.stdout)
        self.assertTrue(self.spec.is_file())

    def test_the_environment_decides_and_not_the_setups_exit_status(self):
        # As the real setup when FastFlowLM is missing: the Python side is set up, the status is 1.
        done = self.launch(self.makes_the_environment + "\nexit 1")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("scripts/setup.sh ended with status 1", done.stderr)
        self.assertTrue(self.spec.is_file())

    def test_a_setup_that_leaves_no_environment_fails_and_registers_nothing(self):
        done = self.launch("exit 0")
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertEqual(self.ran.read_text(), "ran\n")
        self.assertIn("after scripts/setup.sh there is still no Python", done.stderr)
        self.assertFalse(self.spec.exists())


class TheFolderOpenTask(unittest.TestCase):
    def test_opening_the_repository_runs_this_launcher_with_kernel_only_and_nothing_else(self):
        tasks = json.loads(TASKS.read_text(encoding="utf-8"))
        self.assertEqual(tasks["version"], "2.0.0")
        # Another workshop may add a task of its own; this workshop has exactly one, run at the folder's opening.
        mine = [task for task in tasks["tasks"] if "Franka-CaP-X-SAM3" in json.dumps(task)]
        self.assertEqual(len(mine), 1)
        task = mine[0]
        self.assertEqual(task["runOptions"], {"runOn": "folderOpen"})
        self.assertEqual((task["type"], task["command"]), ("shell", "bash"))
        self.assertEqual(task["args"], ["${workspaceFolder}/" + LAUNCHER.relative_to(REPOSITORY).as_posix(),
                                        "--kernel-only"])
        self.assertTrue(LAUNCHER.is_file())


if __name__ == "__main__":
    unittest.main()
