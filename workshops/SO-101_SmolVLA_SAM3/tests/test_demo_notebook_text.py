"""The words of notebooks/pick_place_demo.ipynb that other files depend on. No model and no kernel.

- Every mention of the README is a link by web address to a section the README has; the flow diagram is one of
  them, a section of its own ("Flow diagram") whose heading stands directly above the diagram. A web address,
  because in an editor a relative link opens the README as text, where the diagram is not drawn. Which
  repository and branch the address names is not held here: it changes when the branch is merged.
- Its sections are numbered 1, 2, 3 in a row: tests/test_demo_notebook.py finds the cells by those numbers.
- It has one table. The stages in full and the compute placement are the README's tables; until 2026-12-01 the
  notebook repeated both.
- The stages of that table are the README's, by number and name, and the README's flow diagram numbers one box
  for each. The README's table is where a stage is named; the notebook and the diagram follow it.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

WORKSHOP = Path(__file__).resolve().parents[1]
NOTEBOOK = WORKSHOP / "notebooks" / "pick_place_demo.ipynb"
README = WORKSHOP / "README.md"
DIAGRAM_SECTION = "### Flow diagram"  # GitHub names its link target flow-diagram


def _markdown() -> list[str]:
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    return ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "markdown"]


def _targets(readme: str) -> set:
    """What a link into the README can name: the README's own anchors, and its headings as GitHub
    names them (lower case, punctuation dropped, a hyphen for every space)."""
    prose = re.sub(r"```.*?```", "", readme, flags=re.DOTALL)  # a "#" line inside a code block is no heading
    names = set(re.findall(r'<a id="([^"]+)"></a>', prose))
    for heading in re.findall(r"^#{1,6} (.+)$", prose, flags=re.MULTILINE):
        names.add(re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-"))
    return names


def test_every_mention_of_the_readme_is_a_link_to_a_place_the_readme_has_the_flow_diagram_among_them():
    text = "\n".join(_markdown())
    links = re.findall(r"\]\(([^)\s]+)\)", text)
    assert links and all(link.startswith("https://github.com/") for link in links), links
    assert "../README.md" not in text  # the README is linked, not named as a path
    readme = README.read_text(encoding="utf-8")
    targets = _targets(readme)
    named = []
    for link in links:
        address, _, name = link.partition("#")
        assert address.endswith("/workshops/SO-101_SmolVLA_SAM3/README.md"), link
        assert name in targets, f"{link}: the README has no such place"
        named.append(name)
    assert {"flow-diagram", "why-sam-3-is-needed", "compute-placement", "live-demo",
            "use-case-pick-the-cube-the-user-names-and-place-it-in-the-bin"} <= set(named), named

    # The flow diagram is a section of its own: its heading stands directly above the diagram, and the
    # places the notebook links to are sections by name, not anchors nobody sees.
    assert readme.count(DIAGRAM_SECTION + "\n") == 1
    what_follows = readme.split(DIAGRAM_SECTION + "\n", 1)[1].lstrip()
    assert what_follows.startswith("```mermaid\nflowchart"), what_follows[:80]
    assert "<a id=" not in readme
    assert "### Why SAM 3 is needed\n" in readme


def test_the_sections_are_numbered_in_a_row_and_the_notebook_has_one_table():
    markdown = _markdown()
    numbers = [number for cell in markdown for number in re.findall(r"^## (\d+)\. ", cell, flags=re.MULTILINE)]
    assert numbers == ["1", "2", "3"], numbers
    # A Markdown table has one line of dashes between bars under its header.
    tables = [line for cell in markdown for line in cell.splitlines() if re.fullmatch(r"\|(-+\|)+", line.replace(" ", ""))]
    assert len(tables) == 1, tables
    header = markdown[0].splitlines()[markdown[0].splitlines().index(tables[0]) - 1]
    assert header == "| Stage | Model or program | Runs on |", header


def _stages(text: str) -> list[str]:
    """The first cell of every table row that begins with a stage's number: "1. Listen to the environment", ..."""
    return re.findall(r"^\| (\d+\. [^|]+?) \|", text, flags=re.MULTILINE)


def test_the_notebooks_stages_are_the_readmes_and_the_flow_diagram_has_a_box_for_each():
    readme = README.read_text(encoding="utf-8")
    stages = _stages(readme.split("\n### Automated testing", 1)[0])  # the stage table of the section "Use case"
    assert [stage.split(".")[0] for stage in stages] == [str(number) for number in range(1, len(stages) + 1)], stages
    assert len(stages) == 6 and stages[0] == "1. Listen to the environment", stages
    assert stages[1] == "2. Understand the command", stages
    assert _stages(_markdown()[0]) == stages
    # In the notebook's table the column "Runs on" names the runtime in brackets after the processor.
    listen = next(line for line in _markdown()[0].splitlines() if line.startswith("| 1. "))
    assert listen.endswith("| CPU (ONNX Runtime) |") and "VAD (voice activity detection)" in listen, listen
    diagram = readme.split("```mermaid", 1)[1].split("```", 1)[0]
    assert re.findall(r"<b>(\d+)\. ", diagram) == [str(number) for number in range(1, len(stages) + 1)], diagram
