# Franka Panda: CaP-X and GaP as shipped

A baseline. It measures what two published methods for controlling a robot arm
with language models do on this computer exactly as AMD's
[Ryzers](https://github.com/AMDResearch/Ryzers) packages ship them, with every
model running locally and nothing of mine added to either method.

- **CaP-X** (Code-as-Policy): a language model writes a Python program that
  moves the arm. Task here: put the red cube on the green cube.
  Ryzers package `packages/robotics/capx`.
- **GaP** (Graph-as-Policy): language models write a graph of skills that is
  then run. GaP ships no cube stacking task, so it runs its own shipped tasks.
  Ryzers package `packages/robotics/gap`.

Both drive a simulated Franka Panda arm, which is why this is not part of the
`so101-smolvla` workshop.

Since 5 December 2026 the workshop also measures why CaP-X's cube stacking
fails here and repairs it, one cause at a time. Those runs leave the
baseline's rules; which ones, and how, is said under
[Rules of the baseline](#rules-of-the-baseline). With the four repairs in
place, programs written by GPT-OSS-20B on this computer stacked the cube in
10 of 10 trials twice; with CaP-X as shipped they stacked 1 and 2 of 10 (see
[Results in short](#results-in-short)).

The results are in [RESULTS.md](RESULTS.md). What the two methods' papers and
documents say beside them, and what GaP can add on a Franka arm, is in
[RESEARCH.md](RESEARCH.md). Examples of CaP-X programs, written by a human and
written by a language model, are in [PROGRAM_EXAMPLES.md](PROGRAM_EXAMPLES.md).

## The CaP-X robot stack

How a sentence becomes a motion of the arm in CaP-X's cube stacking task, as
read in CaP-X's code at commit `53e9966`. Everything in the diagram runs in
one container on this computer.

```mermaid
flowchart TD
    PROMPT["Prompt<br/>goal and key rules from CaP-X's task file,<br/>then the descriptions of the six functions"]
    HUMAN["Human<br/>CaP-X's reference program in the task file"]
    LLM["Language model<br/>GPT-OSS-20B on llama.cpp, port 11434"]
    PROGRAM["Python program"]
    EXEC["CaP-X runs the program<br/>with the six functions in scope"]

    PROMPT --> LLM
    LLM --> PROGRAM
    HUMAN --> PROGRAM
    PROGRAM --> EXEC
    EXEC -.->|"settings with several turns:<br/>printed output and errors go back"| LLM

    subgraph API["CaP-X's function set FrankaControlApi"]
        POSE["get_object_pose"]
        GRASP["sample_grasp_pose"]
        GOTO["goto_pose"]
        GRIP["open_gripper, close_gripper"]
        HOME["home_pose"]
    end
    EXEC --> API

    SAM["SAM 3 server, port 8114<br/>mask of the named object"]
    BOX["CaP-X: depth points under the mask,<br/>outlying points dropped, box fitted with open3d<br/>gives the object's center and side lengths"]
    CGN["Contact-GraspNet server, port 8115<br/>grasp candidates, the best one is taken"]
    IK["PyRoKI server, port 8116<br/>inverse kinematics: gripper pose to seven joint angles"]

    POSE --> SAM
    GRASP --> SAM
    SAM -->|"for get_object_pose"| BOX
    SAM -->|"for sample_grasp_pose"| CGN
    GOTO --> IK

    subgraph SIM["Simulator: robosuite's task Stack on MuJoCo, Franka Panda arm"]
        CTRL["Arm: joint position controller<br/>Gripper: open or close command"]
        CAM["Camera robot0_robotview<br/>512 x 512 colour and depth picture"]
        CHECK["robosuite's success check and reward"]
    end

    IK -->|"seven joint angles"| CTRL
    HOME -->|"seven fixed joint angles"| CTRL
    GRIP --> CTRL
    CAM --> POSE
    CAM --> GRASP
    CHECK --> RESULT["CaP-X's result for the trial:<br/>task completed, reward, video"]

    classDef repaired stroke-width:4px
    class PROMPT,BOX,CGN,GOTO repaired
```

Where each part is in CaP-X's code:

- **Prompt:** the task's text (`capx/envs/tasks/franka/franka_pick_place.py:3-16`)
  followed by each function's signature and description
  (`capx/envs/tasks/base.py:139-151`). A settings file may replace the task's
  text (`base.py:106-110`).
- **Who writes the program:** a language model behind an OpenAI-style address
  (`--model`, `--server-url`), or nobody: with `--use-oracle-code True` CaP-X
  runs the human-written program of the task file (`capx/envs/trial.py:721-722`).
- **Running it:** Python's `exec` inside CaP-X's own process, with the
  functions put into the program's namespace (`base.py:153-185`).
- **The three servers:** started from the settings file
  (`env_configs/cube_stack/franka_robosuite_cube_stack.yaml:13-27`).
- **The functions:** `capx/integrations/franka/control.py`:
  `get_object_pose` `:139-277`, `sample_grasp_pose` `:279-415`, `goto_pose`
  `:417-501`, `home_pose` `:503-526`.
- **Moving the arm:** there is no motion planner. `goto_pose` asks the
  inverse-kinematics server once per target (`control.py:450-458` and
  `:477-485`; a loop that would ask again stands there commented out) and
  hands the seven joint angles to the simulator's joint position controller,
  which is stepped until the joints are together within 0.02 rad of them or
  100 steps have passed (`capx/envs/simulators/robosuite_base.py:174-208`).
  As shipped, that one answer was 1 to 58 mm beside the target for 15 of 60
  targets in ten trials ([RESULTS.md](RESULTS.md), "Why the hand misses a
  point").
- **Simulator and verdict:** robosuite's `Stack`
  (`capx/envs/simulators/robosuite_cubes.py:87-100`); "task completed" is
  robosuite's own success check (`:195-197`).

The baseline runs of this README use this stack unchanged. The repair runs of
6 December 2026 (see [RESULTS.md](RESULTS.md)) change the four parts drawn
with a thick border. Three are replaced with nothing of CaP-X edited: one key
rule is added to the prompt; the cube's center and sides come from a box
along the robot base's axes instead of the open3d box; and the grasp is
straight down at that box's center instead of Contact-GraspNet's. The fourth
is a change to CaP-X's own `goto_pose`, applied only inside a run's
container: it asks the inverse-kinematics server again until the answer no
longer changes, and gives it the arm's joints when there is no earlier
answer.

## What the Ryzen AI APU does here

An APU (accelerated processing unit) is one chip that holds the processor and
the graphics processor. This workshop runs on an AMD Ryzen AI Max+ PRO 395 with
its built-in Radeon 8060S graphics and 94 GiB of memory. There is no separate
graphics card and no NVIDIA card in the computer.

Every figure below was measured in this workshop on 4 December 2026. How often
the cube ends up stacked is a property of the two methods, not of the chip, and
is in [RESULTS.md](RESULTS.md).

- **GPT-OSS-20B runs locally and writes the robot programs.** The model
  (`ggml-org/gpt-oss-20b-GGUF`, a 12 GB file) is served by llama.cpp with all
  layers on the Radeon (`--n-gpu-layers 999`, the Ryzers README's own command).
  Started from the Hugging Face cache, the server was ready for requests
  5.0 seconds after its start. It wrote the ten programs of one run at 36 to 57 tokens per
  second, one program of 823 to 1,871 tokens in 16 to 36 seconds, and read the
  first 842-token prompt at 618 tokens per second. Those speeds were reached
  while SAM 3 and the grasp network were loaded on the same graphics processor.
- **The whole method runs on the one chip, at the same time.** In one
  container: the language model, the models that find the cubes (SAM 3, or
  OWLv2 with SAM 2), the grasp network (Contact-GraspNet), the arm's inverse
  kinematics (PyRoKI, on the processor cores) and the simulator with its
  rendered camera pictures. Nothing is swapped in and out between steps.
- **The memory is large enough to hold all of it, because processor and
  graphics share it.** During a run with GPT-OSS-20B and SAM 3, the graphics
  driver reported 34.7 GiB of shared memory in use (its limit here is
  47.0 GiB); with nothing running it reported 1.9 GiB.
- **No hosted service, no key, no fee per request.** The Ryzers READMEs name
  OpenRouter, a hosted service, as their recommended setup. Here no request
  leaves the computer: pictures, prompts and programs stay local, and a run
  costs nothing per token.
- **Standard software, unchanged.** The image is AMD's ROCm build of PyTorch
  (`rocm/pytorch:rocm7.14_ubuntu24.04_py3.12_pytorch_release_2.12.0`); PyTorch
  addresses the Radeon as its `cuda` device, so CaP-X's own code runs as
  written. llama.cpp is built by the Ryzers recipe with its Vulkan and its ROCm
  backend for this graphics processor (`gfx1151`). One command builds the
  image (`ryzers build capx llamacpp`).
- **Fast enough to iterate.** Ten trials in which GPT-OSS-20B writes a new
  program each time took 247 to 717 seconds per setup, by CaP-X's own count.
- **A small local model answers GaP's picture questions as well as the hosted
  one, and sooner.** Gemma 4 E4B (`ggml-org/gemma-4-E4B-it-GGUF:Q4_0`) on the
  Radeon answered one picture question in a median of about 7.5 seconds, while
  SAM 3 and Grounding DINO ran on the same graphics processor. With it GaP's
  two shipped graphs succeeded in 15 of 15 runs. The same graphs with Gemini
  3.1 Flash-Lite from Google's free tier succeeded whenever Google answered,
  but took 1.5 times as long per grocery run (1,910 against 1,243 seconds),
  because Google refused or left unanswered 130 tries in two runs.

Not measured here: power draw, and which of llama.cpp's two backends served the
requests (its log does not say at the default level). The NPU (the chip's
neural processing unit) plays no part in these figures.

## Rules of the baseline

- Every command comes from the Ryzers README of the package, or from the
  method's own documentation at the commit Ryzers pins.
- No file of CaP-X, GaP or Ryzers is edited. No program, prompt, graph or grasp
  logic is added.
- A failure is reported as it is. Nothing is retried, tuned or worked around.
- Every model runs on this computer and is stored in the Hugging Face cache
  `~/.cache/huggingface/hub`. No hosted service is used.

Two things differ from the READMEs in every run:

1. The base image carries the company's certificates
   ([scripts/ryzers_base_with_company_certificates.Dockerfile](scripts/ryzers_base_with_company_certificates.Dockerfile),
   handed to Ryzers with its option `--init_image`), because this network
   re-signs https downloads.
2. A model server on this computer stands where the READMEs name OpenRouter, a
   hosted service. For CaP-X this is the README's own section "Local LLM:
   llama.cpp". For GaP it is GaP's documented settings `GAP_VLM_BASE_URL` and
   `GAP_VLM_MODEL` for the picture questions and `endpoint:` for the graph
   writer.

One comparison leaves the rules, on the user's order: GaP's two shipped graphs
were also run with Gemini as the picture model. Three things differ there:

3. A hosted model is used: `gemini-3.1-flash-lite` at Google's own address
   with a key of Google's free tier, not OpenRouter as in the README.
4. The model's name is set, because Google lists GaP's default name
   `gemini-3.1-flash-lite-preview` as shut down
   ([Ryzers issue 110](https://github.com/AMDResearch/Ryzers/issues/110)).
5. A relay of this workshop sends a picture request again when Google refuses
   it or does not answer. GaP itself is not edited.

The CaP-X runs made since the evening of 4 December 2026 leave the rules too,
on the user's order. [RESULTS.md](RESULTS.md) marks each of them, and none
changes a figure of the baseline tables:

6. CaP-X's settings with several turns and picture comparison were run with
   `gemini-3.1-flash-lite` on Google's free tier as the program writer,
   through the same relay; the picture comparison was answered by Gemma 4
   E4B on this computer.
7. Things of this workshop are added to CaP-X's runs: lines that measure, a
   cube position and a grasp under CaP-X's own function names, and one rule
   in the prompt. They reach CaP-X through a settings file written when a
   run starts and through a module of this workshop that the settings file
   names; no file of CaP-X is edited for them.
8. One file of CaP-X is changed for the runs with the solver repair
   (`issues/capx-goto-pose-repeat-solver.patch`). The change is applied
   inside the run's container, which Ryzers removes after the run. The image
   stays as built, and every run first checks that.

## Requirements against this computer

Checked on 4 December 2026.

| The Ryzers READMEs ask for | This computer | Runs here |
|---|---|---|
| AMD Ryzen AI hardware; the models run on ROCm PyTorch on the AMD graphics processor | AMD Ryzen AI Max+ PRO 395 with Radeon 8060S; no NVIDIA card | Yes |
| Docker | Docker 29.1.3 on Ubuntu 24.04.5, kernel 7.0.0-38 | Yes |
| Room for the images | `ryzerdocker:latest` 89.2 GB and `gap:latest` 84.9 GB; 2.3 TB free | Yes |
| Approved access to `facebook/sam3` and a Hugging Face token | SAM 3 is already in the Hugging Face cache; no token is set while a run is made | Yes |
| An OpenRouter key (CaP-X "Recommended Setup"; GaP for picture questions and graph writing) | None | Replaced by local model servers, see the rules above |
| GPT-OSS-20B, about 12 GB (CaP-X "Local LLM: llama.cpp") | In the Hugging Face cache; 94 GiB of memory shared by processor and graphics | Yes |

## Results in short

All details, logs and counting rules are in [RESULTS.md](RESULTS.md).

CaP-X as shipped, red cube on green cube, 10 trials per setup, 4 December
2026:

| Who writes the program | What finds the cubes | Stacked |
|---|---|---|
| CaP-X's human-written reference program | The simulator's own values | 10 of 10 |
| CaP-X's human-written reference program | SAM 3 | 8 of 10 |
| CaP-X's human-written reference program | OWLv2 and SAM 2 | 5 of 10 |
| GPT-OSS-20B, local | The simulator's own values | 9 of 10 |
| GPT-OSS-20B, local | SAM 3 | 2 of 10 |
| GPT-OSS-20B, local | OWLv2 and SAM 2 | 1 of 10 |
| GPT-OSS-20B, local | SAM 3, several turns | 2 of 10 |
| GPT-OSS-20B, local | SAM 3, function set `FrankaControlApiReduced` | 5 of 10 |
| GPT-OSS-20B, local | SAM 3, function set `FrankaControlApiReducedExampleless` | 1 of 10 |

Published beside it: the CaP-X paper
([arXiv 2603.22435](https://arxiv.org/abs/2603.22435), simulation, 100 trials
per figure). Its Table 4 gives for Cube Stack 73 % for the human expert's
program, 4 % for Qwen 2.5 Coder 7B and 44 % for that model after the paper's
own training. Its Figure 17 (page 27) gives GPT-OSS-20B 83 % with the
simulator's values and 29 % with the cubes found by perception models, and
the human program 98 % and 73 %. Ten trials are few: 9 and 2 of 10 here do
not contradict 83 and 29 of 100 there, nor do 8 of 10 and 73 of 100.

With this workshop's repairs (6 December 2026), beside the same setups
without them (3 to 5 December). SAM 3 finds the cubes in every row; each cell
lists every ten-trial run of that kind (the single trials run first to time
each kind are in [RESULTS.md](RESULTS.md)):

| Who writes the program | Repairs in place | Stacked |
|---|---|---|
| CaP-X's reference program | None (four of the six runs with this workshop's measuring lines at the end) | 4, 5, 5, 6, 8 and 9 of 10 |
| CaP-X's reference program | Cube position | 5, 6 and 6 of 10 |
| CaP-X's reference program | Cube position, grasp | 10 of 10, three times |
| CaP-X's reference program | Cube position, grasp, solver question | 10 of 10 |
| GPT-OSS-20B, local | None | 1 and 2 of 10 |
| GPT-OSS-20B, local | Cube position, grasp | 6 and 3 of 10 |
| GPT-OSS-20B, local | Cube position, grasp, prompt rule | 9 and 10 of 10 |
| GPT-OSS-20B, local | Cube position, grasp, prompt rule, solver question | 10 and 10 of 10 |

- **Cube position:** the center and sides of a box along the robot base's
  axes around the depth points under SAM 3's mask, in place of the box that
  CaP-X lets open3d fit. The fitted box's center was 7 to 17 mm from the
  cube's center and moved by millimeters when the points were moved by
  0.001 mm; the box along the base's axes was within 1.5 mm in each
  direction, the same every time.
- **Grasp:** straight down at that center, with the hand turned so that the
  fingers close on two opposite faces, in place of the grasp CaP-X takes
  from Contact-GraspNet.
- **Prompt rule:** "After releasing the cube, retract the gripper straight up
  (at least +0.1m in Z) before any other motion." CaP-X's reference program
  does this; its prompt never says so. Filed as
  [CaP-X issue 40](https://github.com/capgym/cap-x/issues/40).
- **Solver question:** the change to `goto_pose` described under the diagram.
  With it the solver's answer put the hand on the target for 122 of 122
  targets, against 45 of 60 before. Ten trials cannot show a gain in stacked
  trials against 9 and 10 of 10, and none is claimed. Filed as
  [CaP-X issue 41](https://github.com/capgym/cap-x/issues/41).

GaP, its two shipped graphs:

| Graph | Picture model | Succeeded |
|---|---|---|
| Soup can into the basket | Gemma 4 E4B, local | 10 of 10 |
| Grocery packing | Gemma 4 E4B, local | 5 of 5 |
| Soup can into the basket | Gemini 3.1 Flash-Lite, Google free tier | 9 of 10, twice |
| Grocery packing | Gemini 3.1 Flash-Lite, Google free tier | 2 of 2 |

The ten soup-can runs are not ten independent trials: GaP starts every run from
the same scene and replays the picture model's answers from the first run that
got them. Both failed Gemini runs ended because Google did not answer.

GaP, writing a new graph: Gemma 4 E4B was asked to write a graph for LIBERO's
task "stack the middle black bowl on the back black bowl". GaP rejected all
three graphs it wrote, so no generated graph was run.

Published beside it: GaP's README and documentation at the pinned commit give
no success percentage for these graphs. Its own bar for claiming one is
`gap benchmark --gate` with a pooled success rate of at least 0.90
(`docs/source/benchmarks/benchmarking.md:136`).

## What is in this folder

- `scripts/capx_stack_cubes_in_ryzers.sh`: one CaP-X cube stacking run of 10
  trials inside the Ryzers image. It takes the name of one of CaP-X's shipped
  settings files and holds only the README's commands.
- `scripts/gap_model_server_in_ryzers.sh`: the local model server for GaP,
  llama.cpp's `llama-server` from the CaP-X image.
- `scripts/gap_shipped_graph_in_ryzers.sh`: runs one of GaP's shipped graphs a
  number of times inside the GaP image, with the local picture model or with
  Google's.
- `scripts/gap_graph_with_google_pictures.sh`: starts the script above with
  the key from `~/.config/gemini/key`.
- `scripts/picture_request_relay.py` and `tests/test_picture_request_relay.py`:
  the relay of the Gemini comparison and its tests.
- `scripts/gap_generate_graph_in_ryzers.sh`: has the local model write a graph
  with `gap generate` and validates it.
- `scripts/ryzers_base_with_company_certificates.Dockerfile`: the base image.
- `scripts/capx_cubes_gemini_writer_gemma_pictures.sh` (on the computer) and
  `scripts/capx_cubes_gemini_writer_in_ryzers.sh` (in the container): the
  CaP-X runs since the evening of 4 December, one to ten trials of a named
  kind with a time limit. Despite their names they also start the kinds of
  run that ask no hosted model. `scripts/capx_run_watch.py` prints
  progress lines for each trial and stops a run in which nothing is written
  any more; `scripts/capx_stall_snapshot.py` records the container's processes
  when CaP-X has finished.
- `scripts/capx_stack_check_config.py`: writes the settings file for each
  kind of run from CaP-X's own settings file.
- `scripts/capx_franka_api_with_fixes.py`: this workshop's cube position and
  straight-down grasp under CaP-X's function names, and the lines printed
  after every motion and every question to the solver.
- `scripts/capx_truth_report.py`, `capx_call_report.py`,
  `capx_solver_report.py`, `capx_sam3_probe_report.py` and
  `capx_sam3_box_sensitivity.py`: read a run's log or saved records and
  print the tables that [RESULTS.md](RESULTS.md) quotes.
- `scripts/capx_solver_patch_in_ryzers.sh`: checks that CaP-X's `goto_pose`
  in the image is as released and applies the solver patch inside a
  container. `scripts/capx_solver_patch_check.sh` and
  `capx_patched_goto_pose_check.py`: eight tests of the patched function in
  the image. `scripts/capx_solver_start_check.py`: asks CaP-X's solver alone
  for 490 targets, without a simulator.
- `tests/`: the unit tests of all of these (198 tests).
- `runs/` (not in git): the log, record and reports of every run since the
  evening of 4 December.
- `issues/`: reports to the methods' own repositories, each with the proposed
  change as a patch file; each file says at its top whether it was filed. So
  far: `capx-task-prompt-retract-after-release.md` and `.patch`, the one key
  rule of 6 December as a change to CaP-X's own task file, filed as
  [CaP-X issue 40](https://github.com/capgym/cap-x/issues/40);
  `tests/test_capx_prompt_patch.py` fails when the patch and the rule the
  runs sent differ. And `capx-goto-pose-repeat-solver.md` and `.patch`, the
  change to `goto_pose`, filed as
  [CaP-X issue 41](https://github.com/capgym/cap-x/issues/41).
- `third_party/Ryzers` (not in git): the Ryzers clone, with the results under
  `packages/robotics/capx/outputs` and `packages/robotics/gap/outputs`.
- `.venv-ryzers` (not in git): the Python environment with the `ryzers`
  command.

## Running one CaP-X setup

```bash
cd third_party/Ryzers
cp ../../scripts/capx_stack_cubes_in_ryzers.sh llamacpp_cache/
../../.venv-ryzers/bin/ryzers run --name ryzerdocker \
  "bash /root/.cache/capx_stack_cubes_in_ryzers.sh franka_robosuite_cube_stack_sam2.yaml"
```

Add the word `reference` to run CaP-X's own human-written program instead of
one written by the language model.

## Running CaP-X with the repairs

From this folder, in a terminal (the container needs one). Ten trials in
which GPT-OSS-20B writes the programs, with the cube position, the grasp, the
prompt rule and the solver repair; 918 is the time limit in seconds:

```bash
bash scripts/capx_cubes_gemini_writer_gemma_pictures.sh 10 918 gpt-oss-fixes solver-patch
```

Without the word `solver-patch` CaP-X's `goto_pose` stays as released. The
two runs of 6 December took 445 and 389 seconds. The run's log, record and
progress lines are written to `runs/<name of the run>/`; no hosted service is
asked. The reports for a run:

```bash
python3 scripts/capx_call_report.py runs/<name of the run>/container.log
python3 scripts/capx_solver_report.py runs/<name of the run>/container.log
```

## Running GaP

The picture model's server, in one terminal (it stays in the foreground):

```bash
cd third_party/Ryzers
cp ../../scripts/gap_model_server_in_ryzers.sh llamacpp_cache/
../../.venv-ryzers/bin/ryzers run --name ryzerdocker \
  "bash /root/.cache/gap_model_server_in_ryzers.sh ggml-org/gemma-4-E4B-it-GGUF:Q4_0 8192 1"
```

A shipped graph, in a second terminal (`quickstart` is the soup can, `grocery`
the grocery packing; the number is how many runs):

```bash
cd third_party/Ryzers
cp ../../scripts/gap_*.sh ../../scripts/picture_request_relay.py packages/robotics/gap/outputs/
../../.venv-ryzers/bin/ryzers run --name gap \
  "bash /ryzers/graph-as-policy/outputs/gap_shipped_graph_in_ryzers.sh local quickstart 10"
```

Measured durations: the soup-can graph takes about 5.5 minutes for the first
run and 35 seconds for each later one; one grocery run takes 17 to 21 minutes.

Writing a graph needs the server with four slots (replace `8192 1` by
`262144 4`), then:

```bash
../../.venv-ryzers/bin/ryzers run --name gap \
  "bash /ryzers/graph-as-policy/outputs/gap_generate_graph_in_ryzers.sh bowl_stack stack the middle black bowl on the back black bowl"
```

It took 18 minutes here and ended without a valid graph.

## Tests

The workshop's unit tests (198 tests, about 16 seconds here; no container and
no model is started):

```bash
python3 -m unittest discover -s tests -v
```
