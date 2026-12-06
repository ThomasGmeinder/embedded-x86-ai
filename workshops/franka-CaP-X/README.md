# Franka Panda cube stacking with CaP-X

A simulated Franka Panda arm puts a red cube on a green cube. The program
that moves the arm is written by a language model, with CaP-X
(Code-as-Policy) as AMD's [Ryzers](https://github.com/AMDResearch/Ryzers)
package ships it and four repairs that this workshop measured one by one.
Every model runs on one AMD Ryzen AI Max+ PRO 395 chip; no hosted service is
asked.

## Models evaluated

What works and what does not, in short. Every count is in
[RESULTS.md](RESULTS.md); what the methods' papers say beside it is in
[RESEARCH.md](RESEARCH.md).

- **GPT-OSS-20B writes the robot program, on this computer.** With CaP-X as
  shipped its programs stacked the cube in 1 and 2 of 10 trials. With the
  four repairs they stacked it in 10 of 10, twice
  ([the four repairs in short](RESULTS.md#repairs)).
- **SAM 3 (Segment Anything Model 3) finds the cubes, and finds them
  right.** Its mask lay on the cube and was the same, pixel for pixel, for
  the same picture. The wrong cube position came from the step after it
  ([the measurement](RESULTS.md#cause-box-fit)).
- **Contact-GraspNet, CaP-X's grasp planner, does not fit this task.** Its
  grasps were off the cube's center and tilted; the reference program lost
  most of its failed trials there. For the cubes a straight-down grasp takes
  its place ([the measurement](RESULTS.md#repair-grasp)).
- **OWLv2 with SAM 2**, the other way CaP-X ships to find the cubes, was
  measured as shipped only (1 and 3 of 10 with GPT-OSS-20B) and not repaired.
- **A picture model as the judge of the stacking.** CaP-X's settings with
  several turns and a picture comparison (Gemini 3.1 Flash-Lite writing the
  programs, Gemma 4 E4B on this computer comparing the pictures) stacked 3
  of 10: the picture model's verdict could not decide when the stacking was
  finished. With a measured position check as the judge: 9 of 10
  (`RESEARCH.md`, [Finding 6](RESEARCH.md#finding-6)).
- **No VLA (vision-language-action model) is run here.** The arm is moved by
  the written program, SAM 3 and a joint solver. VLAs appear only as
  published figures (`RESEARCH.md`, [Finding 4](RESEARCH.md#finding-4)).
- **GaP (Graph-as-Policy)**, the second method Ryzers ships for this arm, was
  measured as shipped: its two shipped graphs succeeded in 15 of 15 runs with
  a local picture model; writing a new graph with a small local model failed
  ([Other measured setups](#other-measured-setups)).

## Use case: put the red cube on the green cube

Two cubes lie on a table in front of the arm, a red one of 40 mm and a green
one of 50 mm, at other places in every trial. CaP-X gives the language model
the task in words ("Pick up the red cube and gently stack it on top of the
green cube, then release it") and the descriptions of six functions. The
model writes one Python program. CaP-X runs it: the program finds the cubes
through the camera, grasps the red cube, carries it and sets it down. The
simulator's own check says whether the cube is stacked.

### Why the four repairs are needed

With CaP-X as shipped, the programs GPT-OSS-20B wrote stacked the cube in 1
and 2 of 10 trials, and CaP-X's own human-written reference program in 4 to 9
of 10. Four things in CaP-X lost the trials. Each was measured on its own
before it was repaired (`RESEARCH.md`, [Finding 7](RESEARCH.md#finding-7)):

1. **The cube's position.** CaP-X lets open3d fit a box around the depth
   points under SAM 3's mask. The fitted box's center lay 7 to 17 mm from the
   cube's center and changed when the points were moved by 0.001 mm. A box
   along the axes of the robot's base around the same points is within 1.5 mm
   in each direction, the same every time.
2. **The grasp.** CaP-X's grasp planner gave grasps 2 to 35 mm off the cube's
   center, tilted 6 to 66 degrees. The repair grasps straight down at the
   measured center, with the fingers closing on two opposite faces.
3. **One rule in the prompt.** Nothing in CaP-X's prompt says what to do
   after the cube is released. The written programs sent the arm to its home
   pose at once, which knocked the cube off again. One added rule tells the
   writer to move the gripper straight up first
   ([CaP-X issue 40](https://github.com/capgym/cap-x/issues/40)).
4. **The question to the joint solver.** CaP-X asks its inverse-kinematics
   solver (the program that turns a point for the hand into angles for the
   arm's seven joints) once per point. One answer could leave the hand up to
   58 mm beside the point. The repair asks again until the answer no longer
   changes ([CaP-X issue 41](https://github.com/capgym/cap-x/issues/41)).

What was wrong, what each repair does, where its code is and what it gained
is in one place: `RESULTS.md`, [The four repairs in short](RESULTS.md#repairs).
Repairs 1 to 3 edit no file of CaP-X; repair 4 is one patch to one file of
CaP-X, applied only inside a run's container.

### Flow diagram

```mermaid
flowchart TD
  TASK(["📝 Task in words:<br/>'Pick up the red cube and<br/>gently stack it on top of<br/>the green cube'"]):::input
  CAM(["📷 Camera:<br/>colour and depth<br/>picture, 512 x 512"]):::input
  P["<b>1. Prompt</b><br/>CaP-X's task text and<br/>six function descriptions<br/>🔧 one key rule added"]:::repaired
  L["<b>2. Writing<br/>the program</b><br/>GPT-OSS-20B,<br/>llama.cpp"]:::model
  PY["one Python program<br/>per trial"]
  X["<b>3. Running<br/>the program</b><br/>CaP-X, with the six<br/>functions in scope"]:::program
  S["<b>4. Finding<br/>the cube</b><br/>SAM 3"]:::model
  MK["mask of the cube<br/>and the depth points<br/>under it"]
  B["<b>5. Cube position</b><br/>🔧 box along the<br/>robot base's axes"]:::repaired
  C["center and<br/>side lengths"]
  G["<b>6. Grasp</b><br/>🔧 straight down<br/>at the center"]:::repaired
  T["points for the hand:<br/>grasp, lift, place,<br/>move up"]
  K["<b>7. Joint angles</b><br/>PyRoKI solver<br/>🔧 asked until the<br/>answer settles"]:::repaired
  J["seven joint angles<br/>per point"]
  M["<b>8. Moving<br/>and judging</b><br/>robosuite on MuJoCo,<br/>Franka Panda arm"]:::program
  OUT(["🦾 Arm: red cube<br/>on the green cube"]):::input
  TASK --> P --> L --> PY --> X
  X --> S
  CAM --> S
  S --> MK --> B --> C --> G --> T
  C --> T
  T --> K --> J --> M --> OUT
  classDef model fill:#efdcff,stroke:#7b3fa0,stroke-width:2px,color:#000
  classDef program fill:#dff0df,stroke:#3b7a3b,stroke-width:2px,color:#000
  classDef repaired fill:#dff0df,stroke:#3b7a3b,stroke-width:6px,color:#000
  classDef input fill:#fffbe6,stroke:#8a7a2a,color:#000
```

Purple boxes are the stages an AI model runs (two models: GPT-OSS-20B and
SAM 3), green boxes the stages that are programs, yellow rounded boxes the
inputs and the output; the plain boxes are what passes between them. A thick
border and a wrench mark the four stages this workshop repaired. The numbers
are the stages of the table below. The written program of stage 3 is what
calls stages 4 to 8, and it works out the points for the hand from the cube
positions and the grasp.

| Stage | Input | What happens | Model or program |
|---|---|---|---|
| 1. Prompt | CaP-X's task text | The prompt is the task's goal and six "Key rules", followed by the signature and description of each of the six functions. This workshop adds a seventh rule through the settings file's `prompt`, the place CaP-X provides for it: "After releasing the cube, retract the gripper straight up (at least +0.1m in Z) before any other motion." | CaP-X, `capx/envs/tasks/franka/franka_pick_place.py:3-16` and `capx/envs/tasks/base.py:139-151`; the rule is `RETRACT_RULE` in `scripts/capx_stack_check_config.py` |
| 2. Write the program | The prompt, 870 tokens | The model writes one Python program per trial (906 to 1,967 tokens in the run shown below). There is no second try: the first program is the one that runs. | GPT-OSS-20B (`ggml-org/gpt-oss-20b-GGUF`), served by llama.cpp's `llama-server` inside the container |
| 3. Run the program | The Python program | CaP-X runs it with Python's `exec` in its own process, with six functions in scope: `get_object_pose`, `sample_grasp_pose`, `goto_pose`, `open_gripper`, `close_gripper`, `home_pose`. | CaP-X, `capx/envs/tasks/base.py:153-185` |
| 4. Find the cube | The camera's colour picture, renewed, and the cube's name ("red cube") | SAM 3 returns masks for the name; the one with the highest score is kept, as in CaP-X. | SAM 3, in CaP-X's SAM 3 server (`capx/serving/launch_sam3_server.py`) |
| 5. Cube position | The mask and the depth picture | The depth points under the mask are taken and outlying points dropped, as CaP-X does. Then the box along the axes of the robot's base around them gives the cube's center and its three side lengths. | `base_box_object_pose` in `scripts/capx_stack_check_config.py`, given to the program as `get_object_pose` by `scripts/capx_franka_api_with_fixes.py` |
| 6. Grasp | The cube's points and center | The grasp point is that center with the gripper pointing straight down. The hand is turned about the vertical so that the two fingers close on two opposite faces of the cube. | `top_grasp_pose` in `scripts/capx_stack_check_config.py`, given to the program as `sample_grasp_pose` |
| 7. Joint angles | A point for the hand, from `goto_pose` | CaP-X's `goto_pose` asks the solver for the point above (0.1 m higher) and for the point itself. With the repair it asks up to 15 times, each time from the last answer, until the answer no longer changes, and gives the solver the arm's own joints when there is no earlier answer. | PyRoKI, in CaP-X's solver server; CaP-X's `capx/integrations/franka/control.py` with `issues/capx-goto-pose-repeat-solver.patch` |
| 8. Move and judge | Seven joint angles, or an open or close command for the gripper | The simulator's joint position controller is stepped until the joints are together within 0.02 rad of the angles or 100 steps have passed. At the end robosuite's own success check says whether the task is completed. | robosuite's task `Stack` on MuJoCo, through CaP-X (`capx/envs/simulators/robosuite_base.py:174-208`, `robosuite_cubes.py:195-197`) |

### Automated testing

The run of 6 December 2026, 16:31:19 to 16:37:48
(`runs/capx-gpt-oss-fixes-solver-patch-20261206-163119`): ten trials, ten
programs written by GPT-OSS-20B, all four repairs in place, the cube stacked
in all ten (CaP-X's own `summaries.txt`: task completed 10, average reward
1.000). The moving picture shows all ten trials of that run side by side.
Each tile is the video CaP-X recorded of one trial (512 by 512 pixels, 54 to
80 frames), with every frame of it, played at half the recorded speed; a
trial that ends sooner holds its last frame. It is 1280 pixels wide at 15
frames per second and lasts 7.3 seconds. The same picture as a video file,
2560 pixels wide, is
[media/gpt-oss-20b-four-repairs-20261206-163119/ten-trials.mp4](media/gpt-oss-20b-four-repairs-20261206-163119/ten-trials.mp4);
GitHub shows no player for a video file in a repository, only a download.

![Ten trials of the run of 6 December 2026, 16:31: in each tile the arm puts the red cube on the green cube](media/gpt-oss-20b-four-repairs-20261206-163119/ten-trials.gif)

Each tile starts with the two cubes apart, at other places in every trial,
and ends with the red cube on the green cube. The label in a tile's corner
is the trial's number in the run. Nothing was left out: these are the run's
ten trials, not a choice among more.

Measured with SAM 3 finding the cubes. Each cell lists every ten-trial run
of that kind (the single trials run first to time each kind are in
`RESULTS.md`):

| Who writes the program | Repairs in place | Stacked |
|---|---|---:|
| CaP-X's human-written reference program | none | 4, 5, 5, 6, 8 and 9 of 10 |
| CaP-X's human-written reference program | cube position | 5, 6 and 6 of 10 |
| CaP-X's human-written reference program | cube position, grasp | 10 of 10, three times |
| CaP-X's human-written reference program | cube position, grasp, solver question | 10 of 10 |
| GPT-OSS-20B on this computer | none | 1 and 2 of 10 |
| GPT-OSS-20B on this computer | cube position, grasp | 6 and 3 of 10 |
| GPT-OSS-20B on this computer | cube position, grasp, prompt rule | 9 and 10 of 10 |
| GPT-OSS-20B on this computer | cube position, grasp, prompt rule, solver question | 10 and 10 of 10 |

How to read it:

- Twenty trials stacked out of twenty is two runs, not a success rate. The
  runs are too few to say how often a trial fails.
- The solver repair made every answer of the solver put the hand on its
  point (0 of 122 points off, against 15 of 60 before). No gain in stacked
  trials is claimed for it: ten trials cannot show one against 9 and 10 of
  10.
- Published beside it: the CaP-X paper
  ([arXiv 2603.22435](https://arxiv.org/abs/2603.22435), simulation, 100
  trials per figure) gives GPT-OSS-20B 29 % for Cube Stack with the cubes
  found by perception models and 83 % with the simulator's own values, and
  the human-written program 73 % and 98 % (its Figure 17, page 27).

To run it, from this folder, in a terminal (the container needs one). The
numbers are the trials and the time limit in seconds:

```bash
# ten trials, GPT-OSS-20B writes the programs, all four repairs: the run of the picture above
bash scripts/capx_cubes_gemini_writer_gemma_pictures.sh 10 918 gpt-oss-fixes solver-patch
# the same without the solver repair: CaP-X's goto_pose stays as released
bash scripts/capx_cubes_gemini_writer_gemma_pictures.sh 10 918 gpt-oss-fixes
# what the hand and the cubes did at every call, and every question to the solver
python3 scripts/capx_call_report.py runs/<name of the run>/container.log
python3 scripts/capx_solver_report.py runs/<name of the run>/container.log
```

The two runs with all four repairs took 445 and 389 seconds from start to
end, 26 to 52 seconds per trial. A run writes its log, its record and its
progress lines to `runs/<name of the run>/` and a video of every trial to
`third_party/Ryzers/packages/robotics/capx/outputs/gpt-oss-20b/`.

## Summary of employed AI methods and models

The use case chains two AI models and three programs on one AMD Ryzen AI
Max+ PRO 395 processor. GPT-OSS-20B, a language model with open weights,
writes the program that moves the arm. SAM 3, a promptable segmentation
model, finds each cube in the camera picture by its name. A box around the
cube's depth points gives its position, a straight-down grasp is worked out
from it, and PyRoKI, a kinematics solver, turns each point for the hand into
joint angles. The key fact for each, with its source under
[References](#references):

- **Code as policy: CaP-X.** A language model controls the robot by writing a
  program that calls perception and control functions. Its authors describe
  CaP-X as "an open-access framework for systematically studying
  Code-as-Policy agents in robot manipulation".
- **Writing the program: GPT-OSS-20B.** It gets the task and the functions in
  words and returns Python. Here its programs needed no second try once the
  functions answered correctly: all 20 programs of the last two runs ran
  without an error and stacked the cube.
- **Promptable concept segmentation: SAM 3.** Given the words "red cube", it
  outlines the matching object, without any training in this workshop. Its
  paper reports that it "doubles the accuracy of existing systems" in this
  task.
- **Grasp generation: Contact-GraspNet.** The network CaP-X ships for
  grasps; its paper reports "over 90% success rate" on unseen objects in
  clutter. For a small cube that stands flat it gave tilted, off-center
  grasps here, and the straight-down grasp replaced it.
- **Inverse kinematics: PyRoKI.** An optimizer, not a trained model. It finds
  joint angles that put the hand on a point; the `goto_pose` of this task
  hands those angles straight to the arm's controller, with no motion
  planner in between.

Limits that this workshop measured:

- One task in one simulator. No other CaP-X task and no real robot was run
  with the repairs.
- The straight-down grasp fits an object that stands flat, is narrower than
  the open gripper and can be reached from above. It does not replace a grasp
  planner for other shapes.
- Asked on its own for 490 targets a cube task can need, the solver still
  misses 6 (the hand turned 45 degrees, 0.60 to 0.70 m from the robot's
  base). None occurred in the robot runs.
- With several turns, a picture model's verdict could not decide when the
  stacking was finished (`RESEARCH.md`, [Finding 6](RESEARCH.md#finding-6)).

## Compute placement

Everything runs in one container (`ryzerdocker:latest`, built by Ryzers from
AMD's ROCm build of PyTorch; ROCm is Radeon Open Compute, AMD's software for
computing on its graphics processors). The chip is an APU (accelerated
processing unit): processor cores and the Radeon 8060S integrated graphics
processor (iGPU) on one chip, sharing 94 GiB of memory. There is no separate
graphics card. The chip's NPU (neural processing unit) plays no part here.

A run is two long-lived programs: llama.cpp's `llama-server` with GPT-OSS-20B,
and CaP-X, which starts its three servers (SAM 3, Contact-GraspNet, PyRoKI)
from the run's settings file and holds the simulator. The figures of the
language model are from the model server's own log of the two runs of 6
December 2026 with all four repairs (16:23 and 16:31).

<table style="border-collapse: collapse">
<thead>
<tr><th style="background-color: rgba(128, 128, 128, 0.2); border: 1px solid rgba(128, 128, 128, 0.4)">Task</th><th style="border: 1px solid rgba(128, 128, 128, 0.4)">Model or algorithm</th><th style="border: 1px solid rgba(128, 128, 128, 0.4)">What it does</th><th style="border: 1px solid rgba(128, 128, 128, 0.4)">Runs on</th><th style="border: 1px solid rgba(128, 128, 128, 0.4)">Runtime and process</th></tr>
</thead>
<tbody>
<tr><td valign="middle" style="background-color: rgba(128, 128, 128, 0.2); vertical-align: middle; border: 1px solid rgba(128, 128, 128, 0.4)">Writing the program</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">GPT-OSS-20B (<code>ggml-org/gpt-oss-20b-GGUF</code>, a 12 GB file)</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">writes one Python program per trial from CaP-X's prompt</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">iGPU</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">llama.cpp's <code>llama-server</code> on port 11434, all layers on the graphics processor (<code>--n-gpu-layers 999 --ctx-size 8192 --parallel 1</code>). The model was loaded 3.0 and 3.1 s after the server's start. A program of 906 to 1,967 tokens took 14.9 to 39.2 s: 60.2 to 60.7 tokens per second in the run of 16:31, 30.5 to 61.9 in the run of 16:23. The first prompt, 870 tokens, was read at 842 and 1,083 tokens per second. Which of llama.cpp's two backends (Vulkan, ROCm) served the requests is not determined</td></tr>
<tr><td valign="middle" style="background-color: rgba(128, 128, 128, 0.2); vertical-align: middle; border: 1px solid rgba(128, 128, 128, 0.4)">Finding the cubes</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">SAM 3</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">gives the mask of the cube named in the call</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">iGPU</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">PyTorch for ROCm, CaP-X's SAM 3 server on port 8114 (<code>device: cuda</code> in the settings file, which is how PyTorch names the Radeon). One call took 2.04 to 2.15 s, the very first 4.74 s (one trial of 6 December)</td></tr>
<tr><td valign="middle" style="background-color: rgba(128, 128, 128, 0.2); vertical-align: middle; border: 1px solid rgba(128, 128, 128, 0.4)">Cube position and grasp</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">two programs of this workshop: the box along the base's axes, the straight-down grasp</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">turn the mask and the depth picture into the cube's center, its sides and a grasp</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">CPU</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">NumPy and open3d, inside CaP-X's process (<code>capx_franka_api_with_fixes.py</code>). CaP-X's Contact-GraspNet server on port 8115 is still started by the settings file; the grasp no longer comes from it</td></tr>
<tr><td valign="middle" style="background-color: rgba(128, 128, 128, 0.2); vertical-align: middle; border: 1px solid rgba(128, 128, 128, 0.4)">Joint angles</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">PyRoKI, inverse kinematics for the Panda arm</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">turns a point for the hand into seven joint angles; asked 1 to 15 times per point</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">CPU (as read on 4 December; not measured again)</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">CaP-X's PyRoKI server on port 8116</td></tr>
<tr><td valign="middle" style="background-color: rgba(128, 128, 128, 0.2); vertical-align: middle; border: 1px solid rgba(128, 128, 128, 0.4)">Digital twin</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">robosuite's task <code>Stack</code> on MuJoCo</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">simulates the arm, the gripper and the cubes; renders the camera's colour and depth picture; judges the stacked cube</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">CPU for the physics. The pictures are rendered through EGL, the interface for drawing without a window (<code>MUJOCO_GL=egl</code>, set by the Ryzers package); which processor draws them was not checked</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">inside CaP-X's process; CaP-X also writes the video of each trial</td></tr>
</tbody>
</table>

Measured on 4 December 2026, with CaP-X as shipped, and not measured again
with the repairs: during a run with GPT-OSS-20B and SAM 3 the graphics driver
reported 34.7 GiB of shared memory in use (its limit here is 47.0 GiB; 1.9
GiB with nothing running). The language model, SAM 3 and the grasp network
are loaded on the same graphics processor at the same time; nothing is
swapped in and out between steps.

Not measured: power draw, and how many processor cores a run keeps busy.
Nothing is pinned to cores.

## Configuration

Which kind of run is made is the third word of the launcher's command line;
`scripts/capx_stack_check_config.py` then writes that run's settings file
from CaP-X's own, and CaP-X reads it. The settings file of the run shown
above, shortened:

```yaml
env:
  _target_: capx_franka_api_with_fixes.FrankaPickPlaceCodeEnv   # this workshop's module, named here
  cfg:
    apis:
    - FrankaControlApiWithFixes        # repairs 1 and 2 under CaP-X's function names
    prompt: '...                       # CaP-X's task text with the one added rule (repair 3)
      - After releasing the cube, retract the gripper straight up (at least +0.1m in Z) before any other motion.
      ...'
api_servers:
- _target_: capx.serving.launch_sam3_server.main              # SAM 3, port 8114, device: cuda
- _target_: capx.serving.launch_contact_graspnet_server.main  # port 8115
- _target_: capx.serving.launch_pyroki_server.main            # the joint solver, port 8116
record_video: true
output_dir: ./outputs/franka_cube_stack_gpt_oss_fixes_solver_patch
```

| Word on the command line | What it sets |
|---|---|
| first: a number from 1 to 10 | the trials of the run |
| second: seconds | the run's time limit; when it expires the container is stopped and the run counts as failed |
| third: `gpt-oss-fixes` | GPT-OSS-20B writes one program per trial, with repairs 1 to 3 |
| third: `measure-truth-top-grasp` | no model: CaP-X's reference program with repairs 1 and 2, and the simulator's own positions printed after each step |
| third: `capx`, `position-check`, `position-check-rules`, `measure` and the other `measure-…` kinds | the earlier measurements of this workshop; each is described at the top of `scripts/capx_cubes_gemini_writer_gemma_pictures.sh` |
| fourth: `solver-patch` | repair 4: the patch to CaP-X's `goto_pose` is applied inside the run's container. Every run, with or without the word, first checks that CaP-X's file in the image is as released |

The language model and its options are set in one place,
`scripts/capx_cubes_gemini_writer_in_ryzers.sh` (the `llama-server` line). The
repairs' own values (the added rule, the 15 questions, the limits of the
position check) are in `scripts/capx_stack_check_config.py` and in the patch
file.

## Environment

Checked on 4 December 2026 against what the Ryzers READMEs ask for:

| The Ryzers READMEs ask for | This computer | Runs here |
|---|---|---|
| AMD Ryzen AI hardware; the models run on ROCm PyTorch on the AMD graphics processor | AMD Ryzen AI Max+ PRO 395 with Radeon 8060S; no NVIDIA card | Yes |
| Docker | Docker 29.1.3 on Ubuntu 24.04.5, kernel 7.0.0-38 | Yes |
| Room for the images | `ryzerdocker:latest` 89.2 GB and `gap:latest` 84.9 GB; 2.3 TB free | Yes |
| Approved access to `facebook/sam3` and a Hugging Face token | SAM 3 is already in the Hugging Face cache; no token is set while a run is made | Yes |
| An OpenRouter key (CaP-X "Recommended Setup"; GaP for picture questions and graph writing) | None | Replaced by local model servers, see the rules below |
| GPT-OSS-20B, about 12 GB (CaP-X "Local LLM: llama.cpp") | In the Hugging Face cache; 94 GiB of memory shared by processor and graphics | Yes |

What has to be on the computer:

- **The Ryzers clone** in `third_party/Ryzers` (not in git), at commit
  `1c7893b`, and a Python environment with the `ryzers` command in
  `.venv-ryzers` (not in git).
- **The image**, built with the Ryzers README's own command,
  `ryzers build capx llamacpp`. It holds CaP-X at commit `53e9966`, llama.cpp
  and the ROCm build of PyTorch
  (`rocm/pytorch:rocm7.14_ubuntu24.04_py3.12_pytorch_release_2.12.0`).
- **The models** in the Hugging Face cache `~/.cache/huggingface/hub`:
  GPT-OSS-20B and SAM 3 (SAM 3 needs approved access on Hugging Face).
- **On a network that re-signs https downloads:** a base image with the
  company's certificates
  ([scripts/ryzers_base_with_company_certificates.Dockerfile](scripts/ryzers_base_with_company_certificates.Dockerfile)),
  handed to Ryzers with its option `--init_image`.

### Rules of the baseline

The workshop began on 4 December 2026 as a baseline: CaP-X and GaP exactly as
Ryzers ships them. The tables under
[Other measured setups](#other-measured-setups) were measured under these
rules:

- Every command comes from the Ryzers README of the package, or from the
  method's own documentation at the commit Ryzers pins.
- No file of CaP-X, GaP or Ryzers is edited. No program, prompt, graph or grasp
  logic is added.
- A failure is reported as it is. Nothing is retried, tuned or worked around.
- Every model runs on this computer. No hosted service is used.

Two things differ from the READMEs in every run:

1. The base image carries the company's certificates (see above).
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
on the user's order. `RESULTS.md` marks each of them, and none changes a
figure of the baseline tables:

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

## Other measured setups

All details, logs and counting rules are in [RESULTS.md](RESULTS.md).

**CaP-X as shipped**, red cube on green cube, 10 trials per setup, 4 December
2026 ([the runs](RESULTS.md#runs-of-4-december-2026-from-this-workshop)):

| Who writes the program | What finds the cubes | Stacked |
|---|---|---:|
| CaP-X's human-written reference program | The simulator's own values | 10 of 10 |
| CaP-X's human-written reference program | SAM 3 | 8 of 10 |
| CaP-X's human-written reference program | OWLv2 and SAM 2 | 5 of 10 |
| GPT-OSS-20B, local | The simulator's own values | 9 of 10 |
| GPT-OSS-20B, local | SAM 3 | 2 of 10 |
| GPT-OSS-20B, local | OWLv2 and SAM 2 | 1 of 10 |
| GPT-OSS-20B, local | SAM 3, several turns | 2 of 10 |
| GPT-OSS-20B, local | SAM 3, function set `FrankaControlApiReduced` | 5 of 10 |
| GPT-OSS-20B, local | SAM 3, function set `FrankaControlApiReducedExampleless` | 1 of 10 |

In those runs GPT-OSS-20B wrote the ten programs of one run at 36 to 57
tokens per second, and ten trials took 247 to 717 seconds per setup, by
CaP-X's own count.

**CaP-X with several turns and a picture comparison**, 4 and 5 December
([the runs](RESULTS.md#several-turns-with-picture-comparison-4-and-5-december-2026)):
with Gemini 3.1 Flash-Lite writing and Gemma 4 E4B on this computer comparing
the pictures, 3 of 10; with a measured position check added to every
program, 9 of 10.

**GaP, its two shipped graphs**, 4 December
([the runs](RESULTS.md#gap-graph-as-policy)):

| Graph | Picture model | Succeeded |
|---|---|---:|
| Soup can into the basket | Gemma 4 E4B, local | 10 of 10 |
| Grocery packing | Gemma 4 E4B, local | 5 of 5 |
| Soup can into the basket | Gemini 3.1 Flash-Lite, Google free tier | 9 of 10, twice |
| Grocery packing | Gemini 3.1 Flash-Lite, Google free tier | 2 of 2 |

- The ten soup-can runs are not ten independent trials: GaP starts every run
  from the same scene and replays the picture model's answers from the first
  run that got them. Both failed Gemini runs ended because Google did not
  answer.
- Gemma 4 E4B (`ggml-org/gemma-4-E4B-it-GGUF:Q4_0`) on the Radeon answered
  one picture question in a median of about 7.5 seconds. The same graphs
  with Gemini from Google's free tier took 1.5 times as long per grocery run
  (1,910 against 1,243 seconds), because Google refused or left unanswered
  130 tries in two runs.
- GaP ships no cube stacking task. Asked to write a graph for LIBERO's task
  "stack the middle black bowl on the back black bowl" (LIBERO is a published
  set of simulated robot tasks), Gemma 4 E4B wrote three graphs and GaP
  rejected all three, so no generated graph was run.
- GaP's README and documentation at the pinned commit give no success
  percentage for these graphs. Its own bar for claiming one is
  `gap benchmark --gate` with a pooled success rate of at least 0.90
  (`docs/source/benchmarks/benchmarking.md:136`).

How to run these setups:

```bash
# one of CaP-X's shipped settings files, 10 trials; add the word "reference"
# to run CaP-X's own human-written program instead of a model's
cd third_party/Ryzers
cp ../../scripts/capx_stack_cubes_in_ryzers.sh llamacpp_cache/
../../.venv-ryzers/bin/ryzers run --name ryzerdocker \
  "bash /root/.cache/capx_stack_cubes_in_ryzers.sh franka_robosuite_cube_stack_sam2.yaml"

# GaP: the picture model's server, in one terminal (it stays in the foreground)
cp ../../scripts/gap_model_server_in_ryzers.sh llamacpp_cache/
../../.venv-ryzers/bin/ryzers run --name ryzerdocker \
  "bash /root/.cache/gap_model_server_in_ryzers.sh ggml-org/gemma-4-E4B-it-GGUF:Q4_0 8192 1"

# GaP: a shipped graph, in a second terminal ("quickstart" is the soup can,
# "grocery" the grocery packing; the number is how many runs)
cp ../../scripts/gap_*.sh ../../scripts/picture_request_relay.py packages/robotics/gap/outputs/
../../.venv-ryzers/bin/ryzers run --name gap \
  "bash /ryzers/graph-as-policy/outputs/gap_shipped_graph_in_ryzers.sh local quickstart 10"

# GaP: writing a graph; the server needs four slots (262144 4 in place of 8192 1)
../../.venv-ryzers/bin/ryzers run --name gap \
  "bash /ryzers/graph-as-policy/outputs/gap_generate_graph_in_ryzers.sh bowl_stack stack the middle black bowl on the back black bowl"
```

Measured durations: the soup-can graph takes about 5.5 minutes for the first
run and 35 seconds for each later one; one grocery run takes 17 to 21
minutes; writing the graph took 18 minutes and ended without a valid graph.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

The workshop's unit tests: 198 tests, about 15 seconds on this machine (14.8 s
on 6 December 2026, all passed). They start no container and no model: they
test the settings each kind of run writes, the two repair functions, the
patch files as texts, the report readers, the run watcher and the relay. The
tests of CaP-X's real, patched `goto_pose` run inside the image
(`scripts/capx_solver_patch_check.sh`, eight tests). The test of the whole
path is a robot run: the commands under
[Automated testing](#automated-testing).

## What is in this folder

- [RESULTS.md](RESULTS.md): every run with its counts, and
  [the four repairs in short](RESULTS.md#repairs).
- [RESEARCH.md](RESEARCH.md): what the papers and documents of CaP-X and GaP
  say beside the results.
- [PROGRAM_EXAMPLES.md](PROGRAM_EXAMPLES.md): CaP-X programs written by a
  human and written by a language model, side by side.
- `media/`: the recording of the ten trials shown above.
- `issues/`: the reports to CaP-X's repository, each with the proposed change
  as a patch file: the prompt rule
  ([CaP-X issue 40](https://github.com/capgym/cap-x/issues/40)) and the
  change to `goto_pose`
  ([CaP-X issue 41](https://github.com/capgym/cap-x/issues/41)).
- `scripts/capx_cubes_gemini_writer_gemma_pictures.sh` (on the computer) and
  `scripts/capx_cubes_gemini_writer_in_ryzers.sh` (in the container): the
  launcher of every CaP-X run since the evening of 4 December, one to ten
  trials of a named kind with a time limit. Despite their names they also
  start the kinds of run that ask no hosted model.
  `scripts/capx_run_watch.py` prints a progress line for each trial and stops
  a run in which nothing is written any more;
  `scripts/capx_stall_snapshot.py` records the container's processes when
  CaP-X has finished.
- `scripts/capx_stack_check_config.py`: writes the settings file for each
  kind of run from CaP-X's own; it holds the cube position, the grasp and the
  prompt rule.
- `scripts/capx_franka_api_with_fixes.py`: gives the cube position and the
  grasp to a written program under CaP-X's function names, and prints a line
  after every motion and every question to the solver.
- `scripts/capx_solver_patch_in_ryzers.sh`: checks that CaP-X's `goto_pose`
  in the image is as released and applies the solver patch inside a
  container. `scripts/capx_solver_patch_check.sh` and
  `capx_patched_goto_pose_check.py`: the tests of the patched function in
  the image. `scripts/capx_solver_start_check.py`: asks CaP-X's solver alone
  for 490 targets, without a simulator.
- `scripts/capx_truth_report.py`, `capx_call_report.py`,
  `capx_solver_report.py`, `capx_sam3_probe_report.py` and
  `capx_sam3_box_sensitivity.py`: read a run's log or saved records and
  print the tables that `RESULTS.md` quotes.
- `scripts/capx_stack_cubes_in_ryzers.sh`: one run of a shipped CaP-X
  settings file, with the README's commands only.
- `scripts/gap_model_server_in_ryzers.sh`, `gap_shipped_graph_in_ryzers.sh`,
  `gap_graph_with_google_pictures.sh`, `gap_generate_graph_in_ryzers.sh` and
  `picture_request_relay.py`: the GaP runs and the relay of the Gemini
  comparison.
- `scripts/ryzers_base_with_company_certificates.Dockerfile`: the base image.
- `tests/`: the unit tests of all of these.
- `runs/` (not in git): the log, record and reports of every run since the
  evening of 4 December.
- `third_party/Ryzers` (not in git): the Ryzers clone, with the results under
  `packages/robotics/capx/outputs` and `packages/robotics/gap/outputs`.
- `.venv-ryzers` (not in git): the Python environment with the `ryzers`
  command.

## Licences

This workshop's own code and documents are BSD 3-Clause, as the repository's
`LICENSE` says. Everything below is other people's material; none of it is
in this repository. Each licence was read on 6 December 2026 from the place
named in its row. This is a record for readers, not legal advice.

| What | Licence | Read from |
|---|---|---|
| [CaP-X](https://github.com/capgym/cap-x), at commit `53e9966` in the image | MIT | GitHub's licence field of the repository |
| [Ryzers](https://github.com/AMDResearch/Ryzers) | MIT, Copyright Advanced Micro Devices | its `LICENSE` |
| robosuite, the fork CaP-X uses ([uynitsuj/robosuite](https://github.com/uynitsuj/robosuite)) | MIT, with a note that the parts taken from MuJoCo are Apache-2.0 | its `LICENSE`, the same text as that of [ARISE-Initiative/robosuite](https://github.com/ARISE-Initiative/robosuite) |
| [MuJoCo](https://github.com/google-deepmind/mujoco) | Apache-2.0 | GitHub's licence field |
| SAM 3, the code CaP-X uses ([Max-Fu/sam3](https://github.com/Max-Fu/sam3)) and the model files [`facebook/sam3`](https://huggingface.co/facebook/sam3) | the SAM License, Meta's own terms (last updated 19 November 2025); the model files are given out only after approval on Hugging Face. Its conditions were not analysed here | the repository's `LICENSE`, the same text as that of [facebookresearch/sam3](https://github.com/facebookresearch/sam3); the model's page |
| Contact-GraspNet, the build CaP-X uses ([uynitsuj/contact_graspnet_pytorch](https://github.com/uynitsuj/contact_graspnet_pytorch)) | the NVIDIA Source Code License for Contact-GraspNet. Its section 3.3 limits use to non-commercial use, which it defines as "for research or evaluation purposes only". The repaired runs start its server but take no grasp from it | its `License.pdf`, the same text as that of [NVlabs/contact_graspnet](https://github.com/NVlabs/contact_graspnet) |
| [PyRoKI](https://github.com/chungmin99/pyroki) and the optimizer it uses, [jaxls](https://github.com/brentyi/jaxls) | MIT | GitHub's licence field of each |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | MIT | GitHub's licence field |
| GPT-OSS-20B: [`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b) and the files used here, [`ggml-org/gpt-oss-20b-GGUF`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF) | Apache-2.0 | the licence tag of each model page |
| Gemma 4 E4B: [`ggml-org/gemma-4-E4B-it-GGUF`](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF) (GaP's picture questions, CaP-X's picture comparison) | Apache-2.0 | the licence tag of its model page |
| [GaP](https://github.com/graph-robots/graph-as-policy) | Apache-2.0 | GitHub's licence field |
| open3d, PyTorch (the ROCm build), OWLv2 and SAM 2, and the other packages of the image | not read here | – |

The two files in `media/` are put together from the videos CaP-X recorded of
robosuite's scene during the run; they hold no file of either project.

## References

The sources this workshop builds on. Each entry was checked on 6 December
2026: every paper's title and authors were read from arXiv's own record, and
every repository and model page was looked up by its address. What the
papers measured, with the numbers read from their texts, is in
`RESEARCH.md`; the licences are in [Licences](#licences).

### Models

- **GPT-OSS-20B**, which writes the robot program. Model page:
  [`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b); code:
  [openai/gpt-oss](https://github.com/openai/gpt-oss). The files run here:
  [`ggml-org/gpt-oss-20b-GGUF`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF)
  (GGUF is llama.cpp's model file format).
- **SAM 3**, which finds the cubes. N. Carion, L. Gustafson, Y.-T. Hu et al.,
  "SAM 3: Segment Anything with Concepts", 2025.
  [arXiv:2511.16719](https://arxiv.org/abs/2511.16719). Code:
  [facebookresearch/sam3](https://github.com/facebookresearch/sam3).
- **Contact-GraspNet**, CaP-X's grasp planner. M. Sundermeyer, A. Mousavian,
  R. Triebel and D. Fox, "Contact-GraspNet: Efficient 6-DoF Grasp Generation
  in Cluttered Scenes", 2021.
  [arXiv:2103.14127](https://arxiv.org/abs/2103.14127). Code:
  [NVlabs/contact_graspnet](https://github.com/NVlabs/contact_graspnet).
- **Gemma 4 E4B**, the picture model of the GaP runs and of CaP-X's picture
  comparison: [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it).

### Robot and simulator

- **CaP-X**, the method and its framework. L. Fu, J. Yu, K. El-Refai et al.,
  "CaP-X: A Framework for Benchmarking and Improving Coding Agents for Robot
  Manipulation", 2026. [arXiv:2603.22435](https://arxiv.org/abs/2603.22435).
  Code: [capgym/cap-x](https://github.com/capgym/cap-x).
- **robosuite**, whose task `Stack` with the Franka Panda arm is the scene.
  Y. Zhu, J. Wong, A. Mandlekar et al., "robosuite: A Modular Simulation
  Framework and Benchmark for Robot Learning", 2020.
  [arXiv:2009.12293](https://arxiv.org/abs/2009.12293). Code:
  [ARISE-Initiative/robosuite](https://github.com/ARISE-Initiative/robosuite).
- **MuJoCo**, the physics engine under robosuite:
  [google-deepmind/mujoco](https://github.com/google-deepmind/mujoco).
- **PyRoKI**, the joint solver. C. M. Kim, B. Yi, H. Choi et al., "PyRoki: A
  Modular Toolkit for Robot Kinematic Optimization", 2025.
  [arXiv:2505.03728](https://arxiv.org/abs/2505.03728). Code:
  [chungmin99/pyroki](https://github.com/chungmin99/pyroki).
- **GaP**, the second method measured as shipped. K. Chen, S. Xie, L. Fu et
  al., "GaP: A Graph-as-Policy Multi-Agent Self-Learning Harness For
  Variational Automation Tasks", 2026.
  [arXiv:2607.05369](https://arxiv.org/abs/2607.05369). Code:
  [graph-robots/graph-as-policy](https://github.com/graph-robots/graph-as-policy).

### Runtimes

- **Ryzers**, AMD's packages that build and run the images:
  [AMDResearch/Ryzers](https://github.com/AMDResearch/Ryzers), packages
  `packages/robotics/capx` and `packages/robotics/gap`.
- **llama.cpp**, which runs GPT-OSS-20B and Gemma 4 E4B (`llama-server`):
  [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp).
- **ROCm and PyTorch for ROCm**: the image
  `rocm/pytorch:rocm7.14_ubuntu24.04_py3.12_pytorch_release_2.12.0`, which
  the Ryzers packages build on.

### Reports to CaP-X from this workshop

- [CaP-X issue 40](https://github.com/capgym/cap-x/issues/40): the task
  prompt does not say to move the gripper up after the release (repair 3).
- [CaP-X issue 41](https://github.com/capgym/cap-x/issues/41): `goto_pose`
  asks its solver once, and one answer can leave the hand beside the point
  (repair 4).
- Not reported yet: the box fit behind the cube position (repair 1), the
  grasp (repair 2), and the faults listed at the end of
  [the four repairs in short](RESULTS.md#repairs).
