# Franka Panda cube stacking with CaP-X

A simulated Franka Panda arm puts a red cube on a green cube. The program
that moves the arm is written by a language model, with CaP-X
(Code-as-Policy). Every model runs on one AMD Ryzen AI Max+ PRO 395 chip; no
hosted service is asked.

**Which CaP-X.** The code of
[github.com/capgym/cap-x](https://github.com/capgym/cap-x) at commit
`53e9966`, run in the image that AMD's Ryzers package
[packages/robotics/capx](https://github.com/AMDResearch/Ryzers/tree/main/packages/robotics/capx)
builds for this chip. "CaP-X as shipped" in this workshop means that code,
unchanged.

**Where the faults are.** Four faults in that code lost most cube stacking
trials. They are in both places:

- **In [capgym/cap-x](https://github.com/capgym/cap-x):** all four are in
  that repository's own code.
- **In AMD's [Ryzers package for CaP-X](https://github.com/AMDResearch/Ryzers/tree/main/packages/robotics/capx):**
  the package builds that commit and changes none of the files the faults
  are in, so its image has all four. Every cube stacking trial of this
  workshop ran in that image. The package on GitHub was still the same on
  7 December 2026 (Ryzers commit `1c7893b`).

**What this workshop adds.** It measured each fault and repaired it. The
repairs are in this folder; neither CaP-X's repository nor the Ryzers
package is changed by them. One of the four is reported to CaP-X
([issue 41](https://github.com/capgym/cap-x/issues/41)); none is reported
to Ryzers.

> **What we fixed in CaP-X, and what each fix gained in cube stacking:
> [RESEARCH.md, "What we fixed"](RESEARCH.md#what-we-fixed-and-what-each-fix-gained-in-cube-stacking).**
> With CaP-X as shipped in [capgym/cap-x](https://github.com/capgym/cap-x)
> and built by the Ryzers package,
> programs written by GPT-OSS-20B stacked the cube in 3 of 20 trials; with the
> four repairs, in 20 of 20. For each repair the section names the file and
> the lines of CaP-X it applies to, what was wrong, what was changed and where, and
> the stacked trials it added. It also tests the suspicion that the gap to
> CaP-X's human-written program is due to back prompting
> ([that section](RESEARCH.md#is-the-gap-to-the-human-program-due-to-back-prompting-cap-xs-prompts-and-the-paper-set-beside-our-fixes)).

## Models evaluated

GPT-OSS-20B writes the robot program and SAM 3 finds the cubes; what each
model and method that was tried did, and which were set aside, is in
[RESEARCH.md: Models evaluated](RESEARCH.md#models-evaluated).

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
and 2 of 10 trials; the four things that lost the trials (the cube's
position, the grasp, a step missing from the prompt, the question to the
joint solver) and how each was fixed are in
[RESEARCH.md: What we fixed, and what each fix gained in cube stacking](RESEARCH.md#what-we-fixed-and-what-each-fix-gained-in-cube-stacking).

### Flow diagram

```mermaid
flowchart TB
  subgraph R1["Write the program and start it"]
    direction LR
    TASK(["📝 Task in words:<br/>'Pick up the red cube and<br/>gently stack it on top of<br/>the green cube'"]):::input
    P["<b>1. Prompt</b><br/>CaP-X's task text and<br/>six function descriptions<br/>🔧 one key rule added"]:::repaired
    L["<b>2. Writing<br/>the program</b><br/>GPT-OSS-20B,<br/>llama.cpp"]:::model
    PY["one Python program<br/>per trial"]
    X["<b>3. Running<br/>the program</b><br/>CaP-X, with the six<br/>functions in scope"]:::program
    TASK --> P --> L --> PY --> X
  end
  subgraph R2["Find the cube and work out the points for the hand"]
    direction LR
    CAM(["📷 Camera:<br/>colour and depth<br/>picture, 512 x 512"]):::input
    S["<b>4. Finding<br/>the cube</b><br/>SAM 3"]:::model
    MK["mask of the cube<br/>and the depth points<br/>under it"]
    B["<b>5. Cube position</b><br/>🔧 box along the<br/>robot base's axes"]:::repaired
    C["center and<br/>side lengths"]
    G["<b>6. Grasp</b><br/>🔧 straight down<br/>at the center"]:::repaired
    T["points for the hand:<br/>grasp, lift, place,<br/>move up"]
    CAM --> S --> MK --> B --> C --> G --> T
    C --> T
  end
  subgraph R3["Move the arm"]
    direction LR
    K["<b>7. Joint angles</b><br/>PyRoKI solver<br/>🔧 asked until the<br/>answer settles"]:::repaired
    J["seven joint angles<br/>per point"]
    M["<b>8. Moving<br/>and judging</b><br/>robosuite on MuJoCo,<br/>Franka Panda arm"]:::program
    OUT(["🦾 Arm: red cube<br/>on the green cube"]):::input
    K --> J --> M --> OUT
  end
  R1 --> R2 --> R3
  classDef model fill:#efdcff,stroke:#7b3fa0,stroke-width:2px,color:#000
  classDef program fill:#dff0df,stroke:#3b7a3b,stroke-width:2px,color:#000
  classDef repaired fill:#dff0df,stroke:#3b7a3b,stroke-width:6px,color:#000
  classDef input fill:#fffbe6,stroke:#8a7a2a,color:#000
  classDef row fill:transparent,stroke:#999,stroke-width:1px
  class R1,R2,R3 row
```

The diagram reads like a page of text: each row from left to right, the rows
from top to bottom. The arrow between two rows stands for the step from the
last box of the upper row to the numbered stage that begins the lower one.
Purple boxes are the stages an AI model runs (two models: GPT-OSS-20B and
SAM 3), green boxes the stages that are programs, yellow rounded boxes the
inputs and the output; the plain boxes are what passes between them. A thick
border and a wrench mark the four stages this workshop repaired. The numbers
are the stages of the table below. The written program of stage 3 is what
calls stages 4 to 8, and it works out the points for the hand from the cube
positions and the grasp. No VLM (vision-language model, a model that takes a
picture and a text and answers in text) is in the diagram: two were tested
and then left out, as [The programming phase](#programming-phase) explains.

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

How many trials were stacked as the repairs were added one after the other
is in
[RESEARCH.md: Stacked trials with each repair added in turn](RESEARCH.md#stacked-trials-with-each-repair-added-in-turn);
what these counts can and cannot show is in
[RESEARCH.md: How to read the counts of stacked trials](RESEARCH.md#how-to-read-the-counts-of-stacked-trials).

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

<a id="programming-phase"></a>
### The programming phase: how the LLM writes the program and how two VLMs were tested

Before the arm moves, a program has to be written. This is stages 1 and 2 of
the flow diagram. In this use case one model does it, once per trial, from
text alone.

**The LLM (large language model) writes the program.**

- **What it gets.** CaP-X sends GPT-OSS-20B one system line ("You are a
  helpful assistant that generates Python code to directly solve the task.")
  and one text of 870 tokens: the goal, seven "Key rules" (CaP-X's six and
  the one this workshop adds), the line "Write ONLY executable Python code",
  and the signature and description of each of the six functions. No picture
  is in it and no cube position: while it writes, the model does not know
  where the cubes lie.
- **What it returns.** One Python program per trial: 906 to 1,967 tokens,
  written in 14.9 to 39.2 seconds in the two runs with all four repairs. The
  ten programs of the run shown above are ten different texts of 37 to 49
  lines.
- **What it decides.** The order of the steps and the arithmetic between
  them, for example the height at which the red cube is let go. Seeing and
  moving are left to the six functions: the cubes are found only when the
  program runs and calls `get_object_pose`, which asks SAM 3.
- **No second try.** The first program is the one that runs. The model is not
  told how the trial ended and writes nothing more for it.

The program GPT-OSS-20B wrote for trial 1 of the run shown above, as CaP-X
saved it (comments are the model's own):

```python
import numpy as np

# Move robot to a safe home pose before starting
home_pose()

# Retrieve positions and extents of the red and green cubes
red_pos, _, red_extent = get_object_pose('red cube', True)
green_pos, _, green_extent = get_object_pose('green cube', True)

# Sample a reliable grasp pose for the red cube
grasp_pos, grasp_quat = sample_grasp_pose('red cube')

# Open the gripper, approach the red cube from above, and grasp it
open_gripper()
goto_pose(grasp_pos, grasp_quat, z_approach=0.1)  # controlled descent
close_gripper()

# Lift the red cube to a safe height (at least +0.2 m in Z)
lift_pos = grasp_pos + np.array([0, 0, 0.2])
goto_pose(lift_pos, grasp_quat)

# Compute the placement position on top of the green cube
place_z = green_pos[2] + green_extent[2] / 2 + red_extent[2] / 2
place_pos = np.array([green_pos[0], green_pos[1], place_z])

# Approach the placement location from above, using the same grasp orientation
goto_pose(place_pos, grasp_quat, z_approach=0.1)

# Release the red cube onto the green cube
open_gripper()

# Retract the gripper straight up at least +0.1 m in Z
retract_pos = place_pos + np.array([0, 0, 0.1])
goto_pose(retract_pos, grasp_quat)

# Return robot to safe home pose
home_pose()
```

The step "Retract the gripper straight up" is there because of the rule this
workshop added to the prompt. More programs, written by a human and by
language models, are side by side in [PROGRAM_EXAMPLES.md](PROGRAM_EXAMPLES.md).

**Two VLMs were tested for this phase and then left out.** A VLM
(vision-language model) takes a picture and a text and answers in text.
CaP-X can run a trial as a loop: after each program, a VLM compares the
camera picture from before with the one from after and describes what
changed. The LLM reads that description and either answers "finish" or
writes another program:

```mermaid
flowchart LR
  P["Prompt, text only:<br/>goal, key rules,<br/>six function descriptions"]:::program
  L["<b>LLM</b><br/>GPT-OSS-20B<br/>writes the program"]:::model
  PY["one Python<br/>program"]
  X["CaP-X runs it:<br/>the arm moves"]:::program
  V["<b>VLM</b>, tested and left out:<br/>describes what changed<br/>between the picture before<br/>and the picture after"]:::notused
  P --> L --> PY --> X
  X -. "camera pictures" .-> V
  V -. "description, as text" .-> L
  classDef model fill:#efdcff,stroke:#7b3fa0,stroke-width:2px,color:#000
  classDef program fill:#dff0df,stroke:#3b7a3b,stroke-width:2px,color:#000
  classDef notused fill:#f2f2f2,stroke:#777,stroke-width:2px,stroke-dasharray: 6 4,color:#000
```

Solid arrows are what the final setup runs. The dashed part is CaP-X's loop
with a VLM, which this workshop ran and then left out.

- **The test in the loop.** Gemini 3.1 Flash-Lite, on Google's servers, wrote
  the programs, and Gemma 4 E4B on this computer described the pictures
  (CaP-X's settings file `franka_robosuite_cube_stack_multiturn_vdm.yaml`,
  unchanged). The cube was stacked in 3 of 10 trials. In five of the seven
  failed trials the LLM answered "finish" while the red cube lay on the
  table beside the green one: the VLM's description did not distinguish a
  cube lying beside the green one from a cube on top of it.
- **The two VLMs on their own.** Both were then asked "Is the red cube on
  the green cube?" about 38 saved pictures, three times per picture. Gemini
  3.1 Flash-Lite was right in 114 of 114 answers, Gemma 4 E4B in 65 of 114.
- **A measurement in place of the VLM's verdict.** In the same loop, the LLM
  was allowed to answer "finish" only after a check of the measured cube
  positions said "stacked". The cube was then stacked in 9 of 10 trials.
- **The final setup has no loop and no VLM.** With the four repairs,
  GPT-OSS-20B writes one program per trial, and the cube was stacked in 10
  of 10 trials, twice. The only model that sees the camera picture is SAM 3,
  and it answers with a mask (the pixels of the cube), not with text. That
  is why the flow diagram shows no VLM.
- **Not tested.** CaP-X's other setting,
  `franka_robosuite_cube_stack_multiturn_vf.yaml`, sends the camera picture
  to the model that writes the program, but only if that model is on
  CaP-X's fixed list of hosted models. GPT-OSS-20B would get no picture.

The measurements are in
[RESEARCH.md: Finding 6](RESEARCH.md#finding-6-a-picture-models-verdict-cannot-decide-when-the-stacking-is-finished).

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

Where these results stop (one task, one simulator, one kind of object) is in
[RESEARCH.md: Limits that this workshop measured](RESEARCH.md#limits-that-this-workshop-measured).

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
<tr><td valign="middle" style="background-color: rgba(128, 128, 128, 0.2); vertical-align: middle; border: 1px solid rgba(128, 128, 128, 0.4)">Writing the program</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">GPT-OSS-20B (<code>ggml-org/gpt-oss-20b-GGUF</code>, a 12 GB file)</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">writes one Python program per trial from CaP-X's prompt</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">iGPU</td><td style="border: 1px solid rgba(128, 128, 128, 0.4)">llama.cpp's <code>llama-server</code> on port 8132 (11434 until 12 December 2026 and in the two runs these figures are from; moved because the editor Cursor listens on 11434 on this computer), all layers on the graphics processor (<code>--n-gpu-layers 999 --ctx-size 8192 --parallel 1</code>). The model was loaded 3.0 and 3.1 s after the server's start. A program of 906 to 1,967 tokens took 14.9 to 39.2 s: 60.2 to 60.7 tokens per second in the run of 16:31, 30.5 to 61.9 in the run of 16:23. The first prompt, 870 tokens, was read at 842 and 1,083 tokens per second. Which of llama.cpp's two backends (Vulkan, ROCm) served the requests is not determined</td></tr>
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
| An OpenRouter key (CaP-X "Recommended Setup"; GaP for picture questions and graph writing) | None | Replaced by local model servers ([RESEARCH.md: Rules of the baseline](RESEARCH.md#rules-of-the-baseline)) |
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

The workshop began on 4 December 2026 as a baseline, CaP-X and GaP exactly as
Ryzers ships them; the rules of that baseline and where later runs leave
them are in [RESEARCH.md: Rules of the baseline](RESEARCH.md#rules-of-the-baseline).

## Other measured setups

CaP-X as shipped, CaP-X with several turns and a picture comparison, and
GaP's two shipped graphs were measured too; their counts, durations and the
commands to run them are in
[RESEARCH.md: Other measured setups](RESEARCH.md#other-measured-setups).

<a id="real-robot"></a>
## Connecting a real Franka arm

Nothing in this section was run. This workshop has no real arm, and all its
trials are in the simulator. The section says what the code bases this
workshop re-uses already hold for a real Franka arm, how those parts connect,
and what is missing. It was read on 11 December 2026 from the code itself:

- **CaP-X** at commit `53e9966`, the commit in the workshop's image.
- **[robots_realtime](https://github.com/uynitsuj/robots_realtime)** at
  commit `a8f5ff7`: the program that CaP-X's instructions name for driving
  the arm. It is called "the bridge" below. It is not in the workshop's
  image.
- **GaP** at commit `a7bdaf3`, the commit in the `gap` image.

File names with line numbers in this section are files of those
repositories at those commits.

> **A real arm can hurt people and break things.** The motions come from a
> program that a language model wrote and from positions a camera found. On
> this path nothing checks for collisions and nothing limits where the arm
> may go (see [What is missing](#real-robot-missing)). GaP's safety page
> (`docs/source/real-robots/safety.md`) asks for the emergency stop within
> reach for the whole session, nobody and nothing fragile within the arm's
> reach, and a run of the same task in the simulator first.

### What the code bases hold today

| Code base | What it holds for a real Franka arm | Where |
|---|---|---|
| CaP-X | Instructions for a real Franka Panda arm with a Robotiq gripper and a ZED stereo camera | `docs/real-franka.md` |
| CaP-X | A settings file for the real arm. Its task is "pick up the red cube and lift it". After each program the language model answers `REGENERATE` with a new program or `FINISH`. A web page on port 8200 shows the run | `env_configs/real/real.yaml` |
| CaP-X | A stand-in for the simulator: a class that opens a network port (TCP port 9000), sends seven joint angles and the gripper's opening, and receives the arm's joint angles and the camera's pictures | `capx/envs/simulators/franka_real.py:99-237`; it is registered as `franka_real_low_level` in `capx/envs/simulators/__init__.py:5-6` |
| CaP-X | The same functions for the written program as in the simulator (`get_object_pose`, `sample_grasp_pose`, `goto_pose`, `open_gripper`, `close_gripper`), set up for the Robotiq gripper: the gripping point lies 0.157 m from the arm's hand flange. `home_pose` is not offered on the real arm | `capx/integrations/__init__.py:117`, `capx/integrations/franka/control.py:89-101` |
| The bridge | Drives the arm with panda-py, a Python binding of libfranka (Franka's own library for its control interface): it can log in to the arm's web interface and switch the control interface on, and it runs a loop at 300 Hz that turns the joint angles it is given into joint torques | `robots_realtime/robots/franka_osc.py:108-144`, `:168-273` |
| The bridge | One session file that starts the arm, the Robotiq gripper (serial port `/dev/robotiq`), the ZED camera with depth, and the client that connects to CaP-X's port 9000 | `configs/franka/franka_robotiq_client.yaml`, `robot_configs/franka/franka_robotiq_gripper.yaml` |
| The bridge | A file for the camera's position and angles in the frame of the robot's base, which the ZED driver reads and sends along with every picture | `configs/camera_extrinsics/autolab_franka_zed_top.yaml`; `robots_realtime/sensors/cameras/zed_camera.py:160-185` |
| The bridge | A session for testing arm, gripper and camera without CaP-X: the arm follows a handle that is dragged in a browser page. CaP-X's instructions name it as the test to make first | `configs/franka/franka_robotiq_viser_teleop.yaml` |
| GaP | The same bridge behind one command, `gap run <graph> --real franka`, which starts the bridge by itself. It adds what CaP-X's class does not have: a hold command for the arm before the bridge connects, a line per second that says which side of the link has stopped, limits on the number of perception and motion calls that can be set, and a check of a graph without any hardware (`--validate-only`). A shipped example puts boxes into a bucket | `gap/envs/franka_real_env.py`, `docs/source/real-robots/connectors.md`, `docs/source/examples/real-franka-pick-place.md` |

GaP takes its copy of the bridge from another repository
(`graph-robots/controllers`, commit `b91fa9d`); that copy was not read. The
`gap` image of Ryzers does not fetch it
(`packages/robotics/gap/Dockerfile:37-45` fetches the simulators only).

### How the parts connect

```mermaid
flowchart LR
  CX["<b>CaP-X</b>, in the workshop's image:<br/>the written program, SAM 3,<br/>the grasp, the PyRoKI solver.<br/>Opens port 9000"]:::program
  BR["<b>The bridge</b> (robots_realtime),<br/>not in the image,<br/>on a computer with a<br/>real-time kernel:<br/>connects to port 9000,<br/>torque loop at 300 Hz<br/>with panda-py on libfranka"]:::program
  CAM(["📷 ZED stereo camera<br/>and the file with its pose"]):::input
  ARM(["🦾 Franka arm,<br/>through its control box"]):::input
  GR(["Robotiq gripper,<br/>on a serial port"]):::input
  CX -- "seven joint angles, gripper opening" --> BR
  BR -. "joint angles, colour and depth picture, camera pose" .-> CX
  CAM --> BR
  BR --> ARM
  BR --> GR
  classDef program fill:#dff0df,stroke:#3b7a3b,stroke-width:2px,color:#000
  classDef input fill:#fffbe6,stroke:#8a7a2a,color:#000
```

- **CaP-X never talks to the arm.** In the place of the simulator it opens
  port 9000 and waits. The bridge connects to that port. In every exchange
  the bridge sends what it measured (seven joint angles and the gripper, the
  camera's colour picture, its depth picture, its lens values and its pose)
  and gets back the latest command (seven joint angles and the gripper's
  opening).
- **The written program does not change.** It calls the same functions as in
  the simulator. `get_object_pose` and `sample_grasp_pose` find the object
  with SAM 3 in the camera's picture and place it with the depth picture and
  the camera's pose (`control.py:257-260`). `goto_pose` asks the PyRoKI
  solver for joint angles and sends them.
- **A motion counts as done by the arm's own joint angles.** `goto_pose`
  waits until the seven reported angles are together within 0.051 rad of the
  command, or until 350 rounds of 10 ms have passed, and goes on in either
  case (`franka_real.py:190-237`).
- **The bridge needs a real-time kernel, and it may run on another
  computer.** Only the computer that runs the bridge must have a real-time
  kernel ([Required: a real-time kernel](#real-robot-rt-kernel)); CaP-X and
  the models need none. The settings file of the Ryzers package says that
  the container uses the computer's own network
  (`packages/robotics/capx/config.yaml:32-33`), so CaP-X's port 9000 is a
  port of the computer, and a bridge on a second computer can connect to it.

<a id="real-robot-rt-kernel"></a>
### Required: a real-time kernel on the computer that drives the arm

> **The computer that runs the bridge must run Linux with a real-time
> kernel.** A real-time kernel is a Linux kernel built with the option
> `PREEMPT_RT`; it lets a program with real-time priority run within a
> bounded delay, which an ordinary kernel does not promise. This is Franka's
> own requirement for every program that commands the arm through its
> control interface. None of the three code bases mentions it in its
> instructions for the real arm, and none checks it in its code. This
> computer does not meet it.

- **Who requires it.** Franka's page
  "[Minimum system and network requirements](https://frankarobotics.github.io/docs/doc/libfranka/docs/system_requirements.html)"
  gives the operating system of the workstation as "Linux with PREEMPT_RT
  patched kernel". Its page
  "[Setting up the real-time kernel](https://frankarobotics.github.io/docs/doc/libfranka/docs/real_time_kernel.html)"
  says: "the controller program on the workstation PC must run with
  real-time priority under a `PREEMPT_RT` kernel".
- **Why.** The arm exchanges data with the workstation 1,000 times a second.
  Franka's page asks that the network round trip, the workstation's control
  loop and the arm's own processing together take less than 1 ms. A torque
  command that comes later is dropped, and the arm repeats the last torques.
  After 20 dropped commands in a row the arm stops with the error
  `communication_constraints_violation`.
- **Which computer.** Only the one that runs the bridge. The loop that sends
  the torques runs there, inside panda-py and libfranka. CaP-X, the models
  and the solver send joint angles to the bridge over an ordinary network
  connection and need no real-time kernel. That leaves two layouts:
  - one computer with a real-time kernel for everything;
  - a second computer with a real-time kernel for the bridge, cabled to the
    arm's control box, and this computer for CaP-X and the models. The
    bridge's session file must then name the computer that runs CaP-X: its
    `client_host` is shipped as `"0.0.0.0"`, which names no other computer
    (`configs/franka/franka_robotiq_client.yaml:15`).
- **Nothing in the software refuses an ordinary kernel.** libfranka by
  itself does: unless told otherwise it opens the arm with the setting
  `kEnforce`, and the start of a control loop then fails with "libfranka:
  Running kernel does not have realtime capabilities."
  ([libfranka 0.10.0](https://github.com/frankarobotics/libfranka/tree/0.10.0),
  `include/franka/robot.h:84`, `src/control_loop.cpp:69-76`). But panda-py
  opens the arm with the setting `kIgnore` unless told otherwise
  ([panda-py 0.7.5](https://github.com/JeanElsner/panda-py/tree/v0.7.5),
  `src/_core.cpp:127-130`), and the bridge does not tell it otherwise
  (`robots_realtime/robots/franka_osc.py:112`). By the code, the bridge
  therefore starts on an ordinary kernel, and the missing guarantee shows
  only later, as dropped commands and stops of the arm. This was not tried.
- **How to tell.** Franka's page: after the start of the computer `uname -a`
  "should include `PREEMPT RT`", and `/sys/kernel/realtime` "should exist
  and contain `1`". libfranka reads that same file
  (`src/control_tools.cpp:25-34`).

  ```bash
  uname -a                   # the kernel's build line; Franka's page looks for "PREEMPT RT" in it
  cat /sys/kernel/realtime   # prints 1 on a real-time kernel
  ```

- **How to get it, by Franka's page.** For Ubuntu 22.04 and 24.04 Franka
  recommends the real-time kernel of Ubuntu Pro. The other way it describes
  is to patch a kernel by hand, which it tested with kernel 6.8.0.
  Afterwards the user that runs the bridge is put into a group `realtime`
  that is allowed real-time priority 99 and locked memory (the page's
  section "Allowing Real-Time Permissions").
- **This computer, checked on 11 December 2026.** Ubuntu 24.04.5 with kernel
  `7.0.0-38-generic`. Its build settings say `# CONFIG_PREEMPT_RT is not
  set` and `CONFIG_PREEMPT_DYNAMIC=y` (`/boot/config-7.0.0-38-generic`), the
  file `/sys/kernel/realtime` does not exist, and no real-time kernel
  package is installed. By Franka's requirement the bridge should not drive
  an arm from this computer as it is. Replacing the kernel is a change of
  the system that this workshop did not make, and whether ROCm, on which
  every model of this workshop runs, works under a real-time kernel was not
  checked. The second layout above leaves this computer as it is.

### The steps, as CaP-X's instructions give them

From `docs/real-franka.md`, with what the bridge's files and Franka's pages
add:

1. **Prepare the computer that runs the bridge, and the arm.** That computer
   must run a real-time kernel
   ([Required: a real-time kernel](#real-robot-rt-kernel)); CaP-X's
   instructions do not say so. Franka's control interface (FCI, the Franka
   Control Interface) must be switched on, and that computer is connected by
   cable to the LAN port of the arm's control box. The bridge looks for the
   arm at the address `172.16.0.1`
   (`robot_configs/franka/franka_robotiq_gripper.yaml`).
2. **Test the bridge alone**, without CaP-X, from a clone of robots_realtime:

   ```bash
   uv run rr-session configs/franka/franka_robotiq_viser_teleop.yaml
   ```

3. **Tell the bridge where the camera is.** Copy
   `configs/camera_extrinsics/autolab_franka_zed_top.yaml`, enter the
   position (in meters) and the three angles (in radians) of your camera in
   the frame of the robot's base, and name the copy as `extrinsics_file` in
   `configs/franka/franka_robotiq_client.yaml`. The camera's serial number
   (`device_id`) is set in the same file. The values have to be measured;
   see [What is missing](#real-robot-missing).
4. **Start CaP-X with the settings file of the real arm.** CaP-X's
   instructions give `uv run --no-sync --active capx/envs/launch.py
   --config-path env_configs/real/real.yaml`. In the workshop's image CaP-X
   is installed with pip, and this workshop's launcher starts the same
   program as `python3 capx/envs/launch.py` with the address and name of the
   local model server (`scripts/capx_cubes_gemini_writer_in_ryzers.sh:296-301`).
5. **Start the bridge** when CaP-X prints `Waiting for observation from real
   environment...`:

   ```bash
   uv run rr-session configs/franka/franka_robotiq_client.yaml
   ```

6. **Watch the run** on CaP-X's web page, `http://localhost:8200`.

The settings file of the real arm switches on CaP-X's picture comparison
between two programs (`use_img_differencing: true`, `real.yaml:54`). That is
the loop this workshop tested in the simulator and left out
([The programming phase](#programming-phase)); it needs a second model that
describes pictures.

### What this path asks for, set against this computer

Checked on 11 December 2026. Franka's requirements are from its pages
"[Minimum system and network requirements](https://frankarobotics.github.io/docs/doc/libfranka/docs/system_requirements.html)"
and
"[Setting up the real-time kernel](https://frankarobotics.github.io/docs/doc/libfranka/docs/real_time_kernel.html)".

| Asked for | This computer | Can run here |
|---|---|---|
| A Franka arm with its control interface switched on, on a direct cable | No arm is connected: the wired network adapter is on the local network, and it has no address in the network where the bridge's file expects the arm (`172.16.0.1`) | No arm here |
| **A real-time kernel (`PREEMPT_RT`) on the computer that runs the bridge.** Franka requires it ([Required: a real-time kernel](#real-robot-rt-kernel)) | Kernel `7.0.0-38-generic`: `CONFIG_PREEMPT_RT` is not set, and the file `/sys/kernel/realtime` does not exist | **No.** The bridge needs a real-time kernel on this computer or a second computer that has one |
| libfranka in the version that fits the arm's system version. The bridge ships panda-py 0.7.5 built on libfranka 0.10.0 (`pyproject.toml:67`). [panda-py's README](https://github.com/JeanElsner/panda-py#libfranka-version) says that the older arm (Franka Emika Robot, formerly "Panda") supports libfranka below 0.10 and that the Franka Research 3 requires 0.10 or later, and it offers one archive per group of system versions (from 5.2.0, from 5.5.0, from 5.7.0, from 5.7.2, from 5.9.0). By that, the shipped build is for a Franka Research 3, although CaP-X's instructions say "Franka Panda" | No arm, so no system version to compare | To be checked on the arm; an arm with another system version needs another panda-py archive |
| Python 3.11 for the bridge (`pyproject.toml:10`) | uv has CPython 3.11.15 | Yes |
| A Robotiq gripper on a serial port. CaP-X's functions for the real arm are set to its length | None attached | Not here |
| A stereo camera that gives depth in meters. The shipped session uses a ZED camera through Stereolabs' software (the bridge ships its Python package `pyzed` 5.1) | No such camera on USB, and Stereolabs' software is not installed (`/usr/local/zed` does not exist). Stereolabs' [install page](https://www.stereolabs.com/docs/installation/linux) states that this software needs CUDA. The software is closed, so that statement could not be checked in its code, and nothing was tried here. Two ways that do not need that software: Stereolabs' open driver [zed-open-capture](https://github.com/stereolabs/zed-open-capture), whose README says it "doesn't require CUDA", reads the camera's two pictures, and depth is then computed with OpenCV as in its example; and the bridge has a RealSense driver with depth. The bridge has no driver for the first, and only its ZED driver reads the file with the camera's pose | Not measured here |
| SAM 3, Contact-GraspNet and the solver, as in the simulator | They ran here in every trial of this workshop | Yes |

<a id="real-robot-missing"></a>
### What is missing

- **Any word about the real-time kernel, and any check for it.** The word
  "kernel" does not occur in CaP-X's instructions for the real arm, in the
  bridge's README or in GaP's pages on real robots, and the bridge starts
  without a real-time kernel
  ([Required: a real-time kernel](#real-robot-rt-kernel)).
- **A measurement of the camera's pose.** No code base has a tool for it.
  CaP-X's instructions say only that the values "must match your physical
  camera mounting" and that a poor calibration shifts the grasps away from
  the objects. The usual way to measure them is a board with printed markers
  (a ChArUco board) on the gripper, pictures of it from a number of arm
  poses, and OpenCV's function `calibrateHandEye`, whose
  [documentation](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)
  describes this case of a fixed camera and a pattern on the arm's hand. The
  instructions of the DROID robot setup,
  "[Calibrating Cameras](https://droid-dataset.github.io/droid/example-workflows/calibrating-cameras.html)",
  work with such a board on the gripper.
- **The gripper's data on the arm itself.** For a gripper that is not
  Franka's own, the arm's system takes a file with the gripper's mass,
  center of mass, inertia and its offset from the flange, uploaded in the
  arm's web interface
  ([End effector commissioning](https://download.franka.de/ride-cli-doc-v1.1.1/end_effector_commissioning.html)).
  Neither CaP-X's instructions nor GaP's pages on real robots mention this
  step.
- **A check that the task is done.** On the real arm CaP-X's reward is
  always 0 and "task completed" always false (`franka_real.py:271-283`). A
  run ends when the language model answers `FINISH`; a person judges the
  result.
- **Limits for the arm.** `goto_pose` solves for joint angles and sends them
  straight to the arm; on the real arm it asks the solver from scratch for
  every point (`control.py:450-453`, `:477-480`), so two neighbouring points
  can get joint angles far from each other. The bridge raises the arm's own
  collision thresholds to 100 on every joint and axis (`franka_osc.py:137`).
  What bounds a motion is the bridge's control loop: it never acts on more
  than 0.08 m and 0.2 rad of the distance that remains to the command, and
  it caps the torque (`franka_osc.py:29-30`, `:209-216`, `:259`). GaP's safety page says the
  same of its path: no collision detection, no force limit, no fence around
  the workspace.
- **A safe first command in CaP-X.** Until the written program sends its
  first command, CaP-X answers the bridge with an empty one
  (`capx/utils/msgpack_server_client_utils.py:37`, `franka_real.py:112-117`),
  and the bridge's client then follows its own handle
  (`robots_realtime/agents/client/franka_osc_client_cartesian.py:257-259`).
  GaP's documents describe this as able to jolt the arm at the start; GaP
  sends a hold command from the beginning
  (`docs/source/real-robots/connectors.md`, "Startup ordering").
- **A lock on port 9000.** CaP-X opens it on every network address of the
  computer and accepts any client (`franka_real.py:112`). GaP's class opens
  it for the same computer only, unless told otherwise
  (`gap/envs/franka_real_env.py:51-58`).
- **This workshop's four repairs on the real arm.** They were built and
  measured in the simulator. The cube position and the grasp (repairs 1 and
  2) are registered with the simulator's values
  (`scripts/capx_franka_api_with_fixes.py:388`); the prompt rule (repair 3)
  belongs to the stacking task's prompt, and the settings file of the real
  arm has its own; the solver repair (repair 4) leaves the branch for the
  real arm unchanged (`issues/capx-goto-pose-repeat-solver.md`). Whether any
  of them helps on a real arm is not measured.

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
  [the four repairs in short](RESULTS.md#the-four-repairs-in-short-6-december-2026).
- [RESEARCH.md](RESEARCH.md): the models evaluated,
  [what we fixed in CaP-X and what each fix gained](RESEARCH.md#what-we-fixed-and-what-each-fix-gained-in-cube-stacking), the
  test of the back prompting suspicion, the other measured setups, and what
  the papers and documents of CaP-X and GaP say beside the results.
- [PROGRAM_EXAMPLES.md](PROGRAM_EXAMPLES.md): CaP-X programs written by a
  human and written by a language model, side by side.
- `media/`: the recording of the ten trials shown above.
- `issues/`: the two reports written for CaP-X's repository, each with the
  proposed change as a patch file: the prompt rule (a draft; no report on it
  is open) and the change to `goto_pose`
  ([CaP-X issue 41](https://github.com/capgym/cap-x/issues/41), open).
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
[RESEARCH.md](RESEARCH.md); the licences are in [Licences](#licences).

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

- [CaP-X issue 41](https://github.com/capgym/cap-x/issues/41): `goto_pose`
  asks its solver once, and one answer can leave the hand beside the point
  (repair 4).
- No report is open on: the box fit behind the cube position (repair 1), the
  grasp (repair 2), the step missing from the task prompt (repair 3; a draft
  is in `issues/`), and the faults listed at the end of
  [the four repairs in short](RESULTS.md#the-four-repairs-in-short-6-december-2026).
- Nothing about the four faults is reported to Ryzers, whose package builds
  this CaP-X code and so has them too. Its six issues were listed on
  7 December 2026; the one from this workshop,
  [Ryzers issue 110](https://github.com/AMDResearch/Ryzers/issues/110), is
  about the default model name of the GaP package.
