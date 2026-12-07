# Research: what CaP-X and GaP can add to controlling a Franka arm

Written on 4 December 2026; the runs of 5 December 2026 and the
comparison of the two picture models in [Finding 6](#finding-6) were
added that day. On 6 December 2026 four causes of the failed cube
stacking were measured and repaired; what the CaP-X paper and CaP-X's
repository say about each is in [Finding 7](#finding-7), and sentences of
the earlier findings that these measurements overtook are marked where
they stand. The measured figures of this workshop are in
[RESULTS.md](RESULTS.md); this file sets them beside what the two methods'
own papers and documents say, and beside what other papers report.

On the evening of 6 December 2026 three chapters and two lists were moved
here from the workshop's [README](README.md), which now only points to them:
[Models evaluated](#models-evaluated),
[The problems found in CaP-X and in its prompt, and how they were fixed](#problems-and-fixes)
with [How to read the counts of stacked trials](#reading-the-counts) and
[Limits that this workshop measured](#limits), and
[Other measured setups](#other-measured-setups) with the
[rules of the baseline](#baseline-rules). The table
[Stacked trials with each repair added in turn](#stacked-per-repair)
followed later the same evening.

On 7 December 2026 a paragraph of [Finding 6](#finding-6) was brought up
to date: it still gave a test of Gemini that Google's daily limit had cut
off on 4 December as the state, although the test was completed on 5
December. The comparison of the two picture models now stands in short at
the head of that finding:
[Gemma 4 E4B against Gemini 3.1 Flash-Lite](#gemma-against-gemini).

- **CaP-X** (Code-as-Policy): a language model writes a Python program that
  moves the arm.
- **GaP** (Graph-as-Policy): language models write a graph of skills. The
  graph is checked, stored, and then run.
- **VLA** (vision-language-action model): a trained network that turns
  camera pictures and a sentence directly into arm motion. Examples named
  below: π0.5, MolmoAct2, SmolVLA.
- **VLM** (vision-language model, called "picture model" in this file): a
  model that takes a picture and a text and answers in text. Examples
  below: Gemma 4 E4B, Gemini 3.1 Flash-Lite.

<a id="models-evaluated"></a>
## Models evaluated

What works and what does not, in short. Every count is in
[RESULTS.md](RESULTS.md).

- **GPT-OSS-20B writes the robot program, on this computer.** With CaP-X as
  shipped its programs stacked the cube in 1 and 2 of 10 trials. With the
  four repairs they stacked it in 10 of 10, twice
  ([the problems and their fixes](#problems-and-fixes)).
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
  ([Finding 6](#finding-6)).
- **Gemma 4 E4B against Gemini 3.1 Flash-Lite as the picture model.** Asked
  directly whether the red cube is on the green cube, Gemini was right in
  114 of 114 answers and Gemma in 65 of 114. To the request CaP-X itself
  sends in a run, Gemini was right in 21 of 30 answers and Gemma in 15 to
  16 of 30. Nearly all of Gemma's errors are one error: it says
  "stacked" when the red cube lies on the table near the green cube
  ([the comparison](#gemma-against-gemini)).
- **No VLA (vision-language-action model) is run here.** The arm is moved by
  the written program, SAM 3 and a joint solver. VLAs appear only as
  published figures ([Finding 4](#finding-4)).
- **GaP (Graph-as-Policy)**, the second method Ryzers ships for this arm, was
  measured as shipped: its two shipped graphs succeeded in 15 of 15 runs with
  a local picture model; writing a new graph with a small local model failed
  ([Other measured setups](#other-measured-setups)).

<a id="problems-and-fixes"></a>
## The problems found in CaP-X and in its prompt, and how they were fixed

With CaP-X as shipped, the programs GPT-OSS-20B wrote stacked the cube in 1
and 2 of 10 trials, and CaP-X's own human-written reference program in 4 to 9
of 10. Four things lost the trials: three in CaP-X's functions and one in
its prompt. Each was measured on its own before it was repaired. With all
four repaired, GPT-OSS-20B's programs stacked the cube in 10 of 10 trials,
twice.

This chapter says what was wrong and what was done. The measurements, the
code of each repair and its tests are in `RESULTS.md`,
[The four repairs in short](RESULTS.md#repairs). What the CaP-X paper and
CaP-X's repository say about the same four things is in
[Finding 7](#finding-7).

| | Problem in CaP-X as shipped | How it was fixed | What the fix gained (ten trials per run) |
|---|---|---|---|
| 1 | **The cube's position.** CaP-X lets open3d fit a box around the depth points under SAM 3's mask. The fitted box's center lay 7 to 17 mm from the cube's center and changed when the points were moved by 0.001 mm. SAM 3 was not the cause | A box along the axes of the robot's base around the same points. Its center is within 1.5 mm of the cube's center in each direction, the same every time | The position is right. Alone it gained no trial: the reference program stacked 5, 6 and 6 of 10, because its trials were lost at the grasp |
| 2 | **The grasp.** CaP-X takes the best-scored grasp of its grasp planner (Contact-GraspNet). The grasps were 2 to 35 mm off the cube's center and tilted 6 to 66 degrees | The gripper comes straight down at the measured center, turned so that the two fingers close on two opposite faces | Reference program: 31 of 31 trials, against 17 of 31 with the planner |
| 3 | **The prompt.** Nothing in it says what to do after the cube is released. The written programs sent the arm to its home pose at once, and the hand took the cube off again | One rule added to the prompt: move the gripper straight up first | GPT-OSS-20B: 9 and 10 of 10, against 6 and 3 of 10 without the rule |
| 4 | **The question to the joint solver.** CaP-X's `goto_pose` asks its inverse-kinematics solver (the program that turns a point for the hand into angles for the arm's seven joints) once per point. One answer could leave the hand up to 58 mm beside the point | `goto_pose` asks again until the answer no longer changes, and tells the solver where the arm stands when there is no earlier answer | Every answer put the hand on its point (0 of 122 off, against 15 of 60). Stacked 10 and 10 of 10; no gain in stacked trials is claimed against 9 and 10 of 10 |

Repairs 1 to 3 edit no file of CaP-X: they reach it through a run's
settings file. Repair 4 is one patch to one file of CaP-X, applied only
inside a run's container.

<a id="stacked-per-repair"></a>
### Stacked trials with each repair added in turn

This table is the workshop's ablation study (the same test repeated while
one part at a time is added or taken away). The repairs were added one
after the other, in the order they were found. Only the cube position was
also measured on its own. All runs were measured with SAM 3 finding the
cubes. Each cell lists every ten-trial run of that kind; the single trials
run first to time each kind are in `RESULTS.md`.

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

<a id="reading-the-counts"></a>
### How to read the counts of stacked trials

The count of every ten-trial run is in the table above and in `RESULTS.md`,
[The four repairs in short](RESULTS.md#repairs).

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
  the human-written program 73 % and 98 % (its Figure 17, page 27; the
  whole row is in [Finding 4](#finding-4)).

### The prompt: what it holds, what it leaves out, and how the rule was added

**What CaP-X sends the program writer** (read from the prompt CaP-X saved
for the run of 6 December 2026, 16:31): one system line ("You are a
helpful assistant that generates Python code to directly solve the
task."), then one text with the goal ("Pick up the red cube and gently
stack it on top of the green cube, then release it."), a list of "Key
rules", the line "Write ONLY executable Python code", and under "APIs:"
the signature and the description of each of the six functions. It is
text only; no picture is sent.

**What the shipped prompt leaves out.** Its six rules
(`capx/envs/tasks/franka/franka_pick_place.py:8-13`) name the cube's
side length, the orientation for placing, the approach from above, the
lift after the grasp, the stacking height and the controlled descent.
None says what to do after the release. CaP-X's own reference program,
in the same file, moves the gripper 0.1 m straight up at that point
(lines 44 to 47).

**What the missing rule did.** Where `home_pose` is offered, all 32 saved
programs by GPT-OSS-20B ended with it, 23 of them straight from the
release. `home_pose()` moves all seven joints at once, so the hand does
not rise first: in the one run that measured it, that move knocked 6 of
7 well-placed cubes off the green cube.

**The fix.** One line is added as the last of the Key rules: "After
releasing the cube, retract the gripper straight up (at least +0.1m in
Z) before any other motion." It reaches CaP-X through the settings
file's `prompt`, the place CaP-X provides for a task prompt of one's own
(`capx/envs/tasks/base.py:106-110`). All 22 programs of the first four
runs with the rule moved the gripper up first, and no cube was knocked
off.

**Reported?** No report on the rule is open at CaP-X. A draft of one, with
the change to CaP-X's task file as a patch, is in this workshop's folder
`issues/`.

**A second gap in the prompt, read and not fixed.** CaP-X's two settings
files for cube stacking with its low-level functions
(`franka_robosuite_cube_stack_reduced_api.yaml` and
`franka_robosuite_cube_stack_reduced_api_exampleless.yaml`; the paper's
settings S3 and S4) take the same prompt; each says "prompt is inherited
from FrankaPickPlaceCodeEnv class default". The first two rules of that
prompt name `get_object_pose` and `sample_grasp_pose`. The low-level
function set offers neither: the two files that define it
(`capx/integrations/franka/control_reduced.py` and
`control_reduced_exampleless.py`) do not hold these names. So in these
settings the prompt tells the writer about functions it cannot call.
Read on 6 December 2026 in a copy of CaP-X at commit `acac62f`; the image
in use here holds commit `53e9966`. Measured here as shipped on 4
December 2026 with the set without usage examples: 1 of 10 stacked, and
seven of the ten programs stopped with an error, one of them because it
called `get_object_pose`
([the runs](RESULTS.md#runs-of-4-december-2026-from-this-workshop)).
How many trials this gap costs was not measured, and nothing was changed
for it.

### Found on the way and not fixed

These are listed with their places in CaP-X's code at the end of
[The four repairs in short](RESULTS.md#repairs). None was reported to
CaP-X's authors.

- The first picture of a trial is older than the simulator: it shows both
  cubes 11.5 mm above where they rest. This workshop's cube position and
  grasp renew the picture themselves.
- CaP-X reads the cube's orientation from the simulator in the wrong
  order. The position is not affected.
- CaP-X keeps the best of SAM 3's masks whatever its score.
- CaP-X's motion to a point ends with the hand still up to 7 mm from it.
  No lost trial was traced to this.
- CaP-X keeps the solver's last answer from one trial to the next.
- The solver alone still misses 6 of 490 targets. None occurred in the
  robot runs.

<a id="limits"></a>
### Limits that this workshop measured

- One task in one simulator. No other CaP-X task and no real robot was run
  with the repairs.
- The straight-down grasp fits an object that stands flat, is narrower than
  the open gripper and can be reached from above. It does not replace a grasp
  planner for other shapes.
- Asked on its own for 490 targets a cube task can need, the solver still
  misses 6 (the hand turned 45 degrees, 0.60 to 0.70 m from the robot's
  base). None occurred in the robot runs.
- With several turns, a picture model's verdict could not decide when the
  stacking was finished ([Finding 6](#finding-6)).

What else the four repairs do not show is listed at the end of
[Finding 7](#finding-7).

## Main conclusion

> **For stacking cubes, GaP as it ships adds nothing today. What GaP adds
> is for a different kind of job: the same pick-and-place task repeated
> many times with objects in changing places, run from a stored graph that
> no longer needs the model that wrote it.**

Three facts carry this:

1. **GaP ships no stacking.** Its first version is limited to
   pick-and-place into a container ([Finding 1](#finding-1)).
2. **What GaP ships works here; writing a new graph did not.** Its two
   shipped graphs succeeded in 15 of 15 runs with a local picture model.
   The local model wrote no valid graph for a bowl stacking task
   ([Finding 2](#finding-2)).
3. **For cube stacking, the published code-writing methods already report
   98 %** on the same simulator task, with large hosted models
   ([Finding 4](#finding-4)). The low counts of this workshop (2 of 10)
   come from the small local model that writes the program and from the
   models that find the cubes, not from the method. With a hosted writer
   over several turns the count was 3 of 10; there the decision when to
   stop failed. With that decision taken from a measurement of the two
   cubes instead of a picture model's description, the count was 9 of 10
   in one run ([Finding 6](#finding-6)).

   **Corrected on 6 December 2026.** The sentence above on where the low
   counts come from was a guess and is wrong. Measured since
   ([Finding 7](#finding-7)): SAM 3 finds the cubes; the losses came from
   four things in CaP-X as shipped (the box it fits around the cube's
   points, the grasp it takes from its grasp planner, a step its prompt
   leaves out, and its joint solver being asked once). With these four
   repaired, the same small local model, GPT-OSS-20B, stacked 10 of 10
   twice, with one program per trial and no hosted model.

On 4 December 2026 the user reported that a parallel agent session had
concluded that GaP adds no value for stacking, and decided that cube
stacking on the Franka arm goes on with CaP-X. That session's reasoning
for the conclusion is not in its record; the three facts above are what
this file can show for it.

## How this file was made

- Run on this computer: everything in [RESULTS.md](RESULTS.md).
- Read in full on 4 December 2026, in a copy of GaP at commit `a7bdaf3`
  (the commit the Ryzers package pins): `docs/source/getting-started/overview.md`,
  `docs/source/developers/roadmap.md`, `docs/source/examples/index.md`,
  `real-franka-pick-place.md`, `steered-policy.md`, `collect-and-train.md`,
  `docs/source/real-robots/connectors.md` and `safety.md`,
  `docs/robosuite-connector.md`; the Ryzers package's `README.md` and the
  list in its `patch_skills.py:22-39`. File and line numbers below refer to
  these.
- Opened on 4 December 2026, the text version of each paper: GaP
  ([arXiv 2607.05369](https://arxiv.org/abs/2607.05369)), CaP-X
  ([arXiv 2603.22435](https://arxiv.org/abs/2603.22435)), RoboAuto
  ([arXiv 2610.36533](https://arxiv.org/abs/2610.36533)), a meta-analysis
  of manipulation benchmarks
  ([arXiv 2611.37509](https://arxiv.org/abs/2611.37509)) and a study of
  harness design ([arXiv 2611.34778](https://arxiv.org/abs/2611.34778)).
  Only the passages and tables quoted below were read, not the whole
  papers. Charts were not read.
- Read again on 6 December 2026, this time with its charts: the CaP-X
  paper, version 2 of 2 July 2026, 58 pages. Read in full: the main
  text, appendices A to E, F.1, H.4, H.5, I.3 and K. Read in parts or
  searched only: appendices F.2, G, H.1 to H.3, I.1, I.2 and J. Its
  Figure 17 (page 27) gives the result of every model in every test
  setting; see "The CaP-X paper's own figures for cube stacking" in
  [Finding 4](#finding-4).
- Read on the evening of 6 December 2026 for [Finding 7](#finding-7),
  each as the text of the whole page (`pdftotext -layout`, one file per
  page): pages 3, 17, 27, 34, 40 to 43, 46, 48 to 51, 54 and 56 to 58 of
  the same PDF. Every page number in Finding 7 is one of these. Also
  read: CaP-X's code in a copy of its repository at commit `acac62f` (the
  files named in Finding 7; the image in use here holds commit
  `53e9966`), the history of its cube stacking task file, and three
  threads of its repository: issues 25 and 29 and pull request 26. These
  threads are other people's reports. They are quoted as such; none of
  their figures was reproduced here.
- Read on 4 December 2026 for [Finding 6](#finding-6): Google's pages for
  Gemma 4 on [best practices](https://gemma.ai/get-started/best-practices/),
  [prompt formatting](https://gemma.ai/get-started/prompt-formatting/) and
  [image understanding](https://gemma.ai/get-started/capabilities/image/);
  CaP-X's code at commit `53e9966` and llama.cpp's at commit `ff067f7`
  (the commits in use here).
- Three answers of the parallel session were read. Each of its figures
  used here was looked up in its source; what could not be found is in
  [Not verified, not found](#not-verified-not-found).

<a id="finding-1"></a>
## Finding 1: GaP's first version is pick-and-place into a container; stacking is not in it

- GaP's roadmap draws the line of version 1 at "language → verified
  pick-and-place graphs on LIBERO and real Franka/UR hardware"
  (`roadmap.md:3-5`). LIBERO is a set of simulated tabletop tasks.
- Cut from version 1 and "planned to return": repairing a graph from
  failed runs, learned grasp planners, two-arm work, rehearsal in the
  Isaac simulator, and everything that is not pick-and-place: turning a
  stove knob, inserting a plug, tasks of many stages (`roadmap.md:30-50`).
- No skill description mentions stacking: the word "stack" is in none of
  the 33 `SKILL.md` files of the skills collection at commit `752dfbd`.
- GaP has a connector to robosuite, the simulator of CaP-X's cube
  stacking task, and its page names "Stack" among the tasks it serves.
  But "the host benchmark remains responsible for constructing its task"
  (`docs/robosuite-connector.md:23-25`, `:55-57`), GaP ships no example
  that does so, and the command `gap run --sim` reaches only the LIBERO
  suites (`docs/source/running/environments.md:62-64`). Running GaP on
  CaP-X's cube task would need code of our own. That is no longer "as
  shipped".
- The nearest shipped task is LIBERO's bowl stacking, for which a graph
  has to be written first ([Finding 2](#finding-2)).

<a id="finding-2"></a>
## Finding 2: measured here, GaP's shipped graphs are reliable with a small local model; writing a graph is not

From [RESULTS.md](RESULTS.md), all on this computer:

| What | Result |
|---|---|
| Soup can into the basket, shipped graph, Gemma 4 E4B local | 10 of 10 |
| Grocery packing (seven pick rounds), shipped graph, Gemma 4 E4B local | 5 of 5 |
| The same two graphs with Gemini 3.1 Flash-Lite, Google free tier | 9 of 10 twice, and 2 of 2 |
| `gap generate` for "stack the middle black bowl on the back black bowl", writer Gemma 4 E4B local | no valid graph after GaP's three attempts, 1,105 s |

What the figures do and do not show:

- The ten soup-can runs are one scene. `gap run` starts every run from
  the same starting state, and GaP replays the picture model's answers
  from the first run. The grasp and the placing repeated ten times; the
  picture model was judged once.
- In that one judgement Gemma was wrong and Gemini right. To GaP's
  yes-or-no check of the close-up Gemma answered "NO" twice, Gemini
  "YES". The simulator's own record names the held object
  `alphabet_soup` (line 91 of `run_02.log`, `run_06.log` and `run_08.log`
  in `outputs/quickstart-20261204-132148/`), so "YES" was the right
  answer. GaP went on with its cautious default and the run succeeded
  either way.
- Both failed Gemini runs ended because Google did not answer.
- A grocery run took 1,023 to 1,243 seconds for seven pick rounds, that
  is about two and a half to three minutes per round.
- The GaP paper wrote its graphs with a hosted model: "For GaP and CaP-X,
  we use Gemini-3.1-Flash-Lite for LLM agents and VLM" (section 5.2). The
  Ryzers README's example uses `google/gemini-3.1-pro-preview`
  (`README.md:109-112`). Neither was tried here as the writer.

<a id="finding-3"></a>
## Finding 3: what the language model does in each method

- **Neither method replaces the motion.** In both, ordinary code finds
  the object (SAM 3, Grounding DINO), chooses a grasp and solves the
  inverse kinematics (joint angles computed from a target position).
- **CaP-X replaces the engineer who writes the robot program.** The model
  writes the program for every trial, so every trial depends on the
  writer. Measured here: with the simulator's own cube positions the
  local GPT-OSS-20B stacked 9 of 10; with SAM 3 finding the cubes 2 of 10,
  where CaP-X's human-written program reached 8 of 10.
- **GaP replaces hand-built task graphs.** The language model writes the
  graph once. While a graph runs, GaP asks only a picture model, to pick
  the target among detected boxes and to confirm a close-up. No file
  under `gap/runtime`, `gap/connector` or `gap/envs` imports the graph
  writer `gap.agent` (searched at commit `a7bdaf3`).
- **GaP's own argument against CaP-X** (`overview.md:67-80`): free-form
  Python from one agent is unstructured for repeated execution, "the
  context window grows, constraints are hard to obey", while a typed
  graph routes data explicitly and can be validated before it runs.

<a id="finding-4"></a>
## Finding 4: published figures; neither method leads overall

Cube stacking in robosuite, the task of this workshop:

| Source | Who writes the program | Cube stack |
|---|---|---|
| CaP-X paper, Table 4, simulation, 100 trials | Human expert | 73 % |
| CaP-X paper, Table 4 | Qwen 2.5 Coder 7B | 4 % |
| CaP-X paper, Table 4 | The same model after the paper's training (CaP-RL) | 44 % |
| CaP-X paper, Table 4, real Franka, 25 trials | Human expert / Qwen / Qwen after training | 84 % / 12 % / 76 % |
| RoboAuto paper, Table 11, 100 test scenes | RoboAuto / ASPIRE / CaP-Agent0 / RHO | 98 / 99 / 98 / 98 % |
| This workshop, 10 trials, SAM 3 finds the cubes | CaP-X's reference program / GPT-OSS-20B local | 8 of 10 / 2 of 10 |
| This workshop, 10 trials, SAM 3 finds the cubes, several turns ([Finding 6](#finding-6)) | Gemini 3.1 Flash-Lite, with Gemma 4 E4B local describing the pictures | 3 of 10 |
| The same, with the position check of this workshop deciding "finished" ([Finding 6](#finding-6)) | Gemini 3.1 Flash-Lite | 9 of 10 |

CaP-Agent0 is CaP-X's own agent with several turns, a skill library and
several hosted models in parallel. RoboAuto's Table 11 comes from a
search over programs with 45 rollouts on 15 training scenes before the
test (its Table 2). Under which setting it ran CaP-Agent0 was not read.

Ten trials place a method only roughly. CaP-X's reference program, the
same program each time, stacked 8 of 10 in the run of this table and 6
of 10 and 9 of 10 in two later runs ([Finding 6](#finding-6)).

### The CaP-X paper's own figures for cube stacking (read on 6 December 2026)

The paper's Figure 17 (page 27, "Complete Evaluation Matrix") gives the
share of stacked trials for every model in every test setting, 100
trials per cell. The numbers are text in the PDF
(`pdftotext -layout -f 27 -l 27`); each row holds 49 values, seven tasks
times seven settings, and the columns below follow that order. The human
row agrees with the paper's Table 4 (Cube Lift 93 %, Cube Stack 73 %,
Spill Wipe 100 %).

| Who writes the program | S1 | S2 | S3 | S4 | M1 | M2 | M3 |
|---|---|---|---|---|---|---|---|
| Human expert (the paper's authors) | 98 | 73 | 73 | 73 | – | – | – |
| Gemini-3-Pro | 97 | 37 | 47 | 41 | 67 | 58 | 87 |
| Claude Opus 4.5 | 99 | 25 | 39 | 18 | 37 | 15 | 75 |
| GPT-5.2 | 95 | 45 | 22 | 29 | 69 | 34 | 73 |
| GPT-5.1 | 97 | 48 | 8 | 5 | 40 | 31 | 66 |
| o1 | 90 | 48 | 21 | 9 | 53 | 47 | 75 |
| o4-mini | 98 | 58 | 19 | 17 | 50 | 44 | 75 |
| Claude Haiku 4.5 | 95 | 10 | 0 | 10 | 41 | 34 | 60 |
| GPT-OSS-120B | 98 | 48 | 28 | 9 | 51 | – | 83 |
| **GPT-OSS-20B** | **83** | **29** | 9 | 4 | 30 | – | 51 |
| Qwen3 235B | 95 | 15 | 9 | 0 | 31 | – | 63 |
| Kimi K2 | 60 | 30 | 2 | 5 | 31 | – | 64 |
| DeepSeek V3.1 | 77 | 33 | 7 | 13 | 44 | – | 74 |

The settings (the paper's Table 1):

- **S1**: one program per trial, CaP-X's high-level functions, cube
  positions taken from the simulator.
- **S2**: the same with the cubes found by perception models. This is
  the setting of this workshop's runs with one program per trial.
- **S3, S4**: low-level functions, with and without usage examples.
- **M1 to M3**: several programs per trial. After each program the
  writer gets the printed output and errors (M1), also the camera
  picture (M2), or a picture model's description of what changed (M3).
- CaP-Agent0 (low-level functions, several turns, a skill library, nine
  parallel requests to three hosted models) reaches 98 % on cube
  stacking (the paper's Table 5).

Set beside this workshop's counts (ten trials per run, from
[RESULTS.md](RESULTS.md); the last two rows were brought to the state of
the evening of 6 December 2026):

| Setting | Paper, human program | Here, CaP-X's reference program | Paper, GPT-OSS-20B | Here, GPT-OSS-20B |
|---|---|---|---|---|
| Cube positions from the simulator (S1) | 98 % | 10 of 10 | 83 % | 9 of 10 |
| Cubes found with SAM 3, CaP-X as shipped (S2) | 73 % | 4 to 9 of 10 in six runs | 29 % | 1 and 2 of 10 |
| The same with this workshop's cube position and grasp | – | 31 of 31 | – | 6 and 3 of 10 |
| The same with the rule "move up after the release" in the prompt | – | – | – | 9 and 10 of 10 |
| The same with CaP-X's `goto_pose` changed to ask its joint solver again, starting from the arm's joints | – | 10 of 10 | – | 10 and 10 of 10 |

What the paper says, and does not say, about these figures:

- The human programs are not first attempts. Seven of the authors wrote
  one program per task and setting and repeated "normal trial-and-error
  … until the program achieved high reliability" (appendix K.1); cube
  stacking took "a few hours".
- For the step from S1 to S2 the paper names "compounding perception
  and control errors" that "can cause otherwise correct programs to fail
  during execution" (section 5). It does not break them down.
- The words "retract" and "home_pose" are nowhere in the paper. Its one
  printed program for this task (appendix E, a model after the paper's
  training, in setting S1) ends at `open_gripper()`. (Two programs
  printed for other stacking tasks do move the hand up after the
  release; see [Finding 7](#finding-7).)
- Under future work the paper names "relying solely on inverse
  kinematics solutions that may be suboptimal when directly interpolated
  to in joint space" (appendix A, page 17).
- The three low-level `solve_ik` functions printed in appendix G (pages
  40 to 43) ask the solver up to 15 times and stop when two answers
  agree to 0.001. In the released code that loop stands commented out in
  `goto_pose` (`capx/integrations/franka/control.py:459-471` and
  `:486-498`), which asks once. An earlier version of this file said
  that it was not measured whether this is why the hand stops beside the
  point it is sent to. It was measured on 6 December 2026: it is one of
  two causes ([Finding 7](#finding-7)).

So CaP-X as shipped behaves here as the paper reports it, for the human
program and for GPT-OSS-20B, within what ten trials can show. The rows
with repairs are one to three runs of ten trials each; the paper's
cells are 100 trials.

GaP against other methods, the GaP paper's Table 1 (simulation, 100 task
instances per cell; the numbers were read from the text version of the
table, in the order of its heading):

| Method | LIBERO object | LIBERO-Pro object swap | Grocery order, objects moved within 20 × 20 cm | basket swap | permutation | all mixed | Packing, fixed | Packing, varied |
|---|---|---|---|---|---|---|---|---|
| CaP-X | – | 0.22 | 0.07 | 0.05 | 0.11 | 0.10 | 0.01 | 0.01 |
| π0.5 | 0.96 | 0.24 | 0.78 | 0.15 | 0.20 | 0.20 | 0.17 | 0.18 |
| MolmoAct2 | 0.97 | 0.43 | 0.90 | 0.26 | 0.10 | 0.20 | 0.18 | 0.18 |
| TipTop | 0.22 | 0.22 | 0.29 | 0.24 | 0.31 | 0.24 | 0.34 | 0.46 |
| π0.5 with GaP | 0.85 | 0.60 | 0.79 | 0.32 | 0.50 | 0.39 | 0.67 | 0.66 |
| MolmoAct2 with GaP | 0.70 | 0.62 | 0.84 | 0.58 | 0.39 | 0.66 | 0.59 | 0.59 |
| GaP | 0.95 | 0.95 | 0.95 | 0.97 | 0.93 | 0.97 | 0.99 | 0.98 |

TipTop is a system for task-and-motion planning. On a real Franka arm
(the paper's Table 2): grocery orders 25 of 25 for GaP against 8 of 25
for TipTop, packing 28 of 30 against 10 of 30, making popcorn 18 of 20
against 0 of 20.

How far these figures carry:

- They are the authors' own, on benchmarks the authors made. The paper
  says of its CaP-X row: "this is not a fair comparison as GaP is
  designed for Variational Automation where environment geometry is
  known" (section 5.2).
- The paper's limits, in its own words: "execution reliability is not yet
  at industry levels", execution times are "well below industry standards
  of 500 units per hour (7 seconds per instance)", and the benchmarks
  "focus on quasi-static pick-and-place operations" (section 6).
- CaP-X against a VLA under changed conditions (CaP-X paper, Table 2,
  LIBERO-PRO): with moved objects CaP-Agent0 reaches 0.22, 0.26 and 0.12
  on the object, goal and spatial suites, π0.5 0.17, 0.38 and 0.20. With
  a reworded task CaP-Agent0 reaches 0.18, 0.17 and 0.14, π0.5 0.01, 0.00
  and 0.01. So the code agent is clearly ahead only on rewording.
- Human-written programs average 88.5 % in CaP-X's single-turn test
  (CaP-X paper, Takeaway 1); the paper states that no model matches them
  there.
- Speed (CaP-X paper, Table 9 and the text below it): one round of code
  writing took 6.8 to 23.8 seconds with Gemini-3-Pro; a VLA takes about
  73 to 167 milliseconds per step. The paper itself calls the direct
  comparison misleading, because one program holds a whole sequence.
- Across benchmarks (the meta-analysis, 44 policies on one scale): first
  place goes to a VLA, WALL-OSS-1.0-lite; six of the eight best are
  world-action models; an agent built on a language model with no robot
  training, GPT-6-Astra, ranks sixth.
- Combining the two (the harness study, its summary table): on
  LIBERO-PRO, π0.5 alone reached 58.6; with a language model writing the
  code around it 82.2, 89.3 and 95.4, depending on the language model.
  On standard LIBERO, where π0.5 alone already reaches 97.2, nothing was
  gained (96.6, 97.5, 96.1). The largest gain the study states is 42.8
  points (its abstract; in its table of gains that figure stands for
  the benchmark VLABench with the strongest of three language models).

<a id="finding-5"></a>
## Finding 5: what GaP can add on a Franka arm

GaP's paper names its target "Variational Automation": between fixed
automation, which repeats identical motions, and a general-purpose robot.
The cell, the robot and the cameras are known; the objects differ in
shape and lie in different places (`overview.md:18-27`, `:52-66`). Its
examples: "sort packages, make coffee, build sandwiches"
(`overview.md:31-34`).

| Use | What GaP gives | Evidence | Can it run on this computer |
|---|---|---|---|
| **Clear the table / pack everything** | A graph with a loop: find the next item, grasp, place, ask a picture model "is everything packed?", repeat | Measured here: 5 of 5 runs, seven pick rounds each. Paper, real Franka: 28 of 30 | **Yes, it did**, with every model local |
| **Pick the described item among look-alikes in changing places** | Detection, then a picture model chooses and confirms the target; the motion is plain inverse kinematics | Measured here: 10 of 10 on one scene. Paper Table 1: 0.93 to 0.97 where π0.5 has 0.15 to 0.78 | Yes for the one shipped scene. The paper's varied scenes need `gap benchmark`, which writes a graph per task; not run |
| **A stored program that needs no language model** | The graph is a folder (`workflow.json`, scripts, checks) that can be read, compared and versioned. Runs 2 to 10 of the soup can took 34 to 36 s with no model request at all | Measured here | Yes |
| **A graph that places the arm above the right object and then hands over to a VLA** | "Steered policy": the graph does the finding and the approach, the VLA does the grasp | Paper Table 1: π0.5 rises from 0.24 to 0.60 and from 0.17 to 0.67. Same direction as the harness study above | Not as documented: the example asks for a CUDA graphics processor and a π0.5 server (`steered-policy.md:3-8`). This computer has no NVIDIA card. Whether it runs in the Ryzers image is not verified |
| **A graph as the teacher of a VLA** | A reliable graph runs many varied episodes; the simulator marks each as success or failure; the successful ones become a training set that maps "1:1 onto a LeRobot dataset" (`collect-and-train.md:9-14`, `:58-63`, `:78-83`) | Documented, with a shipped script. No figure published | Not verified. The page asks for CUDA (`:3-7`), but the graph it uses by default is the soup-can graph that ran here 10 of 10 |
| **The same graph on a real Franka arm** | A shipped example: every Jello box into a bucket, in a loop (`real-franka-pick-place.md:3-8`) | Paper Table 2 | Needs a real Franka Panda with a Robotiq gripper and a ZED camera (`:10-16`). None is known to be here |

In the paper but not in the shipped version 1, so not available to run:

- **Self-learning.** GaP rehearses a graph in simulation and rewrites it
  from the failures. Paper: making popcorn rose to 94 % in simulation,
  and cycle time fell by up to 57 % with no loss of success rate
  (sections 5.5 and 5.6). Cut from version 1 (`roadmap.md:30-32`,
  `:43-46`).
- **Two Franka arms lifting and flipping a crate together.** Paper: 143
  of 150 against 148 of 150 for a hand-engineered graph (section 5.8).
  Two-arm work is cut (`roadmap.md:41-42`).
- **Making popcorn**: turn a stove knob, move a pan, turn the knob back.
  Tasks that are not pick-and-place are cut (`roadmap.md:47-50`). The
  Ryzers README shows one generated step of it, a pan placed on a stove.
- **Inserting USB-C plugs**, on a UR5 arm with force sensing: 121 of 130
  (section 5.7).

What GaP does not give on a real arm, by its own documents:

- Its checks after each step compare with the simulator's state. On a
  real robot there is none, so "your graph's postconditions are simply
  not checked on hardware" (`connectors.md:90-95`). The real Franka
  example has "no automatic success check"
  (`real-franka-pick-place.md:142-146`).
- "No force/torque limiting, no speed scaling, no collision detection on
  real hardware"; moves by direct inverse kinematics have "no collision
  awareness" (`safety.md:102-107`).
- In the Ryzers image the planner that avoids collisions (cuRobo, which
  needs an NVIDIA card) is replaced: "It has no collision-aware planner"
  (Ryzers `README.md:84-85`), and ten skill folders are set aside
  (`patch_skills.py:22-39`).

<a id="finding-6"></a>
## Finding 6: a picture model's verdict cannot decide when the stacking is finished

<a id="gemma-against-gemini"></a>
### In short: Gemma 4 E4B against Gemini 3.1 Flash-Lite on the cube stacking pictures

Both picture models were asked about pictures that CaP-X saved in this
workshop's runs and whose truth is known. Every picture was asked three
times. Both tests are complete: every request was answered.

| What the model was asked | Pictures | Gemma 4 E4B, on this computer | Gemini 3.1 Flash-Lite, at Google |
|---|---|---|---|
| **A direct question about one picture**: is the red cube on the green cube? (5 December) | 38 pictures, 114 answers per model | **65 of 114 right** | **114 of 114 right** |
| **CaP-X's own request**, the one a run sends: describe what changed between the picture before a program and the picture after it (Gemma on 4 December, Gemini on 5 December) | The last two pictures of each of the ten trials of 4 December, 30 answers per model | **16 of 30 right** with the picture detail of the run (121 tokens per picture), 15 of 30 with more detail (576 tokens) | **21 of 30 right** |

- **Both recognise a real stack.** To the direct question each was right in
  39 of 39 answers. To CaP-X's request Gemma was right in 8 and 7 of 9,
  Gemini in 9 of 9.
- **They differ on a red cube that lies on the table near the green
  cube.** Asked directly about the pictures of 5 December in which the
  cubes are not stacked and their centers are at most 0.10 m apart, Gemma
  was right in 11 of 42 answers, Gemini in 42 of 42. For the seven
  trials of 4 December that did not stack (five with the cube beside,
  two with the cubes apart) Gemma was right in 4 of 21, Gemini in 21 of
  21. To CaP-X's request Gemma said "on top" in 13 of 15 answers for a
  cube lying beside, Gemini in 9 of 15.
- **Gemma makes one error, over and over.** It wrote STACKED in 88 of its
  114 direct answers where 39 were due. It is right where the cubes are
  stacked or far apart (11 of 12 for centers more than 0.10 m apart).
- **With Gemini the request decides, not the picture.** To CaP-X's request
  it called the cube "on top" in all three answers for three of the five
  trials in which it lay beside. Asked the direct question about the last
  picture of these same three trials, it answered NOT STACKED in 9 of 9.
- **Time and availability** (direct question). Gemma, which runs on this
  computer, answered in 0.7 seconds (median; longest 2.2). Gemini
  answered in 1.3 seconds (median; longest 35.9). Google refused 49
  tries during the 144 requests of 5 December; a relay of this workshop
  sent each again, and all were answered. On 4 December Google's daily
  limit of 500 requests had cut Gemini's first test off after 34 of 58
  requests; the part of it that the figures above use was repeated in
  full on 5 December.
- **What follows.** For this question Gemini 3.1 Flash-Lite is clearly the
  better picture model. Neither can be the judge inside CaP-X as it
  ships, because a run sends CaP-X's own request, and to that request
  Gemini too calls a cube lying beside "on top". This workshop therefore
  decides "finished" from a measurement of the two cubes.

How the answers were counted: a direct answer by its verdict STACKED or
NOT STACKED (seven of Gemma's answers by their last words; counted
strictly by the last line Gemma has 61 right). An answer to CaP-X's
request is a description; it was read by the agent that wrote this
finding, not by a second judge. The tests in full, with what they do not
cover, are below: [the first test of 4 December](#picture-model-alone) and
[the comparison of 5 December](#picture-models-compared).

### The run and the tests in full

Measured on 4 December 2026 with CaP-X's settings file
`franka_robosuite_cube_stack_multiturn_vdm.yaml`, used unchanged. In
these settings the program writer never gets a picture. After each
program CaP-X sends the picture from before and the picture from after
to a picture model, and hands that model's description to the writer as
text. The writer then answers "finish" or writes another program
(`capx/envs/trial.py:553-599`).

**The run.** Gemini 3.1 Flash-Lite (Google's free tier) wrote the
programs, Gemma 4 E4B on this computer described the pictures, SAM 3
found the cubes. Result: 3 of 10 stacked (CaP-X's `summaries.txt`:
average reward 0.316, 567.44 seconds).

**Why seven trials failed**, from the videos, the programs and the
pictures CaP-X saved:

- In five trials (4, 5, 8, 9 and 10) the writer answered "finish" while
  the red cube lay on the table beside the green cube, touching it or
  close to it. These are called the "beside" trials below.
- In trial 1 the writer finished with the cubes far apart. Trial 3 ran
  until the simulator's step limit.
- Before that, the first program of most trials did not stack: it missed
  or pushed the red cube, or let it go beside the green one. Why the
  grasps miss was not determined.

<a id="picture-model-alone"></a>
**The picture model was then tested alone**, on the saved pictures: the
last pair of pictures of each of the ten trials, each asked three times,
which makes 15 answers for the five beside trials, 6 for the two trials
with the cubes apart (1 and 3) and 9 for the three stacked trials (2, 6
and 7). CaP-X's question was taken from its own source file. Every
figure below comes from reading the answers; the reader was the agent
that wrote this finding, not a second judge.

| Model and request | Says "on top" for a cube lying beside (of 15) | Says "on top" for cubes apart (of 6) | Recognises a real stack (of 9) | Right answers (of 30) |
|---|---|---|---|---|
| Gemma 4 E4B, CaP-X's request, 121 tokens per picture (as in the run) | 13 | 0 | 8 | 16 |
| The same with 576 tokens per picture | 13 | 0 | 7 | 15 |
| 576 tokens, both pictures placed before the text | 6 | 3 | 6 | 18 |
| 576 tokens, pictures before the text, thinking on | 11 | 2 | 9 | 17 |
| 576 tokens, the current picture only, with a short question of our own | 11 | 2 | 9 | 17 |

The question of our own asked whether the green cube's top face is
covered, whether the red cube rests on the table or on the green cube,
and for a last line "STACKED" or "NOT STACKED".

**Gemini 3.1 Flash-Lite on the same request: cut off on 4 December,
completed on 5 December.** (This paragraph was brought up to date on 7
December 2026. Until then it gave only the cut-off test, as if trials 8
to 10 had never been asked.)

- On 4 December Gemini got CaP-X's request on the same pictures. Google's
  daily limit of 500 requests for this model was reached, and the test
  ended after 34 of its 58 requests: trials 1 to 6 in full and the first
  three picture pairs of trial 7. For the beside trials 4 and 5 Gemini
  said "on top" in 6 of 6 answers, for the cubes apart it was right in 6
  of 6, for the stacked trials 2 and 6 in 6 of 6. Trials 8, 9 and 10
  were not reached that day.
- On 5 December, with a new day's requests, the last pair of pictures of
  all ten trials was asked again, three times each, and all 30 requests
  were answered. Gemini was right in 21 of the 30 answers: it said "on
  top" for a cube lying beside in 9 of 15, never for the cubes apart,
  and recognised the stack in 9 of 9. For the six trials already asked
  in full on 4 December the verdicts were the same on both days. The
  table with Gemma beside it is in
  [the comparison of 5 December](#picture-models-compared).
- Not asked again: the earlier picture pairs of a trial, which the test
  of 4 December asked once each (28 of its 58 requests; Gemini answered
  16 of them before the limit). The tables of this finding count only
  the last pair of each trial.

**More picture detail changes nothing.**

- llama.cpp gives Gemma 4 between 40 and 280 tokens per picture unless
  told otherwise (`tools/mtmd/clip.cpp:1443`). CaP-X's picture of 512 by
  512 pixels then takes 121 tokens (measured: 123 prompt tokens with the
  two markers around a picture). The robot run used this default.
- Google names 70, 140, 280, 560 and 1120 as the supported budgets. With
  560 (`--image-min-tokens 560 --image-max-tokens 560`) llama.cpp
  enlarges the picture to 1152 by 1152 pixels and it takes 576 tokens
  (measured: 578). All of a picture's tokens must fit into one batch, so
  the server needs `-ub 1024`; without it, it aborts on the first
  picture. The host script of this workshop now starts Gemma this way.
- The enlargement is interpolation and adds no detail. CaP-X renders 512
  by 512 pixels, fixed in its code
  (`capx/envs/simulators/robosuite_base.py:57-58`).

**The picture itself is sufficient.** The camera (`robot0_robotview`,
`robosuite_base.py:53`) looks down on the table at an angle. A red cube
that stands on the green cube hides it; a red cube beside it does not.
Green pixels visible in a trial's last picture, as a share of its first
picture:

| What the last picture shows | Trials | Green pixels still visible |
|---|---|---|
| Red cube stacked on the green cube | 2, 6, 7 | 32 %, 50 %, 13 % |
| Red cube beside the green cube | 4, 5, 8, 9, 10 | 120 %, 101 %, 90 %, 94 %, 123 % |
| Cubes apart | 1, 3 | 101 %, 88 % |

**Google's guide for Gemma 4, set beside what CaP-X sends:**

- Sampling (temperature 1.0, top-p 0.95, top-k 64): met. The server
  reports these as its defaults, read from the model file, and CaP-X
  sends temperature 1.0.
- "Image content before the text": not met. CaP-X sends the writer's
  whole first prompt before the pictures: 388 words in trial 5, with the
  list of robot functions and the line "ONLY write the executable Python
  code". Then comes the question, then the two pictures
  (`capx/envs/trial.py:347-363`).
- Thinking: a switch in the guide. It was off in the run.
- Token budget: see above.
- The guide gives no advice on how to word a question about where
  objects are.

**What this shows.**

- Every variant lands between 15 and 18 right answers of 30. Each change
  moves the errors: the pictures-first order halves the wrong "on top"
  for a cube lying beside, and starts calling cubes that are far apart
  "on top".
- The same picture gets different answers when asked again.
- Thinking costs time: about 14 seconds per answer against about 5.
- CaP-X's request is fixed in its code. Changing its order would need a
  program between CaP-X and the model server that rewrites each request.

The scripts and all answers of these tests are kept on this computer in
`runs/picture-judge-20261204/`. That folder is not in the repository.

**The replacement, built and measured the same evening: a position
check.** Seven lines are added to the end of a program. They move the
arm to its home pose, out of the camera's view, ask CaP-X's
`get_object_pose` (SAM 3 and the depth camera) where both cubes are, and
print one line, for example:

    STACK CHECK: the red cube center is 0.045 m above the green cube center; horizontal distance 0.015 m; verdict: STACKED

To see what the check prints, two fixed programs were run with the
lines added, with no model asked at all (CaP-X's option
`--use-oracle-code`): CaP-X's own reference program for this task, and
the same program changed in one place so that it sets the red cube down
on the table next to the green cube. "Stacked" in the table is CaP-X's
own "task completed", which it takes from the simulator.

| Trials | What CaP-X reported | Red center above green center | Horizontal distance of the centers |
|---|---|---|---|
| 16 trials used to set the limits | 6 stacked | +0.040 to +0.052 m | 0.008 to 0.026 m |
| | 10 not stacked | −0.009 to −0.002 m | 0.060 to 0.223 m |
| 15 further trials, run after the limits were set | 9 stacked | +0.041 to +0.057 m | 0.002 to 0.015 m |
| | 6 not stacked | −0.010 to −0.007 m | 0.081 to 0.341 m |

- The limits: the verdict is STACKED when the red center is at least
  0.02 m above the green center and the two centers are at most 0.04 m
  apart horizontally. Each limit lies about in the middle of the gap
  that the first 16 trials left.
- In the 15 further trials the verdict was the same as CaP-X's "task
  completed" every time.
- The ten trials of the changed program (five in each group of the
  table) all read −0.010 to −0.002 m, with the centers 0.060 to 0.216 m
  apart. That the red cube lay beside the green one in them is taken
  from the program and these distances; their videos were not looked at.
- The reference program itself stacked 0 of 1, 6 of 10 and 9 of 10 in
  these runs, and 8 of 10 in the earlier run of
  [RESULTS.md](RESULTS.md). Why its trials fail was not determined.
- A trial of a fixed program took about 17 seconds (the first of a run
  27 to 28), ten trials 211 and 219 seconds.

The logs of these runs are kept on this computer in
`runs/capx-position-measure-20261204-*` and
`runs/capx-position-measure-beside-20261204-*`, not in the repository.

**The run with the position check and a program writer, 5 December
2026.** For such a run the script `scripts/capx_stack_check_config.py`
writes a settings file from CaP-X's own: the first prompt tells the
writer to end every program with the check lines, and the prompt after
each turn tells it to answer "finish" only on the verdict STACKED. The
picture description still reaches the writer, because CaP-X builds that
part of the question itself. Writer, picture model and task were those
of the run of 4 December.

| | 4 December, CaP-X's settings unchanged | 5 December, with the position check |
|---|---|---|
| Stacked (CaP-X's "task completed") | 3 of 10 | 9 of 10 |
| Average reward | 0.316 | 0.911 |
| "Finish" answers while the cubes were not stacked | 6 | 0 |
| Programs per trial, average | 3.9 | 3.7 |
| Time for the ten trials | 567.44 s | 859.23 s |
| Requests to Google that were answered | 48 | 46 |

- Each of the nine "finish" answers followed a check line with the
  verdict STACKED, and CaP-X counted each of these trials as completed.
- In trials 3, 4 and 7 the first program stacked the cubes. The six
  other successful trials needed two to six programs.
- The writer kept the check lines: 36 of the 37 programs end with them
  unchanged.
- 12 of the 37 programs stopped with an error and printed no check line:
  6 took a wrong number of values from a robot function ("too many
  values to unpack"; 8 such errors on 4 December), 4 used `np` without
  importing numpy, and in 2 the grasp sampler returned no grasp. The
  four `np` errors are new. The reason, tested later that day (see
  "Why programs stopped" below): the check lines import numpy at the
  end of the program, and the writer then leaves the import out at the
  top.
- The one failed trial (2): nine programs, three of them stopped by an
  error, the last one cut off by the simulator's step limit. Every
  check line said NOT STACKED (centers 0.060 to 0.166 m apart) and the
  writer never answered "finish". All 301 frames of the trial's video
  were looked at on 5 December; the programs are numbered 1 to 9:
  - Programs 4 and 6 carried the red cube to the green cube and lost it
    there. In program 4 the red cube sat off-center on the green cube
    with the gripper open for four frames and came off in the frame in
    which the arm left for its home pose; SAM 3's position of the green
    cube was 0.046 m further on afterwards. In program 6 the red cube
    came off while the gripper opened.
  - Programs 7 and 8 closed the gripper without taking the red cube
    along. The cube stayed on the table against the green cube (its
    measured position changed by less than 0.01 m) while the empty
    gripper went to the green cube and opened.
  - Program 8 measured the green cube after the grasp, with the arm in
    the camera's view: 0.040 to 0.043 m away from the readings before
    and after.
  - What the writer's programs do differently from CaP-X's reference
    program: they place with the fixed orientation "gripper straight
    down" and not with the grasp's orientation, so the hand turns with
    the cube in it (by 63 and 46 degrees in programs 4 and 6, of which
    24 and 10 degrees are tilt, computed from the printed grasp
    orientations); they do not lift the cube after the grasp; they do
    not move up after opening the gripper. Whether these three
    differences cause the losses was not tested.
  An earlier version of this file said that four programs "picked and
  placed"; that was read from the check lines and from every tenth
  frame, and is wrong for programs 7 and 8.
- Before the ten trials a single trial was run and timed: stacked on its
  fourth program, 150.99 seconds, 5 requests to Google.

What the comparison of the two days does not separate: besides the
position check, Gemma's token budget per picture differed (121 on 4
December, 560 on 5 December), and whether the two runs start from the
same ten cube layouts is not verified. It is one run of ten trials;
CaP-X's fixed reference program alone ranged from 6 to 9 of 10 between
runs. What the run does show is that the wrong "finish" answers are
gone. The logs are in `runs/capx-position-check-20261205-090739/` and
`runs/timed-start/position-check-20261205/` on this computer.

**Three rules for moving the cube in the first prompt, one trial, 5
December 2026.** The kind of run `position-check-rules` of the same
script adds three rules to the first prompt, the three steps named
above for the failed trial 2: lift the cube 0.2 m after the grasp, place
with the grasp's orientation, move the gripper 0.1 m up after opening
it. All else is the run with the position check.

- The trial stacked on its third program (CaP-X: 127.87 seconds; 4
  requests to Google).
- All three programs hold the three steps.
- Programs 1 and 2 lost the red cube during the lift. In the trial's
  video the cube is in the closed gripper above the table in frames 20
  and 74 and on the table in frames 21 and 76. The arm then went to the
  green cube with an empty gripper (check lines: centers 0.152 and
  0.115 m apart). In the frames before the loss the cube sits turned
  between the fingers. Why it fell was not determined.
- Program 3 carried the cube over, set it down and moved up; the check
  read 0.058 m above and 0.026 m apart.

Set beside the 11 trials without the rules (the single timed trial and
the ten trials), counted per program:

| | Without the rules | With the rules |
|---|---|---|
| Trials stacked | 10 of 11 | 1 of 1 |
| Programs | 41 | 3 |
| Stopped with an error or by the step limit | 13 | 0 |
| Ran to the check line | 28 | 3 |
| Of these, verdict STACKED | 10 | 1 |

- One trial decides nothing: three programs stand against 41.
- The three steps are not what the successful programs have in common.
  Of the ten programs that stacked without the rules, seven did not
  lift the cube after the grasp.
- Four programs without the rules already held all three steps (trial 1
  of the ten-trial run, programs 2 to 5; the lift was 0.2 m once and
  0.1 m three times). One stopped with an error, two left the centers
  0.095 and 0.085 m apart, one stacked. Together with the rules trial
  that is two stacks in six such programs that ran to the check; the
  other programs stacked in 9 of 25.
- So the results so far show no gain from the rules. They show that the
  writer follows them, and a loss the rules do not address: the cube
  falling out of the gripper during the lift.

Which program holds which step was read from its `goto_pose` calls by
the agent that wrote this finding. A run of ten trials with the rules
was not made (the user's decision of 5 December 2026). The video and
the frame sheets are in `runs/capx-position-check-rules-20261205-105607/`
on this computer.

**Why programs stopped, and a first line for the numpy import, 5
December 2026.** The 13 stopped programs of the 11 trials without the
rules, read from CaP-X's record of each trial:

| Programs | What stopped them | Where |
|---|---|---|
| 4 | `name 'np' is not defined` | The first program of trials 1, 2, 8 and 9 of the ten-trial run. Each stopped after `close_gripper`, with the gripper closed on the red cube |
| 2 | `sample_grasp_pose` found no grasp ("argmax of an empty sequence", `capx/integrations/franka/control.py:393`) | The second program of trials 2 and 9, each directly after an `np` error |
| 6 | "too many values to unpack": the program takes two values from `get_object_pose`, which returns three | Trials 1, 2, 5 and 6, first to fifth program |
| 1 | The simulator's step limit | Trial 2, ninth program |

- The `np` error comes from the check lines of this workshop. They
  begin with `import numpy as np` and stand at the program's end. In
  the six runs with CaP-X's settings unchanged (20 trials, 56 programs,
  no check lines) no program stopped on `np` and none found no grasp.
- Tested without the robot: CaP-X's first prompt of the ten-trial run
  was sent to the writer 20 times as it was, and 20 times with one
  sentence added before the check lines ("every program you write must
  begin with the line import numpy as np as its very first line"),
  taking turns, with the settings CaP-X sends. Each returned program
  was parsed, not run.

  | First prompt | Programs | Use `np` before importing it | Begin with the import |
  |---|---|---|---|
  | As in the run of the morning | 20 | 10 | 3 |
  | With the sentence on the first line | 20 | 0 | 20 |

  The sentence is now in the first prompt of both kinds of run that
  have a writer (`FIRST_PROMPT_ADDITION` in
  `scripts/capx_stack_check_config.py`). The check lines keep their own
  import. The 40 requests took two minutes; Google refused 14 tries and
  the relay sent each again.
- Not shown by this test: a robot trial with the new sentence has not
  been run. Whether the two missing grasps go away with the `np` error
  is not tested either; they are counted with it here only because
  each followed one directly.
- The unpack error is the writer's own: with CaP-X's settings unchanged
  it stopped 8 of the 39 programs of the ten-trial run of 4 December.
  Nothing was changed for it.

**The cube lost at the lift: looked for in the stored numbers, not
found.** For the 26 programs of the 11 trials without the rules that
printed a grasp and a check line, the grasp CaP-X chose was set beside
what became of the red cube:

| What became of the red cube | Programs | Tilt of the grasp against "straight down", median (range) | Grasp point from the cube's measured center, sideways / below, median |
|---|---|---|---|
| Stacked | 10 | 21.9° (4.2° to 23.5°) | 13 mm / 11 mm |
| Set down beside the green cube | 6 | 21.2° (2.5° to 24.4°) | 18 mm / 14 mm |
| Stayed where it was (moved less than 20 mm) | 4 | 17.4° (4.5° to 25.5°) | 14 mm / 12 mm |
| Ended somewhere else | 2 | 14.4° (9.0° to 14.4°) | 10 mm / 21 mm |
| Not stacked, no measurement of the cube before the grasp | 4 | 30.7° (21.6° to 38.1°) | – |

- The three programs of the trial with the rules had the same tilt
  (20.6°, 21.2° and 21.2°); the first two lost the cube, the third
  stacked.
- Neither the tilt nor the place of the grasp on the cube separates the
  programs that stacked from those that left the cube behind. So the
  cube is also left behind without the rules (4 of these 26 programs),
  and the lift of the rules is not shown to be the cause.
- Not measured, and what a next step would have to measure: where the
  fingers touch the cube when the gripper closes, and whether the arm
  arrives where the program sends it.

<a id="picture-models-compared"></a>
**The two picture models compared on one question, 5 December 2026.**
"Is the red cube on the green cube?" was asked of both models on 38
pictures whose truth is known:

- the last picture of each of the ten trials of 4 December (truth:
  CaP-X's "task completed"; 3 stacked, 7 not);
- every picture that a program of the 11 trials of 5 December without
  the rules left after printing a check line (28 pictures; truth: the
  check's verdict; 10 stacked, 18 not).

All 38 were also looked at on one sheet, and each picture shows what its
truth says. Each picture was asked three times, which makes 114 answers
per model. The request was the picture followed by the question of our
own described above (is the top face of the green cube covered, does
the red cube rest on the table or on the green cube, and a last line
"STACKED" or "NOT STACKED"). Gemma 4 E4B ran on this computer as the
host script starts it: llama.cpp, thinking off, token budget 560.
Gemini 3.1 Flash-Lite was asked through Google's API with no setting of
its own changed. Both got temperature 1.0, as CaP-X sends it.

| Pictures | Answers | Gemma 4 E4B right | Gemini 3.1 Flash-Lite right |
|---|---|---|---|
| Stacked | 39 | 39 | 39 |
| Not stacked, 4 December (five beside, two apart) | 21 | 4 | 21 |
| Not stacked, 5 December, centers up to 0.10 m apart | 42 | 11 | 42 |
| Not stacked, 5 December, centers further apart | 12 | 11 | 12 |
| All | 114 | 65 | 114 |

- Gemma wrote STACKED in 88 of its 114 answers; 39 were due. It is
  right where the cubes are stacked or far apart. In 45 of its 49 wrong
  answers it wrote both that the top face of the green cube is visible
  and that the red cube rests on the green cube.
- Gemma answered right three times out of three for 19 of the 38
  pictures and never for 13; Gemini answered right three times for all
  38.
- Seven of Gemma's answers put the verdict at the end of a sentence's
  line and not on a line of its own. They are counted here by their
  last words. Counted strictly by the last line Gemma has 61 right, 46
  wrong and 7 without a verdict.
- The same question on the ten pictures of 4 December gave Gemma 17 of
  30 the day before and 13 of 30 this time.
- Seconds per answer, median and longest: Gemma 0.7 and 2.2, Gemini 1.3
  and 35.9. Over the 144 requests of this test Google refused 49 tries
  with "too many requests" (HTTP 429) and left one without an answer
  for 30 seconds. The relay sent each again and all 144 were answered.

CaP-X's own request, which is what a run sends (the first prompt, the
question, the picture before, the picture after), was put to Gemini on
the last pair of pictures of each trial of 4 December, three times
each. The 30 descriptions were read as for the table of the first test,
by the same reader:

| Model | Says "on top" for a cube lying beside (of 15) | Says "on top" for cubes apart (of 6) | Recognises a real stack (of 9) | Right answers (of 30) |
|---|---|---|---|---|
| Gemini 3.1 Flash-Lite, CaP-X's request | 9 | 0 | 9 | 21 |
| Gemma 4 E4B, CaP-X's request, 576 tokens per picture (from the first test) | 13 | 0 | 7 | 15 |

- Gemini's nine wrong answers are all three answers for each of the
  beside trials 4, 5 and 9 ("placed on top of the green cube"). For the
  beside trials 8 and 10 it wrote "next to" or "adjacent" in all six.
- The last pictures of trials 4, 5 and 9 are among the 38 pictures.
  Asked the direct question about that one picture, Gemini answered
  NOT STACKED in 9 of 9. With Gemini the request decides the answer,
  not the picture.

What this comparison does not cover: one camera view, one wording of
the direct question, one compressed version of Gemma (`Q4_0`), Gemini
with its default settings, and no second judge for the 30 descriptions.
The scripts and all answers are in `runs/picture-compare-20261205/` on
this computer, not in the repository.

<a id="finding-7"></a>
## Finding 7: four causes of the failed stacking, each set beside the CaP-X paper and CaP-X's repository

On 6 December 2026 this workshop measured four things in CaP-X as shipped
that lose cube stacking trials, and repaired each. The measurements are
in [RESULTS.md](RESULTS.md); this finding says what the paper and CaP-X's
own repository say about the same four things. Page numbers are those of
the paper's PDF (version 2), read as named in "How this file was made".

| Cause in CaP-X as shipped | Measured here | Repair | Stacked before and after (ten trials per run) |
|---|---|---|---|
| The cube's position is the center of a box that open3d fits around the cube's points | The box's center was 7 to 17 mm from the cube's center and moved by millimeters when the points were moved by 0.001 mm | The center of a box along the robot base's axes around the same points: within 1.5 mm in each direction | Reference program: 4 to 9 of 10 in six runs before; 5, 6 and 6 of 10 after. This repair alone gained nothing |
| The grasp is the best-scored one of the grasp planner (Contact-GraspNet) | The planner's grasps were tilted against "straight down" (2.5 to 38 degrees in the programs of 5 December) | Straight down at the measured center, the hand turned to the cube's faces | Reference program: 17 of 31 with the planner, 31 of 31 with the straight-down grasp |
| The prompt has no rule for what to do after the release | Where `home_pose` is offered, all 32 saved programs by GPT-OSS-20B ended with it, 23 of them straight after the release, from the placing height; the hand then took the cube along | One rule added to the prompt: move the hand straight up first | GPT-OSS-20B: 6 and 3 of 10 before, 9 and 10 of 10 after |
| `goto_pose` asks the joint solver once per target, and never tells it where the arm stands | The solver's answer was 1 mm or more off the target for 15 of 60 targets | CaP-X's own function for asking again, and the arm's joints for the first question | Off the target for 0 of 122 targets. Stacked 10 and 10 of 10; no gain in stacked trials is claimed against 9 and 10 of 10 |

**1. The cube's position.**

- The paper names "standard vision libraries like OpenCV … and Open3D"
  among the perception functions (section 2.1, page 3). It gives no
  figure for how exact an object position is.
- A program by Gemini-3-Pro that the paper prints in full (appendix I.1,
  "Stack These as High as You Can", pages 49 to 50) takes the object's
  center from the fitted box
  (`get_oriented_bounding_box_from_3d_points`), but its top and bottom
  height from the points themselves, the 98th and the 2nd percentile of
  their heights, with the comment "to filter outliers". So the paper's
  strongest writer did not take the height from the box either.
- Another report on CaP-X's repository,
  [issue 25](https://github.com/capgym/cap-x/issues/25) (open, with
  [pull request 26](https://github.com/capgym/cap-x/pull/26), open): with
  video recording off, CaP-X hands the perception functions the camera
  picture of the reset for the whole trial; its author reports 0 of 20
  for the restack task's reference program with recording off and 9 to
  14 of 20 with it on. This is not the setting of this workshop's runs:
  CaP-X's cube stacking settings file has `record_video: true`, and every
  trial here saved a video. What was measured here is a different stale
  picture: the first picture of a trial shows both cubes 11.5 mm above
  where they rest, because the cubes fall after the reset and the
  observation is not renewed. This workshop's cube position and grasp
  renew the picture themselves. Whether pull request 26 would cure that
  as well was not tested.

**2. The grasp.**

- The paper says so itself. Appendix F.2.3 (page 34): the grasp
  planner's "learned scoring lacks awareness of the broader task
  setting", and for a tabletop scene "a top-down approach strategy is
  inherently more reliable than side-approaches, regardless of their raw
  grasp scores". Its agent with a skill library (CaP-Agent0) wrote itself
  a function for it, `select_top_down_grasp` (appendix H.1, page 46),
  and the program of appendix I.1 calls it (page 50).
- Appendix J (page 56), on the LIBERO-PRO tasks: "many grasps generated
  on desired objects will be at an angle, this, when combined with the
  lack of collision-aware motion planning often results in other objects
  in the scene being knocked over during execution".
- CaP-X's high-level function `sample_grasp_pose`, the one the cube
  stacking prompt offers, takes the best-scored grasp
  (`capx/integrations/franka/control.py:279-415`) and has no such
  filter. CaP-X's own setup with the simulator's values does not ask the
  planner at all: it grasps at the cube's center with the hand straight
  down (`control_privileged.py:79-88`), which is the grasp this
  workshop's repair makes from the camera.
- A follow-up comment on
  [CaP-X issue 29](https://github.com/capgym/cap-x/issues/29) reports
  that the grasp planner's server is never put into evaluation mode and
  draws random numbers without a seed, so that "for the same depth and
  mask the chosen grasp moves by about 5 mm between calls, which flips
  roughly a quarter of Stack oracle outcomes from run to run". Not
  reproduced here; it would fit the 4 to 9 of 10 of the same fixed
  program in six runs.

**3. The step after the release.**

- The prompt is a fixed text in CaP-X's task file
  (`capx/envs/tasks/franka/franka_pick_place.py:3-16`). That file has one
  commit in CaP-X's history, the release (`823fcc5`, 24 March 2026). The
  pages of the paper read here do not say who wrote the task prompts or
  how.
- The paper's human programs were improved by trial and error: "an
  author wrote a single Python script … and iterated through normal
  trial-and-error … until the program achieved high reliability"; for
  Cube Lift and Cube Stack this took "a few hours (<1 day)" (appendix
  K.1, pages 57 to 58). Whether the reference program shipped in the
  task file is that script is not said; the reporter of issue 29 asks
  CaP-X's authors just that. The shipped reference program moves the
  hand 0.1 m up after the release. The prompt's six rules name every
  other step of that program and not this one.
- Two programs by Gemini-3-Pro that the paper prints in full, written
  with the low-level functions for other stacking tasks, both move the
  hand up after the release: "# Move to Post-Place (Lift Up)" (appendix
  I.1, page 51) and "# Move back up" (appendix I.2, page 54). The paper
  does not remark on the step.
- No report on this is open at CaP-X. A draft, with the one rule as a
  change to the task file, is in this workshop's folder `issues/`
  ([the prompt in detail](#problems-and-fixes)).

**4. The joint solver.**

- The paper: agents "call motion planners or inverse kinematics solvers
  such as PyRoki", which "can handle collision checking, reachability
  constraints, and action-space transformations, allowing agents to
  reason in a task-oriented Cartesian space while delegating execution
  feasibility to the controller" (section 2.1, page 3). Under future
  work it names "relying solely on inverse kinematics solutions that may
  be suboptimal when directly interpolated to in joint space" (appendix
  A, page 17).
- The three low-level `solve_ik` functions printed in appendix G (pages
  40 to 43) ask the solver up to 15 times, each time from the answer
  before, and stop when two answers agree to 0.001. The released
  low-level function set does the same through
  `solve_ik_with_convergence` (`capx/integrations/franka/common.py:66-98`).
  The released high-level `goto_pose`, the one the cube stacking prompt
  offers, asks once; the loop stands there commented out
  (`control.py:459-471` and `:486-498`).
- Measured here: asking again was not enough on its own. Asked for 490
  targets without a robot, the solver missed 38 as released, 38 when
  asked again, and 6 when it was also given the arm's joints for the
  first question. CaP-X's function set for its LIBERO tasks starts that
  way (`capx/integrations/franka/libero_privileged.py:29`).
- A comment on [CaP-X issue 29](https://github.com/capgym/cap-x/issues/29)
  reports a related fault: CaP-X keeps the solver's last answer from one
  trial to the next, so that a trial's first motion starts from the
  previous trial's last posture. Its author reports 31 of 100 for the
  Peg Insertion reference program as released and 100 of 100 with that
  answer cleared at every reset; for Cube Stack the same change gave 52
  to 54 of 100 against 49. This workshop's change does not clear the
  answer between trials. In its 20 trials the first target of every
  trial was reached all the same.
- Reported to CaP-X as
  [issue 41](https://github.com/capgym/cap-x/issues/41), with the change
  as a diff (`issues/capx-goto-pose-repeat-solver.md`).

**How the published 73 % for the human program holds up elsewhere.** The
same comment on issue 29 reports, for the cube stacking reference
program with the cubes found by SAM 3 (the paper's 73 %), 49 of 100
with the released defaults and 46 to 58 of 100 with other settings,
477 of 900 together. This workshop's six runs of ten trials gave 4 to 9
of 10, 37 of 60 together. Both lie below the paper's figure; neither
report knows the settings of the paper's runs (that comment asks
CaP-X's authors for them).

**Deciding "finished"** ([Finding 6](#finding-6)). The paper met the
same fault: "one failure case was inaccurate verification of task
completion". Its remedy, a prompt that tells the writer to verify and
debug, "did not empirically improve success rate": without and with
that prompt, cube stacking 98 and 100 of 100, the average over seven
tasks 68.29 and 65.43 % (appendix H.4, Table 5, page 48, whose two rows
are named "3M" and "3M + debug"). The pages read here report no attempt
to decide by a measurement of the cubes.

**Speed.** The paper's Table 9 (page 58; Gemini-3-Pro, cube stacking, 20
trials): with one program per trial and the cubes found by perception
models, 9.6 s to write the program and 20.0 s for the whole trial. Here,
with GPT-OSS-20B on this computer, ten such trials took 383 to 448 s by
CaP-X's own count in the four runs of 6 December made before the solver
repair, that is 38 to 45 s per trial.

**What this finding does not show.**

- Every count here is from one task, cube stacking, in simulation. No
  other task of CaP-X was run with any of the four repairs, and no real
  robot.
- The repairs were measured in the order they were found, each on top of
  the ones before. What each would gain alone was measured only for the
  cube position (nothing).
- The figures quoted from issues 25 and 29 are their reporters'. None
  was reproduced here. As read on 6 December 2026, both issues were open;
  issue 25 had no comment, the three comments on issue 29 were its
  reporter's own, and on pull request 26 a contributor of CaP-X had
  asked a colleague to look at it.
- Whether the paper's own runs used the released prompt, the released
  `goto_pose` and the released grasp settings is not known.

<a id="other-measured-setups"></a>
## Other measured setups

The setups measured beside the repaired cube stacking: CaP-X as Ryzers
ships it, CaP-X with several turns and a picture comparison, and GaP's
two shipped graphs. All details, logs and counting rules are in
[RESULTS.md](RESULTS.md).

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
program, 9 of 10 ([Finding 6](#finding-6)).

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

How to run these setups, from the workshop folder:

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

<a id="baseline-rules"></a>
### Rules of the baseline

The workshop began on 4 December 2026 as a baseline: CaP-X and GaP exactly as
Ryzers ships them. The tables above were measured under these rules:

- Every command comes from the Ryzers README of the package, or from the
  method's own documentation at the commit Ryzers pins.
- No file of CaP-X, GaP or Ryzers is edited. No program, prompt, graph or grasp
  logic is added.
- A failure is reported as it is. Nothing is retried, tuned or worked around.
- Every model runs on this computer. No hosted service is used.

Two things differ from the READMEs in every run:

1. The base image carries the company's certificates (the README's chapter
   [Environment](README.md#environment)).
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

## What follows for this workshop

State of 6 December 2026, which overtakes the first and the fourth point
of the list below:

- **Cube stacking with CaP-X works on this computer with a small local
  model.** With the four repairs of [Finding 7](#finding-7), programs
  written by GPT-OSS-20B stacked 10 of 10 in two runs, one program per
  trial, with no hosted model and no search over programs. With CaP-X as
  shipped the same model stacked 1 and 2 of 10.
- **What was missing was not a stronger writer.** Three of the four
  causes lie in CaP-X's functions and one in its prompt. The paper names
  two of them itself (straight-down grasps are more reliable; the solver
  loop of its low-level functions), and other people have reported
  related faults on CaP-X's repository.
- **Open:** the solver change is reported to CaP-X (issue 41) and not
  answered yet; no report on the prompt rule is open; the other faults
  found on the way (the
  box fit, the stale first picture, the cube orientation read in the
  wrong order) have no report yet; and every count is ten trials per run
  on one task.

The list as written on 4 and 5 December 2026:

- **Cube stacking goes on with CaP-X** (the user's decision). What the
  published 98 % have and this workshop's 2 of 10 lacks is a stronger
  program writer and a search over programs before the test.
- **The decision "finished" should rest on a measurement, not on a
  picture model's description** ([Finding 6](#finding-6)). The
  replacement: every program ends by moving the arm out of the camera's
  view and printing how far the red cube's center is above the green
  cube's center, as SAM 3 and the depth camera measure it, and the
  writer may finish only on that figure. It is built and has unit
  tests. On fixed programs its verdict agreed with CaP-X's own result
  in 15 of 15 trials. In its one run with a program writer 9 of 10
  trials stacked and no trial was finished wrongly.
- **Of the two picture models only Gemini tells a stack from a cube
  lying beside, and only when asked directly.** On 38 pictures Gemini
  3.1 Flash-Lite answered a direct question right in 114 of 114
  answers, Gemma 4 E4B in 65. To CaP-X's own request, the one a run
  sends, Gemini still said "on top" for three of the five beside
  trials. So the position check stays the basis of "finished" with
  either model.
- **What now limits the count is the programs, not the stop decision.**
  A third of the writer's programs stopped with an error. Four of these
  errors, each in a trial's first program, came from where the check
  lines import numpy; a sentence in the first prompt removed that in a
  test of 20 programs without the robot (10 of 20 before, 0 of 20
  after). In the one
  failed trial the red cube came off the green cube twice at the
  release, and twice the gripper closed without taking it along. Three
  rules for moving the cube, added to the prompt, were followed by the
  writer in one trial; the results so far show no gain from them, and
  in that trial the cube fell out of the gripper twice during the lift.
- **GaP stays in this workshop as a measured baseline.** If it is used
  further, its strengths point to packing and sorting jobs, to steering
  a VLA, and to producing training episodes, not to stacking.
- **The one open test that would settle "GaP for stacking"** is
  `gap generate` on the bowl stacking task with the writer the paper
  used, Gemini 3.1 Flash-Lite. Its duration has not been measured; with
  Gemma it took 1,105 seconds for 22 requests.

<a id="not-verified-not-found"></a>
## Not verified, not found

- "About 27.7 %" for the best model in CaP-X's single-turn test, given by
  the parallel session: not found in the text of the paper (its per-model
  results are in charts). Not used above.
- Under which CaP-X setting, and with which models, the RoboAuto paper
  ran CaP-Agent0 for its 98 % on cube stacking; and whether the cube
  positions came from the simulator or from a perception model.
- Whether `examples/collect_and_train` and `examples/steered_policy` run
  in the Ryzers image on this computer. Their pages ask for CUDA.
- GaP's varied scenes (moved objects, swapped basket) were not run here;
  the 15 of 15 are two fixed scenes.
- Whether a stronger writer produces a valid graph for bowl stacking.
- The GaP paper's Table 1 was read from text; the assignment of numbers
  to columns follows the order of the table's heading and was not
  checked against the typeset table.
- No figure in this file comes from a real robot of ours. There is none
  in this workshop.
- For [Finding 6](#finding-6):
  - Whether a picture rendered larger than 512 by 512 pixels changes
    Gemma's answers. Only the enlarged 512 by 512 picture was tested.
  - The budget 1120: the server aborted with its default batch size, and
    no larger one was tried.
  - At which resolution Gemini reads a picture.
  - Google's limit of requests per minute for Gemini 3.1 Flash-Lite on
    the free tier. Its page names none; in the comparison of the two
    picture models 49 tries were refused.
  - Three requests left untested: thinking with CaP-X's order unchanged,
    the question of our own with thinking, and the guide's detection
    format ("detect red cube and green cube", answered with boxes).
  - Why the first program of a trial misses the grasp. (Measured on 6
    December 2026 for programs with one program per trial: the cube
    position, the grasp planner's grasp and the solver's single answer,
    [Finding 7](#finding-7). The runs with several turns were not
    repeated with the repairs.)
  - The answers were read by one reader. A second judge with a written
    rubric did not grade them.
  - How much the 9 of 10 with the position check varies from run to
    run. It was run once.
  - How much of the step from 3 to 9 of 10 is due to the position check
    alone. Gemma's token budget per picture changed between the two
    runs as well.
  - Whether a robot run with the sentence on the first line has fewer
    stopped programs and more stacked trials. The sentence was tested
    on the writer's first program without the robot; no trial has been
    run with it.
  - Whether the two programs in which the grasp sampler found no grasp
    failed because the program before them stopped with the gripper
    closed on the cube.
  - In the failed trial 2: whether placing with the grasp's
    orientation, a lift after the grasp and a move up after opening
    would have kept the red cube on the green one; and why two grasps
    closed without taking the cube along.
  - Whether the three rules for moving the cube change the share of
    stacked trials. One trial was run with them.
  - Why the red cube fell out of the gripper during the lift in two
    programs of that trial, and whether the lift itself causes it. The
    grasp's tilt and its place on the cube do not explain it; where the
    fingers touch the cube was not measured.
  - What the check prints while the gripper still holds the red cube
    above the green cube. That case was not measured; by its numbers
    the check could call it STACKED.
  - What the check prints when SAM 3 does not find a cube after the
    program. Not seen in the 31 trials.
  - The cubes' real sizes. The limits come from the measured gaps, not
    from the sizes.

## Unfinished

- The run with the position check has been made once. A repeat was not
  run (the user's decision of 5 December 2026).
- The errors in the writer's programs of that run were read one by one.
  For the `np` error a sentence was added to the first prompt and
  tested on the writer alone; no robot trial has been run with it. The
  "too many values to unpack" error was left as it is.
- Trial 2's video was looked at frame by frame. One change to the
  prompt, three rules for moving the cube, was tested in a single
  trial; a run of ten trials with it was not made.
- Why a closed gripper leaves the cube behind or loses it at the lift
  is not known for the grasp planner's grasps. With the straight-down
  grasp at the measured center (6 December 2026) the reference program
  completed 31 of 31 trials.
- Of [Finding 7](#finding-7): the runs with several turns were not
  repeated with the four repairs; no task other than cube stacking was
  run with them.
