# Plan: Graph-as-Policy around SmolVLA

Status: plan of 2026-12-01. The user settled the decisions of section 2 on
that day and chose Stage A as the first stage of the plan. No stage has been
ordered to start, and nothing of this plan is built. A measurement script for
Stage A was written and tried on that day without the user's word; its trials
are not results of this plan.

Picked up on 2026-12-03 for a cube stacking demo: the user had the stash
popped (this file and the Stage A script
`vla_testing/diagnostics/gemma_call_lists.py` with its test are back in the
working tree, not committed) and ordered Step 0, checks only, after it
Step 1, a measurement, and after that Step 2, as a measurement only. All
three are done; the decisions and measured results are in section 10. Step 3
has not been ordered, and still nothing of this plan is built: no product
file was changed.

Graph-as-Policy (GaP, `graph-robots/graph-as-policy`, Apache-2.0, paper
arXiv 2607.05369) runs a robot task as a typed graph: nodes call tools, each
group of nodes (a "subgraph") declares how it can end, and the graph says what
follows each ending. This plan puts that graph around the workshop's unchanged
SmolVLA checkpoint, so that a pick is checked, retried, and can be one step of
a longer task.

Every count in this file is either measured and cited, or marked "proposal".
Pass counts are the user's to set (as in `SPEC.md`, section 9, lines
1135-1136). Line numbers of `SPEC.md` are as of 2026-12-01, 12:35; the file
is being edited by other work, so each citation also names its section.

## 1. What exists today, and what is missing

- The workshop turns one sentence into one robot command: Gemma 4 answers in a
  fixed line of words from closed lists (`src/so101_smolvla/voice/intents.py`),
  SAM 3 outlines the cubes, the picture editor paints the other cubes over, and
  SmolVLA moves the arm (`src/so101_smolvla/pick_place.py:437-640`).
- Measured: 29 of 30 commands with the other cubes painted over, 1 of 30
  without (`README.md:115-117`); stacking the one trained pair 24 of 60
  (`README.md:12`, `SPEC.md:1167`).
- Missing: one sentence cannot ask for several steps; a failed pick is given
  up (`pick_place.py:589-597`) where the specification asks for one retry of
  a stack move (`SPEC.md`, section 7, lines 1103-1104); "stop" does not
  interrupt a pick (`SPEC.md`, section 10, lines 1232-1233).
- The AMD Ryzers GaP package covers a simulated Franka arm in LIBERO with
  hosted language models. It has no SO-101 and no SmolVLA.
- `kabilankb/so101-gap` runs GaP with an SO-101 on a Jetson AGX Orin, but
  moves the arm by geometry and a depth camera, with a 30-billion-parameter
  local model. Its main source of failures is that model answering "is the
  cube in the box?" (its `README.md`).

## 2. Decisions

Settled by the user on 2026-12-01:

| Decision | Answer |
| --- | --- |
| Who moves the arm | SmolVLA, with the program-driven way home (`pick_place.py:395-435`) as the standing exception. For stacking a second program-driven motion is planned as an alternative and measured against SmolVLA alone: SmolVLA picks the cube, a program places it on the stack (Stage 5). Everywhere else GaP's geometric motion tools are not used and fail loudly if called. |
| Where the plan lives | This file. |
| Where the work lives | Inside this workshop, as an optional layer with its own Python environment. The demo notebook does not depend on it until Stage 2 is accepted. Reasons in section 3. |
| Who writes the graph | Gemma 4 writes a short list of calls from closed word lists; a plain program builds the graph from that list out of tested templates. Gemma does not write graph files. Decided for good only after the measurement of Stage A. Reasons in section 4. |
| What comes first | Stage A, the measurement with Gemma. |

## 3. Does GaP belong in this workshop?

Honest answer: not for the three fixed tasks alone. A check and one retry
written in plain Python inside `PickPlaceScene` would be less work than GaP.
GaP earns its place only through what it adds beyond that.

What GaP would make possible:

1. **Several steps from one sentence.** "Put the red cube in the box, then the
   blue one." Each step is the same tested subgraph: choose, move, check,
   retry once.
2. **Commands over sets.** "Put all cubes in the box", "everything except the
   green one". The graph repeats the pick subgraph until the checker finds no
   cube left. GaP repeats across subgraphs, each visit starting fresh
   (GaP `docs/source/reference/executor.md:59-61`).
3. **Conditions.** "If there is a yellow cube, put it in the box." A router
   node reads the scene facts and chooses the next subgraph.
4. **Check, retry and recovery in one written form.** Each subgraph declares
   its endings and an error ending; an end node can call recovery tools
   (GaP `docs/source/reference/workflow-schema.md:44-46`). The way home
   becomes that recovery call.
5. **Stacking as a sequence.** "Learn the stack" and "rebuild the stack"
   (`SPEC.md` sections 7 and 8) are a list of stack moves with a check after
   each. See the limit below.
6. **A stop that interrupts a pick.** GaP nodes are asked to stop through a
   cancel token (GaP `gap/runtime/policy.py:313-315`). Not verified that this
   reaches a node written by us in time; to be shown in Stage 3.
7. **A record of every run.** `gap.execute(..., trace_dir=...)` writes what
   each node received and returned. Useful for teaching and for finding which
   step failed. Upstream's viewer has not been tried here.
8. **Something new for AMD's GaP package.** SmolVLA on an SO-101, steered by
   editing its pictures, with every model local. Upstream GaP has neither this
   robot, this policy, nor this way of steering.

What GaP does not do:

- It does not make SmolVLA better at a single attempt. While SmolVLA does the
  whole stack move, stacking stays at the checkpoint's own skill per attempt
  (24 of 60). The way past that is the alternative of Stage 5: SmolVLA picks,
  a program places. Whether it stacks more often is not measured. (An earlier
  version of this line spoke of "GaP's reliable geometric stacking"; no
  stacking skill of GaP and no success figure of one was found in the GaP
  sources read, so that wording is withdrawn.)
- A retry is not an independent second try. Policy and simulator are
  deterministic (`TESTING_LEDGER.md:2896-2901`), so what a retry gains depends
  on how the failed attempt left the scene. It has to be measured (Stage 5).
- The three-cube test fails 1 of 30 times, so a retry cannot be shown to help
  there. Stacking is where check and retry can show a difference.

What it costs:

- A fourth Python environment beside `.venv`, `.venv-sam3`, `.venv-sapien`.
- An engine that still changes: the robot boundary used here was added
  upstream on 2026-09-29.
- GaP's full package requires cuRobo, CUDA packages, LIBERO and robosuite
  (its `pyproject.toml`). The plan installs it without those. Whether it then
  imports cleanly on this machine is not verified; Stage 0 finds out.
- Two loops exist until Stage 2 is accepted. `PickPlaceScene` stays the
  authority until then.

Alternatives: a separate workshop folder that imports `so101_smolvla` (clean
separation, second setup to maintain); or no GaP, with check and retry added
to `PickPlaceScene` (least work, none of items 1 to 3 and 8).

## 4. Can Gemma 4 write the graphs?

Not measured here. The evidence says: not as graph files, yes as a short list
of calls.

Against Gemma 4 E4B writing graph files by prompting alone:

- Its answer today is at most 48 tokens (`configs/voice.toml`, `[request]`),
  at about 15 tokens a second on the NPU (`voice/intents.py:10`). One small
  upstream example graph is 7,955 bytes
  (`examples/steered_policy/graph_loop/workflow.json`; tokens not counted).
- The Jetson project's 30-billion-parameter local model needed 5 to 15
  minutes per graph, a catalogue cut to 5 skills, and a repair pass
  (`kabilankb/so101-gap` `README.md`).
- The GaP paper's test with a single language model writing the graph falls
  to zero (arXiv 2607.05369, ablations).
- A study of 470,000 runs finds that fixed templates help weaker models and
  free code suits stronger ones (arXiv 2611.34778, takeaway 4).
- With Gemma 4 31B, a much larger model, generated robot programs succeeded
  on 30 of 60 tasks without templates and 50 of 60 with them
  (arXiv 2607.12220, results table).
- Small models that do write robot programs well were trained for it: a
  1-billion-parameter model after training on 5,000 examples, with output
  held to a closed list of actions (BTGenBot-2, arXiv 2602.01870).

The form that fits this workshop:

1. Gemma writes a list of calls, each from the closed word lists it already
   uses. The grammar and the JSON schema in `voice/intents.py` are extended
   from one call to a short list, so every answer can be parsed.
2. A plain program builds the graph from that list, out of subgraph templates
   that were tested once.
3. GaP's validator checks the graph. Nothing moves before it passes.

This keeps `SPEC.md:144-149`: Gemma translates the user's words; no program
works out a command from them. The program only assembles what Gemma named.

Is it differentiating? As a method, no: a small model with a closed vocabulary,
templates and a validator is published work (arXiv 2602.01870, 2610.10812,
2608.22149, 2607.12220). As a demonstration, yes, if Stage A passes: a spoken
sentence becomes a checked multi-step robot program on a 4-billion-parameter
model on the NPU, with no hosted model and no training, where upstream GaP
uses hosted Gemini and the Jetson project needs minutes with a 30-billion
model. That claim stands or falls with the measurement of Stage A.

## 5. Stages

Each stage ends with a stop for review. Compared with the plan given in chat
on 2026-12-01, Stage A and Stage 4 are new and the later stages moved by one.

### Stage A: Gemma writes a list of calls (measurement only, needs no GaP)

- A set of sentences with the expected list of calls: two and three steps in
  order, "all" and "all except", one condition, the single commands of today,
  and sentences that must give "none".
- Typed and spoken, on both backends (FastFlowLM on the NPU, llama.cpp on the
  integrated graphics), in the way of measurement M8 (`SPEC.md:1148`: single
  commands, typed 19 of 20, spoken 17 of 20).
- Reported: exact matches per kind of sentence, and the time until the answer
  is complete.
- Acceptance: pass counts are a proposal for the user to set. The single
  commands must not get worse than M8.
- After it, the user decides: build Stage 4 as planned, restrict it (for
  example to plain sequences), or drop it. Also decided then: whether the
  robot says the list back and waits for "yes" before moving.

### Stage 0: Environment

- `scripts/setup_gap.sh` creates `.venv-gap` and clones GaP (commit
  `e572392c`) and open-robot-skills (commit `752dfbd`) into `third_party/`,
  which is ignored by git (`.gitignore:20`), as the other setup scripts do.
  GaP's core package is installed normally, the full package without its
  dependencies, as `kabilankb/so101-gap` does (`jetson/install.sh`).
- Acceptance: `gap run --validate-only` passes on one upstream example, and
  importing what we use loads neither cuRobo, LIBERO nor torch.

### Stage 1: The twin as a GaP robot

- A driver for GaP's `RobotIO` boundary (`gap/robot_io.py:52-71`) over
  `SapienPolicyEnvironment`: one exchange is one `env.step`. No depth picture.
- `world_snapshot` built from the simulator's `scene_facts`
  (`sapien_bin_env.py:293-333`), for GaP's ground-truth checks.
- No inverse kinematics in this stage: the Cartesian motion tools fail
  loudly. What the program-driven place step needs is decided in Stage 5.
- Open point: `RobotIOEnv` requires a function giving the gripper's pose
  (`gap/connector/robot_io_env.py:43-48`). The workshop has none. Taking the
  pose from the simulator is the likely source; not verified.
- Acceptance: the same seed and the same joint targets give the same readings
  through GaP as through `env.step` directly.

### Stage 2: SmolVLA as a graph node

- A policy bundle `smolvla-so101` whose server runs in `.venv` and calls the
  existing `_action` (`sapien_rollout.py:85-108`). GaP's own policy loop is
  tied to LIBERO (`gap/runtime/policy.py:296-339`, `413-541`), so the node
  brings its own loop.
- Tool bundles that call the existing SAM 3 outlines and picture editor. No
  copies of their logic.
- A hand-built graph: choose the cube, move, end.
- Acceptance: on ten layouts with three commands each, every command succeeds
  at the same step as with `PickPlaceScene`. The time per layout is reported
  beside the 92 to 128 s measured today (`TESTING_LEDGER.md:2896-2901`).
- After it, the user chooses: move the demo to the graph and delete the old
  loop's control code, or stop here. Two loops do not stay.

### Stage 3: Checker, one retry, stop

- The checker is a program on SAM 3's outlines, not a language model
  (Gemma reads the scene from raw pictures 0 of 12 times, a plain program on
  outlines 12 of 12, `SPEC.md:262-266`).
- GaP's ground-truth checks compare the checker with the simulator's own rule
  on every run. A disagreement is reported, never hidden.
- One retry after a failed pick, with the way home as the recovery call.
- "Stop" during a pick: shown to interrupt it, or reported as not possible.
- Acceptance: checker and simulator agree on every run of the Stage 2 set
  (count is a proposal); results not worse than Stage 2.

### Stage 4: Several steps from one sentence (only if Stage A was accepted)

- The grammar and schema of `voice/intents.py` extended to a list of calls.
- The program that builds a graph from the list, with tests for every kind of
  list of Stage A; invalid lists are refused before anything moves.
- Acceptance: the sentences of Stage A, typed, run in the twin; reported per
  sentence: list correct, graph valid, task done by the simulator's rule.

### Stage 5: Stacking

Two ways to do a stack move are built and measured side by side, on the same
layouts and seeds (decided by the user on 2026-12-01):

- **SmolVLA alone.** SmolVLA does the whole stack move, with check and one
  retry, against the 24 of 60 of today.
- **SmolVLA picks, a program places.** SmolVLA picks the cube up as in the
  bin task. Once the checker sees the cube held, a program moves it over the
  lower cube and sets it down; SmolVLA is not asked during that motion. Check
  and one retry as in the first way.

Open before the second way is built, each to be answered by reading or by a
short measurement, and put to the user (section 10 holds what the checks of
2026-12-03 found on each of the three):

- Where the two cubes' places come from. In the twin the simulator's scene
  facts hold them (`sapien_bin_env.py:293-333`); a real robot has no such
  facts and would need them from the cameras. Which source the plan uses is
  not decided.
- How a place on the table becomes joint targets. The way home only drives
  the joints back to a known pose and needs no such step. Whether the
  workshop has anything that turns a gripper position into joint targets is
  not verified; GaP's own Cartesian tools belong to the dependencies this
  plan leaves out (section 3, costs).
- What `SPEC.md` says about who moves the arm during a stack move. If the
  second way is kept, the specification is amended first; which lines is not
  checked.

After the comparison the user chooses one way; two do not stay. Then "learn
the stack" and "rebuild the stack" as sequences with that way. The remembered
stack stays where `SPEC.md` section 5 puts it (task state).

- Acceptance: both counts reported; the pass count is the user's.

### Stage 6: Tuning in the twin

- A plain sweep over actions used per plan, picture mode and step limits.
- A setting is kept only if fresh layouts are not worse.

### Stage 7: Publishing (only with the user's go-ahead for each action)

- Proposals to AMD Ryzers (newer GaP commit, SO-101 example) and to
  open-robot-skills (the bundles). Nothing is pushed without being asked.

## 6. Rules kept

- One loop in the end; `PickPlaceScene` is the authority until Stage 2 is
  accepted.
- No waiting by sleeping or repeated asking in our code. GaP's own start-up
  check sleeps in a loop (`gap/runtime/policy_manager.py:396-415`); our server
  is started by an event and handed to GaP by address instead.
- One language model at run time (`SPEC.md:123`). No language model inside
  the motion loop.
- Each fact keeps its one owner (`SPEC.md`, section 5, line 601).
- Tests go through the real entry points and are run by the agent.

## 7. Deferred

- A learned failure detector on SmolVLA (arXiv 2610.32941): it was trained on
  20,000 labelled runs. At today's 92 to 128 s per layout of three commands,
  one run at a time, that is about 170 to 240 hours (arithmetic, not
  measured).
- Self-improvement driven by a coding agent (arXiv 2611.09030): needs an
  NVIDIA graphics card and a hosted model.

## 8. Not verified

- GaP imports and runs on this machine when installed without its heavy
  dependencies.
- Where the gripper pose for `RobotIOEnv` comes from.
- Whether `sapien_env_client` can be imported in an environment without torch.
- Whether GaP's cancel token stops our node quickly enough for "stop".
- Whether a program-driven place stacks more often than SmolVLA alone, where
  its cube places come from, and how a place becomes joint targets (Stage 5).
- GaP's recording of runs for later training.
- The licence of open-robot-skills (needed before any of its code is copied;
  `THIRD_PARTY_NOTICES.md` gets an entry then).
- Everything about Gemma 4 E4B and lists of calls, until Stage A.

## 9. Sources

- GaP: `graph-robots/graph-as-policy`, main at `e572392c` (2026-11-11);
  paper arXiv 2607.05369.
- AMD Ryzers package: `AMDResearch/Ryzers`, `packages/robotics/gap` (GaP at
  `a7bdaf39`, 2026-09-19).
- `kabilankb/so101-gap` (2026-11-10).
- Study of 470,000 runs on programs around robot policies: arXiv 2611.34778.
- Small models writing robot programs: arXiv 2602.01870, 2610.10812,
  2608.22149, 2607.12220.
- Failure detector on SmolVLA: arXiv 2610.32941. Self-improvement loop:
  arXiv 2611.09030.

## 10. Picked up on 2026-12-03: cube stacking, and Step 0 (checks only)

Line numbers in this section were printed on 2026-12-03. Counts come from the
result files named beside them, all in `vla_testing/gap-step0-20261203/`
(ignored by git).

### 10.1 What the user decided on 2026-12-03

- The idea is taken up again for a cube stacking demo, now with two
  references: Graph-as-Policy (GaP) and Code-as-Policy (CaP-X, AMD Ryzers
  `packages/robotics/capx`), with the note that CaP-X could use SAM 3 to
  find the cubes.
- First a short plan for the two parts both references need: the cubes'
  places from SAM 3, and a program that moves the SO-101 twin's gripper to a
  place.
- Who moves the arm: as on 1 December. Both ways are built and measured side
  by side (Stage 5).
- Inverse kinematics (joint angles computed from a wanted gripper pose): "re-use
  the best published method"; the question put was whether LeRobot's own
  qualifies. No solver of our own is written.
- Step 0, checks only and no product code, then stop.
- After Step 0 (answers on a form, same day): Step 1 as a measurement, then
  stop (10.6); the `placo` library that LeRobot's kinematics needs goes into
  a Python environment of its own, as SAM 3 has one, when Step 2 comes; the
  two flawed result files and the trial files of Step 0 are deleted.
- After Step 1 (answers on a form, same day): Step 2 as a measurement only:
  build the placo environment, let a diagnostic move the twin's gripper to
  places with LeRobot's kinematics, report how exactly it arrives, then stop
  (10.7). On committing, the user asked for a branch to be suggested and
  wrote that this may become a separate workshop "because it does not use
  VLA". Nothing is committed and no branch is made before the user says so.

The steps given in chat on that day, in short. The chat's record is not on
disk, so this is from the session's notes and not the chat's wording:

- Step 0: checks only (10.3).
- Step 1: the cubes' places from SAM 3's outlines.
- Step 2: a program that moves the twin's gripper to a place.
- Step 3: the stack move on those two parts, both ways, measured side by side.

### 10.2 Who measures the cubes and who solves the inverse kinematics in the references

Read earlier on 2026-12-03 at these commits: CaP-X `53e9966`, AMD Ryzers
`1c7893b`, `kabilankb/so101-gap` `33f6cc1`, GaP `a7bdaf3`. Not read again
while this section was written.

| Reference | Inverse kinematics | Cube places |
| --- | --- | --- |
| CaP-X | PyRoKi, a third-party library; cuRobo optional | needs a depth picture |
| GaP | cuRobo by default (needs CUDA, that is an NVIDIA graphics card), or PyRoKi | needs a depth picture |
| `kabilankb/so101-gap` | a solver of its own (damped least squares) | depth camera |

Neither reference brings an SO-101 solver that runs on this machine as it
stands, and the twin has no depth picture in the observation SmolVLA gets.
Published for the SO-101: LeRobot's `RobotKinematics`, and a closed-form
solver (`stepankandrushin/lerobot-so101-inverse-kinematics`, Apache-2.0) that
states it does better than LeRobot's. The second was not measured here.

### 10.3 Step 0: what was measured

Three scripts in `vla_testing/diagnostics/`, each with its usage at the top.
No product file was changed and no unit test was written for them.

**a. The twin's arm poses** (`arm_poses_from_the_scene.py`, result
`arm-poses.json`, `arm-poses.npz`). One stored stacking test
(`vla_testing/random-stacking-recording-rig-sapien-20261120-110153/seed-00003`)
replayed, 285 steps:

- The simulator's own arm model against the scene: at most 0.0002 mm and
  0.045 degrees over four gripper links.
- The frame LeRobot solves for by default, `gripper_frame_link`, is 7.2 to
  26.9 mm from the scene's tip (the midpoint of the two fingertips) over the
  285 steps. A program has to work in one of the two and say which.

**b. Does LeRobot's inverse kinematics qualify?**
(`lerobot_ik_on_the_twin.py`, result `lerobot-ik-3.json`; the two flawed
earlier results, `lerobot-ik.json` and `lerobot-ik-2.json`, were deleted on
the user's word.)
LeRobot 0.7.0 with placo 0.9.15 on the twin's own robot description file
(`third_party/Xbotics-SO101-Sim/so101_sim/robots/kit_assets/kit_v1_so101.urdf`).

- Forward (joints to pose) it equals the twin: at most 0.0002 mm and 0.042
  degrees over the 285 steps. Its joint limits are the twin's.
- It follows, it does not plan. Used as LeRobot's own control code uses it
  (forward kinematics on the current joints, then one inverse call, target a
  few millimetres away: `robots/so_follower/robot_kinematic_processor.py:106`,
  `:331`, `:342-344`), along a straight line in 5 mm steps, it reached 474 of
  500 gripper poses the arm can take by construction (tilt up to 60 degrees
  from straight down), counting a pose and the same pose with the two jaws
  swapped as one grasp. As drawn only: 322 of 500; in 176 of the 178 misses
  the wrist roll joint sat on its limit.
- One call from the rest pose to a far pose, which is how a program would
  naively use it: 224 of 500 as drawn (335 with the jaws swapped) with its
  default of 8 solver steps.
- It gives no "cannot be reached" answer. It returns joints in every case;
  whether they reach the pose has to be checked with its forward kinematics.
- Found on the way: the inverse call sets the start joints but refreshes the
  links' places only after each solver step (`model/kinematics.py:126-127`,
  `:136-138`). Without a forward call on the same joints just before, the
  same request gave answers up to 291 degrees apart. With it, 20 repeats are
  identical.
- Time: 0.05 ms per call with 8 solver steps (median), 0.09 ms per call along
  a line.
- Nothing in it knows the table, the cubes or the arm's own links: no
  collision check.

Straight-down poses over the reachable square (5 by 5 places, three heights,
four jaw directions, 300 targets; best way: along a line, orientation weight
0.01): 151 reached. A search from 30 starts each found a pose for 15 of the
148 targets no way reached and none for 133. Jaw directions reached, of 4,
per place (rows: x = 0.17, 0.22, 0.27, 0.32, 0.37 m from the robot base;
columns: y = -0.055 to 0.145 m):

| Height of the frame | x 0.17 | x 0.22 | x 0.27 | x 0.32 | x 0.37 |
| --- | --- | --- | --- | --- | --- |
| red cube on the table (0.0055 m) | 4 4 4 4 4 | 4 4 4 4 4 | 4 4 4 4 2 | 0 1 0 0 0 | 0 0 0 0 0 |
| red cube on the blue cube (0.0455 m) | 4 4 4 4 4 | 4 4 4 4 4 | 4 4 4 4 1 | 0 0 0 0 0 | 0 0 0 0 0 |
| carried above the blue cube (0.1155 m) | 4 4 4 4 4 | 4 4 4 3 0 | 0 0 0 0 0 | 0 0 0 0 0 | 0 0 0 0 0 |

So in the far part of the square (x of 0.32 m and more) the arm has no
straight-down pose at all, and at carrying height none from x = 0.27 m on.
That is the arm's reach, not the solver's fault.

Answer to the user's question: yes, LeRobot's kinematics qualifies as the
published method to reuse, under four conditions that the program around it
has to meet: (1) call it as a follower, forward call first, small steps;
(2) choose between the two equal jaw directions so that the wrist roll stays
off its limit; (3) check every answer with the forward kinematics and stop
loudly when the pose is not reached; (4) plan places in the far part of the
square with a tilted gripper. About 5 in 100 reachable poses (26 of 500) were
still missed.

What it needs: both `.venv` and `.venv-sapien` already hold LeRobot 0.7.0;
the `placo` library is in neither. The check ran in a scratch environment
outside the repository (`~/.cache/lerobot-ik-check`). Decided by the user
after Step 0: placo gets an environment of its own when Step 2 comes; it is
not added to `.venv` or `.venv-sapien`.

**c. Does SAM 3 find and name the two cubes of the stacking scene?**
(`sam3_on_the_stacking_scene.py`, result `sam3-on-the-stacking-scene.json`
and a picture sheet `.png`.) The product's `Sam3Outlines` unchanged
(`sam3-tracker-rocm` 0.4.0-rc1, word "cube", outlines named by the colour
inside them), on the start pictures of the scene `stack2-recording-rig` for
the environment seeds 0 to 19, the arm at rest. An outline is checked against
the cube's centre from the scene's facts, put into the picture with the
scene's own camera projection.

| Camera, cube | Centre in the picture | Outlined and named | Outline holds the centre | Outline's middle from the centre, pixels (median, largest) |
| --- | --- | --- | --- | --- |
| top, red (20 mm) | 20 of 20 | 20 | 20 | 0.6, 2.2 |
| top, blue (40 mm) | 20 of 20 | 20 | 20 | 0.9, 1.3 |
| wrist, red | 9 of 20 | 9 | 9 | 3.2, 12.0 |
| wrist, blue | 16 of 20 | 16 | 16 | 14.7, 33.2 |

- No outline without a cube's name in either camera. In the wrist camera
  two red and two blue outlines were named where the cube's centre is outside
  the picture; those pictures were not looked at.
- SAM 3's time per picture: 0.20 s (median, top), 0.21 s (median, wrist); the
  first picture after the start took 6.7 s.
- Limits of this check: only the start of a test. No cube in the gripper, no
  cube hidden by the arm, no finished stack. Pixels were not turned into
  millimetres on the table, so this shows that the cubes are found and named,
  not yet how exactly a place can be measured.

### 10.4 What this means for the next steps (proposals, nothing ordered)

- Step 1, cube places: the top camera alone gives both cubes in every start
  picture checked, and the scene's facts hold that camera's projection. A
  place on the table then follows from the outline and the known cube size.
  `vla_testing/diagnostics/cube_places_from_pictures.py` already fits a cube
  of known size to a picture (its header, lines 9-14); whether it can be
  reused is to be read in Step 1. To be measured there: the error in
  millimetres against the scene's facts, and the two cases not covered above
  (cube in the gripper, cube on the stack). Done: see 10.6.
- Step 2, moving to a place: LeRobot's `RobotKinematics` with the four
  conditions of 10.3 b. Second candidate, if the 5 in 100 misses matter: the
  published closed-form solver, measured on the same 500 poses first. Done
  as a measurement with LeRobot's kinematics: see 10.7.
- Step 3, the stack move both ways: the lower (blue) cube stands anywhere in
  the square, so a program that places has to work with a tilted gripper in
  the far part. Whether a tilted release stacks is not measured.
- `SPEC.md:121-122` says "The arm is moved by the VLA only. No pick by
  measured position and inverse kinematics." Before "SmolVLA picks, a program
  places" is built, that decision is amended by the user.

### 10.5 Not verified on 2026-12-03

- The published closed-form SO-101 solver on the same poses.
- Anything on the real arm.
- (Measured since, in Step 1: cube places in millimetres from SAM 3's
  outlines, also with the arm over the cubes. See 10.6. In Step 2: how
  exactly the twin's gripper arrives where LeRobot's kinematics sends it,
  straight down and without a cube in the gripper. See 10.7.)
- A cube's turn on the table, and the place of a cube that is held.
- Why the stored run of 2026-11-20 holds other cube layouts than the scene
  draws today for the same environment seed (seed 1: 0.0955 m apart; seed 0
  agrees).
- Whether GaP or CaP-X installs and runs on this machine (Stage 0 of the
  plan of 1 December; not part of today's Step 0).

### 10.6 Step 1: cube places from SAM 3's outlines, measured

Ordered by the user after Step 0 as a measurement; no product code.
Script `vla_testing/diagnostics/cube_places_from_sam3_outlines.py`, result
`vla_testing/gap-step1-20261203/cube-places-from-sam3.json` (ignored by git),
tmux job `gap-step1-places-1796287628`, 09:47:08 to 09:56:39, exit 0.

**How a place is estimated.** From one thing only: the outline the product's
`Sam3Outlines` names for the cube in the top picture. The outline's middle is
followed along the camera's line of sight (the scene's own top-camera
projection) down to the height at which the cube's centre is known to be:
table plus half the cube for a cube on the table, table plus the blue cube
plus half the red cube for the red cube on the stack. Nothing is fitted and
no turn is estimated, so the search of `cube_places_from_pictures.py` was not
needed and is not copied. The table's height is in no fact of the scene; the
script reads it from the start facts.

**Against what.** The cube's place in the scene's facts, in millimetres on
the table. One pixel of the top picture is 1.14 to 1.21 mm there (medians).

**Start of a test** (seeds 0 to 49, arm at rest, both cubes on the table):

| Cube | Named by SAM 3 | Distance from the true place: median, 95th percentile, largest |
| --- | --- | --- |
| red (20 mm) | 50 of 50 | 0.74, 1.14, 2.86 mm |
| blue (40 mm) | 50 of 50 | 1.23, 1.63, 1.82 mm |

The mean error points away from the robot (red +0.74 mm, blue +1.18 mm in
x); it was not corrected.

**During tests.** The 20 stored tests of
`vla_testing/random-stacking-recording-rig-sapien-20261120-180023` (10 of
them stacked) were played again through the product's client from their
seeds and stored commands, no model run. All 20 repeat the stored test (cubes
within 0.0 mm at every one of the 10,116 steps). SAM 3 was given the top
picture at every 25th step and at the last one: 411 samples. What a cube is
doing at a sample is read from the scene's facts.

| Cube, what it is doing | Samples | Named | Distance: median, 95th percentile, largest |
| --- | --- | --- | --- |
| blue, on the table | 381 | 361 | 1.48, 20.72, 29.08 mm |
| red, on the table | 320 | 293 | 1.51, 11.01, 16.72 mm |
| red, on the blue cube | 14 | 13 | 0.99, 8.70, 10.23 mm |
| blue, on the table while the red cube is held | 34 | 31 | 1.38, 17.09, 27.64 mm |
| red, held | 34 | 29 | no estimate: one camera cannot tell its height |

The large errors are the arm in front of the cube. Split by the outline's
size against the same cube's size at the start (median 2,289 mm² on the
table for blue, 577 mm² for red), blue on the table: outline under half its
size, median 19.04 mm (64 estimates); half to 0.8, 8.76 mm (48); 0.8 to
0.95, 1.89 mm (65); above 0.95, 1.21 mm (184). Keeping only outlines of at
least 0.8 of the full size:

| Cube, what it is doing | Estimates kept | Distance: median, 95th percentile, largest |
| --- | --- | --- |
| blue, on the table | 249 of 361 | 1.24, 3.92, 6.90 mm |
| red, on the table | 178 of 293 | 1.11, 2.40, 4.46 mm |
| red, on the blue cube | 9 of 13 | 0.58, 3.96, 4.74 mm |
| blue, on the table while the red cube is held | 25 of 31 | 1.32, 3.08, 4.76 mm |

**Does the place at the start hold until the hand-over?** Read from the same
20 stored tests' cube tracks: the red cube gets 20 mm above its start height
in 15 of 20 tests (10 of them go on to stack). By that step the blue cube
has moved by more than 2 mm in 2 of the 15 (4.2 and 15.2 mm). So the blue
cube's place has to be measured again when the program takes over, not only
at the start.

**What follows for the plan (proposals, nothing ordered):**

- The top camera and SAM 3 give a cube's place on the table to about 1 to
  2 mm when the outline is whole. Placing a 20 mm cube on a 40 mm cube leaves
  10 mm on each side.
- An estimate needs a completeness check before it is used: the outline's
  size against the size a cube of that place would have. An outline cut by
  the arm gives a place up to 29 mm off without any other sign. Where the
  threshold lies (0.8 was used above) is a choice to make when the part is
  built.
- For "SmolVLA picks, a program places" the blue cube's place is taken from
  the last picture with a whole outline before the red cube is carried over
  it, and checked again after the pick.
- A held cube's place comes from the arm (forward kinematics), not from the
  top picture.
- In this stored run SmolVLA lifts the red cube in 15 of 20 tests and stacks
  in 10. Whether a program-driven place turns lifted cubes into stacks is
  what Step 3 measures; it is not predicted here.

**Not measured in Step 1:** a cube's turn; the wrist camera as a second
view; a constant correction of the mean error; other runs than the one
named; the real camera, whose projection has to come from a calibration
where the twin hands its own out.

### 10.7 Step 2: moving the twin's gripper to a place with LeRobot's kinematics, measured

Ordered by the user after Step 1 as a measurement only. No product file was
changed, and no unit test was written for the two new files.

**What was built for it.**

- `scripts/setup_placo_env.sh` builds `.venv-placo` (714 MB), the environment
  of its own the user decided on. It reads LeRobot's version from `.venv`,
  installs that LeRobot without its dependencies, and beside it only what
  LeRobot's kinematics import needs, in the ranges LeRobot's own package
  data gives, and scipy. As its log printed: lerobot 0.7.0, placo 0.9.15,
  cmeel-urdfdom 4.0.1, cmeel-tinyxml2 10.0.0, numpy 2.2.6, scipy 1.18.1,
  draccus 0.11.6, huggingface-hub 2.5.0, tqdm 4.70.1; 61 packages with what
  those pull in, and PyTorch is not among them. tmux job
  `gap-step2-env-1796289300`, exit 0. The two names are a proposal.
- `vla_testing/diagnostics/move_to_places_on_the_twin.py`, usage at its top.
  Results in `vla_testing/gap-step2-20261203/` (ignored by git).

**How it measures.**

- The scene `stack2-recording-rig` through the product's client, no model.
  The scene takes absolute joint targets (`sapien_config.py:116-117`) and
  adds the recording robot's measured zero points to the arm joints
  (`sapien_stack_env.py:243`); the script commands in simulated degrees and
  takes the zero points off.
- Where the gripper is: the scene's fact `simulated_arm_deg`
  (`sapien_stack_env.py:273`) through LeRobot's forward kinematics, for the
  frame `gripper_frame_link`. Checked again on the 285 stored steps of
  Step 0: at most 0.0002 mm from the scene's own place. The scene's facts
  hold neither a gripper place nor a contact with the table.
- The cubes are put on two far corners of the square, (0.37, 0.145) and
  (0.37, -0.055), out of the arm's way. No cube moved in any move.
- Targets: 5 by 5 places over the reachable square, the three heights of
  10.3 b, the line between the fingertips in two directions, the gripper
  straight down: 150. Per place and direction the arm goes from the start
  pose to the highest height that has a plan, straight down to the next,
  to the lowest, and back to the start pose.
- A plan follows the four conditions of 10.3 b: targets 5 mm apart on a
  straight line, a forward call before every inverse call, the jaw direction
  that keeps the wrist roll farther from its limit, and a plan is refused
  when its last answer misses the target by more than 2 mm, 3 degrees of
  tilt or 5 degrees of jaw direction, or leaves the joint limits.
- Speed: the joint targets are fed no faster than the simulator's own limit
  for one control step (`so101_sim/robots/so101_kit_slow.py`: the real
  arm's measured joint speeds times 0.6, at 30 steps a second): pan 0.58,
  lift 1.266, elbow 1.318, wrist flex 0.83, wrist roll 0.632 degrees a
  step. The scene's absolute joint mode has no limit of its own.
- "At rest": five successive readings of every arm joint within 0.005
  degrees.
- A correction: the command is raised by what the reading stays behind the
  planned joints, then held to rest. Up to three rounds per target.
- Two ways. "fresh": every height is approached with the planned joints as
  they are. "carried": what the corrections at one height added to the
  command is kept on the way down to the next height of the same place.

**The two runs.**

| Way | tmux job | Time | Exit | Steps, tests, seconds | Result file |
| --- | --- | --- | --- | --- | --- |
| fresh | `gap-step2-moves-1796289623` | 10:20:23 to 10:26:02 | 0 | 16,549, 15, 337.0 | `moves-on-the-twin.json` |
| carried | `gap-step2-carried-1796290248` | 10:30:48 to 10:35:48 | 0 | 14,875, 15, 298.5 | `moves-on-the-twin-carried.json` |

The first file was written before the way "carried" existed, so its rows
lack the two keys that way added.

**Which targets have a plan** (the same in both runs): 75 of 150, 17 at
carrying height, 29 on the blue cube, 29 on the table. No plan at any height
for the ten places with x = 0.32 and 0.37 m; none at carrying height from
x = 0.27 m on, and at x = 0.22 m none at (0.22, 0.145) and only for one of
the two jaw directions at (0.22, 0.095). The table of 10.3 b shows the same
edge. All 75 planned targets were reached and came to
rest, in both runs. All 30 returns to the start pose in each run came to
rest within 0.004 degrees of the first rest there.

**The arm hangs below what it is told.** LeRobot's plan is exact; the twin's
arm is not where the plan puts it. The scene builds the arm that way on
purpose: its drives give way as the recording robot's motors did
(`sapien_stack_env.py:117`, "a reading stays behind its command as
recorded").

- At the start pose, at rest after 27 steps: the frame is 8.215 mm from its
  commanded place, 7.483 mm below it; shoulder lift 0.413 and elbow 1.899
  degrees behind their command.
- At a target, at rest, before any correction (way "fresh", 75 targets;
  median, 95th percentile, largest): 7.849, 11.569, 19.606 mm from the
  target; below it 4.755, 9.209, 17.462 mm; sideways 6.527, 7.446, 8.916 mm;
  tilted 2.347, 3.223, 4.508 degrees. Shoulder lift behind its command by
  0.696, 1.664, 3.279 degrees, elbow by 1.496, 1.689, 1.738.
- The largest: place (0.27, 0.145) on the blue cube, 19.61 mm from the
  target, 17.46 mm below it.

**One correction in free space is enough for a stack.** Distance from the
target, at the first height of a chain (the same numbers in both runs):

| Height | Targets | No correction | One | Three |
| --- | --- | --- | --- | --- |
| carried above the blue cube | 17 | 6.951, 9.369, 9.675 mm | 0.166, 1.24, 1.278 | 0.009, 1.021, 1.068 |
| red cube on the blue cube (way "fresh") | 29 | 9.092, 13.586, 19.606 mm | 0.379, 0.622, 0.809 | 0.007, 0.009, 0.459 |

The millimetre that stays at carrying height is the plan's own miss where
the wrist flex joint is on its limit of 105 degrees (place (0.17, 0.145):
joints on the plan, 1.07 mm from the target).

**Going down to the table without the correction ends on the table (way
"fresh").** At the table height (29 targets): 7.667, 8.322, 9.431 mm from
the target before a correction, and below it 3.709, 3.747, 3.752 mm, that
is, the same depth nearly everywhere. One correction changes nothing (7.431,
8.318, 9.451 mm), three make it worse (0.224, 12.231, 12.485 mm). At place
(0.22, 0.145), jaw direction 0: 8.06, 8.07, 8.06 mm after no, one and two
corrections while the wrist flex joint falls 0.892, 1.555, 2.221 degrees
behind its command; after the third the arm comes free and stands 12.48 mm
from the target, 3.34 mm above it. Reading: the gripper rests on the table,
and every correction pushes harder against it until something gives.

- Which part touches was not read. Arithmetic on Step 0's numbers, not a
  measurement: the frame's target is 10 mm above the table, and the fixed
  fingertip ends 6.13 mm short of the frame, so it has 3.87 mm of air at
  this target; the arm stops 3.75 mm low.

**Carrying the correction down avoids that (way "carried").** At the heights
below the first of a chain, on arrival and before any new correction:

| Height | Targets | From the target | Above the target |
| --- | --- | --- | --- |
| red cube on the blue cube | 17 | 0.663, 1.092, 1.147 mm | all, by 0.08 to 1.08 mm |
| red cube on the table | 29 | 1.061, 1.861, 3.507 mm | all, by 0.48 to 3.25 mm |

- No target ends on the table. One more correction at the table height:
  0.053, 0.067, 0.083 mm.
- All 75 targets of this run: 1.21, 11.569, 19.606 mm before a correction
  (the large ones are the first heights), 0.056, 0.684, 1.278 mm after one,
  0.004, 0.472, 1.079 after two, 0.009, 0.46, 1.068 after three.
- On the way down the frame strays 1.5 to 2.4 mm from the planned line (the
  run's log lines); on the first move from the start pose about 8 mm, as it
  hangs.
- Steps: a move takes 43 steps (median; 167.7 at the 95th percentile, 197
  the longest, for a line of 197.8 mm), coming to rest after it 27 (median,
  32 the longest), coming to rest after one correction 19 (median, 28 the
  longest). At the
  scene's 30 steps a second the longest move is 6.6 s of simulated time
  (arithmetic). The computer needed 20.1 ms a step.

**What follows for the plan (proposals, nothing ordered):**

- LeRobot's kinematics is enough to plan the place. What decides whether
  the cube lands on the stack is the arm's hanging: 4 to 17 mm, against the
  10 mm a 20 mm cube has on each side of a 40 mm cube (10.6). A program that
  places has to read where the arm is and correct; a plan alone is not
  enough.
- The correction uses only the arm's joint readings. They are the state the
  scene hands out anyway (state plus zero points equals `simulated_arm_deg`
  within 0.01 degrees, checked at every step of both runs), so nothing is
  taken from the twin that a real arm does not report. No smoothing and no
  filter is involved.
- Order of a place: come to rest above the blue cube, correct once (within
  1.3 mm), go down with that correction kept (arrives within 1.2 mm on the
  blue cube, slightly high), release.
- Never add a correction while the gripper is held by something. A
  correction after which the reading does not move is the sign; the program
  has to stop there, loudly.
- Straight-down places exist up to x = 0.27 m, and at carrying height only
  up to x = 0.22 m. For a blue cube farther out the program needs a tilted
  gripper or a lower carrying height. Neither is measured.
- The frame height taken here for "red cube on the table" leaves the fixed
  fingertip about 4 mm above the table (arithmetic above). It matters for a
  program-driven pick, which this plan does not have; a place on the blue
  cube is 40 mm higher.

**Not measured in Step 2:** a cube in the gripper (its weight changes the
hanging, and so the correction to carry down); opening and closing the
gripper; tilted targets; moves from one place to another (every chain starts
at the start pose); other speeds; which part touched the table; the
published closed-form solver; the real arm.
