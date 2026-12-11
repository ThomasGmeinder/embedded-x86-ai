# Results

Everything below was measured on this computer (AMD Ryzen AI Max+ PRO 395,
Radeon 8060S, 94 GB of memory) on 5 December 2026. Each figure is copied from
the log or report of the run named beside it; the logs are in `runs/`, which
is not in the repository.

## In one paragraph

LeWM (LeWorldModel), trained from scratch for three epochs on 700 recorded
episodes, learned to predict what the arm's own motion does to the picture: it
passes three of four held-out checks, and the planner brings the hand to
within 2.7 cm of its goal on average. It knows too little about where the
cubes are. The test: estimate the position of the hand and of each cube from
the embedding (the 192 numbers the model makes of a picture, which are all
the planner sees) and compare it with the true position from the simulator.
For the hand the estimate is off by 2.1 cm on average. For a cube lying on
the table it is off by about 10 cm (red) and 8 cm (green), where always
answering the average position is off by 12 and 11 cm. The cubes are 4 and
5 cm wide. The planner
moves a cube to its goal about as often as a random policy does. It never
placed a cube and never stacked: 0 of 30 trials each, where the scripted
expert gets 30 of 30. That is in line with what is published for plain LeWM
on cube stacking (4.0 % against 3.0 % for a random policy, see the README).

## Conclusion: the work stops here

Decided by the user on 5 December 2026, after the published work and the
issues of the LeWM repositories had been read. LeWM as released is not a way
to stack cubes with the Franka arm:

- **Here:** 0 of 30 stacks and 0 of 30 pick-and-place trials, with a model we
  trained on 700 episodes of our own.
- **With far more data, by others:** the authors of arXiv 2610.01224 trained
  an unmodified LeWM on 20,000 demonstrations of robosuite's stacking task.
  It moved a cube to a goal 25 steps ahead in 16.1 % of the trials in which
  a cube had to move. They did not test a whole stack.
- **In the library's own repository:** an open pull request reports LeWM on a
  Franka Panda picking up one cube at 2 % (1 of 50), and three issues say
  that the paper's 74 % on its single-cube task counts trials in which the
  cube never had to be moved or was never held.

The sections "What others measured with LeWM on cubes" and "Matching issues
in the LeWM repositories" have the sources. No further training was run. What
does stack cubes on this computer is in the table "Beside CaP-X on the same
scene", and the section "Looked at after the stop: what does stack cubes with
a Franka arm" sets it beside what others publish. This branch
(`Franka-stacking-LeWM`) is kept as the record of a negative result; the work
on cube stacking goes on with CaP-X on the branch `franka-stacking-capx`.

**This run is not the paper's training.** It made 4,149 gradient steps on
210,000 recorded steps. The paper's recipe for its cube task is 10 epochs on
10,000 episodes of 200 steps, which is about 127,000 gradient steps on
2,000,000 recorded steps: this run is 3.3 % of that training and 10.5 % of
that data. So the result says what three epochs on 700 episodes give, not
what LeWM can do. The section "The cause, as far as it is measured" has the
evidence.

## The ladder: steering towards a goal picture

Job `plan-eval-run1-20261205-191841`, weights `franka_run1`, epoch 3, held-out
file `franka_heldout`. 30 trials per rung; every trial was run with all four
policies from the same start and with the same goal. Successes of 30:

| Rung | random | recorded actions replayed | scripted expert | LeWM with the planner |
|---|---|---|---|---|
| reach | 0 | 27 | 30 | **11** |
| push or lift | 1 | 30 | 28 | **4** |
| pick and place | 0 | 30 | 30 | **0** |
| stack | 0 | 30 | 30 | **0** |

The environment's distance to the goal, mean over the 30 trials, in cm: at the
start, at the closest point of the trial, at the end.

| Rung | random | scripted expert | LeWM with the planner |
|---|---|---|---|
| reach (the hand) | 10.5 / 7.9 / 11.8 | 10.5 / 0.4 / 0.4 | 10.5 / 2.7 / 3.7 |
| push or lift (the cubes) | 7.9 / 6.7 / 7.7 | 7.9 / 1.2 / 1.5 | 7.9 / 6.3 / 7.6 |
| pick and place (the cubes) | 15.2 / 14.8 / 15.5 | 15.2 / 0.7 / 0.7 | 15.2 / 14.8 / 16.3 |
| stack | 17.8 / 17.2 / 18.3 | 17.8 / 0.3 / 0.3 | 17.8 / 17.2 / 18.1 |

How to read it:

- **Reach.** The planner moves the hand towards the goal (10.5 cm to 2.7 cm
  at the closest), a random policy does not. It counts as a success only when
  the hand stays within 2 cm for 10 control steps in a row, which happened in
  11 of 30 trials. Three of the replayed recordings do not meet that rule
  either (27 of 30).
- **Push or lift.** 4 of 30 against 1 of 30 for the random policy; with 30
  trials that is too few to call a difference, and the cubes' mean distance
  to the goal is the same as with the random policy.
- **Pick and place, stack.** The cubes end where they started.
- The scripted expert reads the cubes' positions from the simulator, which the
  model does not get. It shows that every rung can be done within its budget.
- The library's answer "success" and the environment's own record of the
  trial agreed in all 480 trials (the job stops when they differ).
- A plan (300 action sequences, 30 rounds, 5 model steps ahead) took 1.5 to
  1.6 s. A LeWM trial took 6.0 s (reach), 12.2 s (push or lift), 39.6 s (pick
  and place) and 39.8 s (stack) on average.
- Videos of the first two trials of every rung and policy are in the run's
  folder `videos/`.

### Beside CaP-X on the same scene

From `../franka-capx-gap/RESULTS.md` (that workshop is on the branch
`franka-stacking-capx`, which was named `franka-capx-gap` until 5 December
2026 and still has that name on GitHub), cube stacking, 10 trials per setup:

| Who decides the motion | What finds the cubes | Stacked |
|---|---|---|
| CaP-X's reference program | the simulator's own values | 10 of 10 |
| CaP-X's reference program | SAM 3 | 8 of 10 |
| GPT-OSS-20B writes the program | the simulator's own values | 9 of 10 |
| GPT-OSS-20B writes the program | SAM 3 | 2 of 10 |
| Gemini writes the program, with the position check | SAM 3 | 9 of 10 |
| This workshop's scripted expert | the simulator's own values | 30 of 30 |
| LeWM with the planner | the picture only | 0 of 30 |

The trials are not the same: CaP-X starts from fresh scenes and is given a
sentence; here a trial starts from a state of a held-out episode at least 60
control steps before its stack and is given the picture of the stack.

## The four held-out checks of the trained model

Job `model-checks-franka_run1-20261205-205248` (epoch 3): 560 clips of 13
model steps from the 70 held-out episodes; the positions fit is made on 27,300
pictures of the 700 training episodes (`--fit-on franka_train`) and measured
on the 7,280 held-out pictures. Report `model_checks.json` in the run's
folder.

| Check | Result | Measured |
|---|---|---|
| one step | passed | error of the prediction 0.0355 against 0.2547 for "the picture does not change"; the ratio is 0.15, 0.12 and 0.14 with 1, 2 and 3 context pictures |
| rollout | passed | after 5 model steps the prediction with the true actions is closer to the truth than with another clip's actions in 545 of 560 clips (error 0.124 against 1.210); after 10 steps in 97.7 % (0.236 against 1.573) |
| rank | passed | the true action sequence is among the best 30 of 300 in 530 of 560 cases (by chance 10 %); median rank 1 |
| positions | **not passed** | a straight-line fit on the embedding explains 0.96 of the spread of the hand's position (2.1 cm mean error; always answering the mean position: 12.6 cm), 0.47 of the red cube's (8.4 cm; 12.7 cm) and 0.55 of the green cube's (7.3 cm; 11.8 cm). The rule asks for more than 0.5 for all three. |

The plan allows the second, long training run (10 epochs, about 8 hours) only
when the first run passes the checks. It does not, so **Run 2 was not
started**. The ladder was run on the weights of Run 1.

**Correction.** The first version of this file gave 0.26 and 0.25 for the
cubes (job `model-checks-franka_run1-20261205-191228`) and said that the model
ignores the cubes. Those figures came from a fit on 47 held-out episodes,
which is too few: a cube lies still in most pictures of an episode, so the fit
saw about as many cube positions as episodes, for 193 fitted numbers per
coordinate. The fit on the 700 training episodes gives the figures above. The
conclusion changes from "ignores the cubes" to "its estimate of where a cube
is, is off by 7 to 10 cm, too much to grasp a cube 4 cm wide".

### The same checks after every epoch

Jobs `model-checks-franka_run1-20261205-205627` (epoch 1), `-205941`
(epoch 2), `-205248` (epoch 3), all with the fit on the training episodes:

| | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| one step: prediction error / "no change" | 0.1314 / 0.1703 | 0.0604 / 0.2688 | 0.0355 / 0.2547 |
| rollout, 5 steps: true actions closer in | 484 of 560 | 542 of 560 | 545 of 560 |
| rank: true sequence among the best 30 of 300 | 272 of 560 | 509 of 560 | 530 of 560 |
| hand: explained, mean error | 0.95, 2.4 cm | 0.96, 2.2 cm | 0.96, 2.1 cm |
| red cube: explained, mean error | 0.47, 8.4 cm | 0.47, 8.5 cm | 0.47, 8.4 cm |
| green cube: explained, mean error | 0.54, 7.5 cm | 0.55, 7.3 cm | 0.55, 7.3 cm |

The predictions got better with every epoch. What the embedding holds about
the cubes did not change from the first epoch to the third. (The weights of
epoch 1 are measured with batch-normalisation averages that lag behind, see
below; that makes its first three rows look worse than the weights are.)

### Where the cubes' half comes from

Job `probe-cube-source-20261205-210447` (`runs/probes/probe_cube_source.py`,
epoch 3, the check's own fit and embeddings):

| | Red cube (the one that is carried) | Green cube |
|---|---|---|
| all pictures, fit on the embedding | 0.47 explained, 8.4 cm | 0.55, 7.3 cm |
| all pictures, fit on the hand's position alone (3 numbers) | 0.42, 8.9 cm | 0.14, 10.6 cm |
| the first two pictures of an episode (the cubes lie untouched), fit on all training pictures | 0.19, 10.5 cm | 0.54, 7.6 cm |
| the same pictures, fit on the first two pictures of the training episodes | 0.23, 10.1 cm | 0.50, 7.7 cm |
| the same pictures, always answering the mean start position | 12.2 cm | 11.2 cm |

So most of what the embedding holds about the red cube is where the hand is
(a carried cube is at the hand). For a red cube that lies untouched, the
position estimated from the embedding is off by about 10 cm on average,
hardly better than the 12 cm of always answering the average position. For
the larger green cube it is off by 7.6 cm against 11.2 cm. Both are far too
much to grasp a cube 4 or 5 cm wide.

## The cause, as far as it is measured

**Was LeWM trained?** With the library's own training script, model and
settings, with three differences: the LayerNorm replacement (README, fault
1), the amount, and the course of the learning rate (the row "Epochs" below;
found on 5 December 2026 at 22:16, after the work had stopped, and not
tested). In amount it is far from the paper (arXiv 2603.19312 v3,
appendices D and E, read again on 5 December 2026; the gradient steps are
computed from the paper's figures, not printed in it):

| | The paper's cube task | This run |
|---|---|---|
| Episodes x steps | 10,000 x 200 = 2,000,000 | 700 x 300 = 210,000 (10.5 %) |
| Epochs | 10, stopped early on a learning-rate schedule laid out for the 100 epochs of the library's settings file (an author of LeWM in issue 52 of `lucas-maes/le-wm`: "we did setup training for 100 epoch but stop after 10 epoch"). By the schedule's formula the learning rate was still at about 98 % of its peak when they stopped | 3, on a schedule laid out for 3, so the learning rate fell to zero over the run |
| Gradient steps of 128 clips | about 127,000 | 4,149 (3.3 %) |
| Cubes in the scene | 1 | 2 |
| A cube's position read from the embedding | r = 0.997 (table 4 of the paper) | 0.47 and 0.55 of the spread explained |

**Was it the right data?** The right kind: pictures of 224 pixels and actions
only, from a scripted policy, 5 control steps per model step, as in the
paper's cube task. Not the right amount: a tenth of the paper's. The paper
says that the method "relies on offline datasets with sufficient coverage" and
gives no smallest amount. The published data ablation of the related DINO-WM
on PushT goes from 0.08 success with 200 episodes over 0.48 with 1,000 to
0.92 with 18,500.

**Did the training converge, and was it stable?** Stable: the loss fell in
every epoch, SIGReg settled between 2.1 and 2.5, no loss was "not a number",
and after the last epoch training and validation agree. Not converged: the
prediction error was still falling (validation 0.119, 0.055, 0.032) when the
run ended, and it ended because its learning-rate schedule ended. The
schedule is warm-up over 1 % of the steps and then a cosine down to zero at
the last step of the last epoch (`scripts/train/lewm.py` lines 152 to 163 of
the library; `stable_pretraining/module.py` lines 588 to 590 step it after
every optimizer step). The weights of epoch 3 can therefore not simply be
trained on; a longer training is a new run.

**What that leaves open.** Two causes fit the measurements, and the
measurements made here do not separate them:

1. Too little training and data, by a factor of 31 and of 10. With its full
   recipe the paper reads a cube's position almost exactly.
2. A known weakness of plain LeWM when little of the picture moves. Three
   follow-up papers of 2026 name it: the prediction loss costs little when
   the model ignores a small object (arXiv 2610.03137), the class token
   changes little during pick and place (arXiv 2610.09940), and plain LeWM
   stacks three cubes in 4.0 % of the trials. That the cubes' figures did not
   move from epoch 1 to epoch 3 while the predictions improved fits this
   cause; three epochs are too few to rule out the first.

The section "What others measured with LeWM on cubes" below was added
afterwards. It makes the first cause the better supported one: on robosuite's
stacking task, an unmodified LeWM that the authors of arXiv 2610.01224
trained on 20,000 demonstrations knows where the cubes are to 1 to 2 cm.
(Their scene is robosuite's stacking task by their paper's words; its camera,
cube sizes and arm controller were not compared with ours.)

**What others did about it** (read on 5 December 2026; none of it was run
here):

| Remedy | Published effect | Needs here |
|---|---|---|
| Two extra training losses on the embedding: read the hand's and the objects' positions from it, and read the action from two neighbouring embeddings (arXiv 2609.03565, code `zsibot/gawm`, built on the same library) | OGBench-Cube 74 % to 87 % | the positions the dataset already stores; a change of the training script; not tried on this graphics processor |
| The second loss alone (arXiv 2610.03137) | pushing several objects 0.003 to 0.35; no gain on the single-cube task | a change of the training script |
| More epochs on more episodes (the paper's own recipe) | r = 0.997 for the cube's position | recording 1.39 s per episode; 2.06 s per gradient step |
| Patch features of a frozen DINOv2 in the place of LeWM's encoder (`prejepa.py` of the same library, DINO-WM) | OGBench-Cube 86 % against 72 to 74 %; 0.00 on robosuite Stack in another paper's table | a download of DINOv2; planning about 48 times slower |
| Goal pictures of the steps in between (sub-goals) | 0.16 to 0.55 and 30 % to 76 % in two papers | the held-out episodes already hold them |

No published work stacks cubes in robosuite from one goal picture by planning
alone. The figures of this table and of the three follow-up papers come from
a literature survey made with a helper agent on 5 December 2026; they were
not checked against the papers a second time.

## What others measured with LeWM on cubes

Read first-hand on 5 December 2026 after 21:24: the LeWM paper in full, and
the pages named below. "Position error" means: the position of the hand or of
a cube is estimated from the embedding with a straight-line fit and compared
with the true position.

| Who | Trained on | Test | Result |
|---|---|---|---|
| The LeWM paper (arXiv 2603.19312 v3, appendices D to F) | one cube (OGBench-Cube), 10,000 episodes of 200 steps, 10 epochs | start at a state of a recorded episode; the goal is the picture 25 steps later; 50 steps allowed; success when the cube is within 4 cm | 74 %. No stacking, and no goal further away than 25 steps. Its own limitation: "Planning remains restricted to short horizons" |
| Users of the LeWM code (issues 23, 89 and 113 of `lucas-maes/le-wm`) | the published weights | the same, but started before the cube was moved | "close to ~5 %" (issue 23): the 74 % counts trials whose cube is already within 4 cm of its goal at the start. The author's answer: "We are aware of this" |
| arXiv 2610.01224, on the paper's cube task | the paper's data | the paper's test, 2,000 trials | 745 trials are solved at their start; of the 1,255 in which the cube has to move, 49.7 % |
| arXiv 2610.01224, on **robosuite's Stack task** (the task of this workshop; camera, cube sizes and arm controller not compared with ours) | 20,000 demonstrations made with MimicGen, 2,196,344 pictures of 224 pixels, 10 epochs | goal 25 steps ahead, 50 steps allowed; success when the cubes are within 4 cm and the hand within 2 cm; 2,000 trials | 30.1 % overall; 44.8 % of the 980 trials in which only the hand has to move; 16.1 % of the 1,020 trials in which a cube has to be moved by 4 cm or more. Position error (median): hand 3.15 cm, carried cube 1.82 cm, resting cube 0.96 cm; always answering the same position gives 8.93, 7.56 and 6.96 cm |
| Sigma-LeWM (arXiv 2611.12732, section 5.5 and table 3) | cube stacking in IsaacSim, 1,000 demonstrations | the goal is the first picture of the finished stack | the figures are in its figure 6, which was not read as text this time (the README's 4.0 % is from the earlier reading). Its table 3: a fully trained LeWM on OGBench-Cube explains 0.93 of the spread of the cube's position and 0.84 of the hand's |
| PyTorch World's LeWM example page (a small model, 96-pixel pictures, a UR10e arm with one cube) | a scripted policy's play data | reach, and pick and place, 16 trials each | reach 75 %, pick and place 0 %. Its explanation: carrying the cube needs a detour (go down, grasp, lift, carry) that a short planning horizon never finds attractive, and the cube is a small part of the picture |

What this says about the run of this workshop:

- **Plain LeWM can learn where the cubes are in a robosuite stacking scene.**
  With the 20,000 demonstrations and 10 epochs of the authors of arXiv
  2610.01224 its position error for a cube is 1 to 2 cm
  (median). Here, with 700 episodes and 3 epochs, it is 7 to 10 cm (mean; the
  two figures are not the same statistic). This run had 29 times fewer
  episodes and a tenth of the pictures.
- **More episodes are the likelier remedy than more epochs.** Here the cubes'
  figures did not move from epoch 1 to epoch 3. 700 episodes are 700
  arrangements of the cubes at the start; 20,000 demonstrations are 20,000.
  This is a conclusion from the two sources set side by side, not a
  measurement.
- **Even fully trained, plain LeWM is far from stacking.** The published test
  asks for a goal 25 steps ahead, which is the "push or lift" rung of this
  workshop's ladder; there plain LeWM gets 16 % on robosuite Stack when a cube
  has to move. The rungs "pick and place" (goal 150 steps ahead) and "stack"
  (goal: the finished stack) ask for more than any of these sources shows for
  plain LeWM.

## Matching issues in the LeWM repositories

Read on 5 December 2026 between 22:03 and 22:05 with `gh` (GitHub's
command-line tool): the lists of all issues of `lucas-maes/le-wm` (the
paper's code) and of `galilai-group/stable-worldmodel` (the library this
workshop's image clones), the full text of the ones below, and a search of
the issue and pull-request texts of both for "stack", "stacking",
"robosuite", "franka", "panda", "pick and place", "grasp", "mimicgen" and
"small object".

| Where | State | What it says |
|---|---|---|
| stable-worldmodel, pull request 251, "Add ManiSkill3 environments (Franka Panda + SIMPLER Bridge)" | open since 9 June 2026 | The closest match. It adds Franka Panda scenes of the ManiSkill3 simulator, among them picking up a cube and stacking cubes. Its author trained LeWM on a recorded dataset of the pick-up scene (data of a random policy, 30 epochs) and steered with the planner: **2 % (1 of 50)**, "a real but low baseline". No result for the stacking scene |
| le-wm, issue 23, "Success Rate Inflation due to Sampling Strategy on Cube Task" | closed | The paper's 74 % on its single-cube task counts trials whose cube is already within 4 cm of its goal at the start. Started before the cube was moved, the success rate "drops dramatically to close to ~5%". An author of LeWM: "We are aware of this! The success rate is the same as the one proposed in the original og-bench paper!" |
| le-wm, issue 89, and stable-worldmodel, issue 271 (the same text) | open; closed | Saved videos show trials counted as successes in which the gripper "never actually secures the cube". A second user: "Same observation here as well." The author keeps the criterion, to stay comparable with other work on that benchmark |
| le-wm, issue 113, "RE: Cube task: success evaluation" | open since 16 November 2026, no answer | "The success rate of 74% seems HIGHLY inflated to me" |
| le-wm, issue 111 (and the closed issue 21 it names) | open | The evaluation draws its starts and goals from the training data; no episode is held out. This workshop holds 70 episodes out |
| le-wm, issue 49, "… how to train a robot arm in isaac/other simulation using this method" | closed | The answer is the recipe this workshop followed: record enough data, convert it to HDF5, write a data configuration, train. No result is reported |
| le-wm, issue 35 | closed | A user is "struggling" to train LeWM on a table scene with several objects (OGBench-Scene). The authors: "We did not run any training on OGBench-Scene" |
| le-wm, issue 83, "practical question about deployment" | open since 9 June 2026 | Asks how LeWM could control a real robot when no goal picture exists. No answer from the authors |

Not found: any issue or pull request about robosuite's stacking task or about
MimicGen's demonstrations. "Stack" occurs in the texts only in other senses
and as the stacking scene of pull request 251.

This workshop's result was posted on 5 December 2026 at 22:20 as a comment on
le-wm issue 113 and on stable-worldmodel pull request 251, on the user's word
and under the user's GitHub account. The text is in
`reports/comment-posted-20261205.md`; the comments are
`https://github.com/lucas-maes/le-wm/issues/113#issuecomment-7445568945` and
`https://github.com/galilai-group/stable-worldmodel/pull/251#issuecomment-7445569287`.

Faults this workshop met that have an issue of their own, by title only (the
texts were not read, except issue 97): le-wm 97 (`pyarrow` version), le-wm 60
and 46 (questions on LayerNorm), le-wm 66 (a question on batch
normalisation), stable-worldmodel 339 (`hdf5plugin` is not a declared
dependency), stable-worldmodel 280 (learning-rate schedule). Le-wm issue 15
reports LeWM running on AMD Instinct MI300X graphics processors with ROCm
without code changes; it does not report the LayerNorm fault this workshop
found on the Radeon 8060S.

## Looked at after the stop: what does stack cubes with a Franka arm

Read on 5 December 2026 between 22:25 and 23:10, after the user asked which
method is the best in the world. Nothing in this section was trained or run
here, except our own rows and the short checks on this computer's graphics
processor at the end. Each source says how it was read.

**In one sentence:** the highest counts come from finding the cubes'
positions with a camera and then running a programmed or planned pick and
place, with a language model writing or choosing the program when the task is
given in words. Models that go from the picture straight to the motion score
lower, and a world model that plans towards a goal picture, like LeWM, lowest.

### The largest public comparison

RoboLab-120, NVIDIA's simulation benchmark of 120 table-top tasks for a
Franka arm. Its leaderboard page was read first-hand (the saved copy again at
23:09). "All tasks" counts the successes over all episodes, 25 or 10 per
task. The page also groups the tasks by what they ask for; its group
"Procedural" ("affordances, reorientation, and stacking") is the one that
holds the stacking tasks. The page gives no figure for cube stacking alone.
Eight of its 21 rows:

| Entry (by whom) | Kind, in the page's words | All tasks | Group that holds stacking |
|---|---|---|---|
| AMP1 (Apple) | "Agentic LM", a language-model agent; it is given colour pictures, depth and the arm's own pose | 2,579 of 3,000 (86.0 %) | 491 of 550 (89.3 %) |
| SenseNova-RoboRSI (Nanyang Technological University) | "Agentic LM" | 685 of 1,200 (57.1 %) | 119 of 220 (54.1 %) |
| Lakeside (PrI) | "LWM" (the page does not spell it out) | 1,531 of 3,000 (51.0 %) | 169 of 550 (30.7 %) |
| BiMind v0.5 (Bicameral Robotics) | vision-language-action model: from picture and sentence straight to the motion | 590 of 1,200 (49.2 %) | 96 of 220 (43.6 %) |
| Praxis-1 (Runway) | world action model: predicts the coming video and the actions together | 555 of 1,200 (46.2 %) | 88 of 220 (40.0 %) |
| FLUX 3 Action (Black Forest Labs) | world action model | 515 of 1,200 (42.9 %) | 79 of 220 (35.9 %) |
| Cosmos3-Nano-Policy (NVIDIA) | world action model | 441 of 1,200 (36.8 %) | 60 of 220 (27.3 %) |
| π0.5 (Physical Intelligence) | vision-language-action model | 336 of 1,200 (28.0 %) | 48 of 220 (21.8 %) |

For AMP1 the page gives no size and no memory figure. Whether it can be
downloaded was not looked up.

### Programs that are given the cubes' positions, or find them with a camera

- **Our own runs** are in the table "Beside CaP-X on the same scene" above:
  10 of 10 and 30 of 30 with the simulator's own positions, 8 of 10 and 9 of
  10 with positions from SAM 3, 0 of 30 for LeWM.
- **GitHub project `TrigunAI-Innovations-Private-Limited/franka-cube-stacking`**
  (its README, read first-hand), in the simulator Isaac Sim: a scripted
  controller that is given the cubes' true positions stacked 24 of 24. With
  positions from a network the author trained on pictures of one camera on
  the wrist, 27.3 % ± 2.6 % (four seeds of 32 trials; the README calls this
  figure historical and "not re-validated for this release"). Four changes to
  the controller did not raise it. The README's own lesson: "perception
  precision sets a ceiling that control-side fixes can't escape".

So in both places the arm's motion is solved, and what is lost is lost in
finding the cubes.

### Policies trained on demonstrations of the stacking task, on a real Franka

- **"Hierarchical Policy Learning via Spectral Decomposition"** (arXiv
  2606.29570, table 4, read first-hand): a real Franka Emika Panda with one
  fixed and one wrist camera, 10 trials per task. "Stack uniform block":
  Diffusion Policy 6, Baku 6, Action Binning 9, the paper's own method (CSP)
  9 of 10. "Stack thin block": 2, 3, 6 and 9 of 10. The paper says that its
  operators themselves succeeded in about 90 % of the demonstrations of the
  uniform block and in about 50 % of the thin one.
- **Only from the summaries of a web search; the pages were not opened:** an
  index site lists π0.5, fine-tuned on 110 demonstrations, at 93 % on real
  Franka block stacking. A report on a preprint by Dynin-Robotics gives 62 to
  68.5 % for its model and 63.5 to 64 % for π0.5 without training on the
  task. The card of the Hugging Face dataset `LeeHakHo/stackcube_real60`
  (60 demonstrations on a real Franka) says that the pose tracker
  FoundationPose loses a 41 mm cube while the gripper carries it.

### The three open world action models on this computer

How they are released (file lists from Hugging Face's interface at 23:09):

| Model | Weight files | Download | Memory by the leaderboard |
|---|---|---|---|
| Praxis-1, `runwayml/praxis-1-droid` | 17 safetensors files, 54.40 GB (50.7 GiB) | needs the owner's approval | about 70 GB |
| FLUX 3 Action, `black-forest-labs/flux-3-action-droid` | `model.safetensors`, 13.89 GB; two variants of the same size and three of 7.11 GB beside it | needs the owner's approval | 69 GiB |
| Cosmos3-Nano-Policy, `nvidia/Cosmos3-Nano-Policy-DROID` | 9 safetensors files, 32.91 GB (30.6 GiB) | open | 40 GB |

Safetensors files are not tied to a maker of graphics processors. The code
of Praxis-1 (`runwayml/praxis-1-oss`, 204 Python files) and of FLUX 3 Action
(`black-forest-labs/flux-action`, 91 Python files) holds no C or CUDA C++
file.

Measured on this computer's Radeon 8060S, in the local image
`cosmos3-rocm714-gfx1151:local` (PyTorch 2.11.0 for ROCm 7.13, Triton 3.6.0).
The logs are `probe-stage2.log` and `probe-stage3.log` in
`/tmp/wam-release-check`, a temporary folder:

- PyTorch reports 47.0 GiB of graphics memory, free and in total. The weight
  files of Praxis-1 are larger than that; those of FLUX 3 Action and of
  Cosmos3-Nano-Policy are smaller.
- Recording a `torch.cuda.CUDAGraph` and running it again works. Attention
  in 16-bit (bfloat16) works. PyTorch's compiled `flex_attention` with a
  block mask works: 1.44 s for the first call, which compiles it, and 0.6 ms
  for the second.
- Triton, a language in which Praxis-1 has kernels of its own, has a
  compiler for AMD in this build. A kernel that takes `exp` from the
  namespace that chooses by processor compiles and agrees with PyTorch to
  9.5e-07. The same kernel with `exp` from Triton's CUDA namespace is
  refused. Five kernel files of Praxis-1 import from that namespace
  (`praxis/kernels/moe_gemm_triton.py`, `vae_decoder_norm_triton.py`,
  `nvfp4.py`, `nvfp4_pair.py`, `nvfp4_sm110.py`); each would need that one
  import changed. Two functions, `div_rn` and `sqrt_rn`, do not exist for AMD
  in Triton 3.6.0.
- Praxis-1 decides by the processor's capability number whether it is an
  NVIDIA Blackwell chip (`praxis/hardware.py:12-18`: first number 10 or 11).
  This Radeon reports (11, 5) and would be taken for one.

Not done: no weights were downloaded and no model was run, so the time per
action here is not measured. All three releases carry "DROID" in their name,
a published set of recordings of a Franka arm; whether they work with this
workshop's camera views is not known.

## Training (Run 1)

Job `train-franka_run1-20261205-164553`: 3 epochs of 1,383 steps of 128 clips
on `franka_train`, 8,533 s in all, exit status 0. The three launch gates
passed. 1.93 to 1.95 s per step in the progress lines of the third epoch.
Weights:
`data/checkpoints/franka_run1/weights_epoch_{1,2,3}.pt`.

Loss, prediction part, SIGReg part (the regulariser that keeps the embeddings
spread out):

| Epoch | Mean over the epoch's training steps | Validation after the epoch |
|---|---|---|
| 1 | 0.5180 / 0.1162 / 4.464 | 3.7348 / 0.1190 / 40.181 |
| 2 | 0.2551 / 0.0448 / 2.337 | 0.5391 / 0.0549 / 5.380 |
| 3 | 0.2277 / 0.0373 / 2.115 | 0.2572 / 0.0316 / 2.507 |

### Why the validation after epoch 1 looks nine times worse than training

LeWM has two batch-normalisation layers (in its projector and in the
predictor's projector). In training they use the statistics of the batch; in
evaluation, which is the validation, the checks and the planner, they use
averages stored during training. While the weights still move fast, the
stored averages lag behind. An independent reproduction of LeWM describes
this (arXiv 2608.10145, section 4.3, read on 5 December 2026). Measured here
with `runs/probes/probe_batchnorm.py` on one batch of 128 training clips
(jobs `probe-batchnorm-epoch1-20261205-191028` and
`probe-batchnorm-unit-20261205-190856`):

| | Epoch 1 | Epoch 3 |
|---|---|---|
| Stored mean of the projector's layer against the batch's mean, in batch spreads (median unit; 95 % unit) | 0.69; 1.85 | 0.056; 0.15 |
| SIGReg with the batch's statistics | 2.82 | 2.20 |
| SIGReg with the stored averages | 42.90 | 2.75 |
| Prediction error with the batch's statistics | 0.048 | 0.030 |
| Prediction error with the stored averages | 0.110 | 0.027 |

So the weights of epoch 3 are calibrated and were used as trained; nothing
was recalibrated. Weights taken from the middle of a run would have to be
checked this way before any planning with them. The same probe shows that the
graphics processor computes the layer like the processor does (relative
difference of the layer's output in 32-bit: at most 4 in 10 million).

## Measured times and the limits derived from them

Every job got a time limit of twice its projection, a bound for its first
progress line and one between two progress lines.

| Job | Took | Limits given (whole job / first line / between lines) |
|---|---|---|
| Training, 3 epochs | 8,533 s | 18,920 / 12 / 256 s |
| Batch-normalisation probe, 2 batches | 71 s and 67 s | 490 / 22 / 120 s, then 142 / 22 / 30 s |
| Model checks, 70 clips (run first to time them) | 25 s | 82 / 22 / 30 s |
| Model checks, 560 clips | 79 s | 162 / 22 / 16 s |
| Model checks, 560 clips, with the positions fit on the 700 training episodes | 202 s (epoch 3), 196 s (epoch 2) | 766 / 22 / 20 s, then 404 / 22 / 20 s |
| Probe of where the cubes' figures come from | 167 s | 392 / 22 / 20 s |
| Ladder, 2 trials per rung with videos (run first to time it) | 236 s | 542 / 22 / 60 s |
| Ladder, 30 trials per rung | 3,154 s (projected 3,316 s) | 6,632 / 22 / 80 s |

## Decisions taken while the user was away

The user had said not to stop for questions. Each of these is open to change:

- What counts as passed in the four checks (function `verdicts` in
  `src/franka_lewm/model_checks.py`), and that the plan's condition for Run 2
  means all four.
- The four rungs, their success conditions and step budgets
  (`src/franka_lewm/plan_eval.py`), and running four policies per trial.
- 30 trials per rung drawn evenly over the held-out episodes with seed 0.
- The driver switch `radeonsi_sync_compile=true` for equal pictures.
- The gradients gate with 128 clips.
- Starting Run 1 and the full ladder (55 minutes) without asking.
- Reading the stored averages of the weights files once with the Python
  environment of the workshop `so101-smolvla` (reading only).

## Not done, and open

- Run 2 (10 epochs). Whether more epochs or more episodes make the cubes
  readable is not known. Projected from this run (2,844 s per epoch of 1,383
  steps; recording 974 s and checking 830 s per 700 episodes): 10 epochs on
  the present data take 7.9 hours; 3,000 episodes take 70 minutes to record,
  59 minutes to check, 138 GB of disk and 3.4 hours per epoch; the paper's
  amount of gradient steps (about 127,000) takes about 73 hours at 2.06 s
  per step; 10 epochs on 10,000 episodes of this workshop's 300 steps take
  113 hours. None of this is planned: the work stops here (see
  "Conclusion").
- None of the remedies of the table above, and none of the helpers the README
  lists (sub-goal pictures, hard-coded opening and closing of the gripper, a
  prediction loss over several steps, a closer camera).
- The size of the embedding that is in use (its effective rank) was not
  measured.
- The LayerNorm fault, the memory fault and the first-pictures fault are
  written up as drafts in `reports/`; nothing was sent.
- No world action model was downloaded or run (see "Looked at after the
  stop"). Closing the gap between 9 of 10 and 10 of 10 with CaP-X, which is
  the camera-found position of the cubes, is work for the branch
  `franka-stacking-capx`, not for this one.
