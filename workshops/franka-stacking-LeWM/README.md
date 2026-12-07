# Franka cube stacking with LeWorldModel

This workshop records pictures and actions of a Franka arm in a simulated cube
scene, trains LeWM (LeWorldModel, arXiv 2603.19312) on them on this computer's
Radeon graphics processor, and then steers the arm towards a **goal picture**
by planning with the trained model. What came out is in
[RESULTS.md](RESULTS.md). In short: after three epochs the model predicts the
arm's own motion well and the planner brings the hand near its goal (11 of 30
reach trials), but it hardly knows where a cube is: a cube's position
estimated from the model's 192 numbers per picture is off by 8 to 10 cm on
average (the hand's by 2 cm; the cubes are 4 and 5 cm wide). The planner never
placed or stacked a cube (0 of 30 each; the scripted expert 30 of 30). The run made 3.3 % of the gradient steps of the
paper's recipe on a tenth of its data. **The work stops here** (the user's
decision of 5 December 2026): what others published, and the issues of the
LeWM repositories on GitHub, show that LeWM as released does not move cubes
reliably even with far more data (16 % of short cube moves after 20,000
demonstrations; 2 % at picking up one cube with a Franka Panda). RESULTS.md
has the sources. [RESEARCH.md](RESEARCH.md) sums up the limits of LeWM that
this workshop found and sets beside them what AMI Labs (Yann LeCun's company)
and its authors have published since to address them: hierarchical planning
(H-JEPA, ID-WM), embeddings that keep a resting object (Slow SVReg) and
sparse embeddings (LpWM). None of them tests stacking.

LeWM is a small model that learns, from camera pictures and actions, to predict
the embedding (a vector of 192 numbers) of the next picture. The planner is CEM
(the cross-entropy method): it draws 300 action sequences, asks the model where
each one leads, keeps the 30 whose predicted end is closest to the goal
picture's embedding, draws again around those, and repeats that 30 times.

Compared with the workshop [franka-capx-gap](../franka-capx-gap), LeWM with the
planner takes the place of four parts: the language model that writes a
program, the cube finder (SAM 3), the grasp network and the inverse-kinematics
server. The simulated scene (robosuite on MuJoCo) and robosuite's own
controller stay. The task is given as a picture, not as a sentence.

Nothing in here runs on a hosted service, and nothing was downloaded except
the library itself: the model is trained from scratch on data recorded here.

## What is published, so that the expectation is honest

Read on 5 December 2026, before the work started:

- Plain LeWM on stacking three cubes (Sigma-LeWM paper, figure 6, strict
  success): 4.0 %; a random policy 3.0 %; that paper's improved model 36.8 %.
- LeWM on the single-cube benchmark OGBench-Cube: 66.5 to 74 %, where a random
  policy already gets 43.6 % and success is counted without a real grasp
  (issues 23, 89, 111 and 113 of `lucas-maes/le-wm`, the repository of the
  paper's code; an earlier version of this file named the library
  stable-worldmodel for them, which was wrong).
- What did work elsewhere: sub-goal pictures (V-JEPA 2-AC), hard-coded opening
  and closing of the gripper (World Action Planner), a prediction loss over
  several steps (Sigma-LeWM, PRISM).

So the workshop measures plain LeWM on a ladder of four tasks from easy to
hard, always next to a random policy and a scripted expert. The helpers of the
last item are not built: after the result the user decided to stop.

## This computer

Measured on 5 December 2026:

- AMD Radeon 8060S (gfx1151, part of the Ryzen AI Max+ PRO 395), no NVIDIA
  card. Mesa 25.2.8 draws the camera pictures.
- 94 GB of memory, 32 processor threads, an NVMe disk with 2.3 TB free.
- The image `ryzerdocker:latest` of the workshop franka-capx-gap: PyTorch
  2.12.0 for ROCm 7.14 (AMD's computing software, in the place of NVIDIA's
  CUDA), robosuite 1.5.1, MuJoCo 3.5.0.
- The library stable-worldmodel, which holds LeWM, its training script and its
  planner, assumes an NVIDIA card. It runs here with the fixes of the next
  section. It is pinned at commit `21446f1ede6d5284e981bd7b47f432b994e6d812`.

## Five faults of this computer's software, and what the workshop does about each

Each was measured here; each fix has a test or a gate that fails when the fix
is missing.

1. **`torch.nn.LayerNorm` returns wrong gradients on this graphics processor**
   for its weight and bias, from 128 normalised rows up to at least 8,224. Its
   output and the gradient of its input are right. Measured again at the start
   of the training run (`runs/train-franka_run1-20261205-164553/job.log`): with
   8,224 rows the weight gradient is off by 0.63 of its size and the bias
   gradient by 0.66. With the published batch of 128 clips the training loss
   became "not a number" after 12 steps.
   Fix: `src/franka_lewm/layernorm.py` replaces every LayerNorm of the model
   (38 of them) by a module that keeps PyTorch's normalisation and applies
   weight and bias as a plain multiplication and addition. The names of the
   weights stay the same. The image build patches the library's own training
   script to call it; that script stays the only training script.
2. **Training runs out of graphics memory at 19 of 47 GiB**, because the
   library `stable_pretraining` switches on PyTorch's "expandable segments"
   when it is imported. Fix: the image sets
   `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`, and every job checks
   that before it starts (`scripts/in_container.sh`).
3. **`pyarrow` 26 needs NumPy 2**; the image has NumPy 1.26.4. Fix: the build
   pins `pyarrow==25.0.1` and uses the image's own package list as a
   constraints file, and fails when any package of the base image was replaced.
4. **Camera pictures come out wrong** in a process in which robosuite takes its
   first simulator step while a renderer exists (robosuite compiles parts of
   its controller with numba during that step). Fix: `warm_up_numba` in
   `src/franka_lewm/env.py` takes one step in a scene without a renderer
   first.
5. **The first 18 to 32 pictures a process draws can differ from all its later
   pictures of the same scene**: one pixel, by 3 colour steps, in 1 of the
   210,000 recorded states (`runs/probe-picture3-20261205-160757/job.log`).
   The dataset's pictures gate found it. Fix: `env.py` sets the driver's
   switch `radeonsi_sync_compile=true` before MuJoCo is imported; the first
   picture then equals the later ones. Every process therefore prints one
   line "ATTENTION: default value of option radeonsi_sync_compile overridden
   by environment." Two tests in `tests/test_env.py` hold both sides: with the
   switch the pictures are equal, without it they differ (so the test says
   when a newer driver no longer needs the switch).

Faults 1, 2 and 5 are written up for the makers of ROCm, PyTorch and Mesa as
drafts in [reports/](reports/); nothing was sent.

## The scene and the action

`src/franka_lewm/env.py`, registered for stable-worldmodel as
`swm/FrankaStack-v0`:

- robosuite's task `Stack` with the Panda arm, a red cube with 4 cm edges and
  a green cube with 5 cm edges, placed at random within x ±0.18 m and
  y ±0.12 m of the table's centre, 20 control steps per second. That is the
  scene of CaP-X in the workshop franka-capx-gap.
- The controller is robosuite's default hand-step controller (`OSC_POSE`:
  each action moves the hand's target by at most 5 cm per axis from where the
  hand is). CaP-X drives absolute joint angles; a planner that draws small
  steps around zero needs the hand-step controller.
- An action is 4 numbers from -1 to 1: dx, dy, dz of the hand, and the gripper
  (-1 open, +1 closed). The hand's rotation gets no command.
- A picture is 224 x 224 pixels from the camera `agentview`.
- `get_state` gives a row of 273 numbers that brings the scene back exactly:
  MuJoCo's state plus the state robosuite keeps outside MuJoCo. A restored
  state gives the same pictures and the same future, bit for bit.

## The training data

A planner compares 300 mostly wrong action sequences, so the model has to have
seen what wrong actions do. The data is therefore not only clean stacking.

`src/franka_lewm/expert.py` holds scripted behaviours that read the simulator's
state (where the hand and the cubes are) and re-target at every step. One
behaviour per episode of 300 control steps (15 seconds), with a noise level
per episode drawn from 0 to 0.3:

| Behaviour | Share | What it does |
|---|---|---|
| play | 45 % | stack, unstack to a free spot, move either cube |
| near miss | 25 % | grasps aimed 1 to 4 cm off, releases half on the green cube, drops from a height, pushes |
| wander | 20 % | smooth random hand motion with the gripper opening and closing, half of it close to a cube |
| start stacked | 5 % | the episode starts with red already on green |
| start in hand | 5 % | the episode starts with a cube in the closed gripper |

The plan started with 50 % play and 20 % near misses. The coverage report of
the first 20 episodes showed one step of 6,000 in a deliberate push, so weight
was moved to the near misses and, among them, to pushes.

`src/franka_lewm/collect.py` writes one file per dataset in the library's own
format (`HDF5Writer`). Row t of an episode holds the picture before action t
and action t; the file also keeps the hand's and the cubes' positions, the
full state and labels of what the script was doing.

| File | Episodes | Steps | Size | Seeds | Recorded in |
|---|---|---|---|---|---|
| `data/datasets/franka_train.h5` | 700 | 210,000 | 32.1 GB | 10000 to 10699 | 974 s |
| `data/datasets/franka_heldout.h5` | 70 | 21,000 | 3.2 GB | 20000 to 20069 | 105 s |
| `data/datasets/franka_smoke.h5` | 20 | 6,000 | 0.9 GB | 5000 to 5019 | 34 s |

The held-out file is separate because the library splits its data by clip,
not by episode, so its own validation set shares episodes with the training
set. Checks and trials of this workshop use the held-out file only.

What the training file holds (`runs/check-franka_train-20261205-161544/report.json`):
1,364 grasps, 1,044 lifts, 367 stacks, 314 stacks undone, 148 drops and 990
pushes; the gripper is commanded closed in 50.1 % of the steps; the hand is
within 5 cm of a cube in 56.3 % of the steps; the simulator's own check says
"stacked" in 9.1 % of the steps; the whole gripper is in the picture in 98.3 %
of the steps.

### The five gates a dataset has to pass

`src/franka_lewm/dataset_checks.py`; a training run refuses a file without a
record of all five.

| Gate | What has to hold |
|---|---|
| layout | the columns and counts, no value that is not a number, actions within -1 to 1, every action dimension varies, no episode seed shared with the other file |
| expert | the scripted expert without noise stacks in at least 9 of 10 fresh scenes (measured: 10 of 10) |
| coverage | each kind of event, task and phase occurs at least once per 20 episodes |
| pictures | a second process restores every stored state and draws it again: every picture has to be equal, value for value |
| actions | every episode is replayed from its first stored state with its stored actions: every later state has to come out equal, number for number |

Both files pass all five (`data/datasets/franka_train.checks.json`,
`franka_heldout.checks.json`). The check of the training file took 830 s, of
which the replay of all 700 episodes took 704 s.

## Training

- The library's own script `scripts/train/lewm.py` and its own settings: 128
  clips per batch, learning rate 5e-5, 16-bit floating point (bf16), embedding
  of 192 numbers, three context pictures.
- `config/data/franka_stack.yaml` adds the data: one model step is 5 control
  steps (0.25 s), so the model's action input is 5 x 4 = 20 numbers; a clip is
  4 model steps (1 s).
- The model has 18.0 million parameters; its weights file is 72 MB.
- Three launch gates run before every training (`src/franka_lewm/train_gates.py`):
  the dataset's record of passed checks; the LayerNorm fault (the stock module
  has to be wrong, the replacement right, so that the gate itself is known to
  see the fault); and the gradients of one real batch of 128 clips, computed
  on the processor and on the graphics processor, which have to agree to 1 in
  1,000 for every part of the model (largest difference measured in four runs
  of the gate: 1.4 in 10,000).
- `src/franka_lewm/train_hooks.py` prints a progress line every 50 steps and
  stops the run when the loss is not a number.
- Measured speed with the pictures read from the 32 GB file: 1.9 to 2.2 s per
  step, 58 to 68 clips per second; an epoch is 1,383 steps. Memory in use on
  the computer during the run of three epochs: 60 GB two minutes after the
  start, 66 GB at the end, of 94 GB.
- Training needs no network; every job's container runs with `--network=none`.
- The validation figures during a run look much worse than the training
  figures while the weights still move fast (after epoch 1: SIGReg 40.2
  against 4.5). The cause is the model's two batch-normalisation layers, whose
  stored averages lag behind; it is not a fault of the weights. After the last
  epoch the two agree. `runs/probes/probe_batchnorm.py` measures it for the
  weights of any epoch; RESULTS.md has the figures. Weights from the middle of
  a run should be checked with it before any planning.

## After training: four checks, then the ladder

`src/franka_lewm/model_checks.py` asks four questions on the held-out file
before any planning is tried. What counts as passed is defined in one place,
its function `verdicts`:

| Check | Question | Passed when |
|---|---|---|
| one step | Is the predicted next embedding closer to the true one than "the picture does not change"? | yes, with three context pictures |
| rollout | Over 1 to 10 model steps, is the prediction with the true actions closer to the truth than the prediction with another clip's actions? | in more than half of the clips after 5 model steps (lower end of the 95 % range) |
| rank | Among 300 action sequences, is the true one among the 30 with the lowest cost of the planner? | in at least half of the cases |
| positions | Can the hand's and the cubes' positions be read from the embedding with a straight-line fit? | the fit explains more than half of the spread of each of the three, on episodes it has not seen. With `--fit-on franka_train` the fit is made on the training episodes and measured on all held-out ones; without it the fit has too few episodes for the cubes |

`src/franka_lewm/plan_eval.py` then runs the ladder. Every trial starts from a
stored state of a held-out episode and gets a picture of the same episode as
its goal. The same trials are run with four policies:

- **random**: an action drawn at random at every step.
- **recorded**: the held-out episode's own actions, replayed. Not a policy to
  compare with; it shows for every trial that the goal can be reached.
- **scripted**: the scripted expert, steered on the simulator's state towards
  the goal's positions. It sees what the model does not see.
- **lewm**: the library's planner (`CEMSolver`, `ShootingCostEvaluator` with
  `GoalMSE`) with the trained model, looking 5 model steps (25 control steps)
  ahead and executing them before it plans again.

| Rung | Goal | Counts as success when, for 10 control steps in a row | Budget |
|---|---|---|---|
| reach | the picture 25 steps ahead, in which the hand has moved at least 5 cm | the hand is within 2 cm of where it is in the goal | 50 steps |
| push or lift | the picture 25 steps ahead, in which a cube that lay still has moved at least 3 cm | both cubes are within 2 cm of where they are in the goal | 100 steps |
| pick and place | the picture 150 steps ahead, in which a cube has gone to another place on the table, at least 5 cm away | both cubes are within 2 cm | 300 steps |
| stack | the first picture of the episode in which the simulator's check says "stacked" | robosuite's own check of the task: red on green, the gripper has let go | 300 steps |

## How to run it

All commands run on the computer, from this folder. Each starts one container
of the image `franka-lewm:latest` as a bounded job: a time limit, a progress
line per unit, a stop when a progress line is overdue. The log of a job is
`runs/<job name>-<date>-<time>/job.log`, its exit status is in the file `exit`
beside it. Only one container runs at a time; a launcher refuses to start
while another one is running.

```bash
# The image (208 s; needs the network and the image ryzerdocker:latest)
scripts/build_image.sh

# The tests in the container (160 tests took 237 s) and the checks of the job wrapper
TESTS_LIMIT_S=474 TESTS_FIRST_S=22 TESTS_BETWEEN_S=140 scripts/run_tests.sh
python3 -m unittest -v tests/host/job_sh_check.py

# Record: <dataset name> <episodes> <first seed>
scripts/collect.sh franka_train 700 10000
scripts/collect.sh franka_heldout 70 20000

# Check: <dataset name> <episodes>
scripts/check_dataset.sh franka_train 700
OTHER_EPISODES=700 scripts/check_dataset.sh franka_heldout 70 --other franka_train

# Train: <run name> <dataset name> <epochs> <clips in the gradients gate>
TRAIN_LIMIT_S=18920 TRAIN_FIRST_S=12 TRAIN_BETWEEN_S=256 bash scripts/train.sh franka_run1 franka_train 3 128

# The four checks of a trained model (202 s): <run name> <epoch> <held-out dataset name> [arguments of franka_lewm.model_checks]
CHECKS_LIMIT_S=404 CHECKS_FIRST_S=22 CHECKS_BETWEEN_S=20 bash scripts/model_checks.sh franka_run1 3 franka_heldout --fit-on franka_train

# The ladder: <job name> <held-out dataset name> [arguments of franka_lewm.plan_eval]
EVAL_LIMIT_S=6632 EVAL_FIRST_S=22 EVAL_BETWEEN_S=80 bash scripts/plan_eval.sh run1 franka_heldout --run franka_run1 --epoch 3 --videos 2
```

The limits of the tests, the training, the checks and the ladder are given by
the caller, each as twice a measured time; RESULTS.md names the measured times
of the runs made here. The limits of the build, the recording and the dataset
check are derived in their scripts from measurements that their headers name.

## What is where

| Path | Holds |
|---|---|
| `RESEARCH.md` | the experiments in short, the limits of LeWM found, and AMI Labs' published work that addresses them |
| `docker/` | the image's recipe, the patch of the library's training script, the build's own check |
| `src/franka_lewm/env.py` | the scene |
| `src/franka_lewm/expert.py` | the scripted behaviours |
| `src/franka_lewm/collect.py`, `dataset_checks.py` | recording and the five gates |
| `src/franka_lewm/layernorm.py`, `train_gates.py`, `train_hooks.py` | the LayerNorm replacement, the launch gates, the progress lines of a training |
| `src/franka_lewm/trained.py`, `model_checks.py`, `plan_eval.py` | loading a trained model, the four checks, the ladder |
| `config/data/franka_stack.yaml` | the data settings of the training |
| `scripts/` | the launchers; `job.sh` is the job wrapper, `run_in_container.sh` starts the container |
| `tests/` | the tests that run in the container; `tests/host/` the checks of the job wrapper |
| `reports/` | drafts of fault reports for the makers of ROCm, PyTorch and Mesa; not sent |
| `runs/probes/` | the one-off measuring programs that this file and RESULTS.md name |
| `data/`, `runs/` (but for `runs/probes/`) | datasets, weights, logs and reports; not in the repository |

## What this workshop does not do

- No real robot.
- No download of the published LeWM datasets or weights.
- No change to the workshop franka-capx-gap or to the image
  `ryzerdocker:latest`.
- Not checked: whether fault 4 or fault 5 also touches the pictures of the
  CaP-X runs in the workshop franka-capx-gap.
