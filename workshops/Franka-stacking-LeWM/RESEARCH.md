# Research: LeWM for cube stacking, the limits found, and what AMI Labs has published since

Written on 7 December 2026. The measured figures of this workshop are in
[RESULTS.md](RESULTS.md); this file says in short what was run, which limits
of LeWM it showed, and sets beside them what AMI Labs and its authors have
published since that addresses those limits. Nothing from those papers was
run here.

- **LeWM** (LeWorldModel, arXiv 2603.19312): a small world model that learns,
  from camera pictures and actions, to predict the embedding (192 numbers) of
  the next picture. A planner then searches for actions whose predicted end
  is closest to the embedding of a goal picture.
- **JEPA** (joint-embedding predictive architecture): the family LeWM belongs
  to. It predicts in the space of embeddings, not of pixels.
- **SIGReg**: LeWM's regulariser. It keeps the embeddings spread out like a
  normal distribution, so that the model cannot make every picture the same
  embedding.
- **CEM** (cross-entropy method): the planner this workshop used, 300 action
  sequences, the best 30 kept, 30 rounds.
- **AMI Labs** (Advanced Machine Intelligence Labs): the Paris company that
  Yann LeCun co-founded after leaving Meta at the end of 2025. Its authors
  publish on JEPA world models; several of them wrote LeWM.
- **OGBench-Cube**: the single-cube benchmark of LeWM's paper. One arm, one
  cube, the goal is a picture of the cube moved.

## In short

- **What was run here** (5 December 2026): 700 recorded episodes of the
  robosuite stacking scene with a Franka Panda arm and two cubes, LeWM
  trained from scratch for three epochs on this computer's Radeon 8060S, four
  checks of the trained model, and 30 trials on each of four tasks from easy
  to hard. LeWM brought the hand near its goal in 11 of 30 reach trials and
  never placed or stacked a cube (0 of 30 each). The user stopped the work on
  5 December 2026 ([RESULTS.md: Conclusion](RESULTS.md#conclusion-the-work-stops-here)).
- **The limits found** are four: the embedding hardly holds where a resting
  cube is; one goal picture and a short planning horizon give the planner no
  way to the goal of a pick and place or a stack; the training was far
  smaller than the paper's, which the measurements here cannot separate from
  the first limit; and the published success on cubes is lower than the
  paper's headline once a cube really has to move.
- **More training is not the remedy.** The authors of arXiv 2610.01224
  (Kyoto University and Fujitsu) trained LeWM, at the size used here, on
  20,000 demonstrations of robosuite's stacking task: its embedding then
  holds where the cubes are to 1 to 2 cm, but in the trials in which a cube
  has to move to a goal 25 steps ahead it succeeds in only 16.1 %, and in
  about 23 % when the cubes' positions are added as a training target
  ([details](#more-training)).
- **What AMI has published since** addresses the first two limits, each on
  benchmarks with one cube or none:
  - H-JEPA stacks several LeWMs, each predicting further ahead, and plans
    from the top down. On OGBench-Cube three levels raise success from
    32.0 % (LeWM) to 60.0 %. Its code and trained models are public and
    built on the same library as this workshop.
  - Slow SVReg (the "content–geometry tradeoff" paper) keeps slowly changing
    things such as a resting object in the embedding. It helps most on
    Push-T, where LeWM's kind of regulariser loses the resting block; on
    OGBench-Cube the gain is small.
  - LpWM makes the embedding sparse. Its gain is with smaller predictors than
    LeWM's; with LeWM's own predictor it plans like LeWM.
  - ID-WM proposes reachable intermediate states with a diffusion model and
    reaches goals hundreds of steps away on Push-T, where a single-level
    world model fails.
- **None of them tests stacking**, two cubes, robosuite, or a goal more than
  25 environment steps away with a cube. The closest test to this workshop is
  H-JEPA's OGBench-Cube test: a 20-step stretch of a recorded episode centred
  on a grasp, with 30 steps allowed.

<a id="what-was-run"></a>
## What this workshop ran

All on 5 December 2026, in seven commits on the branch
`Franka-stacking-LeWM` (`05648bc` to `88abf1c`). Every figure is in
[RESULTS.md](RESULTS.md) with the job that made it.

| Step | What | Outcome | In RESULTS.md |
|---|---|---|---|
| Data | 700 training, 70 held-out and 20 trial episodes of 300 control steps from scripted behaviours (stacking, near misses, wandering), each file through five gates | all gates passed | README "The training data" |
| Software faults | five faults of this computer's software met and fixed, among them wrong LayerNorm gradients on the Radeon 8060S | each fix has a test or a gate | README "Five faults" |
| Training | the library's own training script and settings, 3 epochs, 4,149 gradient steps, 8,533 s | stable, not converged | [Training (Run 1)](RESULTS.md#training-run-1) |
| Four checks | one-step prediction, rollout, ranking of the true actions, and the positions of the hand and the cubes read from the embedding | three passed, positions not | [The four held-out checks](RESULTS.md#the-four-held-out-checks-of-the-trained-model) |
| Probes | the checks after every epoch; where the cubes' figures come from; the batch-normalisation lag | the cubes' figures did not move from epoch 1 to 3 | [Where the cubes' half comes from](RESULTS.md#where-the-cubes-half-comes-from) |
| The ladder | reach, push or lift, pick and place, stack; 30 trials each, with LeWM, a random policy, the recorded actions and the scripted expert | LeWM 11, 4, 0 and 0 of 30 | [The ladder](RESULTS.md#the-ladder-steering-towards-a-goal-picture) |
| Reading | the LeWM paper, follow-up papers, the issues of the LeWM repositories | the work stops | [What others measured](RESULTS.md#what-others-measured-with-lewm-on-cubes), [Matching issues](RESULTS.md#matching-issues-in-the-lewm-repositories) |
| After the stop | what does stack cubes with a Franka arm; three open world action models checked on this computer | none downloaded or run | [Looked at after the stop](RESULTS.md#looked-at-after-the-stop-what-does-stack-cubes-with-a-franka-arm) |

Run 2 (10 epochs) was not started: the plan allowed it only when all four
checks passed.

<a id="limits"></a>
## The limits found

### The embedding hardly holds where a resting cube is

Measured here: a straight-line fit on the embedding gives the hand's position
to 2.1 cm on average, but a cube that lies untouched to 10.5 cm (red, 4 cm
wide) and 7.6 cm (green, 5 cm wide), where always answering the average start
position gives 12.2 and 11.2 cm. Most of what the embedding holds about the
red cube is where the hand is. These figures did not change from epoch 1 to
epoch 3 while the predictions got better
([RESULTS.md](RESULTS.md#where-the-cubes-half-comes-from)).

Published: three follow-up papers of 2026 name the same weakness of plain
LeWM when little of the picture moves (listed in
[RESULTS.md: The cause](RESULTS.md#the-cause-as-far-as-it-is-measured)).
With 20,000 demonstrations of robosuite's stacking task, the authors of
arXiv 2610.01224 read a resting cube from an unmodified LeWM to about 1 cm
(median); RESULTS.md takes this as making the small training here the
better supported cause of this limit. What it means for success is in
"Too little training here; with far more, success stays low" below.

### One goal picture and a short horizon do not lead to a pick and place or a stack

Measured here: the planner looks 5 model steps (25 control steps) ahead. It
brings the hand near its goal, but on the rungs whose goal is 150 steps away
or is the finished stack the cubes end where they started
([RESULTS.md: The ladder](RESULTS.md#the-ladder-steering-towards-a-goal-picture)).

Published: LeWM's own paper says "Planning remains restricted to short
horizons" and tests goals 25 steps ahead only. PyTorch World's LeWM example
explains that carrying a cube needs a detour (down, grasp, lift, carry) that
a short horizon never finds attractive. H-JEPA (below) measures the same
thing: the distance to the goal in the embedding of a LeWM-like lowest level
does not fall steadily even along an expert's path.

<a id="more-training"></a>
### Too little training here; with far more, success stays low

Measured here: this run made 3.3 % of the paper's gradient steps on 10.5 %
of its amount of data, on a learning-rate schedule laid out for 3 epochs.
The measurements here cannot tell whether the cube limit above comes from
this or from LeWM itself
([RESULTS.md: The cause](RESULTS.md#the-cause-as-far-as-it-is-measured)).

Published: Hara (Kyoto University) and Suzuki (Fujitsu), arXiv 2610.01224,
not AMI, trained an unmodified LeWM from scratch, with no pretraining, for
10 epochs on 20,000 demonstrations of robosuite's stacking task made with
MimicGen (2,196,344 pictures of 224 pixels). The model and planner are the
same size as this workshop's: a ViT-Tiny encoder, 192 numbers, CEM with 300
action sequences, the best 30 kept, 30 rounds. It was trained at this one
amount of data only, so the paper shows no curve of success against the
amount of data. Its test: 2,000 trials, each starting at a state of a
training demonstration (not a held-out one) with the picture 25 steps later
as the goal, 50 steps allowed; success when both cubes are within 4 cm and
the hand within 2 cm of where they are in the goal picture.

- **The cubes are learned.** On 5,000 pictures not used in training, a
  straight-line fit on the embedding places the carried cube to 1.82 cm and
  the resting cube to 0.96 cm (median), where always answering the same
  position gives 7.56 and 6.96 cm (Table 7). The hand is placed to 3.15 cm,
  outside the 2 cm the test allows; the authors write that this error
  "does not vanish with representation size or pretraining".
- **Success stays low.** 44.8 % of the 980 trials in which only the hand has
  to move, 16.1 % of the 1,020 trials in which a cube has to move 4 cm or
  more, 30.1 % overall (Table 3).
- **Better positions do not repair it.** An extra training loss that makes
  the embedding hold the cubes' positions brings their error to 0.29 and
  0.18 cm. It changes success by +6.76 points in the trials in which a cube
  has to move (to about 23 %) and by −7.86 points in those in which only the
  hand moves. Holding both the hand's and the cubes' positions gives +9.08
  and +1.18 points; the paper's test does not count the +1.18 as a
  difference. In the authors' words: "A more accurate readout does not by
  itself raise the success rate."

So the small training here may explain the cube limit above, but not the
failure to place or stack: with about 29 times as many episodes, the cubes'
positions are in the embedding and LeWM still moves a cube to a goal
25 steps ahead in fewer than one trial in four. What is left points at the
planning itself (one goal picture, a short horizon, the distance between
embeddings as the only measure of progress), the second limit above.

### Published success on cubes is lower than the headline

The paper's 74 % on OGBench-Cube counts trials whose cube is already within
4 cm of its goal at the start; started before the cube is moved, users report
about 5 % (issues 23, 89 and 113 of `lucas-maes/le-wm`). An open pull request
reports LeWM picking up one cube with a Franka Panda in 1 of 50 trials
([RESULTS.md: Matching issues](RESULTS.md#matching-issues-in-the-lewm-repositories)).

<a id="ami-research"></a>
## What AMI Labs has published since

Rift Capital's article of 11 November 2026 counts 13 preprints since late
June 2026 with at least one author at AMI. Four of them are about planning
with world models and are read below. For each: who is at AMI, what it
changes in LeWM, what it measured, and whether code exists.

<a id="h-jepa"></a>
### H-JEPA: several LeWMs, each predicting further ahead

Zhang, Terver, Rabbat, LeCun, Balestriero; arXiv 2610.06805, 5 October 2026.
All five list AMI Labs (Rift Capital's article; the repository's README
lists "AMI Labs, NYU, INRIA Paris, Brown University"). Code: `github.com/kevinghst/H-JEPA`, MIT
licence, "built on LeWM and stable-worldmodel". Trained models: Hugging Face
`jepa-world-models/h-jepa`, 84 for the four simulated environments (9.7 GB;
21 for OGBench-Cube, 2.7 GB) and 9 for DROID.

**What it changes.** Level 1 is LeWM. Each level above takes the embeddings
of the level below and predicts twice as far ahead in its own embedding.
Planning starts at the top: the top level plans towards the goal, and its
first predicted embedding becomes the sub-goal of the level below. Planning
is by gradient descent through the model (AdamW, up to 90 iterations), not
by CEM; the LeWM baseline in the paper uses the same planner.

**What it measured on cubes.** OGBench-Cube with LeWM's own data (10,000
episodes of 200 steps). The test: 50 start and goal pairs, each a 20-step
stretch of a held-out episode centred on a grasp, 30 steps allowed, three
trained seeds. Success (Table 9, mean ± standard error over three seeds):

| Model, planner | OGBench-Cube | Push-T |
|---|---|---|
| LeWM | 32.0 ± 6.1 | 40.0 ± 2.3 |
| H-JEPA, 2 levels, planned from the top | 47.3 ± 2.7 | 45.3 ± 1.3 |
| H-JEPA, 3 levels, planned from the top | 60.0 ± 5.0 | 17.3 ± 3.5 |
| H-JEPA, 4 levels, planned from the top | 55.3 ± 4.4 | 0.7 ± 0.7 |
| H-JEPA, 2 to 4 levels, level-1 planning only, goal distance in an upper level | 12.0 to 28.0 | 0.7 to 38.0 |

On Visual AntMaze, three levels reach 73.3 % against 18.0 % for LeWM. Push-T
gets worse from three levels on; the paper gives the cause as too few
training clips from Push-T's short episodes.

**What it says about the limits found here.**

- On cubes the gain comes from splitting the task in time, not from a
  better embedding of the cube. Measuring the goal distance in an upper
  level gives "no clear benefit" on Cube and Push-T; the paper sees no
  "selective abstraction" there.
- It measures why one goal picture misleads the planner. Along held-out
  expert paths on Cube, the distance to the goal in the lowest level's
  embedding (the LeWM level of a two-level model) falls with time at a rank
  correlation of only 0.65; the distance to the next sub-goal of a two-level
  H-JEPA falls at 0.99 (Table 10).
- When scenes vary between episodes (DROID), plain LeWM keeps the scene and
  loses the arm; an extra loss that reads the action from two neighbouring
  embeddings (inverse dynamics) is needed. OGBench-Cube does not need it
  because its scene hardly varies. The scene of this workshop does not vary
  either, apart from where the cubes start.
- Its next step, in the paper's words: "test whether these gains translate
  to closed-loop control on a physical robot". It trained on H200 graphics
  processors and did not test stacking.

<a id="slow-svreg"></a>
### Slow SVReg: keeping a resting object in the embedding

Ren, Wang, Hoang, Kuang, LeCun; "The content–geometry tradeoff",
arXiv 2611.35007. Only LeCun lists AMI Labs; the others list New York
University. Whether code is released was not looked up.

**What it changes.** SVReg (sliced variance regularisation) is the paper's
regulariser in the place of SIGReg: it only asks for a minimum variance of
the embeddings along random directions. Its embeddings move smoothly, but it
can lose slowly changing things. Slow SVReg adds two parts: a small fixed set of
embedding channels that are trained to change slowly, and a predictor that
copies the present embedding and learns only the change. Both make a thing
that rarely changes, "such as a resting cube", cheap to keep.

**What it measured.** All models share one ResNet encoder (not LeWM's
vision transformer) per task; SIGReg after a batch-normalised projector, as
in LeWM, is the baseline named SIGReg-BN. OGBench-Cube: 2,000 episodes, goal
25 steps ahead, 50 steps allowed, starts and goals from held-out episodes;
six trained seeds, each over three planning seeds of 50 episodes. Planning
success (Table 1, mean ± standard deviation):

| Method | Cube, all goals | Cube, cube moves 4 cm or more | Push-T |
|---|---|---|---|
| SIGReg-BN (LeWM's regulariser) | 87.4 ± 0.8 | 79.0 ± 1.3 | 60.4 ± 2.6 |
| Slow SVReg | 89.1 ± 1.6 | 81.9 ± 2.5 | 87.3 ± 3.8 |

On Push-T, SIGReg-BN loses the resting block: its held-out readout of the
block is worse than always answering the mean (R² −0.92), Slow SVReg keeps
it (0.79). On Cube, Slow SVReg reads the cube's height almost exactly
(R² 0.98 or more), and both read the free cube's position about equally
(R² 0.59 for SIGReg-BN, 0.57 for Slow SVReg).

**What it says about the limits found here.** It names the same failure as
the cube limit above and repairs it where the object is large and rests
most of the time (Push-T). On OGBench-Cube, where LeWM's kind of model
already plans well in this paper's setup, the gain is small and the cube's
position is not read better.

<a id="lpwm"></a>
### LpWM: a sparse embedding

Kuang, Dagade, Le Lidec, Maes, Balestriero, LeCun; arXiv 2608.22764. All but
Dagade (Duke University) list AMI Labs. Code:
`github.com/YilunKuang/lpworldmodel`.

**What it changes.** LeWM with SIGReg replaced by a regulariser that matches
the embeddings to a rectified Laplace distribution, so that only about 30 to
65 % of the 384 to 4,096 numbers are not zero (Table 3).

**What it measured.** On Push-T, with predictors smaller than LeWM's (linear
or one-layer), sparse LpWM plans better than LeWM by up to 57 % (the text
does not say whether these are percentage points; the figures are in a
chart that was not read). With LeWM's own
six-layer predictor the two "perform similarly". On OGBench-Cube it adds an
optional loss that keeps the set of non-zero numbers stable between frames;
with it, the changes of that set follow the cube's motion (correlation 0.80,
from 0.21 in the text and 0.26 in the figure caption) instead of the hand's,
"at no change in planning success". Its authors note that LeWM's 25-step
Cube test "can make the planning task relatively easy".

**What it says about the limits found here.** Nothing measured on placing or
stacking. It shows a way to make contact with the cube visible in the
embedding, but not a better plan.

<a id="id-wm"></a>
### ID-WM: reachable intermediate states from a diffusion model

Zhou, Wu, Cui, Ballas, Assran, Pinto, LeCun; "Hierarchical World Models with
Implicit Dynamics", arXiv 2610.42146, 30 October 2026. The arXiv listing
gives no affiliations; Rift Capital counts it among the AMI preprints. The
paper names a video page, no code repository.

**What it changes.** A diffusion model proposes states that can be reached
25 environment steps ahead; a planner chains five of them towards the goal,
and a single-level world model of the DINO-WM kind finds the actions between
two of them.

**What it measured.** Wall, Push-T and four mazes, from states (positions),
not pictures, except one test on Push-T from 64-pixel pictures. 50 start and
goal pairs, three seeds. Push-T with random goals: 0.77 success against 0.21
for the single-level world model. Push-T from pictures, goal 75 steps away:
0.50 against 0.00 for DINO-WM.

**What it says about the limits found here.** It addresses the horizon
limit: goals more than 100 steps away, where a single-level world model
fails. No arm, no cube.

### Also from AMI, not aimed at these limits

- **Counterfactual world models** (Balestriero, LeCun, both AMI;
  arXiv 2611.24778; code `github.com/galilai-group/counterfactual-WM`):
  what would have happened under another action with the same hidden
  disturbance, on frozen DINOv2 and MAE encoders. Its abstract names
  "discontinuities" among its failures; contact is one. Only its abstract
  and introduction were read.
- **LeVJEPA, Patch Policy, and the paper on the "Platonic representation
  hypothesis"**: named in Rift Capital's article for training cost, small
  robot policies and shared representations. Not read.

<a id="limits-against-papers"></a>
## The limits set against the papers

| Limit found here | Paper that addresses it | Tested with a cube | Tested with stacking |
|---|---|---|---|
| The embedding hardly holds a resting cube | Slow SVReg; LpWM's temporal loss (contact only); H-JEPA's inverse-dynamics loss when scenes vary | OGBench-Cube, one cube: small or no gain | no |
| One goal picture and a short horizon | H-JEPA; ID-WM | H-JEPA on OGBench-Cube, 20-step grasp stretches: 32.0 to 60.0 % | no |
| Too little training | none from AMI. arXiv 2610.01224 (not AMI) trained plain LeWM on 20,000 robosuite stacking demonstrations: the cubes are held to 1 to 2 cm, success stays low | robosuite Stack, goal 25 steps ahead: 16.1 % when a cube has to move; about 23 % with the cubes' positions as an extra training target | no; 25-step stretches of stacking demonstrations, no whole stack |
| Published success lower than the headline | none; LpWM's authors note that the 25-step Cube test may be too easy | – | – |

So the published work makes two of the four limits smaller on one-cube
tasks, and arXiv 2610.01224 shows that removing the third, too little
training, is not enough by itself. A goal picture of a finished stack,
150 to 300 control steps away, with two cubes, is not tested anywhere in it.

<a id="this-computer"></a>
## What could be tried on this computer (not run, not planned)

The work stopped on the user's decision; whether to resume it is the user's
decision. Of the four papers, only H-JEPA ships both code and trained models
for a cube task, and it is built on the same library this workshop uses.
Its requirements (from its `pyproject.toml` and README, read on 7 December
2026) against this computer:

| Required | This computer (checked on 7 December 2026 unless named) | Can run here |
|---|---|---|
| A graphics processor; the paper trained on H200 | AMD Radeon 8060S (`gfx1151`, part of the Ryzen AI Max+ PRO 395); PyTorch reported 47.0 GiB of graphics memory on 5 December 2026 (RESULTS.md) | not measured here; the 21 Cube models are 2.7 GB together |
| PyTorch 2.7.1, torchvision 0.22.1, installed from PyTorch's CUDA 12.8 wheel index | the workshop image has PyTorch 2.12.0 for ROCm 7.14 (README, measured 5 December 2026) | not verified: the pin would need a ROCm build of 2.7.1 or a relaxed pin. No NVIDIA package is a base dependency; the wheel index is a switch |
| Python 3.11 | not checked today (Docker refused this account, see below) | not verified |
| MuJoCo 3.14.0 ("mujoco versions change episode outcomes (Cube, AntMaze)"), OGBench 1.2.1 | the workshop image has MuJoCo 3.5.0 (README, 5 December 2026) | a separate environment would be needed |
| stable-pretraining 0.1.7 | the workshop image has its own pinned copy of the library | not compared |
| The LayerNorm of LeWM | wrong gradients for LayerNorm's weight and bias on this graphics processor; its output and input gradient are right (README, fault 1) | H-JEPA's level 1 is LeWM, so the workshop's LayerNorm replacement would be needed for training; its planner differentiates with respect to the actions only, which uses the input gradient |
| Memory and disk | 94 GB of memory, 2.3 TB free disk, Ubuntu 24.04.5, kernel 7.0.0-38 | yes |

Two ways an H-JEPA test could go, both open:

- Evaluate its released OGBench-Cube models with its own scripts, to see
  whether its figures come out on this computer.
- Train H-JEPA on this workshop's 700 episodes and run the same ladder. It
  addresses the horizon limit; the paper gives no reason to expect it to fix
  the cube limit.

On 7 December 2026 the Docker socket was owned by `root:root`, so this
account (a member of the group `docker`) could not start containers. That
has to be repaired before any job of this workshop runs again.

<a id="how-made"></a>
## How this file was made

- Run here: everything in [RESULTS.md](RESULTS.md) and the git history of
  this branch (`git log` of the workshop folder, read on 7 December 2026).
- Read in full, as the text of each arXiv page: H-JEPA (arXiv 2610.06805;
  version 2 checked to give the same Cube figures), the content–geometry
  paper (arXiv 2611.35007), ID-WM (arXiv 2610.42146) and LpWM
  (arXiv 2608.22764). Figures in tables were read as text; the numbers of
  charts that the text does not repeat were not read.
- Read in full on 7 December 2026, as the text of its arXiv page:
  arXiv 2610.01224 ("Supervise What Decides Success"), for the section
  "Too little training here; with far more, success stays low"; its tables
  were read as text, its figures not.
- Read: H-JEPA's README and `pyproject.toml` on GitHub and its model card on
  Hugging Face; Rift Capital's article "AMI Labs, eight months in"
  (11 November 2026).
- Read in part: the abstract and introduction of the counterfactual world
  models paper (arXiv 2611.24778).
- The machine figures of "What could be tried on this computer" come from
  `lspci`, `rocm_agent_enumerator`, `lscpu`, `free`, `df`, `uname` and
  `/etc/os-release`, run on 7 December 2026, except those marked
  5 December 2026, which come from the README.

<a id="not-verified"></a>
## Not verified, not read

- The Decoder's article of 27 November 2026, "Three studies from Meta and
  AMI Labs back Yann LeCun's bet on JEPA world models": only its first
  paragraph could be fetched, so which three studies it covers is not known.
- Whether Slow SVReg's code is released; whether ID-WM's code is released
  beyond the paper's video page.
- LeVJEPA, Patch Policy and the "Platonic representation hypothesis" paper.
- Whether H-JEPA installs and runs on this computer: no part of it was
  downloaded.
- LeWAM (Balestriero and others, not an AMI paper) reports contact-rich
  tasks rising from 28.6 % to 89.7 %; only its first part was read, so it is
  not set beside the limits above.
