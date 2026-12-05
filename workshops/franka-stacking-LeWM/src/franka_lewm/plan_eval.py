"""Steering the arm towards a goal picture with a trained LeWM, measured on a ladder of four tasks.

Every trial starts from a stored state of a held-out episode and is given a picture of
the same episode as the goal. Each trial is run with four policies, so that a figure
for the model always stands next to a floor and a ceiling:

  random     an action drawn uniformly at every step (stable-worldmodel's RandomPolicy)
  recorded   the actions of that held-out episode from the start row to the goal row,
             replayed, then standing still. Not a policy to compare with: it shows for
             every single trial whether the goal can be reached within the step budget
  scripted   the scripted expert of expert.py, steered on the simulator's state towards
             the goal's hand and cube positions (`goal_script`). It sees what the model
             does not: where the cubes are and where they have to go
  lewm       stable-worldmodel's planner: CEMSolver (300 action sequences, the best 30
             kept, 30 rounds) with ShootingCostEvaluator(model, GoalMSE()), looking 5
             model steps (25 control steps) ahead and executing all of them before it
             plans again (WorldModelPolicy)

The rungs (`RUNGS`), from easy to hard. A trial counts as a success when the
environment's condition for the task holds for 10 control steps in a row within the
budget (franka_lewm/env.py; that is what ends an episode there):

  reach           goal 25 steps ahead; the hand within 2 cm of where it is in the goal
  push or lift    goal 25 steps ahead, in which a cube that lay still gets moved by at
                  least 3 cm; both cubes within 2 cm of where they are in the goal. The
                  budget is 100 steps, so that a scripted pick from anywhere fits
  pick and place  goal 150 steps ahead, in which a cube goes from one place on the table
                  to another at least 5 cm away; both cubes within 2 cm
  stack           goal = the first picture of the episode in which robosuite's check of the
                  Stack task holds (red on green, the gripper has let go)

Trials run through stable-worldmodel's `World.evaluate(dataset=...)`, one trial per call
(so that every trial gives a progress line and gets its own goal row), and what counts
as a success is the library's answer; the environment's own record of the trial is
compared with it.

usage (in the container):
  python -m franka_lewm.plan_eval --run RUN --epoch N --heldout NAME [--trials 30]
      [--rungs "reach,stack"] [--policies "random,recorded,scripted,lewm"] [--rounds 30] [--videos 0]
exit status: 0 the evaluation ran (whatever the success counts), 3 it could not be run
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

import franka_lewm
from franka_lewm import expert, trained
from franka_lewm.progress import Progress, stage

PLAN_HORIZON = 5  # model steps the planner looks ahead, and executes before it plans again
SAMPLES = 300
ELITE = 30
ROUNDS = 30
TRIALS = 30
POLICIES = ('random', 'recorded', 'scripted', 'lewm')
AT_REST_M = 0.005  # a cube lies on the table when its centre is within this of the table's height plus half its edge
STACK_STANDS_STEPS = 20  # the stack of a goal picture has to stand for this many steps of the recording
STACK_STEPS_AHEAD = 60  # a start of the rung `stack` lies at least this many steps before the stack
CUBE_IS_THERE_M = 0.01  # the scripted expert leaves a cube alone that is this close to its goal


@dataclass(frozen=True)
class Rung:
    name: str
    task: str  # the environment's task (franka_lewm.env.TASKS)
    goal_offset: int | None  # control steps from the start row to the goal row; None: the episode's first stack
    budget: int  # control steps a policy gets


RUNGS = (
    Rung('reach', 'reach', 25, 50),
    Rung('push or lift', 'cubes', 25, 100),
    Rung('pick and place', 'cubes', 150, 300),
    Rung('stack', 'stack', None, 300),
)


@dataclass(frozen=True)
class Trial:
    rung: str
    episode: int
    start: int
    goal_offset: int


# ---- which starts of the held-out episodes are trials of a rung ---------------------------

def candidates(rung: Rung, episode: dict, table_m: float, half_sizes_m) -> list[tuple[int, int]]:
    """(start, goal offset) of every start row of one episode that is a trial of this rung.

    `episode` holds the episode's rows: 'proprio' (T, 4), 'cube_pos' (T, 6), 'stacked' (T,).
    """
    hand = np.asarray(episode['proprio'], dtype=np.float64)[:, :3]
    is_open = np.asarray(episode['proprio'])[:, 3] > expert.GRIPPER_OPEN_ABOVE_M
    cubes = np.asarray(episode['cube_pos'], dtype=np.float64).reshape(-1, 2, 3)
    stacked = np.asarray(episode['stacked']).astype(bool)
    rows = len(hand)
    at_rest = np.abs(cubes[:, :, 2] - (table_m + np.asarray(half_sizes_m))) < AT_REST_M  # (T, 2)

    if rung.name == 'stack':
        first = int(np.argmax(stacked)) if stacked.any() else None
        if first is None or first + STACK_STANDS_STEPS > rows or not stacked[first:first + STACK_STANDS_STEPS].all():
            return []
        starts = [s for s in range(0, first - STACK_STEPS_AHEAD + 1) if is_open[s] and at_rest[s].all()]
        return [(s, first - s) for s in starts]

    offset = rung.goal_offset
    starts = np.arange(0, rows - offset)
    if len(starts) == 0:
        return []
    if rung.name == 'reach':
        keep = np.linalg.norm(hand[starts + offset] - hand[starts], axis=1) >= 0.05
    else:
        moved = np.linalg.norm(cubes[starts + offset] - cubes[starts], axis=2)  # (starts, 2)
        if rung.name == 'push or lift':
            keep = is_open[starts] & ((moved >= 0.03) & at_rest[starts]).any(axis=1)
        elif rung.name == 'pick and place':
            keep = (is_open[starts] & is_open[starts + offset] & at_rest[starts].all(axis=1)
                    & at_rest[starts + offset].all(axis=1) & (moved >= 0.05).any(axis=1))
        else:
            raise ValueError(f'no rule for the rung {rung.name!r}')
    return [(int(s), offset) for s in starts[keep]]


def draw_trials(rung: Rung, per_episode: dict, count: int, rng: np.random.Generator) -> list[Trial]:
    """`count` trials drawn evenly over the episodes that have candidates; fewer when there are not enough.

    With at least `count` such episodes each gives one trial; with fewer, the episodes
    are gone through again and again, each time for a start not used yet.
    """
    episodes = sorted(episode for episode, found in per_episode.items() if found)
    if not episodes:
        return []
    if len(episodes) >= count:
        episodes = [episodes[k] for k in np.linspace(0, len(episodes) - 1, count).round().astype(int)]
    left = {episode: [per_episode[episode][k] for k in rng.permutation(len(per_episode[episode]))] for episode in set(episodes)}
    trials = []
    while len(trials) < count and any(left.values()):
        for episode in episodes:
            if len(trials) == count:
                break
            if left[episode]:
                start, offset = left[episode].pop()
                trials.append(Trial(rung.name, int(episode), int(start), int(offset)))
    return trials


def all_trials(dataset, rungs, count: int, table_m: float, half_sizes_m, seed: int = 0) -> dict:
    """{rung name: trials} from the held-out dataset's small columns."""
    columns = {name: np.asarray(dataset.get_col_data(name)) for name in ('proprio', 'cube_pos', 'stacked')}
    trials = {}
    for rung in rungs:
        per_episode = {}
        for episode, (length, offset) in enumerate(zip(dataset.lengths, dataset.offsets)):
            rows = slice(int(offset), int(offset) + int(length))
            per_episode[episode] = candidates(rung, {name: column[rows] for name, column in columns.items()}, table_m, half_sizes_m)
        trials[rung.name] = draw_trials(rung, per_episode, count, np.random.default_rng((seed, RUNGS.index(rung))))
    return trials


# ---- the four policies ------------------------------------------------------------------

def goal_script(script: expert.Script, task: str, goal_hand, goal_cubes):
    """The scripted expert's commands towards a goal, read from the scene at every step; never ends.

    `task` is the environment's task. `goal_hand` is the hand's position in the goal,
    `goal_cubes` the red and the green cube's position in the goal, (2, 3).
    """
    goal_hand = np.asarray(goal_hand, dtype=np.float64).reshape(3)
    goal_cubes = np.asarray(goal_cubes, dtype=np.float64).reshape(2, 3)
    grip = expert.GRIPPER_OPEN if script.gripper_is_open() else expert.GRIPPER_CLOSED
    if task == 'stack':
        yield from script.stack()
        grip = expert.GRIPPER_OPEN
    elif task == 'reach':
        yield from script.move(lambda: goal_hand, grip, 0.004, 10**6, 'carry')
    elif task == 'cubes':
        on_table = [abs(goal_cubes[cube][2] - script.table() - script.half(cube)) < AT_REST_M for cube in (expert.RED, expert.GREEN)]
        for cube in sorted((expert.RED, expert.GREEN), key=lambda cube: not on_table[cube]):  # cubes that go onto the table first
            if np.linalg.norm(script.cube(cube) - goal_cubes[cube]) < CUBE_IS_THERE_M:
                continue
            script.task = ('move red', 'move green')[cube]
            yield from script.pick(cube)
            if on_table[cube]:
                yield from script.place(lambda cube=cube: goal_cubes[cube] + [0.0, 0.0, expert.RELEASE_GAP_M])
                grip = expert.GRIPPER_OPEN
            else:  # the goal has the cube above the table: carried there and held
                yield from script.move(lambda cube=cube: script.hand() + goal_cubes[cube] - script.cube(cube),
                                       expert.GRIPPER_CLOSED, 0.004, 100, 'carry')
                grip = expert.GRIPPER_CLOSED
    else:
        raise ValueError(f'no script for the task {task!r}')
    while True:
        yield from script.hold(grip, 1, 'wander')


def scripted_policy(task: str, seed: int):
    """The scripted expert as a policy. It reads the goal's positions from the infos of `World.evaluate`."""
    from stable_worldmodel.policy import BasePolicy

    class ScriptedExpert(BasePolicy):
        def __init__(self):
            super().__init__()
            self.type = 'scripted'
            self.commands = None

        def get_action(self, info_dict, **kwargs):
            if self.commands is None:
                script = expert.Script(self.env.envs[0].unwrapped, np.random.default_rng(seed), noise=0.0)
                self.commands = goal_script(script, task, np.asarray(info_dict['goal_proprio']).reshape(-1)[:3],
                                            np.asarray(info_dict['goal_cube_pos']).reshape(2, 3))
            return next(self.commands).action.reshape(self.env.action_space.shape)

    return ScriptedExpert()


def recorded_policy(dataset, trial: Trial):
    """The held-out episode's own actions from the start row to the goal row, then standing still."""
    from stable_worldmodel.policy import BasePolicy

    first = int(dataset.offsets[trial.episode]) + trial.start
    actions = np.asarray(dataset.get_col_data('action'))[first:first + trial.goal_offset].astype(np.float32)

    class RecordedActions(BasePolicy):
        def __init__(self):
            super().__init__()
            self.type = 'recorded'
            self.step = 0

        def get_action(self, info_dict, **kwargs):
            if self.step < len(actions):
                action = actions[self.step]
            else:
                action = np.array([0.0, 0.0, 0.0, actions[-1][3]], dtype=np.float32)
            self.step += 1
            return action.reshape(self.env.action_space.shape)

    return RecordedActions()


def lewm_policy(model, scaler, run: trained.Run, seed: int, rounds: int = ROUNDS, samples: int = SAMPLES, elite: int = ELITE):
    """stable-worldmodel's planner around the trained model. A new one per trial: it keeps the plan it is executing."""
    import stable_worldmodel as swm
    from stable_worldmodel.planning import CEMSolver, GoalMSE, ShootingCostEvaluator

    device = next(model.parameters()).device
    solver = CEMSolver(cost=ShootingCostEvaluator(model, GoalMSE()), num_samples=samples, n_steps=rounds, topk=elite,
                       device=device, seed=seed)
    config = swm.PlanConfig(horizon=PLAN_HORIZON, receding_horizon=PLAN_HORIZON, history_len=run.history,
                            action_block=run.frameskip)
    pictures = trained.picture_transform()
    return swm.policy.WorldModelPolicy(solver=solver, config=config, process={'action': scaler},
                                       transform={'pixels': pictures, 'goal': pictures})


def make_policy(name: str, rung: Rung, trial: Trial, seed: int, dataset, model=None, scaler=None, run=None,
                rounds: int = ROUNDS):
    import stable_worldmodel as swm

    if name == 'random':
        return swm.policy.RandomPolicy(seed=seed)
    if name == 'recorded':
        return recorded_policy(dataset, trial)
    if name == 'scripted':
        return scripted_policy(rung.task, seed)
    if name == 'lewm':
        return lewm_policy(model, scaler, run, seed, rounds)
    raise ValueError(f'unknown policy {name!r}; known: {POLICIES}')


# ---- running the trials -----------------------------------------------------------------

def make_world(rung: Rung):
    import stable_worldmodel as swm

    return swm.World(franka_lewm.ENV_ID, num_envs=1, image_shape=(trained.IMAGE_SIZE, trained.IMAGE_SIZE),
                     max_episode_steps=2 * rung.budget, task=rung.task)


def run_trial(world, dataset, rung: Rung, trial: Trial, policy, video=None) -> dict:
    """One trial through stable-worldmodel's dataset-driven evaluation; returns what happened."""
    world.set_policy(policy)
    t0 = time.perf_counter()
    result = world.evaluate(dataset=dataset, episodes_idx=[trial.episode], start_steps=[trial.start],
                            goal_offset=trial.goal_offset, eval_budget=rung.budget, video=video)
    seconds = time.perf_counter() - t0
    success = bool(result['episode_successes'][0])
    metrics = dict(world.envs.envs[0].unwrapped.metrics)
    if success != metrics['ended_as_success']:
        raise RuntimeError(f'{trial}: stable-worldmodel says success={success}, the environment says '
                           f'{metrics["ended_as_success"]}; one of the two is wrong')
    return {**asdict(trial), 'success': success, 'seconds': round(seconds, 2),
            **{key: (float(value) if isinstance(value, float) else value) for key, value in metrics.items()}}


def summarise(records: list[dict]) -> list[dict]:
    """Per rung and policy: trials, successes, and the mean distances to the goal."""
    table = []
    for rung in dict.fromkeys(record['rung'] for record in records):
        for policy in dict.fromkeys(record['policy'] for record in records):
            rows = [record for record in records if record['rung'] == rung and record['policy'] == policy]
            if not rows:
                continue
            table.append({
                'rung': rung, 'policy': policy, 'trials': len(rows),
                'successes': sum(row['success'] for row in rows),
                'condition_true_at_some_step': sum(row['condition_was_true_at_some_step'] for row in rows),
                'mean_start_distance_cm': 100.0 * float(np.mean([row['start_distance_m'] for row in rows])),
                'mean_smallest_distance_cm': 100.0 * float(np.mean([row['smallest_distance_m'] for row in rows])),
                'mean_last_distance_cm': 100.0 * float(np.mean([row['last_distance_m'] for row in rows])),
                'mean_steps': float(np.mean([row['steps'] for row in rows])),
                'mean_seconds': float(np.mean([row['seconds'] for row in rows])),
            })
    return table


def evaluate(run_name: str | None, epoch: int | None, heldout: str, out_dir, trials: int = TRIALS,
             rungs=RUNGS, policies=POLICIES, rounds: int = ROUNDS, videos: int = 0, seed: int = 0,
             device: str = 'cuda', report=print) -> dict:
    """Run the ladder; writes plan_eval.json into `out_dir`. `run_name` may be None when 'lewm' is not asked for."""
    import stable_worldmodel as swm

    out_dir = Path(out_dir)
    run = model = scaler = None
    if 'lewm' in policies:
        run = trained.find_run(run_name, epoch)
        stage(f'planner evaluation with {run.weights}: fitting the action scaling on {run.train_dataset}')
        _, scaler = trained.action_normalizer(run.train_dataset)
        model = trained.load_model(run, device)
    stage(f'reading the held-out episodes of {heldout}')
    dataset = swm.data.load_dataset(heldout, keys_to_load=['pixels', 'action', 'proprio', 'cube_pos', 'state'],
                                    keys_to_cache=['action', 'proprio', 'cube_pos', 'state'])

    stage('making the scene and choosing the trials')
    worlds = {rungs[0].name: make_world(rungs[0])}
    scene = worlds[rungs[0].name].envs.envs[0].unwrapped
    chosen = all_trials(dataset, rungs, trials, scene.table_height_m(), scene.cube_half_sizes_m, seed)
    for rung in rungs:
        report(f'[plan eval] rung "{rung.name}": {len(chosen[rung.name])} trials from '
               f'{len({trial.episode for trial in chosen[rung.name]})} held-out episodes')
    total = sum(len(chosen[rung.name]) for rung in rungs) * len(policies)
    progress = Progress(total, 'trial')
    records = []
    try:
        for rung in rungs:
            if rung.name not in worlds:
                worlds[rung.name] = make_world(rung)
            world = worlds[rung.name]
            for policy_name in policies:
                for number, trial in enumerate(chosen[rung.name]):
                    policy = make_policy(policy_name, rung, trial, seed + number, dataset, model, scaler, run, rounds)
                    video = out_dir / 'videos' / f'{rung.name.replace(" ", "_")}-{policy_name}-{number:02d}' if number < videos else None
                    record = {'policy': policy_name, **run_trial(world, dataset, rung, trial, policy, video)}
                    records.append(record)
                    progress.done(
                        f'{rung.name}, {policy_name}, episode {trial.episode} from step {trial.start}, goal '
                        f'{trial.goal_offset} steps ahead: {"SUCCESS" if record["success"] else "no success"} after '
                        f'{record["steps"]} steps; distance to the goal {100 * record["start_distance_m"]:.1f} cm at the '
                        f'start, {100 * record["smallest_distance_m"]:.1f} cm at the closest, '
                        f'{100 * record["last_distance_m"]:.1f} cm at the end; {record["seconds"]:.1f} s')
            world.close()
            del worlds[rung.name]
    finally:
        for world in worlds.values():
            world.close()

    table = summarise(records)
    result = {
        'run': run.name if run else None, 'epoch': run.epoch if run else None, 'weights': run.weights if run else None,
        'heldout': str(heldout), 'trials_asked_for': trials, 'seed': seed,
        'planner': {'samples': SAMPLES, 'elite': ELITE, 'rounds': rounds, 'horizon_model_steps': PLAN_HORIZON,
                    'context_pictures': run.history if run else None, 'frameskip': run.frameskip if run else None},
        'rungs': [asdict(rung) for rung in rungs], 'summary': table, 'records': records,
        'evaluated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    (out_dir / 'plan_eval.json').write_text(json.dumps(result, indent=2) + '\n')
    for row in table:
        report(f'[plan eval] {row["rung"]:15s} {row["policy"]:9s} {row["successes"]:2d} of {row["trials"]:2d} trials; '
               f'distance to the goal {row["mean_start_distance_cm"]:5.1f} cm at the start, '
               f'{row["mean_smallest_distance_cm"]:5.1f} cm at the closest, {row["mean_last_distance_cm"]:5.1f} cm at the end '
               f'(means); {row["mean_seconds"]:.1f} s per trial')
    report(f'[plan eval] report {out_dir / "plan_eval.json"}')
    return result


def main(argv=None) -> int:
    from franka_lewm import collect

    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--run', help='run name: the folder under STABLEWM_HOME/checkpoints (needed for the policy "lewm")')
    parser.add_argument('--epoch', type=int)
    parser.add_argument('--heldout', required=True, help='name of the held-out dataset')
    parser.add_argument('--trials', type=int, default=TRIALS)
    parser.add_argument('--rungs', default=','.join(rung.name for rung in RUNGS))
    parser.add_argument('--policies', default=','.join(POLICIES))
    parser.add_argument('--rounds', type=int, default=ROUNDS, help='rounds of the planner per plan')
    parser.add_argument('--videos', type=int, default=0, help='save a video of the first N trials of every rung and policy')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args(argv)
    by_name = {rung.name: rung for rung in RUNGS}
    names = [name.strip() for name in args.rungs.split(',')]
    policies = tuple(name.strip() for name in args.policies.split(','))
    unknown = [name for name in names if name not in by_name] + [name for name in policies if name not in POLICIES]
    if unknown:
        print(f'SETUP FAILURE: unknown rung or policy {unknown}; rungs: {list(by_name)}, policies: {list(POLICIES)}', flush=True)
        return 3
    heldout = collect.dataset_path(args.heldout)
    if not heldout.exists():
        print(f'SETUP FAILURE: {heldout} does not exist', flush=True)
        return 3
    if 'lewm' in policies:
        if args.run is None or args.epoch is None:
            print('SETUP FAILURE: the policy "lewm" needs --run and --epoch', flush=True)
            return 3
        try:
            found = trained.find_run(args.run, args.epoch)
        except FileNotFoundError as error:
            print(f'SETUP FAILURE: {error}', flush=True)
            return 3
        if Path(found.train_dataset).stem == heldout.stem:
            print(f'SETUP FAILURE: {heldout.name} is the file the run was trained on', flush=True)
            return 3
    evaluate(args.run, args.epoch, str(heldout), Path.cwd(), args.trials, [by_name[name] for name in names], policies,
             args.rounds, args.videos, args.seed)
    return 0


if __name__ == '__main__':
    sys.exit(main())
