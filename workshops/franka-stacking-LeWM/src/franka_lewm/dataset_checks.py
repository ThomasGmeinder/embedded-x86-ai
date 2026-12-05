"""Checks of a recorded dataset. Every gate has to pass before a model is trained on the file.

Gates, in the order they run (the cheap ones first; the two expensive ones run only when
the cheap ones passed):
  layout    the columns the collector writes, one row per step, the stated numbers of
            episodes and steps, no value that is not a number, actions within -1 to 1,
            every action dimension varies, labels and seeds consistent; with --other:
            no episode seed that the other file also holds
  expert    the scripted expert without noise stacks in at least 9 of 10 fresh scenes
  coverage  what the data contains: where the hand was, how often the gripper was closed,
            and how many grasps, lifts, stacks, undone stacks, drops and pushes happened
            (definitions at `episode_events`); each kind, each task of the scripted hand
            and each of its phases at least once per 20 episodes
  pictures  a SECOND process restores each stored state, renders it, and compares with
            the stored picture: every picture has to be equal, value for value
  actions   each episode is replayed from its first stored state with its stored actions:
            every later stored state has to come out equal, number for number

"Equal" is exact. Measured 2026-12-05 (runs/probe-checks-20261205-150652/job.log): another
process reproduces 300 of 300 pictures and 299 of 299 states of an episode with difference 0.

The result is written twice: the full report (report.json, with hand_map.png, a contact
sheet and three videos) into the folder the command runs in, and a short record next to
the dataset (<name>.checks.json). The record is the one place that says whether the file
passed; it names the file's size and time of last change, so a file changed afterwards
does not count as checked (`passed_record`).

usage: python3 -u -m franka_lewm.dataset_checks --name NAME [--other NAME]
           [--picture-stride 1] [--replay-episodes N]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from franka_lewm import collect, expert
from franka_lewm.env import (ACTION_DIM, CONTROL_HZ, IMAGE_SIZE, PLACEMENT_X_M, PLACEMENT_Y_M, FrankaStackEnv,
                             project_to_picture)
from franka_lewm.progress import Progress, stage

GATES = ('layout', 'expert', 'coverage', 'pictures', 'actions')
CHEAP_GATES = ('layout', 'expert', 'coverage')
MAX_LISTED = 20  # problems written out per gate; the count of all of them is kept beside it

MIN_ACTION_SPREAD = 0.05  # standard deviation that every action dimension has to have at least
BLANK_PICTURE_SPREAD = 5.0  # a picture whose colour values spread less than this shows nothing
EXPERT_TRIALS, EXPERT_FIRST_SEED = 10, 9000

EVENTS = ('grasps', 'lifts', 'stacks', 'stacks undone', 'drops', 'pushes')
EPISODES_PER_EVENT = 20  # the coverage gate asks for one event of each kind per this many episodes
NEAR_HAND_M = 0.05  # a cube whose centre is this close to the point between the fingers can be in the hand
FULLY_OPEN_M = 0.07  # the fingers are 0.077 m apart when open
OFF_SUPPORT_M = 0.005
LIFT_RISE_M = 0.05
FALL_PER_STEP_M = 0.005  # 10 cm per second at 20 steps per second
DROP_M = 0.02
SLIDE_PER_STEP_M = 0.001
PUSH_M = 0.005
LOW_HAND_M = 0.06  # below this height above the table the fingers can touch a cube
GRIPPER_LENGTH_M = 0.10  # from the point between the fingers up to where the gripper is mounted on the arm


def _plain(value):
    """numpy values as plain Python values, for JSON."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f'cannot write {type(value).__name__} as JSON')


def _gate(name: str, problems: list, figures: dict, seconds: float) -> dict:
    return {'gate': name, 'passed': not problems, 'problem_count': len(problems), 'problems': problems[:MAX_LISTED],
            'figures': figures, 'seconds': round(seconds, 2)}


def _not_run(name: str, reason: str) -> dict:
    return _gate(name, [f'not run: {reason}'], {}, 0.0)


# ---- reading ------------------------------------------------------------------------

_table_cache: dict = {}


def small_columns(path) -> dict:
    """Every column except the pictures, whole, with 'ep_len', 'ep_offset' and 'settings'.

    Read once per state of the file (path, size, time of last change); the layout gate and
    the coverage gate use the same read.
    """
    import h5py

    path = Path(path)
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key not in _table_cache:
        _table_cache.clear()
        with h5py.File(path, 'r') as f:
            table = {}
            for name in f.keys():
                if name != 'pixels':
                    table[name] = f[name][:]
            table['settings'] = json.loads(f.attrs['franka_lewm'])
        _table_cache[key] = table
    return _table_cache[key]


def _spread_evenly(total: int, count: int | None) -> list[int]:
    if count is None or count >= total:
        return list(range(total))
    return sorted({int(round(x)) for x in np.linspace(0, total - 1, count)})


# ---- gate: layout -------------------------------------------------------------------

def check_layout(path, other=None) -> dict:
    """Columns, counts, value ranges and labels of the file; with `other`, no episode seed in both files."""
    import h5py

    t0 = time.perf_counter()
    path = Path(path)
    problems: list = []
    figures: dict = {'bytes': path.stat().st_size}
    with h5py.File(path, 'r') as f:
        expected = set(collect.COLUMNS) | {'ep_len', 'ep_offset'}
        missing, extra = expected - set(f.keys()), set(f.keys()) - expected
        if missing:
            problems.append(f'columns are missing: {sorted(missing)}')
        if extra:
            problems.append(f'columns that the collector does not write: {sorted(extra)}')
        if 'franka_lewm' not in f.attrs:
            problems.append('the file has no attribute franka_lewm with the settings of the recording')
        if problems:
            return _gate('layout', problems, figures, time.perf_counter() - t0)

        settings = json.loads(f.attrs['franka_lewm'])
        lengths, offsets = f['ep_len'][:], f['ep_offset'][:]
        episodes, rows = len(lengths), int(lengths.sum())
        figures.update(episodes=episodes, rows=rows, steps_per_episode=settings['steps_per_episode'])
        if episodes == 0:
            problems.append('the file holds no episode')
        if episodes != settings['episodes']:
            problems.append(f'the file holds {episodes} episodes, its settings say {settings["episodes"]}')
        if not np.all(lengths == settings['steps_per_episode']):
            odd = np.nonzero(lengths != settings['steps_per_episode'])[0]
            problems.append(f'{len(odd)} episodes do not have {settings["steps_per_episode"]} steps, the first is '
                            f'episode {int(odd[0])} with {int(lengths[odd[0]])}')
        if len(offsets) != episodes or not np.array_equal(offsets, np.concatenate([[0], np.cumsum(lengths)[:-1]])):
            problems.append('the episodes do not follow each other without a gap (ep_offset does not fit ep_len)')
        for column in collect.COLUMNS:
            if f[column].shape[0] != rows:
                problems.append(f'column {column} has {f[column].shape[0]} rows, the episodes have {rows} steps')
        shapes = {'pixels': ((IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8), 'action': ((ACTION_DIM,), np.float32),
                  'proprio': ((4,), np.float32), 'cube_pos': ((6,), np.float32)}
        for column, (shape, dtype) in shapes.items():
            if f[column].shape[1:] != shape or f[column].dtype != dtype:
                problems.append(f'column {column} holds {f[column].dtype} values of shape {f[column].shape[1:]}, '
                                f'expected {np.dtype(dtype)} of shape {shape}')
        if f['state'].ndim != 2 or f['state'].dtype != np.float64:
            problems.append(f'column state holds {f["state"].dtype} values of shape {f["state"].shape[1:]}, '
                            f'expected one row of float64 numbers per step')
        if problems:
            return _gate('layout', problems, figures, time.perf_counter() - t0)
        blank = [k for k, start in enumerate(offsets) if float(f['pixels'][int(start)].std()) < BLANK_PICTURE_SPREAD]
        if blank:
            problems.append(f'the first picture of {len(blank)} episodes shows nothing (its colour values spread by '
                            f'less than {BLANK_PICTURE_SPREAD}); the first is episode {blank[0]}')

    table = small_columns(path)
    for column in ('action', 'proprio', 'cube_pos', 'state', 'noise'):
        bad = ~np.isfinite(table[column])
        if bad.any():
            row = int(np.nonzero(bad.reshape(rows, -1).any(axis=1))[0][0])
            problems.append(f'column {column} holds {int(bad.sum())} values that are not finite numbers, the first in row {row}')
    action = table['action']
    finite = np.nan_to_num(action, nan=0.0, posinf=0.0, neginf=0.0)
    outside = np.abs(finite) > 1.0
    if outside.any():
        row = int(np.nonzero(outside.any(axis=1))[0][0])
        problems.append(f'{int(outside.any(axis=1).sum())} actions are outside -1 to 1, the first in row {row}: {action[row].tolist()}')
    spread = finite.std(axis=0)
    figures['action_spread'] = [round(float(x), 3) for x in spread]
    figures['action_smallest'] = [round(float(x), 3) for x in finite.min(axis=0)]
    figures['action_largest'] = [round(float(x), 3) for x in finite.max(axis=0)]
    for dimension, name in enumerate(('dx', 'dy', 'dz', 'gripper')):
        if spread[dimension] < MIN_ACTION_SPREAD:
            problems.append(f'action dimension {name} hardly varies: its spread (standard deviation) is '
                            f'{spread[dimension]:.4f}, at least {MIN_ACTION_SPREAD} is asked for')
    for column, names in (('behaviour', expert.BEHAVIOURS), ('task', expert.TASKS), ('phase', expert.PHASES)):
        wrong = (table[column] < 0) | (table[column] >= len(names))
        if wrong.any():
            problems.append(f'column {column} holds {int(wrong.sum())} labels outside 0 to {len(names) - 1}, '
                            f'the first in row {int(np.nonzero(wrong)[0][0])}')
    if not np.isin(table['stacked'], (0, 1)).all():
        problems.append('column stacked holds values other than 0 and 1')
    per_behaviour = {name: 0 for name in expert.BEHAVIOURS}
    seed_problems = behaviour_problems = noise_problems = 0
    for k, (start, steps) in enumerate(zip(offsets, lengths)):
        rows_of_episode = slice(int(start), int(start) + int(steps))
        seeds = table['episode_seed'][rows_of_episode]
        seed_problems += int(np.any(seeds != settings['first_seed'] + k))
        behaviour = table['behaviour'][rows_of_episode]
        if np.all(behaviour == behaviour[0]) and 0 <= behaviour[0] < len(expert.BEHAVIOURS):
            per_behaviour[expert.BEHAVIOURS[int(behaviour[0])]] += 1
        else:
            behaviour_problems += 1
        noise = table['noise'][rows_of_episode]
        # the level is stored as float32; 1e-6 allows for its rounding at the upper end
        noise_problems += int(not (np.all(noise == noise[0]) and 0.0 <= noise[0] <= settings['max_noise'] + 1e-6))
    if seed_problems:
        problems.append(f'{seed_problems} episodes do not carry their seed (first seed {settings["first_seed"]} plus the '
                        f"episode's number) in every row")
    if behaviour_problems:
        problems.append(f'{behaviour_problems} episodes do not have one behaviour in every row')
    if noise_problems:
        problems.append(f'{noise_problems} episodes do not have one noise level between 0 and {settings["max_noise"]}')
    figures['episodes_per_behaviour'] = per_behaviour
    if per_behaviour != settings['episodes_per_behaviour']:
        problems.append(f'episodes per behaviour are {per_behaviour}, the settings say {settings["episodes_per_behaviour"]}')
    if other is not None:
        other_seeds = np.unique(small_columns(other)['episode_seed'])
        shared = np.intersect1d(np.unique(small_columns(path)['episode_seed']), other_seeds)
        figures['seeds_shared_with_the_other_file'] = int(len(shared))
        if len(shared):
            problems.append(f'{len(shared)} episode seeds are also in {Path(other).name}, the first is {int(shared[0])}; '
                            f'held-out episodes have to come from other seeds')
    return _gate('layout', problems, figures, time.perf_counter() - t0)


# ---- gate: expert -------------------------------------------------------------------

def check_expert(env, trials: int = EXPERT_TRIALS, first_seed: int = EXPERT_FIRST_SEED, trial=expert.stack_trial) -> dict:
    """The scripted expert without noise has to stack in at least 9 of 10 fresh scenes."""
    t0 = time.perf_counter()
    needed = -(-9 * trials // 10)
    progress = Progress(trials, 'expert trial')
    results = []
    for k in range(trials):
        results.append(trial(env, first_seed + k, noise=0.0))
        progress.done(f'seed {first_seed + k}: {"stacked" if results[-1]["stacked"] else "NOT stacked"} '
                      f'after {results[-1]["steps"]} steps')
    stacked = sum(bool(r['stacked']) for r in results)
    failed = [r['seed'] for r in results if not r['stacked']]
    problems = [] if stacked >= needed else [
        f'the expert without noise stacked in {stacked} of {trials} scenes, at least {needed} are asked for; '
        f'seeds that failed: {failed}']
    figures = {'trials': trials, 'stacked': stacked, 'needed': needed, 'seeds_that_failed': failed,
               'steps': [int(r['steps']) for r in results]}
    return _gate('expert', problems, figures, time.perf_counter() - t0)


# ---- gate: coverage -----------------------------------------------------------------

def scene_geometry(env) -> dict:
    """What the coverage figures need to know about the scene, read from the scene itself."""
    return {'table_m': env.table_height_m(), 'half_sizes_m': tuple(env.cube_half_sizes_m),
            'centre': [float(x) for x in env.robosuite_env.table_offset[:2]], 'camera': env.camera_matrix()}


def _runs(mask, shortest: int = 1) -> list[tuple[int, int]]:
    """(first row, row after the last) of every run of True that is at least `shortest` rows long."""
    mask = np.asarray(mask, dtype=bool)
    edges = np.diff(np.concatenate([[False], mask, [False]]).astype(np.int8))
    starts, ends = np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]
    return [(int(s), int(e)) for s, e in zip(starts, ends) if e - s >= shortest]


def episode_events(hand, opening, cube_pos, stacked, table_m: float, half_sizes_m) -> dict:
    """What happened to the cubes in one episode, counted from the stored positions.

    hand (T, 3), opening (T,), cube_pos (T, 6: red, green), stacked (T,). Definitions:
      grasps         a cube begins to be carried: for 3 steps or more it is within 5 cm of the
                     point between the fingers, more than 5 mm above where it rests on the
                     table, the fingers are not fully open, and (red cube) it does not sit on
                     the green cube. A carry that is already under way in the first row does
                     not count.
      lifts          grasps in which the cube rose 5 cm or more above where the carry began
      stacks         robosuite's check of the Stack task becomes true (red on green, let go);
                     a stack that stands in the first row does not count
      stacks undone  the red cube sat on the green one for 5 steps or more and then no longer does
      drops          a cube falls 2 cm or more, faster than 10 cm per second, while the hand
                     does not go down with it
      pushes         a cube slides 5 mm or more on the table (3 steps or more) without being carried
    """
    hand = np.asarray(hand, dtype=np.float64)
    opening = np.asarray(opening, dtype=np.float64)
    cubes = np.asarray(cube_pos, dtype=np.float64).reshape(-1, 2, 3)
    steps = len(hand)
    counts = dict.fromkeys(EVENTS, 0)
    on_green = expert.red_on_green(cubes[:, expert.RED], cubes[:, expert.GREEN], half_sizes_m)
    for cube in (expert.RED, expert.GREEN):
        position = cubes[:, cube]
        height = position[:, 2]
        rest = table_m + half_sizes_m[cube]
        near = np.linalg.norm(position - hand, axis=1) < NEAR_HAND_M
        carried = near & (height > rest + OFF_SUPPORT_M) & (opening < FULLY_OPEN_M)
        if cube == expert.RED:
            carried &= ~on_green
        for start, end in _runs(carried, 3):
            if start == 0:
                continue
            counts['grasps'] += 1
            counts['lifts'] += int(height[start:end].max() - height[start] >= LIFT_RISE_M)

        fall = height[:-1] - height[1:]
        above_hand = height - hand[:, 2]
        left_behind = above_hand[:-1] - above_hand[1:]
        falling = np.concatenate([[False], (fall > FALL_PER_STEP_M) & (left_behind > 0.003)])
        for start, end in _runs(falling):
            counts['drops'] += int(height[start - 1] - height[end - 1] >= DROP_M)

        slide = np.linalg.norm(np.diff(position[:, :2], axis=0), axis=1)
        sliding = np.concatenate([[False], slide > SLIDE_PER_STEP_M]) & ~carried & (np.abs(height - rest) < 0.01)
        for start, end in _runs(sliding, 3):
            counts['pushes'] += int(np.linalg.norm(position[end - 1, :2] - position[start - 1, :2]) >= PUSH_M)

    counts['stacks'] = sum(1 for start, _ in _runs(np.asarray(stacked) > 0) if start > 0)
    counts['stacks undone'] = sum(1 for _, end in _runs(on_green, 5) if end < steps)
    return counts


def coverage_problems(figures: dict) -> list:
    """What the coverage gate refuses, from the figures of `coverage_figures`.

    A kind of event that is (nearly) absent, a task of the scripted hand that was (nearly)
    never started, a phase without steps, a gripper that never changes.
    """
    episodes = figures['episodes']
    needed = max(1, episodes // EPISODES_PER_EVENT)
    per = f'(one per {EPISODES_PER_EVENT} episodes)'
    problems = [f'{figures["events"][name]} {name} in {episodes} episodes, at least {needed} are asked for {per}'
                for name in EVENTS if figures['events'][name] < needed]
    problems += [f'the task "{name}" was started {count} times in {episodes} episodes, at least {needed} are asked for {per}'
                 for name, count in figures['task_segments_started'].items() if count < needed]
    problems += [f'the phase "{name}" has {count} steps in {episodes} episodes, at least {needed} are asked for {per}'
                 for name, count in figures['steps_per_phase'].items() if count < needed]
    closed_share = figures['share_of_steps_with_the_gripper_commanded_closed']
    if not 0.05 <= closed_share <= 0.95:
        problems.append(f'the gripper is commanded closed in {100 * closed_share:.1f} % of the steps; '
                        f'between 5 % and 95 % is asked for')
    return problems


def coverage_figures(table: dict, geometry: dict) -> dict:
    """The coverage report as numbers, from the columns of `small_columns`."""
    offsets, lengths = table['ep_offset'], table['ep_len']
    proprio = table['proprio'].astype(np.float64)
    hand, opening = proprio[:, :3], proprio[:, 3]
    cubes = table['cube_pos'].astype(np.float64)
    rows = len(hand)
    table_m, halves = geometry['table_m'], geometry['half_sizes_m']

    events = dict.fromkeys(EVENTS, 0)
    per_behaviour = {name: dict.fromkeys(EVENTS, 0) for name in expert.BEHAVIOURS}
    episodes_with = dict.fromkeys(EVENTS, 0)
    for start, steps in zip(offsets, lengths):
        rows_of_episode = slice(int(start), int(start) + int(steps))
        counts = episode_events(hand[rows_of_episode], opening[rows_of_episode], cubes[rows_of_episode],
                                table['stacked'][rows_of_episode], table_m, halves)
        behaviour = expert.BEHAVIOURS[int(table['behaviour'][int(start)])]
        for name in EVENTS:
            events[name] += counts[name]
            per_behaviour[behaviour][name] += counts[name]
            episodes_with[name] += int(counts[name] > 0)

    def in_the_picture(points):
        at = project_to_picture(points, geometry['camera'])
        return (at[:, 0] >= 0) & (at[:, 0] < IMAGE_SIZE) & (at[:, 1] >= 0) & (at[:, 1] < IMAGE_SIZE) & (at[:, 2] > 0)

    in_picture = in_the_picture(hand)
    # the gripper is mounted on the arm about 10 cm above the point between its fingers and hangs straight down
    whole_gripper = in_picture & in_the_picture(hand + [0.0, 0.0, GRIPPER_LENGTH_M])
    to_red = np.linalg.norm(hand - cubes[:, :3], axis=1)
    to_green = np.linalg.norm(hand - cubes[:, 3:], axis=1)
    on_green = expert.red_on_green(cubes[:, :3], cubes[:, 3:], halves)
    off_table = (cubes[:, 2] < table_m - 0.02) | (cubes[:, 5] < table_m - 0.02)

    # the cube placement area in cells of 2 cm: over how many of them has the hand been
    centre = np.asarray(geometry['centre'])
    x_edges = centre[0] + np.arange(PLACEMENT_X_M[0], PLACEMENT_X_M[1] + 1e-9, 0.02)
    y_edges = centre[1] + np.arange(PLACEMENT_Y_M[0], PLACEMENT_Y_M[1] + 1e-9, 0.02)
    over = np.histogram2d(hand[:, 0], hand[:, 1], bins=[x_edges, y_edges])[0] > 0
    low = hand[:, 2] < table_m + LOW_HAND_M
    low_over = np.histogram2d(hand[low, 0], hand[low, 1], bins=[x_edges, y_edges])[0] > 0

    def steps_per(column, names):
        counted = np.bincount(table[column].astype(np.int64), minlength=len(names))
        return {name: int(counted[k]) for k, name in enumerate(names)}

    segments = dict.fromkeys(expert.TASKS, 0)
    for start, steps in zip(offsets, lengths):
        task = table['task'][int(start):int(start) + int(steps)]
        for row in np.concatenate([[0], np.nonzero(np.diff(task))[0] + 1]):
            segments[expert.TASKS[int(task[row])]] += 1

    return {
        'episodes': int(len(offsets)), 'steps': int(rows),
        'events': events, 'events_per_behaviour': per_behaviour, 'episodes_with_at_least_one': episodes_with,
        'share_of_steps_with_the_gripper_commanded_closed': float((table['action'][:, 3] > 0).mean()),
        'share_of_steps_with_the_fingers_not_fully_open': float((opening < FULLY_OPEN_M).mean()),
        'share_of_steps_with_the_point_between_the_fingers_in_the_picture': float(in_picture.mean()),
        'share_of_steps_with_the_whole_gripper_in_the_picture': float(whole_gripper.mean()),
        'share_of_steps_with_the_hand_within_5_cm_of_a_cube': float((np.minimum(to_red, to_green) < 0.05).mean()),
        'share_of_steps_with_red_on_green': float(on_green.mean()),
        'share_of_steps_stacked_by_the_simulator_check': float((table['stacked'] > 0).mean()),
        'share_of_steps_with_a_cube_below_the_table_top': float(off_table.mean()),
        'share_of_placement_cells_the_hand_was_over': float(over.mean()),
        'share_of_placement_cells_the_hand_was_low_over': float(low_over.mean()),
        'hand_range_m': {axis: [round(float(hand[:, k].min()), 3), round(float(hand[:, k].max()), 3)]
                         for k, axis in enumerate('xyz')},
        'steps_per_behaviour': steps_per('behaviour', expert.BEHAVIOURS),
        'steps_per_task': steps_per('task', expert.TASKS),
        'steps_per_phase': steps_per('phase', expert.PHASES),
        'task_segments_started': segments,
    }


def hand_map(table: dict, geometry: dict, out_png) -> None:
    """A picture of where the hand was: from above, by height, and in the camera's picture."""
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    hand = table['proprio'][:, :3].astype(np.float64)
    centre, table_m = np.asarray(geometry['centre']), geometry['table_m']
    picture = project_to_picture(hand, geometry['camera'])
    figure, axes = plt.subplots(1, 3, figsize=(16, 5))
    axes[0].hist2d(hand[:, 0] - centre[0], hand[:, 1] - centre[1], bins=[np.arange(-0.4, 0.401, 0.02)] * 2, cmin=1)
    axes[0].plot([PLACEMENT_X_M[0], PLACEMENT_X_M[1], PLACEMENT_X_M[1], PLACEMENT_X_M[0], PLACEMENT_X_M[0]],
                 [PLACEMENT_Y_M[0], PLACEMENT_Y_M[0], PLACEMENT_Y_M[1], PLACEMENT_Y_M[1], PLACEMENT_Y_M[0]], 'r-')
    axes[0].set(title='hand from above (steps per 2 cm cell); red: where cubes start',
                xlabel='x from the table centre, m', ylabel='y from the table centre, m', aspect='equal')
    axes[1].hist((hand[:, 2] - table_m) * 100, bins=np.arange(0, 41, 1))
    axes[1].set(title='height of the point between the fingers', xlabel='cm above the table', ylabel='steps')
    axes[2].hist2d(picture[:, 0], picture[:, 1], bins=[np.arange(-112, 337, 8)] * 2, cmin=1)
    axes[2].plot([0, IMAGE_SIZE, IMAGE_SIZE, 0, 0], [0, 0, IMAGE_SIZE, IMAGE_SIZE, 0], 'r-')
    axes[2].set(title="hand in the camera's picture (red: the picture's border)", xlabel='column', ylabel='row',
                aspect='equal')
    axes[2].invert_yaxis()
    figure.tight_layout()
    figure.savefig(out_png, dpi=90)
    plt.close(figure)


def check_coverage(path, geometry: dict, out_png=None) -> dict:
    t0 = time.perf_counter()
    table = small_columns(path)
    figures = coverage_figures(table, geometry)
    if out_png is not None:
        hand_map(table, geometry, out_png)
        figures['hand_map'] = Path(out_png).name
    return _gate('coverage', coverage_problems(figures), figures, time.perf_counter() - t0)


# ---- gate: pictures (in a second process) -------------------------------------------

def rerender(path, stride: int, result_path) -> None:
    """The second process: restore stored states, render, compare with the stored pictures, write the result."""
    import h5py

    t0 = time.perf_counter()
    checked = differ = largest = 0
    examples = []
    with h5py.File(path, 'r') as f:  # opened first: a file that cannot be read fails before the scene is made
        env = FrankaStackEnv()
        try:
            env.reset(seed=0)
            offsets, lengths = f['ep_offset'][:], f['ep_len'][:]
            progress = Progress(len(offsets), 'episode re-rendered')
            for k, (start, steps) in enumerate(zip(offsets, lengths)):
                start, steps = int(start), int(steps)
                states = f['state'][start:start + steps]
                pictures = f['pixels'][start:start + steps]
                before = differ
                for t in range(0, steps, stride):
                    env.set_state(states[t])
                    rendered = env.render()
                    checked += 1
                    if not np.array_equal(rendered, pictures[t]):
                        difference = int(np.abs(rendered.astype(np.int16) - pictures[t].astype(np.int16)).max())
                        differ += 1
                        largest = max(largest, difference)
                        if len(examples) < MAX_LISTED:
                            examples.append({'episode': k, 'row': t, 'largest_difference': difference})
                progress.done(f'{differ - before} pictures differ' if differ > before else 'all pictures equal')
        finally:
            env.close()
    result = {'rows_checked': checked, 'rows_that_differ': differ, 'largest_difference': largest, 'examples': examples,
              'stride': stride, 'process': os.getpid(), 'seconds': round(time.perf_counter() - t0, 2)}
    with open(result_path, 'x') as out:  # 'x': the file must not exist, so an old result is never read as this one
        json.dump(result, out)


def check_pictures(path, out_dir, stride: int = 1) -> dict:
    """Start the second process and read its result. No result is a failure, never a pass."""
    t0 = time.perf_counter()
    result_path = Path(out_dir) / f'pictures_second_process_{os.getpid()}_{time.time_ns()}.json'
    command = [sys.executable, '-u', '-m', 'franka_lewm.dataset_checks', '--second-process-pictures', str(path),
               '--picture-stride', str(stride), '--result', str(result_path)]
    done = subprocess.run(command, stdin=subprocess.DEVNULL)
    if done.returncode != 0 or not result_path.exists():
        return _gate('pictures', [f'the second process ended with status {done.returncode} and '
                                  f'{"a" if result_path.exists() else "no"} result file'], {},
                     time.perf_counter() - t0)
    figures = json.loads(result_path.read_text())
    figures['this_process'] = os.getpid()
    problems = []
    if figures['process'] == os.getpid():
        problems.append('the pictures were rendered in this process, not in a second one')
    if figures['rows_checked'] == 0:
        problems.append('no picture was compared')
    if figures['rows_that_differ']:
        first = figures['examples'][0]
        problems.append(f'{figures["rows_that_differ"]} of {figures["rows_checked"]} stored pictures differ from the '
                        f'picture of their stored state (largest difference of one colour value: '
                        f'{figures["largest_difference"]}); the first is episode {first["episode"]}, row {first["row"]}')
    return _gate('pictures', problems, figures, time.perf_counter() - t0)


# ---- gate: actions ------------------------------------------------------------------

def check_actions(path, env, episodes: int | None = None) -> dict:
    """Replay each episode's stored actions from its first stored state; every later stored state has to come out."""
    import h5py

    t0 = time.perf_counter()
    problems, compared = [], 0
    with h5py.File(path, 'r') as f:
        offsets, lengths = f['ep_offset'][:], f['ep_len'][:]
        chosen = _spread_evenly(len(offsets), episodes)
        progress = Progress(len(chosen), 'episode replayed')
        for k in chosen:
            start, steps = int(offsets[k]), int(lengths[k])
            states = f['state'][start:start + steps]
            actions = f['action'][start:start + steps]
            env.set_state(states[0])
            note = 'every state equal'
            for t in range(steps - 1):
                env.step(actions[t])
                compared += 1
                state = env.get_state()
                if not np.array_equal(state, states[t + 1]):
                    largest = float(np.abs(state - states[t + 1]).max())
                    problems.append(f'episode {k}: after replaying the actions of rows 0 to {t} the scene is not the one '
                                    f'stored in row {t + 1} (largest difference of one number: {largest:.3g})')
                    note = f'DIFFERS from row {t + 1} on'
                    break
            progress.done(f'episode {k}: {note}')
    figures = {'episodes_replayed': len(chosen), 'episodes_in_the_file': int(len(offsets)), 'states_compared': compared,
               'episodes_that_differ': len(problems)}
    if compared == 0:
        problems.append('no state was compared')
    return _gate('actions', problems, figures, time.perf_counter() - t0)


# ---- pictures to look at ------------------------------------------------------------

def _episodes_to_show(behaviour_of_episode, count: int) -> list[int]:
    """The first episode of each behaviour, then others spread evenly, `count` in all."""
    chosen = []
    for index in range(len(expert.BEHAVIOURS)):
        found = np.nonzero(np.asarray(behaviour_of_episode) == index)[0]
        if len(found) and len(chosen) < count:
            chosen.append(int(found[0]))
    for k in _spread_evenly(len(behaviour_of_episode), count):
        if len(chosen) >= count:
            break
        if k not in chosen:
            chosen.append(k)
    return chosen


def contact_sheet(path, out_png, episodes: int = 8, columns: int = 10, tile: int = 160) -> list[int]:
    """One row of pictures per episode (evenly spaced over the episode), with the episode's number and behaviour."""
    import h5py
    from PIL import Image, ImageDraw

    with h5py.File(path, 'r') as f:
        offsets, lengths = f['ep_offset'][:], f['ep_len'][:]
        behaviour = f['behaviour'][:][offsets.astype(np.int64)]
        shown = _episodes_to_show(behaviour, min(episodes, len(offsets)))
        sheet = Image.new('RGB', (columns * tile, len(shown) * tile))
        draw = ImageDraw.Draw(sheet)
        for line, k in enumerate(shown):
            rows = _spread_evenly(int(lengths[k]), columns)
            for column, t in enumerate(rows):
                picture = Image.fromarray(f['pixels'][int(offsets[k]) + t]).resize((tile, tile))
                sheet.paste(picture, (column * tile, line * tile))
                draw.text((column * tile + 4, line * tile + tile - 14), f'row {t}', fill=(255, 255, 0))
            draw.text((4, line * tile + 4), f'episode {k}: {expert.BEHAVIOURS[int(behaviour[k])]}', fill=(255, 255, 0))
    sheet.save(out_png)
    return shown


def videos(path, out_dir, count: int = 3) -> list[str]:
    """Whole episodes as videos at the speed they were recorded: `count` episodes, of different behaviours first."""
    import h5py
    import imageio.v2 as imageio

    written = []
    with h5py.File(path, 'r') as f:
        offsets, lengths = f['ep_offset'][:], f['ep_len'][:]
        behaviour = f['behaviour'][:][offsets.astype(np.int64)]
        for k in _episodes_to_show(behaviour, min(count, len(offsets))):
            name = f'episode_{k:04d}_{expert.BEHAVIOURS[int(behaviour[k])].replace(" ", "_")}.mp4'
            frames = f['pixels'][int(offsets[k]):int(offsets[k]) + int(lengths[k])]
            imageio.mimwrite(str(Path(out_dir) / name), frames, fps=CONTROL_HZ, macro_block_size=16)
            written.append(name)
    return written


# ---- the record ---------------------------------------------------------------------

def record_path(path) -> Path:
    return Path(path).with_suffix('.checks.json')


def write_record(path, report: dict) -> Path:
    """The short record next to the dataset: did the file pass, and which state of the file was checked."""
    path = Path(path)
    stat = path.stat()
    record = {
        'dataset': path.name, 'bytes': stat.st_size, 'changed_ns': stat.st_mtime_ns,
        'passed': bool(report['passed']), 'gates': {gate['gate']: bool(gate['passed']) for gate in report['gates']},
        'run': report.get('run', ''), 'checked_at': report['checked_at'],
    }
    target = record_path(path)
    target.write_text(json.dumps(record, indent=2) + '\n')
    return target


def passed_record(path) -> tuple[bool, str]:
    """Has this file, as it is now, passed every gate? With the reason in words."""
    path = Path(path)
    if not path.exists():
        return False, f'{path} does not exist'
    target = record_path(path)
    if not target.exists():
        return False, f'{path.name} has no record of its checks ({target.name}); run franka_lewm.dataset_checks'
    record = json.loads(target.read_text())
    stat = path.stat()
    if record.get('bytes') != stat.st_size or record.get('changed_ns') != stat.st_mtime_ns:
        return False, f'{path.name} was changed after its checks of {record.get("checked_at")}; run them again'
    gates = record.get('gates', {})
    failed = [name for name in GATES if not gates.get(name, False)]
    if failed or not record.get('passed', False):
        return False, f'{path.name} did not pass its checks of {record.get("checked_at")}: {failed}'
    return True, f'{path.name} passed all {len(GATES)} gates at {record.get("checked_at")} (run {record.get("run")})'


# ---- all gates ----------------------------------------------------------------------

def run(path, out_dir, other=None, picture_stride: int = 1, replay_episodes: int | None = None, report=print) -> dict:
    """Run every gate on the file, write the report into `out_dir` and the record next to the file."""
    path, out_dir = Path(path), Path(out_dir)
    gates = []

    def add(gate):
        gates.append(gate)
        report(f'[checks] gate {gate["gate"]}: {"PASSED" if gate["passed"] else "FAILED"} in {gate["seconds"]} s')
        for problem in gate['problems']:
            report(f'[checks]     {problem}')
        if gate['problem_count'] > len(gate['problems']):
            report(f'[checks]     ... and {gate["problem_count"] - len(gate["problems"])} more')

    stage(f'layout of {path}')
    add(check_layout(path, other))
    looked_at = {}
    if gates[0]['passed']:
        stage('making the scene')
        env = FrankaStackEnv()
        try:
            env.reset(seed=0)
            add(check_expert(env))
            stage('coverage')
            add(check_coverage(path, scene_geometry(env), out_dir / 'hand_map.png'))
            if all(gate['passed'] for gate in gates):
                stage('pictures: starting the second process')
                add(check_pictures(path, out_dir, picture_stride))
                stage('actions: replaying the episodes')
                add(check_actions(path, env, replay_episodes))
            else:
                failed = [gate['gate'] for gate in gates if not gate['passed']]
                for name in ('pictures', 'actions'):
                    add(_not_run(name, f'the gates {failed} failed first'))
        finally:
            env.close()
        stage('contact sheet and videos')
        looked_at = {'contact_sheet': 'contact_sheet.png',
                     'contact_sheet_episodes': contact_sheet(path, out_dir / 'contact_sheet.png'),
                     'videos': videos(path, out_dir)}
    else:
        for name in GATES[1:]:
            add(_not_run(name, 'the layout gate failed first'))

    result = {
        'dataset': str(path), 'other': str(other) if other is not None else None,
        'passed': all(gate['passed'] for gate in gates) and [gate['gate'] for gate in gates] == list(GATES),
        'gates': gates, 'to_look_at': looked_at, 'run': os.environ.get('JOB_RUN', ''),
        'checked_at': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    (out_dir / 'report.json').write_text(json.dumps(result, indent=2, default=_plain) + '\n')
    record = write_record(path, result)
    report(f'[checks] {path.name}: {"ALL GATES PASSED" if result["passed"] else "NOT PASSED"}; '
           f'report {out_dir / "report.json"}, record {record}')
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--name', help='dataset name; the file is STABLEWM_HOME/datasets/NAME.h5')
    parser.add_argument('--other', help='name of a dataset whose episode seeds must not occur in this one')
    parser.add_argument('--picture-stride', type=int, default=1, help='compare every n-th picture (default: every one)')
    parser.add_argument('--replay-episodes', type=int, default=None, help='replay this many episodes (default: all)')
    parser.add_argument('--second-process-pictures', metavar='FILE', help='internal: the second process of the pictures gate')
    parser.add_argument('--result', help='internal: where the second process writes its result')
    args = parser.parse_args(argv)
    if args.second_process_pictures:
        rerender(args.second_process_pictures, args.picture_stride, args.result)
        return 0
    if not args.name:
        parser.error('--name is required')
    path = collect.dataset_path(args.name)
    other = collect.dataset_path(args.other) if args.other else None
    for file in (path, other):
        if file is not None and not file.exists():
            print(f'SETUP FAILURE: {file} does not exist')
            return 3
    result = run(path, Path.cwd(), other, args.picture_stride, args.replay_episodes)
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
