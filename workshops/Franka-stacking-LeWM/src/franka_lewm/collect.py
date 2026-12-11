"""Records episodes of the scripted behaviours into one HDF5 file of stable-worldmodel.

Row layout, the one place it is defined (`record_episode`): row t of an episode holds
what the scene looked like BEFORE action t, and action t. stable-worldmodel's loader
relies on that order: with frameskip 5 it takes the pictures of rows t, t+5, ... and
groups the actions of rows t..t+4 as the actions that lead from one picture to the next
(stable_worldmodel/data/formats/hdf5.py:113-131, data/dataset.py:91-105).

Columns, one value per control step:
  pixels        224x224x3 uint8, camera agentview
  action        4 float32: dx, dy, dz, gripper
  proprio       4 float32: hand x, y, z, gripper opening in metres
  cube_pos      6 float32: red x, y, z, green x, y, z
  state         float64 row that restores the scene exactly (FrankaStackEnv.get_state)
  stacked       1 when robosuite's check of the Stack task holds
  behaviour, task, phase   indexes into expert.BEHAVIOURS, TASKS, PHASES
  noise         the episode's noise level on dx, dy, dz
  episode_seed  the seed of the episode's scene and of its behaviour
The file's attribute `franka_lewm` holds the settings of the recording as JSON.

usage: python3 -m franka_lewm.collect --name NAME --episodes N --first-seed S [--steps 300]
           [--shares "play=0.5,near miss=0.2,..."] [--overwrite]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from franka_lewm import expert
from franka_lewm.env import CAMERA, CONTROL_HZ, FrankaStackEnv
from franka_lewm.progress import Progress, stage

EPISODE_STEPS = 300
COLUMNS = ('pixels', 'action', 'proprio', 'cube_pos', 'state', 'stacked', 'behaviour', 'task', 'phase', 'noise',
           'episode_seed')


def dataset_path(name: str) -> Path:
    """Where stable-worldmodel looks for a dataset of this name (STABLEWM_HOME/datasets)."""
    from stable_worldmodel.data.utils import get_cache_dir

    return Path(get_cache_dir(None, sub_folder='datasets')) / f'{name}.h5'


def record_episode(env: FrankaStackEnv, episode_seed: int, behaviour: str, steps: int = EPISODE_STEPS) -> dict:
    """One episode as {column: list of per-step values}. Row t: the scene before action t, and action t."""
    rng = np.random.default_rng((episode_seed, 1))
    env.reset(seed=episode_seed)
    noise = float(rng.uniform(0.0, expert.MAX_NOISE))
    commands = expert.begin(env, rng, behaviour, noise)
    episode = {column: [] for column in COLUMNS}
    for _ in range(steps):
        command = next(commands)
        episode['pixels'].append(env.render())
        episode['proprio'].append(np.array([*env.hand_pos(), env.gripper_opening_m()], dtype=np.float32))
        episode['cube_pos'].append(env.cube_pos().astype(np.float32))
        episode['state'].append(env.get_state())
        episode['stacked'].append(np.uint8(env.robosuite_env._check_success()))
        episode['action'].append(command.action)
        episode['behaviour'].append(np.int8(expert.BEHAVIOURS.index(behaviour)))
        episode['task'].append(np.int8(command.task))
        episode['phase'].append(np.int8(command.phase))
        episode['noise'].append(np.float32(noise))
        episode['episode_seed'].append(np.int64(episode_seed))
        env.step(command.action)
    return episode


def collect(path: Path, episodes: int, first_seed: int, steps: int = EPISODE_STEPS, shares: dict | None = None,
            overwrite: bool = False, report=print) -> dict:
    """Record `episodes` episodes with the seeds first_seed, first_seed + 1, ... into `path`."""
    import h5py
    from stable_worldmodel.data.formats.hdf5 import HDF5Writer

    shares = dict(expert.BEHAVIOUR_SHARES if shares is None else shares)
    behaviours = expert.assign_behaviours(episodes, np.random.default_rng((first_seed, 2)), shares)
    path = Path(path)
    env = FrankaStackEnv()
    simulate_s = write_s = 0.0
    counts = {name: 0 for name in expert.BEHAVIOURS}
    progress = Progress(episodes, 'episode')
    try:
        with HDF5Writer(path, mode='overwrite' if overwrite else 'error') as writer:
            for k in range(episodes):
                t0 = time.perf_counter()
                name = behaviours[k]
                episode = record_episode(env, first_seed + k, name, steps)
                t1 = time.perf_counter()
                writer.write_episode(episode)
                t2 = time.perf_counter()
                simulate_s += t1 - t0
                write_s += t2 - t1
                counts[name] += 1
                progress.done(f'seed {first_seed + k}, {name}, noise {float(episode["noise"][0]):.2f}, '
                              f'stacked in {int(np.sum(episode["stacked"]))} of {steps} steps, '
                              f'simulated in {t1 - t0:.1f} s, written in {t2 - t1:.1f} s')
    finally:
        env.close()
    settings = {
        'episodes': episodes, 'steps_per_episode': steps, 'first_seed': first_seed, 'shares': shares,
        'behaviours': expert.BEHAVIOURS, 'tasks': expert.TASKS, 'phases': expert.PHASES,
        'episodes_per_behaviour': counts, 'camera': CAMERA, 'control_hz': CONTROL_HZ, 'max_noise': expert.MAX_NOISE,
        'row_layout': 'row t holds the scene before action t, and action t',
    }
    with h5py.File(path, 'r+') as f:
        f.attrs['franka_lewm'] = json.dumps(settings)
    total = episodes * steps
    measured = {
        'steps': total,
        'simulate_ms_per_step': 1000.0 * simulate_s / total,
        'write_ms_per_step': 1000.0 * write_s / total,
        'bytes': path.stat().st_size,
    }
    report(f'[collect] {path}: {episodes} episodes, {total} steps, {measured["bytes"] / 1e9:.2f} GB; '
           f'measured {measured["simulate_ms_per_step"]:.1f} ms per step for simulation, expert and picture, '
           f'{measured["write_ms_per_step"]:.1f} ms per step for writing; episodes per behaviour: {counts}')
    return measured


def parse_shares(text: str) -> dict:
    shares = {}
    for part in text.split(','):
        name, _, value = part.partition('=')
        shares[name.strip()] = float(value)
    return shares


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--name', required=True, help='dataset name; the file is STABLEWM_HOME/datasets/NAME.h5')
    parser.add_argument('--episodes', type=int, required=True)
    parser.add_argument('--first-seed', type=int, required=True)
    parser.add_argument('--steps', type=int, default=EPISODE_STEPS)
    parser.add_argument('--shares', type=parse_shares, default=None, help='e.g. "play=0.5,near miss=0.2,wander=0.3"')
    parser.add_argument('--overwrite', action='store_true', help='replace an existing file of this name')
    args = parser.parse_args(argv)
    path = dataset_path(args.name)
    if path.exists() and not args.overwrite:
        print(f'SETUP FAILURE: {path} exists; give --overwrite to replace it')
        return 3
    stage(f'recording {args.episodes} episodes of {args.steps} steps into {path}')
    collect(path, args.episodes, args.first_seed, args.steps, args.shares, args.overwrite)
    return 0


if __name__ == '__main__':
    sys.exit(main())
