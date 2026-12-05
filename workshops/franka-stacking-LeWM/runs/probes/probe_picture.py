"""Probe after the pictures gate failed on franka_train.h5 (run check-franka_train-20261205-155101):
1 of 210,000 stored pictures differs from the re-render of its stored state (episode 0, row 28, largest
difference of one colour value: 3). Is the stored picture off, or was the check's re-render off once?

Run in the container: python3 -u /workshop/runs/probes/probe_picture.py
  three fresh processes each re-render rows 0 to 59 of episode 0 and compare with the stored pictures;
  then episode 0 is recorded again the way the collector did, and its pictures are compared with the stored ones.
"""

import subprocess
import sys

import h5py
import numpy as np

from franka_lewm import collect, expert
from franka_lewm.env import FrankaStackEnv

PATH = '/workshop/data/datasets/franka_train.h5'
ROWS = 60


def describe(label, picture, stored):
    difference = np.abs(picture.astype(np.int16) - stored.astype(np.int16))
    rows, columns, channels = np.nonzero(difference)
    print(f'{label}: {len(rows)} colour values differ, largest difference {int(difference.max())}; picture rows '
          f'{rows.min()} to {rows.max()}, columns {columns.min()} to {columns.max()}; the first five: '
          + '; '.join(f'row {r} column {c} channel {ch}: rendered {int(picture[r, c, ch])}, stored {int(stored[r, c, ch])}'
                      for r, c, ch in list(zip(rows, columns, channels))[:5]), flush=True)


def rerender(order):
    with h5py.File(PATH, 'r') as f:
        states, stored = f['state'][:ROWS], f['pixels'][:ROWS]
    env = FrankaStackEnv()
    env.reset(seed=0)
    differ = []
    for t in order:
        env.set_state(states[t])
        picture = env.render().copy()
        if not np.array_equal(picture, stored[t]):
            differ.append(t)
            describe(f'  re-render of row {t}', picture, stored[t])
    env.close()
    return differ


if len(sys.argv) > 1:
    order = list(range(ROWS)) if sys.argv[1] == 'forward' else [28] + [t for t in range(ROWS) if t != 28]
    print(f'  process started, rows in the order "{sys.argv[1]}": rows that differ: {rerender(order)}', flush=True)
    sys.exit(0)

for attempt, order in enumerate(('forward', 'forward', 'row 28 first'), start=1):
    done = subprocess.run([sys.executable, '-u', __file__, order], stdin=subprocess.DEVNULL)
    print(f'[progress] re-render process {attempt} of 3 ended with status {done.returncode}', flush=True)

with h5py.File(PATH, 'r') as f:
    settings = f.attrs['franka_lewm']
    stored = f['pixels'][:ROWS]
    stored_states = f['state'][:ROWS]
    seed = int(f['episode_seed'][0])
    behaviour = expert.BEHAVIOURS[int(f['behaviour'][0])]
print(f'episode 0: seed {seed}, behaviour {behaviour}', flush=True)
env = FrankaStackEnv()
episode = collect.record_episode(env, seed, behaviour, steps=ROWS)
env.close()
states_equal = all(np.array_equal(episode['state'][t], stored_states[t]) for t in range(ROWS))
differ = [t for t in range(ROWS) if not np.array_equal(episode['pixels'][t], stored[t])]
print(f'recorded again in this process: the states of rows 0 to {ROWS - 1} are {"equal" if states_equal else "NOT equal"} '
      f'to the stored ones; rows whose picture differs from the stored one: {differ}', flush=True)
for t in differ:
    describe(f'  recorded again, row {t}', episode['pixels'][t], stored[t])
print('[progress] probe done', flush=True)
