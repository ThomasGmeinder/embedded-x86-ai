"""Fourth probe of the one differing picture (see probe_picture3.py: a process's first 18 to 32 pictures differ
in one pixel from all later ones). Does a switch of the graphics driver make the first picture equal the later ones?

Run in the container: python3 -u /workshop/runs/probes/probe_picture4.py
  two fresh processes for each setting: none, AMD_DEBUG=mono, radeonsi_sync_compile=true, both. Each renders
  row 28 of episode 0 of franka_train.h5 400 times and prints the pictures at which the result changes.
  It also writes the state of that row to /workshop/run/state_with_an_edge_pixel.npy.
"""

import os
import subprocess
import sys
import time

import h5py
import numpy as np

from franka_lewm.env import FrankaStackEnv

PATH = '/workshop/data/datasets/franka_train.h5'
ROW, REPEATS = 28, 400

with h5py.File(PATH, 'r') as f:
    state, stored = f['state'][ROW], f['pixels'][ROW]

if len(sys.argv) > 1:
    env = FrankaStackEnv()
    env.reset(seed=0)
    t0 = time.perf_counter()
    previous, changes = None, []
    for k in range(REPEATS):
        env.set_state(state)
        differing = int((env.render() != stored).sum())
        if differing != previous:
            changes.append(f'picture {k} ({1000 * (time.perf_counter() - t0):.0f} ms): {differing} colour values differ')
            previous = differing
    print(f'  {sys.argv[1]}: ' + '; '.join(changes) + f'; the last picture after {1000 * (time.perf_counter() - t0):.0f} ms',
          flush=True)
    env.close()
    sys.exit(0)

np.save('/workshop/run/state_with_an_edge_pixel.npy', state)
print(f'state of row {ROW} written: {state.shape} {state.dtype}', flush=True)
settings = ({}, {'AMD_DEBUG': 'mono'}, {'radeonsi_sync_compile': 'true'}, {'AMD_DEBUG': 'mono', 'radeonsi_sync_compile': 'true'})
attempt = 0
for setting in settings:
    for _ in range(2):
        attempt += 1
        label = ', '.join(f'{k}={v}' for k, v in setting.items()) or 'no switch'
        done = subprocess.run([sys.executable, '-u', __file__, label], stdin=subprocess.DEVNULL, env={**os.environ, **setting})
        print(f'[progress] process {attempt} of 8 ended with status {done.returncode}', flush=True)
print('[progress] probe done', flush=True)
