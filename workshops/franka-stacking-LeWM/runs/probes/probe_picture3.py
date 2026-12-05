"""Third probe of the one differing picture (see probe_picture.py, probe_picture2.py): does a process render
the same state differently at the start of its life than later?

Run in the container: python3 -u /workshop/runs/probes/probe_picture3.py
  three fresh processes each render row 28 of episode 0 of franka_train.h5 400 times (the state is put in
  again before every picture) and print the pictures at which the result changes, with the time since the
  first picture. The third process waits for 400 ms of other work (re-rendering row 0) before its first picture
  of row 28. Each prints the renderer's name.
"""

import subprocess
import sys
import time

import h5py
import numpy as np

from franka_lewm.env import FrankaStackEnv

PATH = '/workshop/data/datasets/franka_train.h5'
ROW, REPEATS = 28, 400


if len(sys.argv) > 1:
    with h5py.File(PATH, 'r') as f:
        states, stored = f['state'][:ROW + 1], f['pixels'][:ROW + 1]
    env = FrankaStackEnv()
    env.reset(seed=0)
    try:
        from OpenGL import GL

        env.set_state(states[0])
        env.render()
        print(f'  renderer: {GL.glGetString(GL.GL_RENDERER).decode()} | {GL.glGetString(GL.GL_VERSION).decode()}', flush=True)
    except Exception as error:  # the name is extra information; the probe's question does not depend on it
        print(f'  renderer name not available: {error!r}', flush=True)
    t0 = time.perf_counter()
    if sys.argv[1] == 'other pictures first':
        count = 0
        while time.perf_counter() - t0 < 0.4:
            env.set_state(states[0])
            env.render()
            count += 1
        print(f'  {count} pictures of row 0 rendered first, in {1000 * (time.perf_counter() - t0):.0f} ms', flush=True)
    previous, changes = None, []
    for k in range(REPEATS):
        env.set_state(states[ROW])
        differing = int((env.render() != stored[ROW]).sum())
        if differing != previous:
            changes.append(f'picture {k} ({1000 * (time.perf_counter() - t0):.0f} ms): {differing} colour values differ')
            previous = differing
    print(f'  "{sys.argv[1]}": ' + '; '.join(changes) + f'; the last picture after {1000 * (time.perf_counter() - t0):.0f} ms',
          flush=True)
    env.close()
    sys.exit(0)

for attempt, mode in enumerate(('row 28 at once', 'row 28 at once', 'other pictures first'), start=1):
    done = subprocess.run([sys.executable, '-u', __file__, mode], stdin=subprocess.DEVNULL)
    print(f'[progress] process {attempt} of 3 ended with status {done.returncode}', flush=True)
print('[progress] probe done', flush=True)
