"""Second probe of the one differing picture (see probe_picture.py): does the scene's compiled model differ
between processes, and does that go with the differing pixel?

Run in the container: python3 -u /workshop/runs/probes/probe_picture2.py
  eight processes: four with Python's own random string hashing, then PYTHONHASHSEED 0, 0, 1, 2. Each
  prints a checksum of the compiled model, of the order of its surfaces (geoms), bodies, materials and
  lights, and whether row 28 of episode 0 of franka_train.h5 re-renders equal to the stored picture.
"""

import hashlib
import os
import subprocess
import sys

import h5py
import mujoco
import numpy as np

from franka_lewm.env import FrankaStackEnv

PATH = '/workshop/data/datasets/franka_train.h5'
ROW = 28


def short(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:10]


if len(sys.argv) > 1:
    with h5py.File(PATH, 'r') as f:
        state, stored = f['state'][ROW], f['pixels'][ROW]
    env = FrankaStackEnv()
    env.reset(seed=0)
    model = env.robosuite_env.sim.model._model
    buffer = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, None, buffer)

    def names(kind, count):
        return '|'.join(str(mujoco.mj_id2name(model, kind, k)) for k in range(count)).encode()

    env.set_state(state)
    picture = env.render()
    difference = np.abs(picture.astype(np.int16) - stored.astype(np.int16))
    print(f'  hash seed {os.environ.get("PYTHONHASHSEED", "random")}: model {short(buffer.tobytes())}, '
          f'geoms {short(names(mujoco.mjtObj.mjOBJ_GEOM, model.ngeom))} ({model.ngeom}), '
          f'bodies {short(names(mujoco.mjtObj.mjOBJ_BODY, model.nbody))}, '
          f'materials {short(names(mujoco.mjtObj.mjOBJ_MATERIAL, model.nmat))} ({model.nmat}), '
          f'textures {short(names(mujoco.mjtObj.mjOBJ_TEXTURE, model.ntex))} ({model.ntex}), '
          f'lights {short(names(mujoco.mjtObj.mjOBJ_LIGHT, model.nlight))}, '
          f'geom sizes {short(model.geom_size.tobytes())}, geom colours {short(model.geom_rgba.tobytes())}, '
          f'material colours {short(model.mat_rgba.tobytes())}, texture data {short(model.tex_data.tobytes())}; '
          f'row {ROW}: {int((difference > 0).sum())} colour values differ', flush=True)
    env.close()
    sys.exit(0)

for attempt, seed in enumerate((None, None, None, None, '0', '0', '1', '2'), start=1):
    environment = {k: v for k, v in os.environ.items() if k != 'PYTHONHASHSEED'}
    if seed is not None:
        environment['PYTHONHASHSEED'] = seed
    done = subprocess.run([sys.executable, '-u', __file__, 'one'], stdin=subprocess.DEVNULL, env=environment)
    print(f'[progress] process {attempt} of 8 ended with status {done.returncode}', flush=True)
print('[progress] probe done', flush=True)
