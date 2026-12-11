"""Probe before writing dataset_checks.py: libraries, bit-exactness across processes, camera projection.

Run in the container: python3 -u /workshop/runs/probes/probe_checks.py
It reads data/datasets/franka_smoke.h5, which another process recorded.
"""

import importlib
import time

import h5py
import numpy as np

from franka_lewm.env import CAMERA, IMAGE_SIZE, FrankaStackEnv

for name in ('PIL', 'imageio', 'imageio_ffmpeg', 'cv2', 'matplotlib', 'av'):
    try:
        module = importlib.import_module(name)
        print(f'library {name}: {getattr(module, "__version__", "version not given")}')
    except Exception as error:  # noqa: BLE001 - the probe reports what is missing
        print(f'library {name}: MISSING ({type(error).__name__}: {error})')

env = FrankaStackEnv()
env.reset(seed=1)
print('[progress] scene made')

with h5py.File('/workshop/data/datasets/franka_smoke.h5', 'r') as f:
    offsets, lengths = f['ep_offset'][:], f['ep_len'][:]
    behaviour = f['behaviour'][:][offsets]
    print('behaviour index of each episode:', behaviour.tolist())
    for episode in (2, 1):  # a play episode and the start-stacked one (by the recording's log)
        start, steps = int(offsets[episode]), int(lengths[episode])
        states = f['state'][start:start + steps]
        actions = f['action'][start:start + steps]
        pixels = f['pixels'][start:start + steps]

        t0 = time.perf_counter()
        differing_rows, largest = 0, 0
        for t in range(steps):
            env.set_state(states[t])
            difference = np.abs(env.render().astype(np.int16) - pixels[t].astype(np.int16))
            differing_rows += int(difference.max() > 0)
            largest = max(largest, int(difference.max()))
        t1 = time.perf_counter()
        print(f'episode {episode}: re-rendered {steps} rows in {t1 - t0:.2f} s; rows that differ from the stored '
              f'picture: {differing_rows}; largest difference of one colour value: {largest}')

        # stale pictures: how many rows differ when the stored picture is the one of the row before
        stale = sum(int(np.any(pixels[t] != pixels[t - 1])) for t in range(1, steps))
        print(f'episode {episode}: rows whose picture differs from the picture one row earlier: {stale} of {steps - 1}')

        t0 = time.perf_counter()
        env.set_state(states[0])
        worst, first_bad = 0.0, None
        for t in range(steps - 1):
            env.step(actions[t])
            error = float(np.abs(env.get_state() - states[t + 1]).max())
            if error > 0 and first_bad is None:
                first_bad = t + 1
            worst = max(worst, error)
        t1 = time.perf_counter()
        print(f'episode {episode}: replayed {steps - 1} actions in {t1 - t0:.2f} s; largest difference to the stored '
              f'state: {worst:.3e}; first row that differs: {first_bad}')

        # the same replay with the actions shifted by one row
        env.set_state(states[0])
        errors = []
        for t in range(steps - 2):
            env.step(actions[t + 1])
            errors.append(float(np.abs(env.get_state() - states[t + 1]).max()))
        print(f'episode {episode}: with actions shifted by one row the largest difference is {max(errors):.3e}, '
              f'after the first step {errors[0]:.3e}')
        print(f'[progress] episode {episode} done')

    # camera projection: where do the red cube's centre and the hand land in the picture?
    from robosuite.utils import camera_utils

    start = int(offsets[2])
    env.set_state(f['state'][start])
    sim = env.robosuite_env.sim
    world_to_pixel = camera_utils.get_camera_transform_matrix(sim, CAMERA, IMAGE_SIZE, IMAGE_SIZE)
    picture = env.render().astype(np.int16)
    red = (picture[..., 0] - np.maximum(picture[..., 1], picture[..., 2])) > 40
    rows, columns = np.nonzero(red)
    print(f'red pixels: {red.sum()}, centre row {rows.mean():.1f}, column {columns.mean():.1f} (picture as stored)')
    for label, point in (('red cube', env.cube_pos()[:3]), ('green cube', env.cube_pos()[3:]), ('hand', env.hand_pos())):
        pixel = camera_utils.project_points_from_world_to_camera(point[None], world_to_pixel, IMAGE_SIZE, IMAGE_SIZE)
        print(f'{label} at {np.round(point, 3).tolist()} projects to {pixel.tolist()} (robosuite gives row, column)')
    homogeneous = world_to_pixel @ np.append(env.hand_pos(), 1.0)
    print('hand, own projection: column, row =', (homogeneous[:2] / homogeneous[2]).round(1).tolist(), 'depth', round(float(homogeneous[2]), 3))
    proprio = f['proprio'][:]
    print('hand z over the whole file: min %.3f max %.3f; table height %.3f' % (proprio[:, 2].min(), proprio[:, 2].max(), env.table_height_m()))
env.close()
print('[progress] probe done')
