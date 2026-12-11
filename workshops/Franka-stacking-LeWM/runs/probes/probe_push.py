"""Probe after two failed tests: why a deliberate push often leaves the cube where it is, and where the
green cube's pixels are compared with its projected centre.

Run in the container: python3 -u /workshop/runs/probes/probe_push.py
"""

import numpy as np

from franka_lewm import expert
from franka_lewm.env import GRIPPER_OPEN, FrankaStackEnv, project_to_picture

env = FrankaStackEnv()
env.reset(seed=1)
print('[progress] scene made')

gripper = env.robosuite_env.robots[0].gripper['right']
sim = env.robosuite_env.sim
print('gripper geoms by role:', {role: list(names) for role, names in gripper.important_geoms.items()})
pads = {}
for role in ('left_fingerpad', 'right_fingerpad'):
    for name in gripper.important_geoms.get(role, []):
        pads[name] = np.array(sim.data.geom_xpos[sim.model.geom_name2id(name)])
        print(f'{role} {name}: at {pads[name].round(4).tolist()}')
print('point between the fingers:', env.hand_pos().round(4).tolist(), 'opening', round(env.gripper_opening_m(), 4))
if len(pads) >= 2:
    first, second = list(pads.values())[0], list(pads.values())[-1]
    print('from one pad to the other:', (second - first).round(4).tolist())

for seed in range(30, 50):
    env.reset(seed=seed)
    script = expert.Script(env, np.random.default_rng(seed))
    before = script.cube(expert.RED).copy()
    grips, hands, pad_rows, steps, phases = set(), [], [], 0, {}
    detail = seed in (34, 39)
    if detail:
        print(f'seed {seed}: red cube at {(before[:2] - script.centre()).round(3).tolist()} from the table centre, green cube at '
              f'{(script.cube(expert.GREEN) - before).round(3).tolist()} from the red one')
    for command in script.push(expert.RED):
        grips.add(float(command.action[3]))
        phase = expert.PHASES[command.phase]
        phases[phase] = phases.get(phase, 0) + 1
        if detail and phase in ('push start', 'push') and phases[phase] % 4 == 1:
            touching = set()
            for contact in sim.data.contact[:sim.data.ncon]:
                a, b = sim.model.geom_id2name(contact.geom1), sim.model.geom_id2name(contact.geom2)
                if 'gripper' in str(a) or 'gripper' in str(b):
                    touching.add(f'{a} / {b}')
            print(f'seed {seed}: {phase} step {phases[phase]}: hand at {(env.hand_pos() - before).round(3).tolist()} from the cube, '
                  f'action {command.action.round(2).tolist()}, opening {env.gripper_opening_m():.3f}, touching: {sorted(touching)}')
        if phase == 'push':
            hands.append(env.hand_pos())
            pad_rows.append(env.finger_pad_pos())
        env.step(command.action)
        steps += 1
    after = script.cube(expert.RED)
    hands = np.array(hands)
    pad_rows = np.array(pad_rows)
    pad_distance = np.linalg.norm(pad_rows[:, :, :2] - before[:2], axis=2).min(axis=0)
    print(f'seed {seed}: steps per phase {phases}; opening at the start of the push {np.linalg.norm(pad_rows[0, 1] - pad_rows[0, 0]):.3f} m; '
          f'at the start of the push the pads are at {(pad_rows[0, :, :2] - before[:2]).round(3).tolist()} from the cube, '
          f'the hand at {(hands[0] - before).round(3).tolist()}; at its end the pads are at '
          f'{(pad_rows[-1, :, :2] - before[:2]).round(3).tolist()}; each pad came within '
          f'{(100 * pad_distance).round(1).tolist()} cm of the cube; pad height above the table '
          f'{(100 * (pad_rows[:, :, 2].min(axis=0) - env.table_height_m())).round(1).tolist()} cm')
    travel = hands[-1] - hands[0]
    angle = float(np.degrees(np.arctan2(travel[1], travel[0])))
    closest = float(np.linalg.norm(hands[:, :2] - before[:2], axis=1).min())
    print(f'seed {seed}: gripper {"open" if grips == {GRIPPER_OPEN} else "closed"}, pushed along {angle:6.1f} degrees for '
          f'{100 * np.linalg.norm(travel[:2]):4.1f} cm in {len(hands)} steps of {steps}, hand height above the table '
          f'{100 * (hands[:, 2].min() - env.table_height_m()):.1f} cm, came within {100 * closest:.1f} cm of the cube; '
          f'cube moved {1000 * np.linalg.norm(after[:2] - before[:2]):5.1f} mm')
print('[progress] pushes done')

matrix = env.camera_matrix()
for seed in (5, 13):
    _, info = env.reset(seed=seed)
    picture = env.render().astype(int)
    excess = picture[..., 1] - np.maximum(picture[..., 0], picture[..., 2])
    column, row, _ = project_to_picture(info['cube_pos'][3:][None], matrix)[0]
    for limit in (40, 25, 15, 8):
        rows, columns = np.nonzero(excess > limit)
        print(f'seed {seed}: green more than {limit} above red and blue: {len(rows)} pixels, rows {rows.min()} to {rows.max()}, '
              f'centre row {rows.mean():.1f}, column {columns.mean():.1f}; projected centre row {row:.1f}, column {column:.1f}')
env.close()
print('[progress] probe done')
