"""The Franka cube scene: reset, step, action limits, pictures, state restore, tasks, and use through stable-worldmodel's World."""

import gymnasium as gym
import numpy as np
import pytest

import franka_lewm
from franka_lewm.env import ACTION_DIM, GRIPPER_CLOSED, GRIPPER_OPEN, FrankaStackEnv

STAY = np.array([0.0, 0.0, 0.0, GRIPPER_OPEN])


@pytest.fixture(scope='module')
def env():
    e = FrankaStackEnv()
    yield e
    e.close()


def steps(env, action, count):
    for _ in range(count):
        out = env.step(action)
    return out


def test_reset_gives_hand_cubes_state_and_picture(env):
    observation, info = env.reset(seed=1)
    assert observation['proprio'].shape == (4,) and observation['proprio'].dtype == np.float32
    assert set(info) == {'state', 'cube_pos', 'success', 'stacked', 'goal_distance'}
    assert info['cube_pos'].shape == (6,)
    assert info['state'].ndim == 1 and info['state'].dtype == np.float64
    table = env.table_height_m()
    red_half, green_half = env.cube_half_sizes_m
    assert info['cube_pos'][2] == pytest.approx(table + red_half, abs=0.003), 'the red cube lies on the table'
    assert info['cube_pos'][5] == pytest.approx(table + green_half, abs=0.003), 'the green cube lies on the table'
    assert observation['proprio'][2] > table + 0.1, 'the hand starts above the table'
    assert not info['stacked'] and not info['success']
    picture = env.render()
    assert picture.shape == (224, 224, 3) and picture.dtype == np.uint8


def test_the_same_seed_gives_the_same_scene_and_another_seed_another(env):
    _, a = env.reset(seed=7)
    _, b = env.reset(seed=8)
    _, c = env.reset(seed=7)
    assert np.array_equal(a['cube_pos'], c['cube_pos'])
    assert np.array_equal(a['state'], c['state'])
    assert np.abs(a['cube_pos'] - b['cube_pos']).max() > 0.005


def test_cubes_start_inside_the_placement_range(env):
    centre = env.robosuite_env.table_offset
    for seed in range(20):
        _, info = env.reset(seed=seed)
        for cube in (info['cube_pos'][:3], info['cube_pos'][3:]):
            assert abs(cube[0] - centre[0]) <= 0.18 + 1e-3
            assert abs(cube[1] - centre[1]) <= 0.12 + 1e-3


@pytest.mark.parametrize('axis', [0, 1, 2])
@pytest.mark.parametrize('sign', [-1.0, 1.0])
def test_the_hand_moves_the_way_the_action_says(env, axis, sign):
    observation, _ = env.reset(seed=2)
    start = observation['proprio'][:3].copy()
    action = STAY.copy()
    action[axis] = sign
    observation, *_ = steps(env, action, 10)
    moved = observation['proprio'][:3] - start
    assert sign * moved[axis] > 0.03, f'ten full steps move the hand more than 3 cm, moved {moved}'
    others = np.delete(moved, axis)
    assert np.abs(others).max() < 0.02, f'the other two directions stay within 2 cm, moved {moved}'


def test_the_gripper_closes_and_opens(env):
    observation, _ = env.reset(seed=2)
    open_width = observation['proprio'][3]
    observation, *_ = steps(env, np.array([0.0, 0.0, 0.0, GRIPPER_CLOSED]), 20)
    closed_width = observation['proprio'][3]
    observation, *_ = steps(env, np.array([0.0, 0.0, 0.0, GRIPPER_OPEN]), 20)
    assert open_width > 0.06, f'open fingers are more than 6 cm apart, got {open_width}'
    assert closed_width < 0.01, f'closed fingers are less than 1 cm apart, got {closed_width}'
    assert observation['proprio'][3] == pytest.approx(open_width, abs=0.005)


def test_the_finger_pads_are_beside_the_point_between_the_fingers(env):
    env.reset(seed=2)
    pads = env.finger_pad_pos()
    assert pads.shape == (2, 3)
    apart = np.linalg.norm(pads[1] - pads[0])
    assert 0.07 < apart < 0.10, f'open, the pads are 7 to 10 cm apart, got {apart}'
    assert np.linalg.norm(pads.mean(axis=0) - env.hand_pos()) < 0.01, 'the point between the fingers is between the pads'
    steps(env, np.array([0.0, 0.0, 0.0, GRIPPER_CLOSED]), 20)
    assert np.linalg.norm(np.diff(env.finger_pad_pos(), axis=0)) < 0.02, 'closed, the pads are together'


def test_actions_outside_the_limits_act_like_the_limits(env):
    _, info = env.reset(seed=3)
    start = info['state']
    _, _, _, _, far = env.step(np.array([5.0, -7.0, 2.0, 9.0]))
    env.reset(options={'state': start})
    _, _, _, _, limit = env.step(np.array([1.0, -1.0, 1.0, 1.0]))
    assert np.array_equal(far['state'], limit['state'])
    with pytest.raises(ValueError):
        env.step(np.zeros(ACTION_DIM + 3))


def test_a_restored_state_gives_the_same_picture_and_the_same_future(env):
    rng = np.random.default_rng(0)
    env.reset(seed=4)
    steps(env, np.array([0.3, -0.5, -0.8, GRIPPER_CLOSED]), 7)  # the gripper is on its way, the arm is moving
    start = env.get_state()
    start_picture = env.render().copy()
    actions = rng.uniform(-1, 1, size=(25, ACTION_DIM))
    states, pictures = [], []
    for action in actions:
        observation, _, _, _, info = env.step(action)
        states.append(info['state'])
        pictures.append(env.render().copy())

    env.reset(seed=99)  # another scene in between
    steps(env, np.array([-1.0, 1.0, 0.0, GRIPPER_OPEN]), 5)
    _, info = env.reset(options={'state': start})
    assert np.array_equal(info['state'], start)
    assert np.array_equal(env.render(), start_picture)
    for k, action in enumerate(actions):
        _, _, _, _, info = env.step(action)
        assert np.array_equal(info['state'], states[k]), f'the state differs at step {k + 1} of the replay'
        assert np.array_equal(env.render(), pictures[k]), f'the picture differs at step {k + 1} of the replay'


def test_a_state_of_the_wrong_size_is_refused(env):
    env.reset(seed=4)
    with pytest.raises(ValueError):
        env.set_state(np.zeros(5))


def test_the_picture_shows_the_scene(env):
    """Guards against the wrong pictures seen when numba compiles while a renderer exists."""
    _, info = env.reset(seed=5)
    still = env.render().astype(int)
    steps(env, np.array([0.0, 0.0, 0.0, 0.0]), 5)  # no command at all: nothing moves
    after = env.render().astype(int)
    assert np.abs(after - still).mean() < 1.0, 'the picture stays the same while nothing moves'

    # Measured on the picture of this seed (runs/look-20261205-145030): 234 pixels whose red is more than 40
    # above green and blue (mean colour 134, 44, 52), 297 whose green is more than 40 above red and blue
    # (mean colour 89, 144, 93). Table, floor and robot are grey or brown: none of their pixels qualify.
    def red(p):
        p = np.asarray(p).astype(int)
        return int((p[..., 0] - np.maximum(p[..., 1], p[..., 2]) > 40).sum())

    def green(p):
        p = np.asarray(p).astype(int)
        return int((p[..., 1] - np.maximum(p[..., 0], p[..., 2]) > 40).sum())

    assert red(still) > 100 and green(still) > 100, f'both cubes are in the picture: {red(still)} red, {green(still)} green pixels'
    # the red cube far above the table, out of the camera's view of the table top
    env.set_cube_pos(0, info['cube_pos'][:3] + [0.0, 0.0, 2.0])
    assert red(env.render()) == 0, 'the picture follows the scene: the red cube is gone'


def _pictures_that_differ_from_the_last(switch: str) -> str:
    """A fresh process renders one stored state 60 times; returns what it prints about pictures unlike the last."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    code = '\n'.join([
        'import sys, numpy as np',
        'from franka_lewm.env import FrankaStackEnv',
        'state = np.load(sys.argv[1])',
        'env = FrankaStackEnv()',
        'env.reset(seed=0)',
        'pictures = []',
        'for _ in range(60):',
        '    env.set_state(state)',
        '    pictures.append(env.render().copy())',
        'env.close()',
        'print("unlike the last:", [k for k, p in enumerate(pictures) if not np.array_equal(p, pictures[-1])])',
    ])
    state = Path(__file__).parent / 'data' / 'state_with_an_edge_pixel.npy'
    done = subprocess.run([sys.executable, '-c', code, str(state)], stdin=subprocess.DEVNULL, capture_output=True,
                          text=True, env={**os.environ, 'radeonsi_sync_compile': switch})
    assert done.returncode == 0, done.stderr[-2000:]
    return done.stdout


def test_the_first_pictures_of_a_process_equal_its_later_ones():
    """The stored state is row 28 of episode 0 of the training file: the one of 210,000 whose re-render differed
    (runs/check-franka_train-20261205-155101). env.py sets the driver's switch radeonsi_sync_compile for that."""
    import os

    assert os.environ.get('radeonsi_sync_compile') == 'true', 'env.py sets the switch when it is imported'
    assert 'unlike the last: []' in _pictures_that_differ_from_the_last('true')


def test_without_the_drivers_switch_the_first_pictures_differ():
    """If this fails, the driver no longer shows the fault and the switch in env.py is no longer needed."""
    out = _pictures_that_differ_from_the_last('false')
    assert 'unlike the last: [0, 1, 2, ' in out, out[-500:]


def test_the_camera_projection_puts_each_cube_on_its_pixels(env):
    from franka_lewm.env import IMAGE_SIZE, project_to_picture

    matrix = env.camera_matrix()
    for seed in (5, 13):
        _, info = env.reset(seed=seed)
        picture = env.render().astype(int)
        red = picture[..., 0] - np.maximum(picture[..., 1], picture[..., 2]) > 40
        # The green cube's sides are darker than its top. Measured (runs/probe-push-20261205-152252/job.log): a
        # limit of 40 catches the top face only (centre 6.7 and 6.9 rows above the projected centre on these two
        # seeds); a limit of 8 catches the whole cube (centre 0.9 and 0.7 rows above it).
        green = picture[..., 1] - np.maximum(picture[..., 0], picture[..., 2]) > 8
        projected = project_to_picture(info['cube_pos'].reshape(2, 3), matrix)
        for name, pixels, (column, row, distance) in (('red', red, projected[0]), ('green', green, projected[1])):
            rows, columns = np.nonzero(pixels)
            assert abs(row - rows.mean()) < 3 and abs(column - columns.mean()) < 3, (
                f'seed {seed}: the {name} cube projects to row {row:.1f}, column {column:.1f}; '
                f'its pixels are around row {rows.mean():.1f}, column {columns.mean():.1f}')
            assert 0.3 < distance < 3.0, 'the cube is in front of the camera, at a distance in metres'
    # off the table's plane too: the red cube held 15 cm above the table
    lifted = info['cube_pos'][:3] + [0.0, 0.0, 0.15]
    env.set_cube_pos(0, lifted)
    picture = env.render().astype(int)
    rows, columns = np.nonzero(picture[..., 0] - np.maximum(picture[..., 1], picture[..., 2]) > 40)
    column, row, _ = project_to_picture(lifted[None], matrix)[0]
    assert len(rows) > 100, 'the lifted cube is in the picture'
    assert abs(row - rows.mean()) < 3 and abs(column - columns.mean()) < 3, (
        f'the lifted red cube projects to row {row:.1f}, column {column:.1f}; '
        f'its pixels are around row {rows.mean():.1f}, column {columns.mean():.1f}')
    # a point far to the side of the table is outside the picture
    column, row, _ = project_to_picture(np.array([[0.0, 5.0, 0.8]]), matrix)[0]
    assert not (0 <= column < IMAGE_SIZE and 0 <= row < IMAGE_SIZE)


def test_two_scenes_in_one_process_keep_their_own_pictures(env):
    other = FrankaStackEnv()
    try:
        _, a = env.reset(seed=11)
        _, b = other.reset(seed=12)
        picture_a, picture_b = env.render().copy(), other.render().copy()
        assert not np.array_equal(picture_a, picture_b)
        # each scene alone, restored from its state, shows the same picture again
        other.reset(options={'state': a['state']})
        assert np.array_equal(other.render(), picture_a)
        env.reset(options={'state': b['state']})
        assert np.array_equal(env.render(), picture_b)
    finally:
        other.close()


def test_task_stack_ends_when_red_lies_on_green():
    env = FrankaStackEnv(task='stack', hold_steps=5)
    try:
        _, info = env.reset(seed=6)
        red_half, green_half = env.cube_half_sizes_m
        env.set_cube_pos(0, info['cube_pos'][3:] + [0.0, 0.0, green_half + red_half + 0.002])
        ended = [env.step(STAY)[2] for _ in range(5)]
        assert ended == [False, False, False, False, True], 'the condition has to hold for five steps'
        assert env.metrics['ended_as_success'] and env.metrics['steps'] == 5
        assert env.metrics['smallest_distance_m'] < 0.01
    finally:
        env.close()


def test_task_stack_does_not_end_while_the_cubes_lie_apart():
    env = FrankaStackEnv(task='stack', hold_steps=5)
    try:
        env.reset(seed=6)
        assert not any(env.step(STAY)[2] for _ in range(12))
        assert not env.metrics['condition_was_true_at_some_step']
    finally:
        env.close()


def test_task_reach_and_task_cubes_use_the_goal_of_the_reset():
    env = FrankaStackEnv(task='reach', hold_steps=3)
    try:
        with pytest.raises(ValueError):
            env.reset(seed=6)
        observation, info = FrankaStackEnv.reset(env, seed=6, options={
            'goal_proprio': np.array([0.0, 0.0, 5.0, 0.0]), 'goal_cube_pos': np.zeros(6)})
        assert not any(env.step(STAY)[2] for _ in range(6)), 'a goal five metres up is not reached'
        here = observation['proprio']
        env.reset(seed=6, options={'goal_proprio': here, 'goal_cube_pos': info['cube_pos']})
        assert [env.step(STAY)[2] for _ in range(3)] == [False, False, True]
        env.task = 'cubes'
        env.reset(seed=6, options={'goal_proprio': here, 'goal_cube_pos': info['cube_pos']})
        assert [env.step(STAY)[2] for _ in range(3)] == [False, False, True]
        env.reset(seed=6, options={'goal_proprio': here, 'goal_cube_pos': info['cube_pos'] + 0.05})
        assert not any(env.step(STAY)[2] for _ in range(6))
    finally:
        env.close()


def test_task_free_never_ends_and_unknown_tasks_are_refused(env):
    assert env.task == 'free'
    env.reset(seed=6)
    assert not any(env.step(STAY)[2] for _ in range(5))
    with pytest.raises(ValueError):
        FrankaStackEnv(task='juggle')


def test_reset_options_from_a_dataset_row(env):
    _, info = env.reset(seed=6)
    options = env.reset_options_from_dataset(
        {'state': info['state'], 'pixels': env.render()},
        {'goal': env.render(), 'goal_proprio': np.arange(4.0), 'goal_cube_pos': np.arange(6.0), 'goal_state': info['state']},
    )
    assert set(options) == {'state', 'goal_proprio', 'goal_cube_pos'}
    _, again = env.reset(options=options)
    assert np.array_equal(again['state'], info['state'])


def test_the_environment_is_registered_and_a_random_policy_runs_it_through_world():
    import stable_worldmodel as swm

    assert franka_lewm.ENV_ID in gym.registry
    world = swm.World(franka_lewm.ENV_ID, num_envs=2, image_shape=(224, 224), max_episode_steps=12)
    try:
        world.set_policy(swm.policy.RandomPolicy(seed=3))
        result = world.evaluate(episodes=2, seed=20)
        assert result['success_rate'] == 0.0, 'the task "free" has no success'
        infos = world.infos
        assert infos['pixels'].shape == (2, 1, 224, 224, 3)
        assert infos['proprio'].shape == (2, 1, 4)
        assert infos['state'].shape[:2] == (2, 1)
        assert infos['cube_pos'].shape == (2, 1, 6)
        assert infos['action'].shape == (2, 1, ACTION_DIM)
    finally:
        world.close()
