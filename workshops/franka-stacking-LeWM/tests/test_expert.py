"""The scripted behaviours: the clean expert stacks, every behaviour gives valid commands, the rare starts are set up."""

import numpy as np
import pytest

from franka_lewm import expert
from franka_lewm.env import GRIPPER_OPEN, FrankaStackEnv


@pytest.fixture(scope='module')
def env():
    e = FrankaStackEnv()
    yield e
    e.close()


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_the_expert_without_noise_stacks(env, seed):
    result = expert.stack_trial(env, seed, noise=0.0)
    assert result['stacked'], result
    assert result['steps'] < 250, 'the stack is finished before the step limit'


@pytest.mark.parametrize('behaviour', expert.BEHAVIOURS)
def test_every_behaviour_gives_300_valid_commands(env, behaviour):
    rng = np.random.default_rng(5)
    env.reset(seed=30)
    commands = expert.begin(env, rng, behaviour, noise=0.2)
    tasks = set()
    for _ in range(300):
        command = next(commands)
        assert command.action.shape == (4,) and command.action.dtype == np.float32
        assert np.all(np.abs(command.action) <= 1.0) and np.all(np.isfinite(command.action))
        assert 0 <= command.task < len(expert.TASKS) and 0 <= command.phase < len(expert.PHASES)
        tasks.add(expert.TASKS[command.task])
        _, _, _, _, info = env.step(command.action)
    assert np.all(np.isfinite(info['state']))
    if behaviour == 'wander':
        assert tasks == {'wander'}
    if behaviour == 'near miss':
        assert tasks <= {'edge grasp', 'half-on release', 'drop', 'push', 'unstack', 'wander'}


def test_start_stacked_begins_with_red_on_green(env):
    env.reset(seed=31)
    expert.begin(env, np.random.default_rng(6), 'start stacked', noise=0.0)
    assert env.robosuite_env._check_success(), 'before the first recorded step the red cube lies on the green one'
    assert expert.Script(env, np.random.default_rng(0)).red_is_on_green()


# Seeds from runs/probe-push-20261205-152252/job.log: with 31, 33, 34, 38, 39 and 46 the gripper is open and the
# cube first passed between the fingers (it moved by 0 to 8.7 mm); with 36 it is open and the push runs along the
# line of the fingers; with 35 and 41 it is closed. With 34 the green cube lies where one finger would come down.
@pytest.mark.parametrize('seed', [31, 33, 34, 35, 36, 38, 39, 41, 46])
def test_a_push_moves_the_cube_over_the_table(env, seed):
    env.reset(seed=seed)
    script = expert.Script(env, np.random.default_rng(seed))
    before = script.cube(expert.RED).copy()
    phases = []
    for command in script.push(expert.RED):
        phases.append(expert.PHASES[command.phase])
        assert expert.TASKS[command.task] == 'push'
        env.step(command.action)
    after = script.cube(expert.RED)
    assert {'above', 'push start', 'push', 'retreat'} <= set(phases), f'the push ran through its phases: {set(phases)}'
    assert np.linalg.norm(after[:2] - before[:2]) > 0.01, f'the red cube moved more than 1 cm: {before} to {after}'
    assert abs(after[2] - before[2]) < 0.01, 'the cube is still on the table'


@pytest.mark.parametrize('green_side', [1.0, -1.0])
def test_an_open_push_takes_the_finger_that_keeps_clear_of_the_other_cube(env, green_side):
    """The fingers open along y. The green cube lies 8.5 cm beside the red one, where one of the two fingers
    would come down when the other one pushes (seen with seed 34 in runs/probe-push-20261205-152644/job.log)."""
    env.reset(seed=40)
    table, (red_half, green_half) = env.table_height_m(), env.cube_half_sizes_m
    centre = np.asarray(env.robosuite_env.table_offset, dtype=np.float64)[:2]
    env.set_cube_pos(expert.GREEN, [centre[0], centre[1] + green_side * 0.085, table + green_half + 0.001])
    env.set_cube_pos(expert.RED, [centre[0], centre[1], table + red_half + 0.001])
    for _ in range(5):
        env.step(np.array([0.0, 0.0, 0.0, GRIPPER_OPEN]))
    script = expert.Script(env, np.random.default_rng(0))
    red, green = script.cube(expert.RED).copy(), script.cube(expert.GREEN).copy()
    for command in script.push(expert.RED, angle=0.0, grip=GRIPPER_OPEN):
        assert command.action[3] == GRIPPER_OPEN
        env.step(command.action)
    red_moved = np.linalg.norm(script.cube(expert.RED)[:2] - red[:2])
    green_moved = np.linalg.norm(script.cube(expert.GREEN) - green)
    assert red_moved > 0.01, f'the red cube was pushed more than 1 cm, it moved {red_moved:.4f} m'
    assert green_moved < 0.002, f'the green cube was not touched, it moved {green_moved:.4f} m'


def test_the_distance_from_a_point_to_a_path():
    assert expert._distance_to_path([0.5, 0.2], [0.0, 0.0], [1.0, 0.0]) == pytest.approx(0.2), 'beside the path'
    assert expert._distance_to_path([-0.3, 0.4], [0.0, 0.0], [1.0, 0.0]) == pytest.approx(0.5), 'before its start'
    assert expert._distance_to_path([1.3, -0.4], [0.0, 0.0], [1.0, 0.0]) == pytest.approx(0.5), 'past its end'
    assert expert._distance_to_path([0.3, 0.4], [0.0, 0.0], [0.0, 0.0]) == pytest.approx(0.5), 'a path without length'


def test_the_kinds_of_near_miss_have_weights_that_add_up_to_one():
    assert set(expert.NEAR_MISS_WEIGHTS) <= set(expert.TASKS)
    assert sum(expert.NEAR_MISS_WEIGHTS.values()) == pytest.approx(1.0)


def test_red_on_green_is_geometry_on_one_position_or_on_rows():
    halves = (0.02, 0.025)
    green = np.array([0.1, 0.0, 0.825])
    on_top = green + [0.0, 0.0, 0.045]
    assert expert.red_on_green(on_top, green, halves)
    assert not expert.red_on_green(green + [0.06, 0.0, -0.005], green, halves), 'beside the green cube, on the table'
    assert not expert.red_on_green(on_top + [0.0, 0.0, 0.03], green, halves), 'three centimetres above the green cube'
    assert not expert.red_on_green(on_top + [0.03, 0.0, 0.0], green, halves), 'level, but past the green cube\'s edge'
    rows = expert.red_on_green(np.stack([on_top, green + [0.06, 0.0, -0.005]]), np.stack([green, green]), halves)
    assert rows.tolist() == [True, False]


def test_start_in_hand_begins_with_a_cube_off_the_table(env):
    env.reset(seed=32)
    expert.begin(env, np.random.default_rng(7), 'start in hand', noise=0.0)
    cubes = env.cube_pos()
    heights = [cubes[2] - env.table_height_m() - env.cube_half_sizes_m[0],
               cubes[5] - env.table_height_m() - env.cube_half_sizes_m[1]]
    assert max(heights) > 0.05, f'one cube is more than 5 cm above the table, heights {heights}'
    assert env.gripper_opening_m() < 0.06, 'the gripper is closed on it'


@pytest.mark.parametrize('episodes, expected', [
    (20, {'play': 9, 'near miss': 5, 'wander': 4, 'start stacked': 1, 'start in hand': 1}),
    (700, {'play': 315, 'near miss': 175, 'wander': 140, 'start stacked': 35, 'start in hand': 35}),
    # 31.5, 17.5, 14, 3.5, 3.5: the two episodes left over go to the first two of the equal remainders
    (70, {'play': 32, 'near miss': 18, 'wander': 14, 'start stacked': 3, 'start in hand': 3}),
    (3, {'play': 1, 'near miss': 1, 'wander': 1, 'start stacked': 0, 'start in hand': 0}),
])
def test_behaviours_are_handed_out_with_their_shares(episodes, expected):
    assert set(expert.BEHAVIOUR_SHARES) == set(expert.BEHAVIOURS)
    assigned = expert.assign_behaviours(episodes, np.random.default_rng(8))
    assert len(assigned) == episodes
    assert {name: assigned.count(name) for name in expert.BEHAVIOURS} == expected


def test_the_order_of_the_behaviours_depends_on_the_generator_and_single_shares_work():
    a = expert.assign_behaviours(40, np.random.default_rng(1))
    b = expert.assign_behaviours(40, np.random.default_rng(1))
    c = expert.assign_behaviours(40, np.random.default_rng(2))
    assert a == b and a != c and sorted(a) == sorted(c)
    assert set(expert.assign_behaviours(7, np.random.default_rng(0), {'wander': 1.0})) == {'wander'}


@pytest.mark.parametrize('shares', [{'play': 0.5}, {'play': 0.5, 'juggle': 0.5}, {}])
def test_shares_that_do_not_add_up_or_name_unknown_behaviours_are_refused(shares):
    with pytest.raises(ValueError):
        expert.assign_behaviours(10, np.random.default_rng(0), shares)


def test_an_unknown_behaviour_is_refused(env):
    env.reset(seed=1)
    with pytest.raises(ValueError):
        expert.begin(env, np.random.default_rng(0), 'juggle', 0.0)
