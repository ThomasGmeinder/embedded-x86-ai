"""The dataset checks: each gate passes on a file as the collector writes it and fails on a file broken on purpose."""

import json
import os
import shutil

import h5py
import numpy as np
import pytest

from franka_lewm import collect, dataset_checks, expert
from franka_lewm.env import FrankaStackEnv

EPISODES, STEPS = 5, 80
TABLE, HALVES = 0.8, (0.02, 0.025)


@pytest.fixture(scope='module')
def recorded(tmp_path_factory):
    folder = tmp_path_factory.mktemp('checks')
    path = folder / 'good.h5'
    collect.collect(path, EPISODES, first_seed=60, steps=STEPS, shares={'play': 0.6, 'near miss': 0.4},
                    report=lambda line: None)
    return folder, path


@pytest.fixture(scope='module')
def env():
    e = FrankaStackEnv()
    e.reset(seed=0)
    yield e
    e.close()


def broken_copy(recorded, name, change):
    folder, path = recorded
    target = folder / f'{name}.h5'
    shutil.copy(path, target)
    with h5py.File(target, 'r+') as f:
        change(f)
    return target


# ---- layout -------------------------------------------------------------------------

def test_a_recorded_file_passes_the_layout_gate(recorded):
    _, path = recorded
    gate = dataset_checks.check_layout(path)
    assert gate['passed'], gate['problems']
    assert gate['figures']['episodes'] == EPISODES and gate['figures']['rows'] == EPISODES * STEPS
    assert gate['figures']['episodes_per_behaviour'] == {
        'play': 3, 'near miss': 2, 'wander': 0, 'start stacked': 0, 'start in hand': 0}
    assert min(gate['figures']['action_spread']) >= dataset_checks.MIN_ACTION_SPREAD


def _delete_cube_pos(f):
    del f['cube_pos']


def _not_a_number(f):
    f['proprio'][7] = np.array([np.nan, 0.0, 0.0, 0.0], dtype=np.float32)


def _action_too_large(f):
    f['action'][3] = np.array([1.5, 0.0, 0.0, -1.0], dtype=np.float32)


def _no_up_and_down(f):
    actions = f['action'][:]
    actions[:, 2] = 0.0
    f['action'][:] = actions


def _short_episode(f):
    f['ep_len'][0] = STEPS - 1


def _foreign_seed(f):
    f['episode_seed'][100] = 999


def _unknown_task(f):
    f['task'][5] = 99


def _blank_first_picture(f):
    f['pixels'][0] = np.zeros((224, 224, 3), dtype=np.uint8)


def _no_settings(f):
    del f.attrs['franka_lewm']


@pytest.mark.parametrize('change, words', [
    (_delete_cube_pos, 'columns are missing'),
    (_not_a_number, 'not finite numbers'),
    (_action_too_large, 'outside -1 to 1'),
    (_no_up_and_down, 'dz hardly varies'),
    (_short_episode, 'do not have 80 steps'),
    (_foreign_seed, 'do not carry their seed'),
    (_unknown_task, 'labels outside'),
    (_blank_first_picture, 'shows nothing'),
    (_no_settings, 'no attribute franka_lewm'),
])
def test_the_layout_gate_fails_on_a_broken_file(recorded, change, words):
    gate = dataset_checks.check_layout(broken_copy(recorded, f'layout{change.__name__}', change))
    assert not gate['passed']
    assert any(words in problem for problem in gate['problems']), gate['problems']


def test_the_layout_gate_refuses_seeds_that_another_file_also_holds(recorded):
    _, path = recorded
    same = dataset_checks.check_layout(path, other=path)
    assert not same['passed'] and 'episode seeds are also in good.h5' in same['problems'][0]
    assert same['figures']['seeds_shared_with_the_other_file'] == EPISODES

    def other_seeds(f):
        f['episode_seed'][:] = f['episode_seed'][:] + 1000
        settings = json.loads(f.attrs['franka_lewm'])
        settings['first_seed'] += 1000
        f.attrs['franka_lewm'] = json.dumps(settings)

    apart = dataset_checks.check_layout(path, other=broken_copy(recorded, 'other_seeds', other_seeds))
    assert apart['passed'], apart['problems']


# ---- pictures and actions -----------------------------------------------------------

def test_the_pictures_gate_passes_in_a_second_process(recorded):
    folder, path = recorded
    gate = dataset_checks.check_pictures(path, folder)
    assert gate['passed'], gate['problems']
    assert gate['figures']['rows_checked'] == EPISODES * STEPS and gate['figures']['rows_that_differ'] == 0
    assert gate['figures']['process'] != os.getpid(), 'the pictures were rendered by another process'


def test_the_pictures_gate_fails_on_stale_pictures(recorded):
    def one_row_late(f):  # every row holds the picture of the row before it
        pictures = f['pixels'][:]
        pictures[1:] = pictures[:-1].copy()
        f['pixels'][:] = pictures

    folder, _ = recorded
    gate = dataset_checks.check_pictures(broken_copy(recorded, 'stale_pictures', one_row_late), folder)
    assert not gate['passed']
    assert gate['figures']['rows_that_differ'] > EPISODES * STEPS // 2, 'most rows show an older scene'
    assert 'stored pictures differ' in gate['problems'][0]


def test_the_pictures_gate_fails_when_the_second_process_fails(recorded, tmp_path):
    folder, _ = recorded
    gate = dataset_checks.check_pictures(tmp_path / 'no_such_file.h5', folder)
    assert not gate['passed'] and 'no result file' in gate['problems'][0]


def test_the_actions_gate_passes_on_a_recorded_file(recorded, env):
    _, path = recorded
    gate = dataset_checks.check_actions(path, env)
    assert gate['passed'], gate['problems']
    assert gate['figures'] == {'episodes_replayed': EPISODES, 'episodes_in_the_file': EPISODES,
                               'states_compared': EPISODES * (STEPS - 1), 'episodes_that_differ': 0}
    assert dataset_checks.check_actions(path, env, episodes=2)['figures']['episodes_replayed'] == 2


def test_the_actions_gate_fails_on_shifted_actions(recorded, env):
    def one_row_early(f):  # every row holds the action of the row after it
        actions = f['action'][:]
        actions[:-1] = actions[1:].copy()
        f['action'][:] = actions

    gate = dataset_checks.check_actions(broken_copy(recorded, 'shifted_actions', one_row_early), env)
    assert not gate['passed']
    assert gate['figures']['episodes_that_differ'] == EPISODES
    assert 'is not the one stored in row' in gate['problems'][0]


# ---- coverage: the events, on made-up courses of one episode --------------------------

def course(steps=120):
    """A scene in which nothing happens: both cubes rest on the table, the open hand hangs far above them."""
    hand = np.tile([0.0, 0.0, 1.0], (steps, 1))
    opening = np.full(steps, 0.077)
    cubes = np.tile([0.10, 0.10, TABLE + HALVES[0], -0.10, -0.10, TABLE + HALVES[1]], (steps, 1))
    stacked = np.zeros(steps, dtype=np.uint8)
    return hand, opening, cubes, stacked


def events(hand, opening, cubes, stacked):
    return dataset_checks.episode_events(hand, opening, cubes, stacked, TABLE, HALVES)


def carry_red(hand, opening, cubes, first, last, height):
    """From row `first` to row `last` the closed hand holds the red cube and rises to `height` above its rest."""
    rows = np.arange(first, last + 1)
    rise = np.minimum((rows - first + 1) * 0.02, height)
    cubes[rows, 2] = TABLE + HALVES[0] + rise
    hand[rows] = cubes[rows, :3]
    opening[rows] = 0.04


def test_nothing_happens_gives_no_event():
    assert events(*course()) == dict.fromkeys(dataset_checks.EVENTS, 0)


def test_a_cube_carried_up_is_a_grasp_and_a_lift_and_set_down_gently_is_no_drop():
    hand, opening, cubes, stacked = course()
    carry_red(hand, opening, cubes, 20, 40, 0.12)
    down = np.arange(41, 53)  # the hand brings it back down, 1 cm per step
    cubes[down, 2] = TABLE + HALVES[0] + 0.12 - 0.01 * (down - 40)
    hand[down] = cubes[down, :3]
    opening[down] = 0.04
    assert events(hand, opening, cubes, stacked) == {
        'grasps': 1, 'lifts': 1, 'stacks': 0, 'stacks undone': 0, 'drops': 0, 'pushes': 0}


def test_a_cube_that_slips_after_two_centimetres_is_a_grasp_without_a_lift_and_a_drop():
    hand, opening, cubes, stacked = course()
    carry_red(hand, opening, cubes, 20, 25, 0.03)
    hand[26:, 2] = hand[25, 2] + 0.05  # the hand goes on up; the cube is back on the table one step later
    assert events(hand, opening, cubes, stacked) == {
        'grasps': 1, 'lifts': 0, 'stacks': 0, 'stacks undone': 0, 'drops': 1, 'pushes': 0}


def test_a_cube_let_go_from_a_height_is_a_drop():
    hand, opening, cubes, stacked = course()
    carry_red(hand, opening, cubes, 20, 40, 0.10)
    hand[41:] = hand[40]  # the hand stays where it is and opens
    fall = TABLE + HALVES[0] + 0.10 - np.array([0.012, 0.049, 0.10])
    cubes[41:44, 2] = fall
    counts = events(hand, opening, cubes, stacked)
    assert counts['drops'] == 1 and counts['grasps'] == 1 and counts['lifts'] == 1


def test_red_set_on_green_is_a_stack_and_taking_it_off_undoes_it():
    hand, opening, cubes, stacked = course()
    carry_red(hand, opening, cubes, 10, 20, 0.12)
    on_top = np.array([-0.10, -0.10, TABLE + 2 * HALVES[1] + HALVES[0]])
    cubes[21:80, :3] = on_top  # red sits on green from row 21 to row 79
    hand[21:26] = on_top
    opening[21:26] = 0.04  # the hand still holds it for five rows, then lets go and leaves
    stacked[26:70] = 1
    hand[70:80] = on_top  # the hand comes back and closes on it
    opening[70:80] = 0.04
    carry_rows = np.arange(80, 90)
    cubes[carry_rows, :3] = on_top + np.outer(carry_rows - 79, [0.0, 0.0, 0.02])
    hand[carry_rows] = cubes[carry_rows, :3]
    opening[carry_rows] = 0.04
    cubes[90:, :3] = cubes[89, :3]
    hand[90:] = cubes[89, :3]
    opening[90:] = 0.04
    assert events(hand, opening, cubes, stacked) == {
        'grasps': 2, 'lifts': 2, 'stacks': 1, 'stacks undone': 1, 'drops': 0, 'pushes': 0}


def test_a_stack_that_stands_from_the_first_row_is_not_counted_as_stacked_in_this_episode():
    hand, opening, cubes, stacked = course()
    cubes[:, :3] = [-0.10, -0.10, TABLE + 2 * HALVES[1] + HALVES[0]]
    stacked[:] = 1
    assert events(hand, opening, cubes, stacked) == dict.fromkeys(dataset_checks.EVENTS, 0)


def test_a_cube_slid_over_the_table_is_a_push():
    hand, opening, cubes, stacked = course()
    rows = np.arange(30, 41)
    cubes[rows, 0] = 0.10 + 0.004 * (rows - 29)  # 4 mm per step for eleven steps
    cubes[41:, 0] = cubes[40, 0]
    hand[rows] = cubes[rows, :3] - [0.03, 0.0, 0.0]  # the hand is right behind it, at table height
    assert events(hand, opening, cubes, stacked) == {
        'grasps': 0, 'lifts': 0, 'stacks': 0, 'stacks undone': 0, 'drops': 0, 'pushes': 1}


def test_the_coverage_gate_asks_for_every_kind_of_event_and_a_gripper_that_changes():
    def figures(episodes=40, closed=0.4, **changes):
        made = {'episodes': episodes, 'events': dict.fromkeys(dataset_checks.EVENTS, 2),
                'task_segments_started': dict.fromkeys(expert.TASKS, 2), 'steps_per_phase': dict.fromkeys(expert.PHASES, 2),
                'share_of_steps_with_the_gripper_commanded_closed': closed}
        for group, (name, count) in changes.items():
            made[group][name] = count
        return made

    assert dataset_checks.coverage_problems(figures()) == []
    assert len(dataset_checks.coverage_problems(figures(episodes=60))) > 0, 'three of each are asked for in 60 episodes'
    problems = dataset_checks.coverage_problems(figures(20, events=('drops', 0)))
    assert len(problems) == 1 and problems[0].startswith('0 drops in 20 episodes')
    problems = dataset_checks.coverage_problems(figures(20, task_segments_started=('push', 0)))
    assert len(problems) == 1 and problems[0].startswith('the task "push" was started 0 times')
    problems = dataset_checks.coverage_problems(figures(20, steps_per_phase=('push start', 0)))
    assert len(problems) == 1 and problems[0].startswith('the phase "push start" has 0 steps')
    assert 'commanded closed' in dataset_checks.coverage_problems(figures(20, closed=0.0))[0]
    assert 'commanded closed' in dataset_checks.coverage_problems(figures(20, closed=1.0))[0]


def test_the_coverage_report_of_a_recorded_file(recorded, env):
    folder, path = recorded
    gate = dataset_checks.check_coverage(path, dataset_checks.scene_geometry(env), folder / 'hand_map.png')
    figures = gate['figures']
    assert figures['episodes'] == EPISODES and figures['steps'] == EPISODES * STEPS
    assert set(figures['events']) == set(dataset_checks.EVENTS)
    assert sum(figures['steps_per_task'].values()) == EPISODES * STEPS
    assert sum(figures['steps_per_phase'].values()) == EPISODES * STEPS
    assert figures['steps_per_behaviour']['play'] == 3 * STEPS and figures['steps_per_behaviour']['near miss'] == 2 * STEPS
    assert sum(figures['task_segments_started'].values()) >= EPISODES
    for name, value in figures.items():
        if name.startswith('share_'):
            assert 0.0 <= value <= 1.0, name
    assert (folder / 'hand_map.png').stat().st_size > 10_000
    json.dumps(gate, default=dataset_checks._plain)  # the report can be written


# ---- expert -------------------------------------------------------------------------

def test_the_expert_gate_passes_with_the_real_expert(env):
    gate = dataset_checks.check_expert(env, trials=3, first_seed=0)  # the seeds of tests/test_expert.py
    assert gate['passed'], gate['problems']
    assert gate['figures']['stacked'] == 3 and gate['figures']['needed'] == 3


def test_the_expert_gate_fails_when_two_of_ten_trials_fail(env):
    def trial(env, seed, noise):
        return {'seed': seed, 'noise': noise, 'stacked': seed not in (9003, 9007), 'steps': 150}

    gate = dataset_checks.check_expert(env, trial=trial)
    assert not gate['passed'] and gate['figures']['seeds_that_failed'] == [9003, 9007]
    assert 'stacked in 8 of 10 scenes, at least 9' in gate['problems'][0]

    def nine(env, seed, noise):
        return {'seed': seed, 'noise': noise, 'stacked': seed != 9003, 'steps': 150}

    assert dataset_checks.check_expert(env, trial=nine)['passed']


# ---- pictures to look at, the record, the whole run -----------------------------------

def test_contact_sheet_and_videos_are_written(recorded, tmp_path):
    import imageio.v2 as imageio
    from PIL import Image

    _, path = recorded
    shown = dataset_checks.contact_sheet(path, tmp_path / 'sheet.png', episodes=4, columns=6, tile=100)
    assert len(shown) == 4 and len(set(shown)) == 4
    assert Image.open(tmp_path / 'sheet.png').size == (600, 400)
    names = dataset_checks.videos(path, tmp_path, count=2)
    assert len(names) == 2
    with h5py.File(path, 'r') as f:
        behaviours = {expert.BEHAVIOURS[int(b)].replace(' ', '_') for b in f['behaviour'][:]}
    assert {name.split('_', 2)[2].removesuffix('.mp4') for name in names} == behaviours, 'one video per behaviour'
    frames = imageio.mimread(tmp_path / names[0], memtest=False)
    assert len(frames) == STEPS and frames[0].shape == (224, 224, 3)


def passing_report():
    return {'passed': True, 'gates': [{'gate': name, 'passed': True} for name in dataset_checks.GATES],
            'run': 'a-run', 'checked_at': '2026-12-05 15:00:00'}


def test_the_record_counts_only_for_the_file_as_it_was_checked(recorded):
    path = broken_copy(recorded, 'for_the_record', lambda f: None)
    passed, reason = dataset_checks.passed_record(path)
    assert not passed and 'no record of its checks' in reason

    dataset_checks.write_record(path, passing_report())
    passed, reason = dataset_checks.passed_record(path)
    assert passed and 'passed all 5 gates' in reason

    with h5py.File(path, 'r+') as f:  # the file is changed after its checks
        f['noise'][0] = 0.0
    passed, reason = dataset_checks.passed_record(path)
    assert not passed and 'was changed after its checks' in reason


def test_a_record_with_a_failed_or_a_missing_gate_does_not_count(recorded):
    path = broken_copy(recorded, 'failed_record', lambda f: None)
    report = passing_report()
    report['gates'][3]['passed'] = False
    report['passed'] = False
    dataset_checks.write_record(path, report)
    passed, reason = dataset_checks.passed_record(path)
    assert not passed and "['pictures']" in reason

    report = passing_report()
    report['gates'] = report['gates'][:4]  # the actions gate never ran, but the report claims a pass
    dataset_checks.write_record(path, report)
    passed, reason = dataset_checks.passed_record(path)
    assert not passed and "['actions']" in reason


def test_the_whole_run_writes_the_report_and_the_record(recorded, tmp_path):
    path = broken_copy(recorded, 'whole_run', lambda f: None)
    lines = []
    result = dataset_checks.run(path, tmp_path, report=lines.append)
    assert [gate['gate'] for gate in result['gates']] == list(dataset_checks.GATES)
    by_name = {gate['gate']: gate for gate in result['gates']}
    assert by_name['layout']['passed'] and by_name['expert']['passed']
    assert result['passed'] == all(gate['passed'] for gate in result['gates'])
    if not by_name['coverage']['passed']:  # five short episodes need not hold every kind of event
        assert 'not run' in by_name['pictures']['problems'][0] and 'not run' in by_name['actions']['problems'][0]
        assert not result['passed']
    written = json.loads((tmp_path / 'report.json').read_text())
    assert written['passed'] == result['passed'] and len(written['gates']) == 5
    assert (tmp_path / 'contact_sheet.png').exists() and len(result['to_look_at']['videos']) == 3
    for name in result['to_look_at']['videos']:
        assert (tmp_path / name).stat().st_size > 10_000
    assert dataset_checks.passed_record(path)[0] == result['passed']
    assert any('NOT PASSED' in line or 'ALL GATES PASSED' in line for line in lines)


def test_the_whole_run_stops_after_a_failed_layout(recorded, tmp_path):
    result = dataset_checks.run(broken_copy(recorded, 'whole_run_broken', _unknown_task), tmp_path,
                                report=lambda line: None)
    assert not result['passed']
    assert [gate['passed'] for gate in result['gates']] == [False] * 5
    assert all('not run' in gate['problems'][0] for gate in result['gates'][1:])
    assert not dataset_checks.passed_record(recorded[0] / 'whole_run_broken.h5')[0]
