"""The planner evaluation: which starts are trials of a rung, the policies, and trials through stable-worldmodel's World."""

import json

import numpy as np
import pytest

from franka_lewm import plan_eval
from franka_lewm.plan_eval import RUNGS, Rung, Trial

TABLE_M, HALF_M = 0.8, (0.02, 0.025)
BY_NAME = {rung.name: rung for rung in RUNGS}


def _episode(rows=320):
    """A made-up episode: the hand and the cubes stand still, the gripper is open, nothing is stacked."""
    proprio = np.tile(np.array([0.0, 0.0, 1.0, 0.08], dtype=np.float32), (rows, 1))
    cube_pos = np.tile(np.array([0.1, 0.0, TABLE_M + HALF_M[0], -0.1, 0.0, TABLE_M + HALF_M[1]], dtype=np.float32), (rows, 1))
    return {'proprio': proprio, 'cube_pos': cube_pos, 'stacked': np.zeros(rows, dtype=np.uint8)}


def _starts(rung_name, episode):
    return plan_eval.candidates(BY_NAME[rung_name], episode, TABLE_M, HALF_M)


def test_the_ladder_is_the_plans():
    assert [(rung.name, rung.task, rung.goal_offset) for rung in RUNGS] == [
        ('reach', 'reach', 25), ('push or lift', 'cubes', 25), ('pick and place', 'cubes', 150), ('stack', 'stack', None)]
    assert all(rung.budget >= 2 * (rung.goal_offset or 150) for rung in RUNGS)


def test_a_scene_in_which_nothing_moves_gives_no_trial():
    for rung in RUNGS:
        assert plan_eval.candidates(rung, _episode(), TABLE_M, HALF_M) == []


def test_reach_wants_the_hand_to_move_five_centimetres_within_the_goals_distance():
    episode = _episode()
    episode['proprio'][100:, 0] = 0.06  # the hand jumps by 6 cm at row 100
    assert _starts('reach', episode) == [(start, 25) for start in range(75, 100)]
    episode['proprio'][100:, 0] = 0.04
    assert _starts('reach', episode) == []


def test_push_or_lift_wants_a_cube_that_lay_still_to_move_and_an_open_gripper_at_the_start():
    episode = _episode()
    episode['cube_pos'][100:, 2] += 0.05  # the red cube is 5 cm higher from row 100 on
    assert _starts('push or lift', episode) == [(start, 25) for start in range(75, 100)]
    episode['proprio'][:, 3] = 0.03  # with the gripper closed at the start it is no trial
    assert _starts('push or lift', episode) == []
    pushed = _episode()
    pushed['cube_pos'][100:, 3] += 0.02  # 2 cm is not enough
    assert _starts('push or lift', pushed) == []


def test_pick_and_place_wants_both_cubes_on_the_table_at_both_ends():
    episode = _episode()
    episode['cube_pos'][100:200, 2] += 0.10  # the red cube is in the air from row 100 to 199 ...
    episode['cube_pos'][200:, 1] += 0.08  # ... and lies 8 cm further from row 200 on
    episode['proprio'][100:200, 3] = 0.04
    assert _starts('pick and place', episode) == [(start, 150) for start in range(50, 100)]


def test_stack_takes_the_first_row_of_a_stack_that_stands_as_the_goal():
    episode = _episode()
    episode['stacked'][150:] = 1
    episode['proprio'][80:150, 3] = 0.04  # the gripper is closed from row 80 on, so later rows are no starts
    assert _starts('stack', episode) == [(start, 150 - start) for start in range(0, 80)]
    episode['proprio'][:, 3] = 0.08
    assert _starts('stack', episode)[-1] == (150 - plan_eval.STACK_STEPS_AHEAD, plan_eval.STACK_STEPS_AHEAD)
    falls = _episode()
    falls['stacked'][150:160] = 1  # a stack that does not stand for 20 steps is no goal
    assert _starts('stack', falls) == []


def test_trials_are_spread_over_the_episodes_and_no_start_is_used_twice():
    rung = BY_NAME['reach']
    per_episode = {episode: [(start, 25) for start in range(10)] for episode in range(40)}
    per_episode[7] = []
    trials = plan_eval.draw_trials(rung, per_episode, 30, np.random.default_rng(0))
    assert len(trials) == 30 and len({trial.episode for trial in trials}) == 30 and 7 not in {t.episode for t in trials}
    assert trials == plan_eval.draw_trials(rung, per_episode, 30, np.random.default_rng(0)), 'the same seed, the same trials'

    few = {episode: [(start, 25) for start in range(4)] for episode in range(3)}
    trials = plan_eval.draw_trials(rung, few, 30, np.random.default_rng(0))
    assert len(trials) == 12 and len(set(trials)) == 12, 'three episodes with four starts each give twelve trials, not thirty'
    assert [trial.episode for trial in trials[:6]] == [0, 1, 2, 0, 1, 2]
    assert plan_eval.draw_trials(rung, {0: []}, 30, np.random.default_rng(0)) == []


def test_the_summary_counts_per_rung_and_policy():
    def record(rung, policy, success, closest):
        return {'rung': rung, 'policy': policy, 'success': success, 'condition_was_true_at_some_step': success,
                'start_distance_m': 0.10, 'smallest_distance_m': closest, 'last_distance_m': closest, 'steps': 50, 'seconds': 1.0}

    table = plan_eval.summarise([record('reach', 'random', False, 0.08), record('reach', 'random', True, 0.01),
                                 record('reach', 'lewm', True, 0.01), record('stack', 'lewm', False, 0.20)])
    assert [(row['rung'], row['policy'], row['successes'], row['trials']) for row in table] == [
        ('reach', 'random', 1, 2), ('reach', 'lewm', 1, 1), ('stack', 'lewm', 0, 1)]
    assert table[0]['mean_smallest_distance_cm'] == pytest.approx(4.5) and table[0]['mean_start_distance_cm'] == pytest.approx(10.0)


# ---- with the simulator ----------------------------------------------------------------

def test_the_small_recording_holds_trials_for_every_rung(untrained_run):
    import stable_worldmodel as swm

    from franka_lewm.env import FrankaStackEnv

    dataset = swm.data.load_dataset(str(untrained_run.heldout), keys_to_load=['pixels', 'action', 'proprio', 'cube_pos', 'state'])
    env = FrankaStackEnv()
    try:
        trials = plan_eval.all_trials(dataset, RUNGS, 3, env.table_height_m(), env.cube_half_sizes_m)
    finally:
        env.close()
    assert {name: len(found) for name, found in trials.items()} == {rung.name: 3 for rung in RUNGS}
    for rung in RUNGS:
        for trial in trials[rung.name]:
            assert trial.start + trial.goal_offset < 300
            assert rung.goal_offset is None or trial.goal_offset == rung.goal_offset


def test_random_recorded_and_scripted_trials_run_through_the_librarys_evaluation(untrained_run, tmp_path, capsys):
    result = plan_eval.evaluate(None, None, str(untrained_run.heldout), tmp_path, trials=3,
                                policies=('random', 'recorded', 'scripted'))
    out = capsys.readouterr().out
    assert out.count('[progress] trial ') == 4 * 3 * 3 and '[progress] trial 36 of 36' in out
    assert json.loads((tmp_path / 'plan_eval.json').read_text())['summary'] == result['summary']
    by = {(row['rung'], row['policy']): row for row in result['summary']}
    assert len(by) == 12 and all(row['trials'] == 3 for row in by.values())

    # the goal of every trial can be reached within the budget: the episode's own actions do it
    for rung in RUNGS:
        assert by[(rung.name, 'recorded')]['successes'] == 3, by[(rung.name, 'recorded')]
    # the scripted expert reaches a hand position and stacks; with cubes it at least gets them closer to the goal
    assert by[('reach', 'scripted')]['successes'] == 3
    assert by[('stack', 'scripted')]['successes'] >= 2
    for name in ('push or lift', 'pick and place'):
        assert by[(name, 'scripted')]['mean_smallest_distance_cm'] < 0.5 * by[(name, 'scripted')]['mean_start_distance_cm']
    # every policy of a rung gets the same trials
    for rung in RUNGS:
        starts = {policy: [(r['episode'], r['start'], r['goal_offset']) for r in result['records']
                           if r['rung'] == rung.name and r['policy'] == policy] for policy in ('random', 'recorded', 'scripted')}
        assert starts['random'] == starts['recorded'] == starts['scripted']
        assert all(r['start_distance_m'] > 0.02 for r in result['records'] if r['rung'] == rung.name), 'no trial starts at its goal'
    assert all(record['steps'] <= BY_NAME[record['rung']].budget for record in result['records'])


def test_the_planner_steers_the_arm_with_a_saved_model(untrained_run, tmp_path, capsys):
    """An untrained model: this shows that the planner runs with this scene and model, not that it gets anywhere."""
    result = plan_eval.evaluate(untrained_run.run, 1, str(untrained_run.heldout), tmp_path, trials=1,
                                rungs=[BY_NAME['reach'], BY_NAME['stack']], policies=('lewm',), rounds=2, videos=1)
    assert [(row['rung'], row['policy'], row['trials']) for row in result['summary']] == [('reach', 'lewm', 1), ('stack', 'lewm', 1)]
    assert result['planner'] == {'samples': 300, 'elite': 30, 'rounds': 2, 'horizon_model_steps': 5,
                                 'context_pictures': 3, 'frameskip': 5}
    reach, stack = result['records']
    assert reach['steps'] <= 50 and stack['steps'] <= 300
    assert stack['success'] or stack['steps'] == 300, 'a trial without success uses its whole budget'
    assert list((tmp_path / 'videos').rglob('*.mp4')), 'a video of the first trial of each rung was asked for'


def test_the_command_line_refuses_what_it_cannot_run(untrained_run, capsys):
    assert plan_eval.main(['--heldout', 'small_heldout', '--rungs', 'climb']) == 3
    assert plan_eval.main(['--heldout', 'small_heldout', '--policies', 'random,lucky']) == 3
    assert plan_eval.main(['--heldout', 'no_such_file', '--policies', 'random']) == 3
    assert plan_eval.main(['--heldout', 'small_heldout']) == 3, 'the policy lewm needs a run'
    assert plan_eval.main(['--heldout', 'small_heldout', '--run', 'no_such_run', '--epoch', '1']) == 3
    assert plan_eval.main(['--heldout', 'small_train', '--run', 'untrained', '--epoch', '1']) == 3
    out = capsys.readouterr().out
    assert out.count('SETUP FAILURE') == 6 and 'is the file the run was trained on' in out


def test_a_trial_knows_its_rung():
    assert Trial('reach', 3, 40, 25).rung == 'reach' and Rung('x', 'reach', 25, 50).budget == 50
