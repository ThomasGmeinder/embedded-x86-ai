"""The four held-out checks of a trained model: their arithmetic, their pass rules, and one run from end to end."""

import json
import math

import numpy as np
import pytest
import torch

from franka_lewm import model_checks, trained


def test_the_lower_end_of_a_measured_share():
    assert model_checks.wilson_lower(0, 0) == 0.0
    assert model_checks.wilson_lower(50, 100) == pytest.approx(0.4038, abs=1e-3)
    assert model_checks.wilson_lower(100, 100) == pytest.approx(100 / (100 + 1.96 ** 2), abs=1e-6)
    assert model_checks.wilson_lower(0, 100) == pytest.approx(0.0, abs=1e-12)
    assert model_checks.wilson_lower(60, 100) < 0.6 < model_checks.wilson_lower(600, 1000) + 0.04


def test_clips_are_drawn_evenly_over_every_episodes_starts():
    clips = [(0, start) for start in range(10)] + [(1, start) for start in range(3)]
    chosen = model_checks.chosen_clips(clips, 4)
    assert chosen == [(0, 0), (10, 1), (3, 0), (11, 1), (6, 0), (12, 1), (9, 0)]
    assert model_checks.chosen_clips(clips, 1) == [(0, 0), (10, 1)]


def test_a_straight_line_fit_reads_positions_that_are_in_the_embedding_and_not_others():
    rng = np.random.default_rng(0)
    embeddings = rng.normal(size=(300, 8))
    fit, test = np.arange(300) < 200, np.arange(300) >= 200
    readable = 0.1 * embeddings[:, :3] + 0.5
    found = model_checks.fit_positions(embeddings, readable, fit, test)
    assert found['explained'] == pytest.approx(1.0, abs=1e-6) and found['mean_error_cm'] < 1e-6
    assert found['fit_pictures'] == 200 and found['test_pictures'] == 100
    unrelated = rng.normal(size=(300, 3)) * 0.1
    lost = model_checks.fit_positions(embeddings, unrelated, fit, test)
    assert lost['explained'] < 0.1
    assert lost['mean_error_cm'] > 0.9 * lost['mean_error_of_the_mean_position_cm']


def _figures(one_model=0.5, wins=80, median_rank=10.0, explained=0.9):
    clips = 100
    position = {'explained': explained, 'mean_error_cm': 1.0, 'mean_error_of_the_mean_position_cm': 8.0}
    return {
        'clips': clips,
        'one_step': {'3': {'model': one_model, 'no_change': 1.0}},
        'rollout': {'5': {'clips_where_true_is_closer': wins, 'share_lower_end': model_checks.wilson_lower(wins, clips),
                          'true_actions': 0.5, 'other_actions': 0.8}},
        'rank': {'median_rank': median_rank, 'cases_in_the_elite': 70, 'cases': clips, 'share': 0.7, 'share_by_chance': 0.1},
        'positions': {'fitted_on': 'small_train.h5', 'fit_episodes': 3, 'test_episodes': 6,
                      'hand': dict(position), 'red cube': dict(position), 'green cube': dict(position)},
    }


def test_what_counts_as_passed():
    def passed(**changes):
        return {check['check']: check['passed'] for check in model_checks.verdicts(_figures(**changes), history=3)}

    assert passed() == {'one step': True, 'rollout': True, 'rank': True, 'positions': True}
    assert passed(one_model=1.2) == {'one step': False, 'rollout': True, 'rank': True, 'positions': True}
    # 55 of 100 is more than half, but the lower end of its range is not
    assert passed(wins=55) == {'one step': True, 'rollout': False, 'rank': True, 'positions': True}
    assert passed(median_rank=31.0)['rank'] is False and passed(median_rank=30.0)['rank'] is True
    assert passed(explained=0.4)['positions'] is False
    for check in model_checks.verdicts(_figures(), history=3):
        assert check['rule'] and check['measured']


def test_one_predicted_step_is_the_one_the_training_compares_with_the_next_picture(untrained_run):
    """`predict` hands pictures and actions to the model's rollout in the order the training's loss uses."""
    import stable_worldmodel as swm

    run = trained.find_run(untrained_run.run, 1)
    model = trained.load_model(run)
    # A freshly made LeWM does not let the actions through to its prediction (measured 2026-12-05: at the start
    # the action encoder gets a gradient of exactly 0). The weights are shaken here so that an action block in
    # the wrong place would change the prediction.
    torch.manual_seed(1)
    with torch.no_grad():
        for weight in model.parameters():
            weight.add_(0.05 * torch.randn_like(weight))
    transform, _ = trained.action_normalizer(run.train_dataset)
    dataset = swm.data.load_dataset(str(untrained_run.heldout), frameskip=run.frameskip, num_steps=run.history + 1,
                                    keys_to_load=['pixels', 'action'], keys_to_cache=['action'],
                                    transform=trained.clip_transform(transform))
    clips = [dataset[index] for index in (0, 40)]
    pixels = torch.stack([clip['pixels'] for clip in clips]).to('cuda')
    actions = torch.stack([clip['action'] for clip in clips]).to('cuda')
    with torch.no_grad():
        encoded = model.encode({'pixels': pixels, 'action': actions})
        # scripts/train/lewm.py, lejepa_forward: predict(emb[:, :3], act_emb[:, :3]) is compared with emb[:, 1:]
        as_in_training = model.predict(encoded['emb'][:, :run.history], encoded['act_emb'][:, :run.history])[:, -1]
    through_rollout = model_checks.predict(model, pixels, encoded['emb'], actions, run.history,
                                           actions[:, None, run.history - 1:run.history])[:, 0, -1]
    assert torch.allclose(through_rollout, as_in_training, atol=1e-4)
    other_action = model_checks.predict(model, pixels, encoded['emb'], actions, run.history,
                                        -actions[:, None, run.history - 1:run.history])[:, 0, -1]
    assert not torch.allclose(other_action, as_in_training, atol=1e-4), 'with shaken weights the last action matters'
    other_history = actions.clone()
    other_history[:, 0] = -other_history[:, 0]
    earlier = model_checks.predict(model, pixels, encoded['emb'], other_history, run.history,
                                   actions[:, None, run.history - 1:run.history])[:, 0, -1]
    assert not torch.allclose(earlier, as_in_training, atol=1e-4), 'and so does the first action of the context'


def test_the_four_checks_run_on_a_saved_model_and_write_their_report(untrained_run, tmp_path):
    lines = []
    result = model_checks.run(untrained_run.run, 1, str(untrained_run.heldout), tmp_path, starts_per_episode=2,
                              report=lines.append)
    assert json.loads((tmp_path / 'model_checks.json').read_text())['figures'] == result['figures']
    figures = result['figures']
    assert figures['clips'] == 12 and figures['episodes'] == 6
    assert sorted(figures['one_step']) == ['1', '2', '3']
    assert sorted(figures['rollout'], key=int) == [str(step) for step in range(1, 11)]
    for entry in list(figures['one_step'].values()) + list(figures['rollout'].values()):
        assert all(math.isfinite(value) for value in entry.values())
    assert figures['rank']['cases'] == 12 and 1 <= figures['rank']['median_rank'] <= model_checks.SAMPLES
    assert figures['positions']['fit_episodes'] == 4 and figures['positions']['test_episodes'] == 2
    assert figures['positions']['hand']['test_pictures'] == 2 * 2 * 13, '2 episodes, 2 clips each, 13 pictures per clip'
    assert [check['check'] for check in result['checks']] == ['one step', 'rollout', 'rank', 'positions']
    assert result['passed'] == all(check['passed'] for check in result['checks'])
    assert any('one step' in line and 'Rule:' in line for line in lines)


def test_the_positions_fit_can_be_made_on_the_episodes_of_another_dataset(untrained_run, tmp_path):
    """With `fit_on` the fit uses pictures of every episode of that file, and every held-out picture is measured."""
    lines = []
    result = model_checks.run(untrained_run.run, 1, str(untrained_run.heldout), tmp_path, starts_per_episode=2,
                              report=lines.append, fit_on=str(untrained_run.train), fit_starts_per_episode=2)
    positions = result['figures']['positions']
    assert positions['fitted_on'] == 'small_train.h5'
    assert positions['fit_episodes'] == 3 and positions['test_episodes'] == 6
    for name in ('hand', 'red cube', 'green cube'):
        assert positions[name]['fit_pictures'] == 3 * 2 * 13, '3 episodes, 2 clips each, 13 pictures per clip'
        assert positions[name]['test_pictures'] == 6 * 2 * 13, 'all 6 held-out episodes are measured'
        assert math.isfinite(positions[name]['explained'])
    assert any('fitted on 3 episodes of small_train.h5, measured on 6 held-out episodes' in line for line in lines)
    # the three other checks do not depend on where the positions fit is made
    without = model_checks.run(untrained_run.run, 1, str(untrained_run.heldout), tmp_path, starts_per_episode=2,
                               report=lambda line: None)
    for check in ('one_step', 'rollout', 'rank'):
        assert without['figures'][check] == result['figures'][check]
    assert without['figures']['positions']['fitted_on'] == 'the held-out episodes that are not measured'


def test_the_command_line_refuses_what_it_cannot_check(untrained_run, capsys):
    assert model_checks.main(['--run', 'no_such_run', '--epoch', '1', '--heldout', 'small_heldout']) == 3
    assert model_checks.main(['--run', 'untrained', '--epoch', '1', '--heldout', 'no_such_file']) == 3
    assert model_checks.main(['--run', 'untrained', '--epoch', '1', '--heldout', 'small_train']) == 3
    out = capsys.readouterr().out
    assert out.count('SETUP FAILURE') == 3 and 'is the file the run was trained on' in out
    asked = ['--run', 'untrained', '--epoch', '1', '--heldout', 'small_heldout', '--fit-on']
    assert model_checks.main(asked + ['no_such_file']) == 3
    assert model_checks.main(asked + ['small_heldout']) == 3
    out = capsys.readouterr().out
    assert out.count('SETUP FAILURE') == 2 and 'is the held-out file' in out
