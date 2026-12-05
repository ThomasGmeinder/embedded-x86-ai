"""The collector: file layout, loading through stable-worldmodel, repeatability, refusal to overwrite."""

import json

import h5py
import numpy as np
import pytest

from franka_lewm import collect, expert
from franka_lewm.env import FrankaStackEnv

EPISODES, STEPS = 3, 40


@pytest.fixture(scope='module')
def recorded(tmp_path_factory):
    path = tmp_path_factory.mktemp('data') / 'three_episodes.h5'
    lines = []
    measured = collect.collect(path, EPISODES, first_seed=40, steps=STEPS, report=lines.append)
    return path, measured, lines


def test_the_file_has_every_column_with_one_row_per_step(recorded):
    path, measured, lines = recorded
    with h5py.File(path, 'r') as f:
        assert set(f.keys()) == set(collect.COLUMNS) | {'ep_len', 'ep_offset'}
        assert list(f['ep_len'][:]) == [STEPS] * EPISODES
        assert list(f['ep_offset'][:]) == [0, STEPS, 2 * STEPS]
        rows = EPISODES * STEPS
        assert f['pixels'].shape == (rows, 224, 224, 3) and f['pixels'].dtype == np.uint8
        assert f['action'].shape == (rows, 4) and f['action'].dtype == np.float32
        assert f['proprio'].shape == (rows, 4)
        assert f['cube_pos'].shape == (rows, 6)
        assert f['state'].shape[0] == rows and f['state'].dtype == np.float64
        for column in ('stacked', 'behaviour', 'task', 'phase', 'noise', 'episode_seed'):
            assert f[column].shape == (rows,)
        assert list(f['episode_seed'][::STEPS]) == [40, 41, 42]
        settings = json.loads(f.attrs['franka_lewm'])
    assert settings['episodes'] == EPISODES and settings['steps_per_episode'] == STEPS
    assert settings['shares'] == expert.BEHAVIOUR_SHARES
    assert sum(settings['episodes_per_behaviour'].values()) == EPISODES
    assert measured['steps'] == EPISODES * STEPS and measured['simulate_ms_per_step'] > 0
    assert len(lines) == 1 and 'measured' in lines[0]


def test_the_file_loads_through_the_library_as_training_clips(recorded):
    import stable_worldmodel as swm

    path, _, _ = recorded
    dataset = swm.data.load_dataset(str(path), frameskip=5, num_steps=4, keys_to_load=['pixels', 'action'],
                                    keys_to_cache=['action'])
    assert len(dataset) == EPISODES * (STEPS - 20 + 1)
    clip = dataset[0]
    assert tuple(clip['pixels'].shape) == (4, 3, 224, 224)
    assert tuple(clip['action'].shape) == (4, 20)
    assert dataset.get_dim('action') == 4
    with h5py.File(path, 'r') as f:
        # the clip's pictures are rows 0, 5, 10, 15 and its first action block is the actions of rows 0 to 4
        assert np.array_equal(clip['pixels'][1].permute(1, 2, 0).numpy(), f['pixels'][5])
        assert np.array_equal(clip['action'][0].numpy(), f['action'][0:5].reshape(-1))


def test_the_same_seed_records_the_same_episode():
    env = FrankaStackEnv()
    try:
        a = collect.record_episode(env, 77, 'near miss', steps=30)
        b = collect.record_episode(env, 77, 'near miss', steps=30)
    finally:
        env.close()
    for column in collect.COLUMNS:
        assert np.array_equal(np.array(a[column]), np.array(b[column])), column


def test_an_existing_file_is_not_replaced_without_the_word(recorded, capsys):
    path, _, _ = recorded
    with pytest.raises(FileExistsError):
        collect.collect(path, 1, first_seed=1, steps=5)
    with h5py.File(path, 'r') as f:
        assert f['pixels'].shape[0] == EPISODES * STEPS, 'the refused call left the file as it was'


def test_shares_are_read_from_text():
    assert collect.parse_shares('play=0.5, near miss=0.2,wander=0.3') == {'play': 0.5, 'near miss': 0.2, 'wander': 0.3}
