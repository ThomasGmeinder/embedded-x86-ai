"""A trained run is read the way the training wrote it, and its preprocessing is the training's."""

import h5py
import numpy as np
import pytest
import torch
from torchvision import tv_tensors

from franka_lewm import train_gates, trained


def test_a_run_is_found_from_what_the_training_script_leaves(untrained_run):
    run = trained.find_run(untrained_run.run, 1)
    assert run == trained.Run(name='untrained', epoch=1, weights='untrained/weights_epoch_1.pt',
                              train_dataset='small_train.h5', frameskip=5, history=3)
    with pytest.raises(FileNotFoundError, match='weights_epoch_2.pt'):
        trained.find_run('untrained', 2)
    with pytest.raises(FileNotFoundError, match='config.yaml'):
        trained.find_run('no_such_run', 1)


def test_the_action_scaler_is_fitted_on_the_training_files_action_column(untrained_run):
    transform, scaler = trained.action_normalizer('small_train.h5')
    with h5py.File(untrained_run.train) as f:
        actions = f['action'][:]
    mean, std = actions.mean(axis=0, keepdims=True), actions.std(axis=0, keepdims=True)
    assert scaler.mean.shape == (1, 4), 'one figure per number of a control step, not per block of five'
    assert np.allclose(scaler.mean, mean, atol=1e-6) and np.allclose(scaler.std, std, atol=1e-6)
    assert (std > 0.01).all(), 'every number of the action has spread in the small file'

    scaled = transform({'action': torch.from_numpy(actions[:20])})['action']
    assert torch.allclose(scaled, torch.from_numpy((actions[:20] - mean) / std).float(), atol=1e-5)
    assert np.allclose(scaler.inverse_transform(scaler.transform(actions[:20])), actions[:20], atol=1e-6)


def test_a_policys_picture_preprocessing_gives_the_trainings_numbers(untrained_run):
    with h5py.File(untrained_run.train) as f:
        pictures = torch.from_numpy(f['pixels'][:4]).permute(0, 3, 1, 2)  # as the dataset reader hands them on
    in_training = train_gates.load_train_script().get_img_preprocessor(source='pixels', target='pixels', img_size=224)
    expected = in_training({'pixels': pictures.clone()})['pixels']
    assert expected.shape == (4, 3, 224, 224) and expected.dtype == torch.float32
    for_a_policy = trained.picture_transform()
    for k in range(4):
        assert torch.allclose(for_a_policy(tv_tensors.Image(pictures[k])), expected[k], atol=1e-5)


def test_the_model_is_loaded_for_inference_and_a_clip_comes_prepared_as_in_the_training(untrained_run):
    import stable_worldmodel as swm

    run = trained.find_run(untrained_run.run, 1)
    model = trained.load_model(run)
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    assert next(model.parameters()).device.type == 'cuda'
    transform, _ = trained.action_normalizer(run.train_dataset)
    dataset = swm.data.load_dataset(run.train_dataset, frameskip=run.frameskip, num_steps=run.history + 1,
                                    keys_to_load=['pixels', 'action'], keys_to_cache=['action'],
                                    transform=trained.clip_transform(transform))
    clip = dataset[0]
    assert clip['pixels'].shape == (4, 3, 224, 224) and clip['pixels'].dtype == torch.float32
    assert clip['action'].shape == (4, 20), 'four model steps, each with the five control steps that follow its picture'
    embedded = model.encode({'pixels': clip['pixels'][None].to('cuda')})['emb']
    assert embedded.shape == (1, 4, 192) and bool(torch.isfinite(embedded).all())
