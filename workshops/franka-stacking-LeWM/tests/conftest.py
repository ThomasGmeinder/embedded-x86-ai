"""Shared by the tests of what uses a trained model: small recordings and a run folder as the training leaves one.

The model in it is NOT trained (a freshly made LeWM). The tests that use it check that
the code runs and that its pieces fit together, not how good a model is.
"""

from types import SimpleNamespace

import pytest

SEARCH_PATH = 'hydra.searchpath=[file:///workshop/config]'
RUN = 'untrained'


@pytest.fixture(scope='session')
def _run_files(tmp_path_factory):
    import hydra
    import torch
    from omegaconf import OmegaConf
    from stable_worldmodel.wm.utils import save_pretrained

    from franka_lewm import collect, train_gates, trained

    home = tmp_path_factory.mktemp('stablewm_home')
    patch = pytest.MonkeyPatch()
    patch.setenv('STABLEWM_HOME', str(home))
    try:
        train, heldout = collect.dataset_path('small_train'), collect.dataset_path('small_heldout')
        collect.collect(train, 3, first_seed=300, steps=80, report=lambda line: None)
        # play only, so that six episodes hold starts for every rung of the planner evaluation
        collect.collect(heldout, 6, first_seed=400, steps=300, shares={'play': 1.0}, report=lambda line: None)
        cfg = train_gates.compose_training_config([SEARCH_PATH, 'data=franka_stack', 'data.dataset.name=small_train.h5',
                                                   f'output_model_name={RUN}', f'subdir={RUN}'])
        cfg.model.action_encoder.input_dim = cfg.data.dataset.frameskip * 4  # what the training script sets
        torch.manual_seed(0)
        model = hydra.utils.instantiate(cfg.model)
        # the two things the training script leaves in a run's folder: weights with config.json, and config.yaml
        save_pretrained(model, run_name=RUN, config=cfg.model, filename='weights_epoch_1.pt')
        OmegaConf.save(cfg, trained.checkpoints_dir() / RUN / 'config.yaml')
    finally:
        patch.undo()
    return SimpleNamespace(home=home, run=RUN, epoch=1, train=train, heldout=heldout)


@pytest.fixture
def untrained_run(_run_files, monkeypatch):
    """STABLEWM_HOME points at a folder with `small_train`, `small_heldout` and the run `untrained`, for this test."""
    monkeypatch.setenv('STABLEWM_HOME', str(_run_files.home))
    return _run_files
