"""A trained LeWM and the two preprocessing steps it was trained with, for the checks and the planner.

Nothing here is a second definition of what the training does:
  the settings   the run's own config.yaml, which the training script writes next to the
                 weights (frameskip, number of context pictures, the training file);
  the model      stable-worldmodel's `load_pretrained` builds it from the run's config.json
                 and loads the weights the training script saved;
  the actions    stable-worldmodel's `column_normalizer`, fitted on the action column of
                 the TRAINING file, which is what scripts/train/lewm.py does at lines
                 113 to 118 (the training script does not save the fitted figures);
  the pictures   the training script's own `get_img_preprocessor`.

The loaded model has PyTorch's stock LayerNorm. That is right for what happens here:
the fault of this graphics processor is in the gradients of LayerNorm's weight and bias,
and nothing here computes gradients (franka_lewm/layernorm.py).

A dataset is named here the way stable-worldmodel resolves names: a file name under
STABLEWM_HOME/datasets (`franka_train.h5`) or a full path.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from franka_lewm.train_gates import load_train_script

IMAGE_SIZE = 224
EVAL_SCRIPT = '/opt/stable-worldmodel/scripts/plan/eval_wm.py'


@dataclass(frozen=True)
class Run:
    """A finished training run: where its weights are and what it was trained with."""

    name: str
    epoch: int
    weights: str  # as `load_pretrained` takes it: <run name>/weights_epoch_<n>.pt
    train_dataset: str
    frameskip: int
    history: int  # context pictures
    action_dim: int = 4


def checkpoints_dir() -> Path:
    from stable_worldmodel.data.utils import get_cache_dir

    return Path(get_cache_dir(None, sub_folder='checkpoints'))


def find_run(name: str, epoch: int) -> Run:
    """Read a run's settings from the config.yaml the training script wrote; fails when the weights are missing."""
    from omegaconf import OmegaConf

    folder = checkpoints_dir() / name
    weights = folder / f'weights_epoch_{epoch}.pt'
    for file in (folder / 'config.yaml', folder / 'config.json', weights):
        if not file.exists():
            raise FileNotFoundError(f'run {name!r}, epoch {epoch}: {file} does not exist')
    cfg = OmegaConf.load(folder / 'config.yaml')
    return Run(name=name, epoch=int(epoch), weights=f'{name}/{weights.name}',
               train_dataset=str(cfg.data.dataset.name), frameskip=int(cfg.data.dataset.frameskip),
               history=int(cfg.wm.history_size))


def load_model(run: Run, device: str = 'cuda'):
    import stable_worldmodel as swm

    model = swm.wm.utils.load_pretrained(run.weights)
    model = model.to(device).eval()
    model.requires_grad_(False)
    return model


def action_normalizer(train_dataset: str):
    """The training's transform of the action column, and the scaler inside it.

    Returns (transform, scaler): `transform` works on a sample dictionary, as in the
    training; `scaler` has `transform` and `inverse_transform` for plain arrays, which
    is what stable-worldmodel's policies take as `process['action']`.
    """
    import stable_worldmodel as swm
    from stable_worldmodel.data import column_normalizer

    dataset = swm.data.load_dataset(train_dataset, keys_to_load=['action'], keys_to_cache=['action'])
    transform = column_normalizer(dataset, 'action', 'action')
    scaler = transform.lambd  # torchvision's Lambda keeps the callable it wraps under this name
    if not (hasattr(scaler, 'transform') and hasattr(scaler, 'inverse_transform') and scaler.mean is not None):
        raise RuntimeError(f'the action transform of {train_dataset} holds no fitted scaler: {scaler!r}')
    return transform, scaler


def clip_transform(action_transform):
    """What the training applies to every clip: the pictures' preprocessing, then the actions' scaling."""
    import stable_pretraining as spt

    pictures = load_train_script().get_img_preprocessor(source='pixels', target='pixels', img_size=IMAGE_SIZE)
    return spt.data.transforms.Compose(pictures, action_transform)


def picture_transform():
    """The preprocessing of one picture for a policy: the one of stable-worldmodel's own evaluation script.

    `img_transform` of scripts/plan/eval_wm.py (lines 20 to 29), which stable-worldmodel's
    policies apply to the keys `pixels` and `goal`. tests/test_trained.py checks that it
    gives the same numbers as the training's preprocessing.
    """
    from omegaconf import OmegaConf

    return load_train_script(EVAL_SCRIPT).img_transform(OmegaConf.create({'eval': {'img_size': IMAGE_SIZE}}), torch.float32)
