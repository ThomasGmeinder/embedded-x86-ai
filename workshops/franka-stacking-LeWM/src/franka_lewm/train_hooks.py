"""The workshop's additions to a training run of stable-worldmodel's own script.

docker/patch_lewm_train.py inserts one call of `training_callbacks` into
scripts/train/lewm.py. The callback it returns does two things:

1. Progress lines (franka_lewm.progress): one per `progress_every` training steps
   (50 unless the run's configuration says otherwise, e.g. `+progress_every=10`), one
   at the end of every epoch, and lines for the validation that follows each epoch.
   The watcher on the computer stops a run whose next line is overdue.
2. A stop when a loss is not a finite number. The losses are read from what the
   training step itself returns (stable_pretraining/module.py:457-603 returns the
   dictionary of the script's `lejepa_forward`: 'loss', 'pred_loss', 'sigreg_loss').
   When that dictionary does not hold them, the run fails; it never goes on unchecked.
"""

from __future__ import annotations

import math
import time

from lightning.pytorch.callbacks import Callback

from franka_lewm.progress import Progress, stage

LOSSES = ('loss', 'pred_loss', 'sigreg_loss')
PROGRESS_EVERY = 50


class NonFiniteLoss(RuntimeError):
    """A loss of a training or validation step is not a finite number."""


def read_losses(outputs, where: str) -> dict:
    """The losses of one step as plain numbers; fails when the step did not return them."""
    if not isinstance(outputs, dict):
        raise RuntimeError(f'{where}: the step returned {type(outputs).__name__}, not a dictionary with {LOSSES}')
    missing = [name for name in LOSSES if name not in outputs]
    if missing:
        raise RuntimeError(f'{where}: the step returned no {missing}; it returned {sorted(map(str, outputs))}. '
                           'The loss cannot be checked, so the run stops.')
    return {name: float(outputs[name].detach()) for name in LOSSES}


def check_finite(losses: dict, where: str) -> None:
    bad = [name for name, value in losses.items() if not math.isfinite(value)]
    if bad:
        raise NonFiniteLoss(f'{where}: {bad} not finite; the losses are {losses}. The run stops; the weights '
                            'saved at the end of earlier epochs are untouched.')


def _text(losses: dict) -> str:
    return f'loss {losses["loss"]:.4f}, prediction {losses["pred_loss"]:.4f}, SIGReg {losses["sigreg_loss"]:.3f}'


class _Mean:
    """The mean of the losses of some steps."""

    def __init__(self):
        self.sums = dict.fromkeys(LOSSES, 0.0)
        self.steps = 0

    def add(self, losses: dict) -> None:
        for name in LOSSES:
            self.sums[name] += losses[name]
        self.steps += 1

    def mean(self) -> dict:
        return {name: self.sums[name] / max(self.steps, 1) for name in LOSSES}


class TrainingProgress(Callback):
    """Progress lines and the stop on a loss that is not finite."""

    def __init__(self, max_epochs: int, steps_per_epoch: int, every: int = PROGRESS_EVERY, batch_size: int = 0):
        super().__init__()
        if every < 1:
            raise ValueError(f'progress_every must be at least 1, got {every}')
        self.max_epochs = max_epochs
        self.steps_per_epoch = steps_per_epoch
        self.every = every
        self.batch_size = batch_size
        self.progress = None
        self._window = _Mean()
        self._epoch = _Mean()
        self._validation = _Mean()
        self._window_start_s = 0.0

    # ---- training ------------------------------------------------------------------

    def on_train_start(self, trainer, pl_module) -> None:
        self.progress = Progress(self.max_epochs * self.steps_per_epoch, 'training step')
        stage(f'training starts: {self.max_epochs} epochs of {self.steps_per_epoch} steps of {self.batch_size} clips, '
              f'a line every {self.every} steps')

    def on_train_epoch_start(self, trainer, pl_module) -> None:
        self._window, self._epoch = _Mean(), _Mean()
        self._window_start_s = time.time()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        epoch = trainer.current_epoch + 1
        where = f'training, epoch {epoch}, step {batch_idx + 1} of {self.steps_per_epoch}'
        losses = read_losses(outputs, where)
        check_finite(losses, where)
        self._window.add(losses)
        self._epoch.add(losses)
        if self._window.steps < self.every and batch_idx + 1 < self.steps_per_epoch:
            return
        seconds = max(time.time() - self._window_start_s, 1e-9)
        steps = self._window.steps
        self.progress.done(
            f'epoch {epoch} of {self.max_epochs}, step {batch_idx + 1} of {self.steps_per_epoch}; mean of the last '
            f'{steps} steps: {_text(self._window.mean())}; {seconds / steps:.2f} s per step, '
            f'{steps * self.batch_size / seconds:.0f} clips per second', units=steps)
        self._window = _Mean()
        self._window_start_s = time.time()

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        stage(f'epoch {trainer.current_epoch + 1} of {self.max_epochs} ended: mean over its {self._epoch.steps} '
              f'training steps: {_text(self._epoch.mean())}')

    def on_train_end(self, trainer, pl_module) -> None:
        stage('training ended')

    # ---- validation ----------------------------------------------------------------

    def on_validation_epoch_start(self, trainer, pl_module) -> None:
        self._validation = _Mean()
        stage('validation before the training starts (a check that it runs)' if trainer.sanity_checking
              else f'validation after epoch {trainer.current_epoch + 1} starts')

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0) -> None:
        where = f'validation, batch {batch_idx + 1}'
        losses = read_losses(outputs, where)
        check_finite(losses, where)
        self._validation.add(losses)
        if self._validation.steps % self.every == 0:
            stage(f'validation batch {self._validation.steps}')

    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        stage(f'validation ended: mean over {self._validation.steps} batches: {_text(self._validation.mean())}')
        self._window_start_s = time.time()


def training_callbacks(cfg, steps_per_epoch: int) -> list:
    """The callbacks the patched training script adds to its trainer."""
    return [TrainingProgress(
        max_epochs=int(cfg.trainer.max_epochs), steps_per_epoch=int(steps_per_epoch),
        every=int(cfg.get('progress_every', PROGRESS_EVERY)), batch_size=int(cfg.loader.batch_size))]
