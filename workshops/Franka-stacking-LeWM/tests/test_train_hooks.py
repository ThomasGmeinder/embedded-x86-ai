"""The training callbacks: progress lines at the right steps, and a stop when a loss is missing or not finite.

A small model is trained by a real Lightning trainer on the processor, with manual
optimisation and a step that returns a dictionary, as stable_pretraining's module does.
"""

import lightning as pl
import pytest
import torch
from omegaconf import OmegaConf

from franka_lewm import train_hooks

BATCH, TRAIN_BATCHES, VALIDATION_BATCHES, EPOCHS = 4, 7, 2, 2


class Toy(pl.LightningModule):
    def __init__(self, not_finite_at_step=None, leave_out=None, validation_not_finite=False):
        super().__init__()
        self.automatic_optimization = False
        self.layer = torch.nn.Linear(3, 1)
        self.not_finite_at_step = not_finite_at_step
        self.leave_out = leave_out
        self.validation_not_finite = validation_not_finite
        self.training_steps = 0

    def _losses(self, batch):
        loss = self.layer(batch[0]).pow(2).mean()
        return {'loss': loss, 'pred_loss': 0.5 * loss, 'sigreg_loss': 2.0 * loss, 'emb': batch[0]}

    def training_step(self, batch, batch_idx):
        output = self._losses(batch)
        optimizer = self.optimizers()
        optimizer.zero_grad()
        self.manual_backward(output['loss'])
        optimizer.step()
        self.training_steps += 1
        if self.training_steps == self.not_finite_at_step:
            output['pred_loss'] = output['pred_loss'] * float('nan')
        if self.leave_out:
            del output[self.leave_out]
        return output

    def validation_step(self, batch, batch_idx):
        output = self._losses(batch)
        if self.validation_not_finite and not self.trainer.sanity_checking:
            output['loss'] = output['loss'] * float('inf')
        return output

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.01)


def _loader(batches):
    torch.manual_seed(0)
    data = torch.utils.data.TensorDataset(torch.randn(batches * BATCH, 3))
    return torch.utils.data.DataLoader(data, batch_size=BATCH)


def _fit(model, every=3):
    train = _loader(TRAIN_BATCHES)
    cfg = OmegaConf.create({'trainer': {'max_epochs': EPOCHS}, 'loader': {'batch_size': BATCH}, 'progress_every': every})
    trainer = pl.Trainer(max_epochs=EPOCHS, accelerator='cpu', logger=False, enable_checkpointing=False,
                         enable_progress_bar=False, enable_model_summary=False, num_sanity_val_steps=1,
                         callbacks=train_hooks.training_callbacks(cfg, steps_per_epoch=len(train)))
    trainer.fit(model, train, _loader(VALIDATION_BATCHES))


def _progress_lines(capsys):
    return [line for line in capsys.readouterr().out.splitlines() if line.startswith('[progress]')]


def test_a_run_prints_a_line_every_few_steps_at_each_epoch_end_and_for_validation(capsys):
    _fit(Toy())
    lines = _progress_lines(capsys)
    counted = [line for line in lines if line.startswith('[progress] training step ')]
    # every 3 steps, and at the last step of each epoch of 7 steps
    assert [line.split(' | ')[0] for line in counted] == [
        f'[progress] training step {done} of 14' for done in (3, 6, 7, 10, 13, 14)]
    assert all('clips per second' in line and 'loss ' in line and 'SIGReg ' in line for line in counted)
    assert 'epoch 1 of 2, step 3 of 7; mean of the last 3 steps' in counted[0]
    assert 'epoch 1 of 2, step 7 of 7; mean of the last 1 steps' in counted[2]
    assert 'epoch 2 of 2, step 7 of 7' in counted[5]
    assert all('projected end' in line for line in counted[:-1]) and 'projected end' not in counted[-1]
    other = [line for line in lines if not line.startswith('[progress] training step ')]
    assert other[0] == '[progress] validation before the training starts (a check that it runs)'
    assert other[1].startswith('[progress] validation ended: mean over 1 batches: loss ')
    assert other[2] == '[progress] training starts: 2 epochs of 7 steps of 4 clips, a line every 3 steps'
    assert other[3] == '[progress] validation after epoch 1 starts'
    assert other[4].startswith('[progress] validation ended: mean over 2 batches: loss ')
    assert other[5].startswith('[progress] epoch 1 of 2 ended: mean over its 7 training steps: loss ')
    assert other[-1] == '[progress] training ended'


def test_a_loss_that_is_not_finite_stops_the_run_at_that_step(capsys):
    model = Toy(not_finite_at_step=5)
    with pytest.raises(train_hooks.NonFiniteLoss, match=r"training, epoch 1, step 5 of 7: \['pred_loss'\] not finite"):
        _fit(model)
    assert model.training_steps == 5, 'no step after the one with the loss that is not finite'
    assert not any('training ended' in line for line in _progress_lines(capsys))


def test_a_validation_loss_that_is_not_finite_stops_the_run():
    with pytest.raises(train_hooks.NonFiniteLoss, match='validation, batch 1'):
        _fit(Toy(validation_not_finite=True))


@pytest.mark.parametrize('name', train_hooks.LOSSES)
def test_a_step_that_does_not_return_a_loss_stops_the_run(name):
    with pytest.raises(RuntimeError, match=f"returned no \\['{name}'\\]"):
        _fit(Toy(leave_out=name))


def test_losses_are_read_as_numbers_and_only_from_a_dictionary():
    losses = train_hooks.read_losses({name: torch.tensor(1.5, requires_grad=True) for name in train_hooks.LOSSES}, 'here')
    assert losses == {'loss': 1.5, 'pred_loss': 1.5, 'sigreg_loss': 1.5}
    with pytest.raises(RuntimeError, match='here: the step returned Tensor'):
        train_hooks.read_losses(torch.tensor(1.0), 'here')
    train_hooks.check_finite(losses, 'here')
    with pytest.raises(train_hooks.NonFiniteLoss):
        train_hooks.check_finite({**losses, 'sigreg_loss': float('-inf')}, 'here')


def test_the_interval_comes_from_the_configuration_and_is_50_without_it():
    cfg = OmegaConf.create({'trainer': {'max_epochs': 3}, 'loader': {'batch_size': 128}})
    (callback,) = train_hooks.training_callbacks(cfg, steps_per_epoch=1383)
    assert (callback.every, callback.max_epochs, callback.steps_per_epoch, callback.batch_size) == (50, 3, 1383, 128)
    cfg.progress_every = 10
    assert train_hooks.training_callbacks(cfg, steps_per_epoch=39)[0].every == 10
    cfg.progress_every = 0
    with pytest.raises(ValueError):
        train_hooks.training_callbacks(cfg, steps_per_epoch=39)
