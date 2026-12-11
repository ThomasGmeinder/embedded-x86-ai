"""The launch gates of a training run. They run in the workshop image, on the graphics processor."""

import pytest
import torch

from franka_lewm import collect, dataset_checks, layernorm, train_gates

SEARCH_PATH = 'hydra.searchpath=[file:///workshop/config]'


# ---- gate 1: the dataset's record ------------------------------------------------------

def _record(path, passed=True):
    report = {'passed': passed, 'checked_at': '2026-12-05 15:00:00', 'run': 'a-run',
              'gates': [{'gate': gate, 'passed': passed or gate != 'actions'} for gate in dataset_checks.GATES]}
    return dataset_checks.write_record(path, report)


def test_the_dataset_gate_passes_only_with_a_record_of_passed_checks_of_the_file_as_it_is(tmp_path, monkeypatch):
    monkeypatch.setattr(collect, 'dataset_path', lambda name: tmp_path / f'{name}.h5')
    assert 'does not exist' in train_gates.dataset_gate('some_set')[0]
    file = tmp_path / 'some_set.h5'
    file.write_bytes(b'not a real dataset; the gate reads the record only')
    assert 'no record of its checks' in train_gates.dataset_gate('some_set')[0]
    _record(file, passed=False)
    assert "did not pass its checks" in train_gates.dataset_gate('some_set')[0]
    _record(file)
    assert train_gates.dataset_gate('some_set') == []
    file.write_bytes(b'changed after the checks')
    assert 'was changed after its checks' in train_gates.dataset_gate('some_set')[0]


def test_the_command_line_gives_the_gates_result_as_exit_status(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(collect, 'dataset_path', lambda name: tmp_path / f'{name}.h5')
    assert train_gates.main(['dataset']) == 3, 'no dataset name: the gate cannot be run'
    assert train_gates.main(['dataset', '--name', 'missing']) == 1
    assert 'NOT PASSED' in capsys.readouterr().out
    file = tmp_path / 'there.h5'
    file.write_bytes(b'x')
    _record(file)
    assert train_gates.main(['dataset', '--name', 'there']) == 0
    assert '[gate dataset] PASSED' in capsys.readouterr().out


# ---- gate 2: LayerNorm -----------------------------------------------------------------

def test_the_layernorm_gate_passes_on_this_graphics_processor():
    assert train_gates.layernorm_gate() == []


def test_the_layernorm_gate_stops_when_the_stock_module_is_right_or_the_replacement_wrong(monkeypatch):
    right = {'output': 1e-7, 'weight_gradient': 1e-7, 'bias_gradient': 1e-7, 'input_gradient': 1e-7, 'wrong': False, 'rows': 8224}

    monkeypatch.setattr(train_gates, 'layernorm_gradient_report', lambda make, **kwargs: dict(right))
    problems = train_gates.layernorm_gate()
    assert len(problems) == 1 and 'no longer needed' in problems[0]

    def replacement_wrong(make, **kwargs):
        if make is torch.nn.LayerNorm:
            return {**right, 'weight_gradient': 0.7, 'wrong': True}
        return {**right, 'bias_gradient': 0.5}

    monkeypatch.setattr(train_gates, 'layernorm_gradient_report', replacement_wrong)
    problems = train_gates.layernorm_gate()
    assert len(problems) == 4 and all('the replacement differs' in problem for problem in problems)


# ---- gate 3: gradients of the whole model ----------------------------------------------

def test_gradients_are_compared_per_part_of_the_model():
    reference = {'encoder.layer.weight': torch.tensor([3.0, 4.0]), 'encoder.layer.bias': torch.tensor([0.0]),
                 'predictor.norm.weight': torch.tensor([1.0, 0.0])}
    same = train_gates.compare_gradients(reference, {name: value.clone() for name, value in reference.items()})
    assert set(same) == {'encoder.layer', 'predictor.norm'}
    assert same['encoder.layer']['reference'] == pytest.approx(5.0) and same['encoder.layer']['relative_difference'] == 0.0
    losses = {'loss': 1.0, 'pred_loss': 0.5}
    assert train_gates.gradient_problems(losses, dict(losses), same) == []

    other = {name: value.clone() for name, value in reference.items()}
    other['predictor.norm.weight'] = torch.tensor([1.0, 0.1])
    parts = train_gates.compare_gradients(reference, other)
    assert parts['predictor.norm']['relative_difference'] == pytest.approx(0.1)
    problems = train_gates.gradient_problems(losses, dict(losses), parts)
    assert len(problems) == 1 and 'predictor.norm' in problems[0]

    other['encoder.layer.weight'] = torch.tensor([float('inf'), 4.0])
    parts = train_gates.compare_gradients(reference, other)
    assert parts['encoder.layer']['not_finite'] == 1 and parts['encoder.layer']['relative_difference'] == float('inf')
    assert len(train_gates.gradient_problems(losses, dict(losses), parts)) == 2


def test_losses_that_differ_or_are_not_finite_and_a_model_without_gradients_are_problems():
    parts = {'a.b': {'reference': 1.0, 'other': 1.0, 'not_finite': 0, 'relative_difference': 0.0}}
    assert 'pred_loss differs' in train_gates.gradient_problems({'pred_loss': 1.0}, {'pred_loss': 1.01}, parts)[0]
    assert 'loss is not finite' in train_gates.gradient_problems({'loss': 1.0}, {'loss': float('nan')}, parts)[0]
    assert 'no weight of the model got a gradient' in train_gates.gradient_problems({'loss': 1.0}, {'loss': 1.0}, {})[0]
    not_a_number = {'a.b': {**parts['a.b'], 'relative_difference': float('nan')}}
    assert len(train_gates.gradient_problems({'loss': 1.0}, {'loss': 1.0}, not_a_number)) == 1


def test_sigreg_gets_the_same_projections_on_both_devices():
    from stable_worldmodel.wm.loss import SIGReg

    torch.manual_seed(0)
    embeddings = torch.randn(4, 32, 192)
    plain = SIGReg(knots=17, num_proj=1024)
    assert float(plain(embeddings)) != float(plain(embeddings)), 'the library draws new projections at every call'
    same = train_gates.SameProjections(SIGReg(knots=17, num_proj=1024))
    on_processor = float(same(embeddings))
    assert float(same(embeddings)) == on_processor
    on_graphics = float(same.to('cuda')(embeddings.to('cuda')))
    assert on_graphics == pytest.approx(on_processor, rel=1e-4)
    assert torch.randn(3).shape == (3,), 'torch.randn is itself again afterwards'


def test_the_training_configuration_is_composed_with_the_workshops_data_file():
    cfg = train_gates.compose_training_config([SEARCH_PATH, 'data=franka_stack', 'data.dataset.name=some.h5',
                                               'trainer.max_epochs=3', 'output_model_name=a_run', 'subdir=a_run'])
    assert cfg.data.dataset.name == 'some.h5' and cfg.data.dataset.frameskip == 5
    assert list(cfg.data.dataset.keys_to_load) == ['pixels', 'action']
    assert cfg.data.dataset.num_steps == 4, '3 pictures of context and 1 to predict'
    assert cfg.loader.batch_size == 128 and cfg.optimizer.lr == 5e-5 and cfg.trainer.precision == 'bf16'
    assert cfg.trainer.max_epochs == 3 and cfg.subdir == 'a_run'


@pytest.fixture(scope='module')
def small_dataset(tmp_path_factory):
    path = tmp_path_factory.mktemp('gate') / 'three_episodes.h5'
    collect.collect(path, 3, first_seed=50, steps=40, report=lambda line: None)
    return path


def _overrides(path):
    return [SEARCH_PATH, 'data=franka_stack', f'data.dataset.name={path}', 'output_model_name=gate_test', 'subdir=gate_test']


def test_the_gradients_gate_passes_with_the_replacement(small_dataset, capsys):
    """Through the command line, in the form scripts/train_in_container.sh uses: options, "--", the overrides."""
    assert train_gates.main(['gradients', '--batch', '4', '--', *_overrides(small_dataset)]) == 0
    out = capsys.readouterr().out
    assert 'one batch of 4 clips' in out and 'three_episodes.h5' in out, 'batch size and overrides reached the gate'
    assert 'LayerNorm modules replaced: 38' in out
    assert 'encoder.encoder' in out and 'predictor.transformer' in out
    assert '[gate gradients] PASSED' in out


def test_overrides_are_refused_for_a_gate_that_does_not_take_them(capsys):
    assert train_gates.main(['layernorm', '--', 'data=franka_stack']) == 3
    assert 'SETUP FAILURE' in capsys.readouterr().out


def test_the_gradients_gate_finds_the_stock_layernorm(small_dataset, monkeypatch):
    """Without the replacement the whole model shows the fault the gate is there for."""
    monkeypatch.setattr(train_gates, 'replace_layernorm', lambda model: 0)
    problems = train_gates.gradients_gate(_overrides(small_dataset), batch_size=4)
    assert problems and any('encoder.' in problem for problem in problems), problems


def test_the_limits_of_the_layernorm_gate_are_those_of_the_module():
    assert train_gates.LAYERNORM_ROWS == (128, 8224)
    assert set(layernorm.REPLACEMENT_LIMIT) == {False, True}
