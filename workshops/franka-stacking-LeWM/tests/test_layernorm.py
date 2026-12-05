"""Tests of the LayerNorm replacement. They run in the workshop image, on the graphics processor."""

import copy

import pytest
import torch

from franka_lewm.layernorm import LayerNormOwnAffine, layernorm_gradient_report, replace_layernorm, replacement_matches

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason='no graphics processor in this container')


def _small_model():
    torch.manual_seed(0)
    return torch.nn.Sequential(
        torch.nn.Linear(16, 32),
        torch.nn.LayerNorm(32),
        torch.nn.TransformerEncoderLayer(32, 4, dim_feedforward=64, batch_first=True, dropout=0.0),
        torch.nn.LayerNorm(32, elementwise_affine=False),
    )


def test_replacement_keeps_names_and_output():
    stock = _small_model()
    with torch.no_grad():
        for parameter in stock.parameters():
            parameter.add_(0.05 * torch.randn_like(parameter))
    fixed = copy.deepcopy(stock)
    replaced = replace_layernorm(fixed)
    # the one after Linear and the two inside the transformer layer; the one without weight is left alone
    assert replaced == 3
    assert not any(isinstance(m, torch.nn.LayerNorm) and m.elementwise_affine for m in fixed.modules())
    assert list(stock.state_dict()) == list(fixed.state_dict())
    x = torch.randn(4, 7, 16)
    assert torch.allclose(stock(x), fixed(x), atol=1e-5)
    # weights saved from the replaced model load into the stock one, and back
    stock.load_state_dict(fixed.state_dict())
    fixed.load_state_dict(stock.state_dict())


def test_replacement_is_idempotent():
    model = _small_model()
    assert replace_layernorm(model) == 3
    assert replace_layernorm(model) == 0


def test_layernorm_over_two_axes_is_refused():
    model = torch.nn.Sequential(torch.nn.LayerNorm((4, 8)))
    with pytest.raises(ValueError):
        replace_layernorm(model)


def test_replacement_gradients_match_on_the_processor():
    report = layernorm_gradient_report(lambda d: LayerNormOwnAffine(d), rows=512, device='cpu')
    assert not report['wrong'] and report['weight_gradient'] == 0.0


@needs_gpu
@pytest.mark.parametrize('rows', [96, 128, 8224])
@pytest.mark.parametrize('autocast', [False, True])
def test_replacement_gradients_match_the_processor_on_the_graphics_processor(rows, autocast):
    report = layernorm_gradient_report(lambda d: LayerNormOwnAffine(d), rows=rows, autocast=autocast)
    assert replacement_matches(report, autocast), report


def test_the_limit_of_the_replacement_is_applied_to_every_figure():
    good = {'output': 1e-6, 'weight_gradient': 1e-6, 'bias_gradient': 1e-6, 'input_gradient': 1e-6}
    assert replacement_matches(good, autocast=False)
    for name in good:
        assert not replacement_matches({**good, name: 1e-3}, autocast=False), name
        assert replacement_matches({**good, name: 1e-3}, autocast=True), 'under bf16 the limit is wider'
        assert not replacement_matches({**good, name: float('inf')}, autocast=True), name


@needs_gpu
def test_stock_layernorm_fault_is_still_detected():
    """The reproducer of the fault. If this fails, the stock module is right on this build
    and the replacement is no longer needed; that is a finding to report, not to hide."""
    report = layernorm_gradient_report(torch.nn.LayerNorm, rows=8224)
    assert report['wrong'], report
    # the part the replacement relies on is right in the stock module
    assert report['output'] < 1e-4 and report['input_gradient'] < 1e-4, report
