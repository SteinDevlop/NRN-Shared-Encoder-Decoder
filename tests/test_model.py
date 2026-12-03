import pytest
import torch

from sumi_nrn import NRNConfig, SharedEncoderDecoderNRN, compose_refinement


def test_forward_shapes_and_initial_zero_residual():
    model = SharedEncoderDecoderNRN(NRNConfig(base_channels=8))
    x = torch.rand(2, 5, 64, 96)
    residual, gate = model(x)
    assert residual.shape == (2, 3, 64, 96)
    assert gate.shape == (2, 1, 64, 96)
    assert torch.count_nonzero(residual) == 0
    assert torch.all((gate >= 0) & (gate <= 1))


def test_strength_zero_returns_exact_base_tensor():
    base = torch.rand(1, 3, 32, 32)
    residual = torch.randn_like(base)
    gate = torch.rand(1, 1, 32, 32)
    result = compose_refinement(base, residual, gate, strength=0)
    assert result is base


def test_strength_applies_gated_residual():
    base = torch.full((1, 3, 8, 8), 0.5)
    residual = torch.full_like(base, 0.2)
    gate = torch.full((1, 1, 8, 8), 0.5)
    result = compose_refinement(base, residual, gate, strength=0.5)
    assert torch.allclose(result, torch.full_like(base, 0.55))


def test_backward_has_finite_gradients():
    model = SharedEncoderDecoderNRN(NRNConfig(base_channels=8))
    x = torch.rand(1, 5, 32, 32)
    residual, gate = model(x)
    loss = residual.abs().mean() + gate.mean()
    loss.backward()
    assert model.residual_head.weight.grad is not None
    assert torch.isfinite(model.residual_head.weight.grad).all()


def test_rejects_invalid_spatial_dimensions():
    model = SharedEncoderDecoderNRN(NRNConfig(base_channels=8))
    with pytest.raises(ValueError, match="divisible by 8"):
        model(torch.rand(1, 5, 30, 32))


def test_rejects_invalid_strength():
    with pytest.raises(ValueError, match="strength"):
        compose_refinement(torch.rand(1, 3, 8, 8), torch.rand(1, 3, 8, 8),
                           torch.rand(1, 1, 8, 8), strength=1.1)
