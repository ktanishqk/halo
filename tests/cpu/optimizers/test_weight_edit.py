#!/usr/bin/env python
"""Weight edit updates, parameter selection and exact optimizer resume."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from halo.optimizers.registry import NAMED_OPTIMIZER_BUILDERS
from halo.optimizers.weight_edit import WeightEdit


def test_step_moves_against_gradient_and_skips_missing_gradient():
    active = nn.Parameter(torch.zeros(2))
    idle = nn.Parameter(torch.ones(2))
    optimizer = WeightEdit([active, idle], lr=0.1, weight_decay=0.5)
    active.grad = torch.tensor([2.0, -3.0])
    optimizer.step()

    torch.testing.assert_close(active, torch.tensor([-0.1, 0.1]))
    torch.testing.assert_close(idle, torch.ones(2))
    assert idle not in optimizer.state


def test_resume_matches_uninterrupted_adam():
    param = nn.Parameter(torch.tensor([1.0, -2.0]))
    optimizer = WeightEdit([param], lr=0.03, betas=(0.8, 0.95), eps=0.01, weight_decay=0.2)
    param.grad = torch.tensor([0.5, -0.25])
    optimizer.step()

    restored = nn.Parameter(param.detach().clone())
    resumed = WeightEdit([restored])
    resumed.load_state_dict(deepcopy(optimizer.state_dict()))
    assert resumed.state[restored]["step"].item() == 1
    for key in ("exp_avg", "exp_avg_sq"):
        torch.testing.assert_close(resumed.state[restored][key], optimizer.state[param][key])

    param.grad = torch.tensor([-0.75, 1.0])
    restored.grad = param.grad.clone()
    optimizer.step()
    resumed.step()
    assert resumed.state[restored]["step"].item() == 2
    torch.testing.assert_close(restored, param, rtol=0, atol=0)


def test_registered_builder_matches_adam_on_trainable_decay_groups():
    model = nn.Linear(2, 1)
    nn.init.ones_(model.weight)
    nn.init.ones_(model.bias)
    model.register_parameter("frozen", nn.Parameter(torch.ones(1), requires_grad=False))
    args = SimpleNamespace(learning_rate=0.05, adam_beta1=0.7, adam_beta2=0.8, adam_epsilon=0.02, weight_decay=0.4)
    builder, _ = NAMED_OPTIMIZER_BUILDERS["weight_edit"]
    optimizer = builder(model, args, ["weight", "frozen"])
    assert isinstance(optimizer, WeightEdit)
    assert [group["param_names"] for group in optimizer.param_groups] == [["weight"], ["bias"]]
    reference = deepcopy(model)
    adam = torch.optim.Adam(
        [{"params": [reference.weight], "weight_decay": 0.4}, {"params": [reference.bias]}],
        lr=0.05,
        betas=(0.7, 0.8),
        eps=0.02,
    )
    for grad in (0.1, -0.3):
        for layer in (model, reference):
            layer.weight.grad = torch.full_like(layer.weight, grad)
            layer.bias.grad = torch.full_like(layer.bias, grad)
        optimizer.step()
        adam.step()
        torch.testing.assert_close(model.weight, reference.weight)
        torch.testing.assert_close(model.bias, reference.bias)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
