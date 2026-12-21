#!/usr/bin/env python
"""Weight edit steps on gradients, skips missing gradients, and resumes."""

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
    optimizer = WeightEdit([active, idle], lr=0.1)
    active.grad = torch.tensor([2.0, -3.0])
    optimizer.step()

    assert active[0] < 0 and active[1] > 0
    torch.testing.assert_close(idle, torch.ones(2))
    assert idle not in optimizer.state


def test_resume_continues_the_saved_step():
    param = nn.Parameter(torch.tensor([1.0, -2.0]))
    optimizer = WeightEdit([param], lr=0.03)
    param.grad = torch.tensor([0.5, -0.25])
    optimizer.step()

    restored = nn.Parameter(param.detach().clone())
    resumed = WeightEdit([restored], lr=0.03)
    resumed.load_state_dict(deepcopy(optimizer.state_dict()))

    param.grad = torch.tensor([-0.75, 1.0])
    restored.grad = param.grad.clone()
    optimizer.step()
    resumed.step()
    torch.testing.assert_close(restored, param, rtol=0, atol=0)


def test_registered_builder_trains_only_parameters_that_require_grad():
    model = nn.Linear(2, 1)
    model.register_parameter("frozen", nn.Parameter(torch.ones(1), requires_grad=False))
    args = SimpleNamespace(learning_rate=0.05, adam_beta1=0.9, adam_beta2=0.999, adam_epsilon=1e-8, weight_decay=0.0)
    builder, _ = NAMED_OPTIMIZER_BUILDERS["weight_edit"]
    optimizer = builder(model, args, ["weight"])
    trained = {id(param) for group in optimizer.param_groups for param in group["params"]}
    assert id(model.weight) in trained
    assert id(model.bias) in trained
    assert id(model.frozen) not in trained


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
