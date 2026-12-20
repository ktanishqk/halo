"""Gradient-based weight editing with Adam and the trainer's weight-decay groups."""

from collections.abc import Sequence
from typing import Any

import torch

from halo.optimizers.param_groups import decay_groups


class WeightEdit(torch.optim.Adam):
    """Use Adam's per-parameter step, moments and checkpoint format."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        # A decay group can mix FSDP2 DTensors with plain expert or adapter weights.
        super().__init__(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, foreach=False)


def weight_edit_optimizer_from_args(model: torch.nn.Module, args: Any, decay_parameters: Sequence[str]) -> WeightEdit:
    return WeightEdit(
        decay_groups(model.named_parameters(), decay_parameters, args.weight_decay),
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.adam_epsilon,
        weight_decay=args.weight_decay,
    )
