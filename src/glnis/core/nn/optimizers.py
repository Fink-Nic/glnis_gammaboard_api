"""PyTorch optimizers selected by configuration ``kind``.

Implementations receive the trainable parameters and the orchestrator's
``learning_rate``. They expose PyTorch's step/zero_grad/state_dict interface
directly, so schedulers and exact restore treat them like any
``torch.optim.Optimizer``.
"""

from collections.abc import Sequence

import torch

from glnis.utils.types import BuildFromKind


class Optimizer(torch.optim.Optimizer, BuildFromKind):
    KIND = "optimizer base"
    DEFAULT_KIND = "adam"


def _betas(betas: Sequence[float]) -> tuple[float, float]:
    if isinstance(betas, (str, bytes)) or len(betas) != 2:
        raise ValueError("optimizer.betas must contain two numbers")
    return float(betas[0]), float(betas[1])


class Adam(torch.optim.Adam, Optimizer):
    KIND = "adam"

    def __init__(self, params, lr: float, betas: Sequence[float] = (0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.0, amsgrad: bool = False):
        super().__init__(params, lr=lr, betas=_betas(betas), eps=eps, weight_decay=weight_decay, amsgrad=amsgrad)


class AdamW(torch.optim.AdamW, Optimizer):
    KIND = "adamw"

    def __init__(self, params, lr: float, betas: Sequence[float] = (0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 1e-2, amsgrad: bool = False):
        super().__init__(params, lr=lr, betas=_betas(betas), eps=eps, weight_decay=weight_decay, amsgrad=amsgrad)


class SGD(torch.optim.SGD, Optimizer):
    KIND = "sgd"

    def __init__(self, params, lr: float, momentum: float = 0.0, dampening: float = 0.0,
                 weight_decay: float = 0.0, nesterov: bool = False):
        super().__init__(params, lr=lr, momentum=momentum, dampening=dampening,
                         weight_decay=weight_decay, nesterov=nesterov)
