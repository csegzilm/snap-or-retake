"""The optimiser's parameter groups and the learning-rate schedule (lab 4)."""
from __future__ import annotations

import math

import torch
from timm.optim import param_groups_layer_decay


def lr_at(step: int, total: int, warmup: float) -> float:
    """Linear warm-up, then a cosine down to zero; a factor on the base learning rate.

    `step` counts optimiser steps (batches), not epochs. The first `warmup`
    fraction of them ramps the factor from almost 0 to 1, so that the first,
    still random updates cannot throw the network far off; the rest follows
    half a cosine from 1 to 0, so that the last epoch makes only small changes
    and the final weights are a settled point rather than a random one.
    """
    w = max(1, int(total * warmup))
    if step < w:
        return (step + 1) / w
    return 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, total - w)))


def param_groups(model: torch.nn.Module, weight_decay: float, lr: float | None = None,
                 backbone_lr_scale: float = 1.0) -> list[dict]:
    """Split backbone/head rates and decay weights but not biases or normalisation parameters.

    Tensors with more than one dimension are convolution kernels and linear
    weight matrices; the one-dimensional ones are biases and the BatchNorm
    scales and shifts. Pulling those towards zero would only fight the
    normalisation, so they get no decay. An optional lower learning rate for
    pretrained backbone parameters helps preserve transferred features.
    """
    groups: dict[tuple[bool, bool], list[torch.nn.Parameter]] = {}
    head_prefixes = ("backbone.fc.", "backbone.classifier.2.", "backbone.head.")
    for name, parameter in model.named_parameters():
        is_backbone = name.startswith("backbone.") and not name.startswith(head_prefixes)
        key = (is_backbone, parameter.ndim > 1)
        groups.setdefault(key, []).append(parameter)

    result = []
    for (is_backbone, has_decay), parameters in groups.items():
        group = {
            "params": parameters,
            "weight_decay": weight_decay if has_decay else 0.0,
        }
        if lr is not None:
            group["lr"] = lr * (backbone_lr_scale if is_backbone else 1.0)
        result.append(group)
    return result


def layer_decay_groups(model: torch.nn.Module, weight_decay: float, lr: float,
                       layer_decay: float) -> list[dict]:
    """Layer-wise learning-rate decay for a timm backbone: each layer group below the head
    learns `layer_decay` times slower than the one above it.

    The deepest layers keep the full rate, the stem gets layer_decay ** (number of
    groups - 1) of it, so the generic low-level features of the pretraining change
    least. Parameters outside the backbone (the auxiliary head) learn at the full rate.
    """
    groups = param_groups_layer_decay(model.backbone, weight_decay=weight_decay,
                                      layer_decay=layer_decay)
    for g in groups:
        g["lr"] = lr * g.pop("lr_scale")
    rest = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    if rest:
        groups.append({"params": [p for p in rest if p.ndim > 1], "weight_decay": weight_decay, "lr": lr})
        groups.append({"params": [p for p in rest if p.ndim <= 1], "weight_decay": 0.0, "lr": lr})
    return [g for g in groups if g["params"]]
