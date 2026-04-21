from __future__ import annotations

from collections.abc import Mapping


def dict_apply(value, fn):
    if isinstance(value, Mapping):
        return {k: dict_apply(v, fn) for k, v in value.items()}
    return fn(value)


def move_to_device(batch, device):
    return dict_apply(batch, lambda x: x.to(device, non_blocking=True))
