from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class _FieldStats:
    offset: np.ndarray
    scale: np.ndarray


class LinearNormalizer:
    def __init__(self):
        self.stats: dict[str, _FieldStats] = {}

    def fit(self, data: dict[str, np.ndarray], mode: str = "limits", eps: float = 1e-6):
        stats: dict[str, _FieldStats] = {}
        for key, value in data.items():
            flat = value.reshape(-1, value.shape[-1]).astype(np.float32)
            if mode == "limits":
                vmin = flat.min(axis=0)
                vmax = flat.max(axis=0)
                scale = np.maximum((vmax - vmin) / 2.0, eps)
                offset = (vmax + vmin) / 2.0
            elif mode == "gaussian":
                offset = flat.mean(axis=0)
                scale = np.maximum(flat.std(axis=0), eps)
            else:
                raise ValueError(f"Unsupported normalization mode: {mode}")
            stats[key] = _FieldStats(offset=offset, scale=scale)
        self.stats = stats
        return self

    def normalize(self, data):
        if isinstance(data, dict):
            return {k: self.normalize_field(v, k) for k, v in data.items()}
        raise TypeError("normalize expects a dict[str, tensor] input")

    def normalize_field(self, value, key: str):
        stats = self.stats[key]
        if isinstance(value, torch.Tensor):
            offset = torch.as_tensor(stats.offset, device=value.device, dtype=value.dtype)
            scale = torch.as_tensor(stats.scale, device=value.device, dtype=value.dtype)
            return (value - offset) / scale
        return (value - stats.offset) / stats.scale

    def unnormalize_field(self, value, key: str):
        stats = self.stats[key]
        if isinstance(value, torch.Tensor):
            offset = torch.as_tensor(stats.offset, device=value.device, dtype=value.dtype)
            scale = torch.as_tensor(stats.scale, device=value.device, dtype=value.dtype)
            return value * scale + offset
        return value * stats.scale + stats.offset

    def __getitem__(self, key: str):
        return _FieldAccessor(self, key)

    def state_dict(self):
        return {
            key: {"offset": value.offset.copy(), "scale": value.scale.copy()}
            for key, value in self.stats.items()
        }

    def load_state_dict(self, state_dict):
        self.stats = {
            key: _FieldStats(
                offset=np.asarray(value["offset"], dtype=np.float32),
                scale=np.asarray(value["scale"], dtype=np.float32),
            )
            for key, value in state_dict.items()
        }


class _FieldAccessor:
    def __init__(self, normalizer: LinearNormalizer, key: str):
        self.normalizer = normalizer
        self.key = key

    def normalize(self, value):
        return self.normalizer.normalize_field(value, self.key)

    def unnormalize(self, value):
        return self.normalizer.unnormalize_field(value, self.key)
