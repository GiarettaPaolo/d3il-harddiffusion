from __future__ import annotations

from typing import Dict

import torch
from torch import nn


class BaseLowdimPolicy(nn.Module):
    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        raise NotImplementedError

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        raise NotImplementedError
