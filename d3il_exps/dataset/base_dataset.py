from __future__ import annotations

from typing import Dict

import torch

from d3il_exps.model.common.normalizer import LinearNormalizer


class BaseLowdimDataset(torch.utils.data.Dataset):
    def get_validation_dataset(self):
        raise NotImplementedError

    def get_normalizer(self, **kwargs) -> LinearNormalizer:
        raise NotImplementedError

    def get_all_actions(self) -> torch.Tensor:
        raise NotImplementedError

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        raise NotImplementedError
