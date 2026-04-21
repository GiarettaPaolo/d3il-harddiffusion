from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch

from d3il_exps.dataset.base_dataset import BaseLowdimDataset
from d3il_exps.model.common.normalizer import LinearNormalizer


@dataclass
class EpisodeIndex:
    episode: int
    start: int


class AvoidingLowdimDataset(BaseLowdimDataset):
    def __init__(
        self,
        dataset_path: str,
        horizon: int,
        pad_before: int = 0,
        pad_after: int = 0,
        seed: int = 42,
        val_ratio: float = 0.1,
        max_train_episodes: int | None = None,
        obs_key: str = "observations",
        action_key: str = "actions",
        episode_ends_key: str = "episode_ends",
    ):
        super().__init__()
        payload = np.load(dataset_path)
        observations = payload[obs_key].astype(np.float32)
        actions = payload[action_key].astype(np.float32)
        episode_ends = payload[episode_ends_key].astype(np.int64)
        if observations.shape[0] != actions.shape[0]:
            raise ValueError("observations and actions must have the same length")

        self.dataset_path = dataset_path
        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after
        self.seed = seed
        self.obs_key = obs_key
        self.action_key = action_key
        self.episode_ends_key = episode_ends_key

        self.episodes = self._split_episodes(observations, actions, episode_ends)
        num_episodes = len(self.episodes)
        rng = np.random.default_rng(seed)
        val_count = int(round(num_episodes * val_ratio))
        permutation = rng.permutation(num_episodes)
        val_mask = np.zeros(num_episodes, dtype=bool)
        if val_count > 0:
            val_mask[permutation[:val_count]] = True
        train_ids = np.flatnonzero(~val_mask)
        if max_train_episodes is not None:
            train_ids = train_ids[:max_train_episodes]
        self.train_episode_mask = np.zeros(num_episodes, dtype=bool)
        self.train_episode_mask[train_ids] = True
        self.indices = self._build_indices(self.train_episode_mask)

    def _split_episodes(self, observations, actions, episode_ends):
        episodes = []
        start = 0
        for end in episode_ends:
            episodes.append(
                {
                    "obs": observations[start:end],
                    "action": actions[start:end],
                }
            )
            start = end
        return episodes

    def _build_indices(self, mask: np.ndarray):
        indices: list[EpisodeIndex] = []
        for episode_id, include in enumerate(mask):
            if not include:
                continue
            length = self.episodes[episode_id]["obs"].shape[0]
            count = max(length, 1)
            for start in range(count):
                indices.append(EpisodeIndex(episode=episode_id, start=start))
        return indices

    def get_validation_dataset(self):
        clone = copy.copy(self)
        clone.indices = clone._build_indices(~self.train_episode_mask)
        clone.train_episode_mask = ~self.train_episode_mask
        return clone

    def _sample_window(self, array: np.ndarray, start: int):
        total_length = self.horizon
        base_start = start - self.pad_before
        out = []
        for idx in range(total_length):
            source_idx = np.clip(base_start + idx, 0, array.shape[0] - 1)
            out.append(array[source_idx])
        return np.stack(out, axis=0)

    def get_normalizer(self, mode: str = "limits", **kwargs) -> LinearNormalizer:
        obs = np.concatenate(
            [episode["obs"] for i, episode in enumerate(self.episodes) if self.train_episode_mask[i]],
            axis=0,
        )
        actions = np.concatenate(
            [episode["action"] for i, episode in enumerate(self.episodes) if self.train_episode_mask[i]],
            axis=0,
        )
        return LinearNormalizer().fit({"obs": obs, "action": actions}, mode=mode, **kwargs)

    def get_all_actions(self) -> torch.Tensor:
        actions = np.concatenate([episode["action"] for episode in self.episodes], axis=0)
        return torch.from_numpy(actions)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx: int):
        index = self.indices[idx]
        episode = self.episodes[index.episode]
        obs = self._sample_window(episode["obs"], index.start)
        action = self._sample_window(episode["action"], index.start)
        return {
            "obs": torch.from_numpy(obs),
            "action": torch.from_numpy(action),
        }
