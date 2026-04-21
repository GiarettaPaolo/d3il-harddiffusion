import numpy as np

from d3il_exps.dataset.avoiding_lowdim_dataset import AvoidingLowdimDataset


def test_avoiding_dataset_windows(tmp_path):
    observations = np.arange(40, dtype=np.float32).reshape(10, 4)
    actions = np.arange(20, dtype=np.float32).reshape(10, 2)
    episode_ends = np.array([5, 10], dtype=np.int64)
    dataset_path = tmp_path / "avoiding.npz"
    np.savez(dataset_path, observations=observations, actions=actions, episode_ends=episode_ends)

    dataset = AvoidingLowdimDataset(
        dataset_path=str(dataset_path),
        horizon=4,
        pad_before=1,
        pad_after=1,
        val_ratio=0.0,
    )
    sample = dataset[0]
    assert sample["obs"].shape == (4, 4)
    assert sample["action"].shape == (4, 2)
    assert len(dataset) == 10
