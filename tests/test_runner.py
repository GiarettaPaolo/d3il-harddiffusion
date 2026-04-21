import numpy as np
import torch

from d3il_exps.env_runner.avoiding_lowdim_runner import AvoidingLowdimRunner


class DummyPolicy(torch.nn.Module):
    def predict_action(self, obs_dict):
        batch = obs_dict["obs"].shape[0]
        return {"action": torch.zeros(batch, 2, 2)}


class DummyEnv:
    def __init__(self):
        self.steps = 0

    def reset(self, seed=None):
        self.steps = 0
        return np.zeros(4, dtype=np.float32), {}

    def step(self, action):
        self.steps += 1
        done = self.steps >= 3
        return np.zeros(4, dtype=np.float32), 1.0, done, False, {"success": done}

    def close(self):
        return None


def test_runner_metrics(monkeypatch):
    monkeypatch.setattr(
        "d3il_exps.env_runner.avoiding_lowdim_runner._make_env",
        lambda env_name: DummyEnv(),
    )
    runner = AvoidingLowdimRunner(
        env_name="avoiding-v0",
        n_obs_steps=2,
        n_action_steps=2,
        n_eval_episodes=2,
        max_steps=5,
    )
    metrics = runner.run(DummyPolicy())
    assert metrics["test/mean_success"] == 1.0
