from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
import torch

from d3il_exps.env_runner.base_lowdim_runner import BaseLowdimRunner


def _make_env(env_name: str):
    try:
        import gymnasium as gym
    except ImportError:
        import gym
    return gym.make(env_name)


class AvoidingLowdimRunner(BaseLowdimRunner):
    def __init__(
        self,
        env_name: str,
        n_obs_steps: int,
        n_action_steps: int,
        n_eval_episodes: int = 10,
        max_steps: int = 200,
        seed: int = 0,
        device: str = "cpu",
    ):
        self.env_name = env_name
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.n_eval_episodes = n_eval_episodes
        self.max_steps = max_steps
        self.seed = seed
        self.device = device

    def _extract_obs(self, obs: Any) -> np.ndarray:
        if isinstance(obs, dict):
            if "observation" in obs:
                obs = obs["observation"]
            elif "obs" in obs:
                obs = obs["obs"]
            else:
                obs = next(iter(obs.values()))
        return np.asarray(obs, dtype=np.float32)

    def run(self, policy):
        episode_rewards = []
        successes = []
        collisions = []
        lengths = []

        policy.eval()
        with torch.no_grad():
            for episode_idx in range(self.n_eval_episodes):
                env = _make_env(self.env_name)
                reset_out = env.reset(seed=self.seed + episode_idx)
                if isinstance(reset_out, tuple):
                    obs = reset_out[0]
                else:
                    obs = reset_out
                obs = self._extract_obs(obs)
                history = deque([obs.copy() for _ in range(self.n_obs_steps)], maxlen=self.n_obs_steps)

                total_reward = 0.0
                success = False
                collision = False
                steps = 0

                for _ in range(self.max_steps):
                    obs_tensor = torch.from_numpy(np.stack(history, axis=0)).unsqueeze(0).to(self.device)
                    action_chunk = policy.predict_action({"obs": obs_tensor})["action"][0].detach().cpu().numpy()
                    for action in action_chunk[: self.n_action_steps]:
                        step_out = env.step(action)
                        if len(step_out) == 5:
                            obs, reward, terminated, truncated, info = step_out
                            done = terminated or truncated
                        else:
                            obs, reward, done, info = step_out
                        obs = self._extract_obs(obs)
                        history.append(obs.copy())
                        total_reward += float(reward)
                        steps += 1

                        success = success or bool(
                            info.get("success")
                            or info.get("is_success")
                            or info.get("goal_reached")
                        )
                        collision = collision or bool(
                            info.get("collision")
                            or info.get("constraint_violation")
                            or info.get("safety_violation")
                        )
                        if done or steps >= self.max_steps:
                            break
                    if done or steps >= self.max_steps:
                        break

                env.close()
                episode_rewards.append(total_reward)
                successes.append(float(success))
                collisions.append(float(collision))
                lengths.append(float(steps))

        return {
            "test/mean_score": float(np.mean(successes)),
            "test/mean_success": float(np.mean(successes)),
            "test/mean_collision": float(np.mean(collisions)),
            "test/mean_reward": float(np.mean(episode_rewards)),
            "test/mean_episode_length": float(np.mean(lengths)),
        }
