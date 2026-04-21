from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def compute_episode_ends(dataset: dict) -> np.ndarray:
    terminals = np.asarray(dataset.get("terminals"), dtype=bool)
    timeouts = np.asarray(dataset.get("timeouts"), dtype=bool) if "timeouts" in dataset else None

    episode_ends = []
    for idx in range(len(terminals)):
        done = terminals[idx]
        if timeouts is not None:
            done = done or timeouts[idx]
        if done:
            episode_ends.append(idx + 1)

    if not episode_ends or episode_ends[-1] != len(terminals):
        episode_ends.append(len(terminals))
    return np.asarray(episode_ends, dtype=np.int64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="avoiding-v0")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    try:
        import gymnasium as gym
    except ImportError:
        import gym

    env = gym.make(args.env)
    if not hasattr(env, "get_dataset"):
        raise RuntimeError(f"{args.env} does not expose get_dataset()")

    dataset = env.get_dataset()
    observations = np.asarray(dataset["observations"], dtype=np.float32)
    actions = np.asarray(dataset["actions"], dtype=np.float32)
    episode_ends = compute_episode_ends(dataset)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        observations=observations,
        actions=actions,
        episode_ends=episode_ends,
    )
    print(f"saved {output_path}")
    print(f"observations: {observations.shape}")
    print(f"actions: {actions.shape}")
    print(f"episodes: {len(episode_ends)}")


if __name__ == "__main__":
    main()
