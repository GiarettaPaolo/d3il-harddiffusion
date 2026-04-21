from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np


def load_episode(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("rb") as stream:
        env_state = pickle.load(stream)

    robot_des_pos = np.asarray(env_state["robot"]["des_c_pos"], dtype=np.float32)[:, :2]
    robot_c_pos = np.asarray(env_state["robot"]["c_pos"], dtype=np.float32)[:, :2]

    observations = np.concatenate((robot_des_pos, robot_c_pos), axis=-1)
    actions = robot_des_pos[1:] - robot_des_pos[:-1]
    observations = observations[:-1]

    if len(observations) != len(actions):
        raise ValueError(f"Episode length mismatch in {path}")
    return observations, actions


def main():
    parser = argparse.ArgumentParser(
        description="Convert the official D3IL Avoiding pickle dataset into this repo's .npz format."
    )
    parser.add_argument(
        "--input-dir",
        required=True,
        help="Directory containing official D3IL Avoiding pickle files, typically environments/dataset/data/avoiding/data",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output .npz path, typically data/avoiding/avoiding_lowdim.npz",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    files = sorted([path for path in input_dir.iterdir() if path.is_file()])
    if not files:
        raise RuntimeError(f"No files found in {input_dir}")

    observations = []
    actions = []
    episode_ends = []
    total = 0

    for path in files:
        obs, act = load_episode(path)
        if len(obs) == 0:
            continue
        observations.append(obs)
        actions.append(act)
        total += len(obs)
        episode_ends.append(total)

    if not observations:
        raise RuntimeError(f"No valid episodes found in {input_dir}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        observations=np.concatenate(observations, axis=0).astype(np.float32),
        actions=np.concatenate(actions, axis=0).astype(np.float32),
        episode_ends=np.asarray(episode_ends, dtype=np.int64),
    )

    print(f"saved {output_path}")
    print(f"episodes: {len(episode_ends)}")
    print(f"steps: {episode_ends[-1]}")


if __name__ == "__main__":
    main()
