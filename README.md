# d3il-exps

Standalone low-dimensional benchmark for D3IL Avoiding using a diffusion-policy-style
training loop and a continuous-time cosine denoiser.

The default training config now mirrors the public DPCC Avoiding training hyperparameters
as closely as possible while replacing the discrete DDPM core with a continuous-time cosine
denoiser.

## Environment setup

Create the conda environment and install the repo:

```bash
conda env create -f env.yaml
conda activate d3il-exps
```

The environment file installs this repo in editable mode. If your `avoiding-v0`
environment is provided by a separate local package, install that into the same env too.

Training itself does not require the simulator. By default, rollout evaluation is disabled so
you can train on a remote machine with only the dataset file.

If you want simulator evaluation too, use:

```bash
conda env create -f env.sim.yaml
conda activate d3il-exps-sim
```

## Dataset format

The default dataset loader expects an `.npz` file with:

- `observations`: shape `(T, obs_dim)`
- `actions`: shape `(T, action_dim)`
- `episode_ends`: shape `(num_episodes,)`, cumulative end indices

Example:

```python
import numpy as np

np.savez(
    "data/avoiding/avoiding_lowdim.npz",
    observations=observations.astype(np.float32),
    actions=actions.astype(np.float32),
    episode_ends=np.asarray(episode_ends, dtype=np.int64),
)
```

For remote training, the self-contained boundary is this single file:

```bash
data/avoiding/avoiding_lowdim.npz
```

If you want the remote machine to stay independent of D3IL, create or convert this file on
your local machine first, then upload or copy it into the repo on the remote host.

### Official D3IL dataset

The official D3IL repository publishes one zip archive for all benchmark datasets:

`https://drive.google.com/file/d/1SQhbhzV85zf_ltnQ8Cbge2lsSWInxVa8/view?usp=drive_link`

The raw Avoiding data inside that archive is expected under:

```bash
environments/dataset/data/avoiding/data
```

You can convert the official raw Avoiding data into this repo's `.npz` format with:

```bash
python scripts/convert_official_d3il_avoiding.py \
  --input-dir /path/to/d3il/environments/dataset/data/avoiding/data \
  --output data/avoiding/avoiding_lowdim.npz
```

## Train

```bash
python train.py
```

Override the dataset path as needed:

```bash
python train.py task.dataset.dataset_path=/path/to/avoiding_lowdim.npz
```

DPCC-matched launch:

```bash
python train.py \
  training.device=cuda:0 \
  task.dataset.dataset_path=data/avoiding/avoiding_lowdim.npz
```

Run the same five seeds used in DPCC:

```bash
for seed in 5 6 7 8 9; do
  python train.py training.device=cuda:0 training.seed=$seed
done
```

The baked-in defaults match the public DPCC Avoiding config:

- `horizon=8`
- `n_obs_steps=1`
- `n_action_steps=1`
- `num_inference_steps=20`
- `batch_size=8`
- `gradient_accumulate_every=2`
- `learning_rate=1e-4`
- `ema_decay=0.995`
- `n_train_steps=100000`
- `n_steps_per_epoch=1000`

Training outputs go to:

```bash
outputs/YYYY.MM.DD/HH.MM.SS_train_continuous_time_diffusion_unet_lowdim_avoiding_lowdim/
```

Checkpoints:

- `latest.pt`: most recent checkpoint
- `best.pt`: best rollout score so far

## Eval

```bash
python eval.py checkpoint=/path/to/checkpoint.pt
```

To run simulator evaluation, you still need an Avoiding environment implementation that
registers `avoiding-v0`. Offline training does not depend on that.

Example:

```bash
python eval.py \
  checkpoint=outputs/.../best.pt \
  training.device=cuda:0 \
  task.dataset.dataset_path=/path/to/avoiding_lowdim.npz
```

## What Training Does

At each training step:

1. The dataset returns an observation window and action window.
2. The policy normalizes both.
3. A continuous time `t ~ Uniform(min_time, 1)` is sampled.
4. The clean action trajectory is corrupted with the cosine noise schedule.
5. The model predicts `epsilon` from the noisy trajectory conditioned on the first `n_obs_steps`.
6. The loss is MSE between predicted and true noise.

At inference time:

1. The sampler starts from Gaussian noise.
2. It runs a deterministic reverse process from `t=1` down to `t=0`.
3. The denoised trajectory is converted back to action space.
4. The action chunk `[n_obs_steps-1 : n_obs_steps-1+n_action_steps]` is executed.
