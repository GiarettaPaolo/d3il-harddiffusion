from __future__ import annotations

import copy
from itertools import cycle
import random

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
import tqdm

from d3il_exps.common import move_to_device
from d3il_exps.dataset.base_dataset import BaseLowdimDataset
from d3il_exps.env_runner.base_lowdim_runner import BaseLowdimRunner
from d3il_exps.workspace.base_workspace import BaseWorkspace

OmegaConf.register_new_resolver("eval", eval, replace=True)


def _update_ema(target: torch.nn.Module, source: torch.nn.Module, decay: float):
    with torch.no_grad():
        for target_param, source_param in zip(target.parameters(), source.parameters()):
            target_param.data.mul_(decay).add_(source_param.data, alpha=1.0 - decay)


class TrainContinuousTimeDiffusionLowdimWorkspace(BaseWorkspace):
    include_keys = ("global_step", "epoch", "best_score")

    def __init__(self, cfg, output_dir=None):
        super().__init__(cfg, output_dir=output_dir)
        seed = cfg.training.seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        self.model = hydra.utils.instantiate(cfg.policy)
        self.ema_model = copy.deepcopy(self.model) if cfg.training.use_ema else None
        self.optimizer = hydra.utils.instantiate(cfg.optimizer, params=self.model.parameters())
        self.global_step = 0
        self.epoch = 0
        self.best_score = float("-inf")

    def run(self):
        cfg = copy.deepcopy(self.cfg)
        device = torch.device(cfg.training.device)

        dataset: BaseLowdimDataset = hydra.utils.instantiate(cfg.task.dataset)
        train_loader = DataLoader(dataset, **cfg.dataloader)
        train_iter = cycle(train_loader)
        val_dataset = dataset.get_validation_dataset()
        val_loader = DataLoader(val_dataset, **cfg.val_dataloader)
        normalizer = dataset.get_normalizer(mode=cfg.training.normalizer_mode)
        self.model.set_normalizer(normalizer)
        if self.ema_model is not None:
            self.ema_model.set_normalizer(normalizer)

        env_runner: BaseLowdimRunner | None = None
        if cfg.training.enable_rollout:
            env_runner = hydra.utils.instantiate(
                cfg.task.env_runner,
                device=cfg.training.device,
            )

        self.model.to(device)
        if self.ema_model is not None:
            self.ema_model.to(device)

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=max(cfg.training.n_train_steps, 1),
        )

        if cfg.training.resume:
            checkpoint_path = self.output_dir / "latest.pt"
            if checkpoint_path.exists():
                self.load_checkpoint(str(checkpoint_path))

        gradient_accumulate_every = cfg.training.gradient_accumulate_every
        n_steps_per_epoch = cfg.training.n_steps_per_epoch

        start_epoch = self.epoch
        n_epochs = int(np.ceil(cfg.training.n_train_steps / n_steps_per_epoch))
        for _ in range(start_epoch, n_epochs):
            self.model.train()
            train_losses = []
            self.optimizer.zero_grad(set_to_none=True)
            with tqdm.tqdm(range(n_steps_per_epoch), desc=f"train {self.epoch}", leave=False) as progress:
                for local_step in progress:
                    if self.global_step >= cfg.training.n_train_steps:
                        break
                    batch_loss = 0.0
                    for _ in range(gradient_accumulate_every):
                        batch = next(train_iter)
                        batch = move_to_device(batch, device)
                        raw_loss = self.model.compute_loss(batch)
                        loss = raw_loss / gradient_accumulate_every
                        loss.backward()
                        batch_loss += raw_loss.item()
                    self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    if self.ema_model is not None:
                        _update_ema(self.ema_model, self.model, cfg.training.ema_decay)
                    train_losses.append(batch_loss / gradient_accumulate_every)
                    progress.set_postfix(loss=train_losses[-1], refresh=False)
                    self.global_step += 1

            metrics = {
                "epoch": self.epoch,
                "global_step": self.global_step,
                "train_loss": float(np.mean(train_losses)) if train_losses else 0.0,
                "lr": float(scheduler.get_last_lr()[0]),
            }

            eval_policy = self.ema_model if self.ema_model is not None else self.model
            if self.global_step == 0:
                self.epoch += 1
                continue

            if (self.epoch % cfg.training.val_every) == 0 and len(val_dataset) > 0:
                eval_policy.eval()
                val_losses = []
                with torch.no_grad():
                    for batch in val_loader:
                        batch = move_to_device(batch, device)
                        val_losses.append(eval_policy.compute_loss(batch).item())
                metrics["val_loss"] = float(np.mean(val_losses)) if val_losses else 0.0

            if env_runner is not None and (self.epoch % cfg.training.rollout_every) == 0:
                rollout_metrics = env_runner.run(eval_policy)
                metrics.update(rollout_metrics)
                score = rollout_metrics.get("test/mean_score", float("-inf"))
                if score > self.best_score:
                    self.best_score = score
                    self.save_checkpoint(str(self.output_dir / "best.pt"))

            if (self.epoch % cfg.training.sample_every) == 0:
                batch = move_to_device(next(train_iter), device)
                with torch.no_grad():
                    pred = eval_policy.predict_action({"obs": batch["obs"]})
                start = eval_policy.n_obs_steps - 1
                end = start + eval_policy.n_action_steps
                gt = batch["action"][:, start:end]
                metrics["train_action_mse"] = torch.mean((pred["action"] - gt) ** 2).item()

            if (self.epoch % cfg.training.checkpoint_every) == 0 or self.global_step >= cfg.training.n_train_steps:
                self.save_checkpoint(str(self.output_dir / "latest.pt"))

            self.append_log(metrics)
            self.epoch += 1
            if self.global_step >= cfg.training.n_train_steps:
                break
