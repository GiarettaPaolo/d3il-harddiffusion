from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn.functional as F

from d3il_exps.model.common.normalizer import LinearNormalizer
from d3il_exps.policy.base_lowdim_policy import BaseLowdimPolicy


class ContinuousTimeDiffusionUnetLowdimPolicy(BaseLowdimPolicy):
    def __init__(
        self,
        model,
        horizon: int,
        obs_dim: int,
        action_dim: int,
        n_action_steps: int,
        n_obs_steps: int,
        num_inference_steps: int = 32,
        obs_as_global_cond: bool = True,
        pred_action_steps_only: bool = False,
        oa_step_convention: bool = True,
        cosine_s: float = 0.008,
        min_time: float = 1e-3,
    ):
        super().__init__()
        self.model = model
        self.normalizer = LinearNormalizer()
        self.horizon = horizon
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.n_action_steps = n_action_steps
        self.n_obs_steps = n_obs_steps
        self.num_inference_steps = num_inference_steps
        self.obs_as_global_cond = obs_as_global_cond
        self.pred_action_steps_only = pred_action_steps_only
        self.oa_step_convention = oa_step_convention
        self.cosine_s = cosine_s
        self.min_time = min_time

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    def _alpha_bar(self, t: torch.Tensor) -> torch.Tensor:
        s = self.cosine_s
        angle = ((t + s) / (1.0 + s)) * math.pi / 2.0
        angle0 = (s / (1.0 + s)) * math.pi / 2.0
        alpha_bar = (torch.cos(angle) ** 2) / (math.cos(angle0) ** 2)
        return alpha_bar.clamp(min=1e-6, max=1.0)

    def _scales(self, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        alpha_bar = self._alpha_bar(t)
        return torch.sqrt(alpha_bar), torch.sqrt(1.0 - alpha_bar)

    def _build_inputs(self, obs: torch.Tensor, action: torch.Tensor | None = None):
        local_cond = None
        global_cond = None
        trajectory = action
        condition_mask = None
        if self.obs_as_global_cond:
            global_cond = obs[:, : self.n_obs_steps].reshape(obs.shape[0], -1)
            if self.pred_action_steps_only and action is not None:
                start, end = self._action_slice()
                trajectory = action[:, start:end]
            condition_mask = torch.zeros_like(trajectory, dtype=torch.bool)
        else:
            trajectory = torch.cat([action, obs], dim=-1)
            condition_mask = torch.zeros_like(trajectory, dtype=torch.bool)
            condition_mask[:, : self.n_obs_steps, self.action_dim :] = True
        return trajectory, condition_mask, local_cond, global_cond

    def _action_slice(self):
        start = self.n_obs_steps if not self.oa_step_convention else self.n_obs_steps - 1
        end = start + self.n_action_steps
        return start, end

    def conditional_sample(
        self,
        condition_data: torch.Tensor,
        condition_mask: torch.Tensor,
        global_cond: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        sample = torch.randn(
            condition_data.shape,
            device=condition_data.device,
            dtype=condition_data.dtype,
            generator=generator,
        )
        times = torch.linspace(1.0, 0.0, self.num_inference_steps + 1, device=sample.device)

        for idx in range(self.num_inference_steps):
            t_now = times[idx].expand(sample.shape[0]).clamp(min=self.min_time)
            t_next = times[idx + 1].expand(sample.shape[0]).clamp(min=0.0)

            sample = torch.where(condition_mask, condition_data, sample)
            alpha_now, sigma_now = self._scales(t_now)
            alpha_next, sigma_next = self._scales(t_next)
            pred_eps = self.model(sample, t_now, global_cond=global_cond)

            alpha_now = alpha_now[:, None, None]
            sigma_now = sigma_now[:, None, None]
            alpha_next = alpha_next[:, None, None]
            sigma_next = sigma_next[:, None, None]

            pred_x0 = (sample - sigma_now * pred_eps) / alpha_now.clamp(min=1e-6)
            sample = alpha_next * pred_x0 + sigma_next * pred_eps

        sample = torch.where(condition_mask, condition_data, sample)
        return sample

    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        assert "obs" in obs_dict
        nobs = self.normalizer["obs"].normalize(obs_dict["obs"])
        batch_size = nobs.shape[0]
        action_shape = (batch_size, self.horizon, self.action_dim)
        if self.pred_action_steps_only:
            action_shape = (batch_size, self.n_action_steps, self.action_dim)

        if self.obs_as_global_cond:
            cond_data = torch.zeros(action_shape, device=nobs.device, dtype=nobs.dtype)
            cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
            global_cond = nobs[:, : self.n_obs_steps].reshape(batch_size, -1)
        else:
            cond_data = torch.zeros(
                (batch_size, self.horizon, self.action_dim + self.obs_dim),
                device=nobs.device,
                dtype=nobs.dtype,
            )
            cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
            cond_data[:, : self.n_obs_steps, self.action_dim :] = nobs[:, : self.n_obs_steps]
            cond_mask[:, : self.n_obs_steps, self.action_dim :] = True
            global_cond = None

        nsample = self.conditional_sample(cond_data, cond_mask, global_cond=global_cond)
        naction_pred = nsample[..., : self.action_dim]
        action_pred = self.normalizer["action"].unnormalize(naction_pred)

        if self.pred_action_steps_only:
            action = action_pred
        else:
            start, end = self._action_slice()
            action = action_pred[:, start:end]

        result = {
            "action": action,
            "action_pred": action_pred,
            "action_pred_normalized": naction_pred,
        }
        if not self.obs_as_global_cond:
            nobs_pred = nsample[..., self.action_dim :]
            result["obs_pred"] = self.normalizer["obs"].unnormalize(nobs_pred)
        return result

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        nbatch = self.normalizer.normalize(batch)
        obs = nbatch["obs"]
        action = nbatch["action"]
        trajectory, condition_mask, _, global_cond = self._build_inputs(obs, action)

        batch_size = trajectory.shape[0]
        noise = torch.randn_like(trajectory)
        t = torch.rand(batch_size, device=trajectory.device, dtype=trajectory.dtype)
        t = t * (1.0 - self.min_time) + self.min_time
        alpha, sigma = self._scales(t)
        noisy = alpha[:, None, None] * trajectory + sigma[:, None, None] * noise
        noisy = torch.where(condition_mask, trajectory, noisy)

        pred_eps = self.model(noisy, t, global_cond=global_cond)
        loss_mask = (~condition_mask).to(pred_eps.dtype)
        loss = F.mse_loss(pred_eps, noise, reduction="none")
        loss = loss * loss_mask
        loss = loss.reshape(loss.shape[0], -1).mean(dim=-1)
        return loss.mean()
