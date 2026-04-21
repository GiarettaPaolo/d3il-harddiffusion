import numpy as np
import torch

from d3il_exps.model.common.normalizer import LinearNormalizer
from d3il_exps.model.diffusion.conditional_unet1d import ConditionalUnet1D
from d3il_exps.policy.continuous_time_diffusion_unet_lowdim_policy import (
    ContinuousTimeDiffusionUnetLowdimPolicy,
)


def test_policy_loss_and_prediction_shapes():
    model = ConditionalUnet1D(input_dim=2, global_cond_dim=8, down_dims=[32, 64], diffusion_step_embed_dim=32)
    policy = ContinuousTimeDiffusionUnetLowdimPolicy(
        model=model,
        horizon=6,
        obs_dim=4,
        action_dim=2,
        n_action_steps=3,
        n_obs_steps=2,
        num_inference_steps=4,
    )
    normalizer = LinearNormalizer().fit(
        {
            "obs": np.random.randn(20, 4).astype(np.float32),
            "action": np.random.randn(20, 2).astype(np.float32),
        }
    )
    policy.set_normalizer(normalizer)

    batch = {
        "obs": torch.randn(5, 6, 4),
        "action": torch.randn(5, 6, 2),
    }
    loss = policy.compute_loss(batch)
    assert loss.ndim == 0
    result = policy.predict_action({"obs": torch.randn(2, 2, 4)})
    assert result["action"].shape == (2, 3, 2)
