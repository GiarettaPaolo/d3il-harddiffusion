import pathlib
import sys

import hydra
import torch
from omegaconf import OmegaConf


ROOT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

OmegaConf.register_new_resolver("eval", eval, replace=True)


@hydra.main(
    version_base=None,
    config_path="d3il_exps/config",
    config_name="train_continuous_time_diffusion_unet_lowdim_workspace",
)
def main(cfg):
    workspace = hydra.utils.instantiate(cfg)
    checkpoint_path = cfg.get("checkpoint")
    if checkpoint_path is None:
        raise ValueError("Set checkpoint=/path/to/checkpoint.pt")
    payload = torch.load(checkpoint_path, map_location=cfg.training.device)
    workspace.model.load_state_dict(payload["model"])
    if "normalizer" in payload:
        workspace.model.normalizer.load_state_dict(payload["normalizer"])
    else:
        workspace.model.set_normalizer(
            hydra.utils.instantiate(cfg.task.dataset).get_normalizer(mode=cfg.training.normalizer_mode)
        )
    workspace.model.to(cfg.training.device)
    runner = hydra.utils.instantiate(cfg.task.env_runner, device=cfg.training.device)
    metrics = runner.run(workspace.model)
    print(metrics)


if __name__ == "__main__":
    main()
