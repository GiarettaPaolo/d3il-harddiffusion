import pathlib
import sys

import hydra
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
    workspace.run()


if __name__ == "__main__":
    main()
