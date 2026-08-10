"""Evaluation entrypoint.  python scripts/eval.py ckpt_path=...

Loads a trained checkpoint and runs validation / KITTI AP evaluation.
"""
from monowad.utils.quiet import quiet_noise

quiet_noise()

import pyrootutils

root = pyrootutils.setup_root(
    __file__, indicator=".project-root", pythonpath=False, dotenv=True
)

import hydra
import pytorch_lightning as pl
from omegaconf import DictConfig

from monowad.data.datamodule import KittiDataModule
from monowad.module import MonoWADModule


@hydra.main(version_base=None, config_path=str(root / "configs"), config_name="config")
def main(cfg: DictConfig) -> None:
    datamodule = KittiDataModule(cfg)
    if cfg.ckpt_path is None:
        # No fine-tuning run to load — build straight from cfg, which warm-starts
        # each submodule from its own composition-yaml `ckpt:` (checkpoints/components/,
        # split from the original MonoWAD_3D.pth by scripts/split_checkpoint.py).
        model = MonoWADModule(cfg)
    else:
        model = MonoWADModule.load_from_checkpoint(cfg.ckpt_path, cfg=cfg, weights_only=False)
    trainer: pl.Trainer = hydra.utils.instantiate(cfg.trainer, logger=False)
    trainer.validate(model, datamodule=datamodule)


if __name__ == "__main__":
    main()
