"""Enhancer slot implementations (see dev_logs/shortcut_modularization_plan.md).

Every enhancer exposes the same two methods so ``MonoWAD.forward`` never branches on
which one it holds:

    losses(clear, foggy, cond, teacher=None, student_out=None) -> dict of loss terms
    enhance(feat, cond) -> enhanced feature tensor

``DiffusionEnhancer`` wraps the legacy Unet + GaussianDiffusion; its enhancing loop is
the byte-identical port of ``MonoWAD.predict`` / ``enhancing_feature_representation``.
State-dict layout is ``diffusion.*`` to match ``diffusion.pth`` from split_checkpoint.py.
The shortcut student lives in ``diffusion/shortcut.py``.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .diffusion.denoising_diffusion_pytorch import Unet, GaussianDiffusion


class DiffusionEnhancer(nn.Module):
    def __init__(
        self,
        dim: int = 64,
        dim_mults=(1, 2, 4),
        full_attn=(False, False, True),
        channels: int = 256,
        flash_attn: bool = True,
        image_size=(36, 160),
        timesteps: int = 15,
    ) -> None:
        super().__init__()
        # tuple() guards against OmegaConf lists: cast_tuple() inside Unet would
        # otherwise wrap the whole list per stage instead of unpacking it.
        unet = Unet(
            dim=dim,
            dim_mults=tuple(dim_mults),
            full_attn=tuple(full_attn),
            channels=channels,
            flash_attn=flash_attn,
        )
        self.diffusion = GaussianDiffusion(unet, image_size=tuple(image_size), timesteps=timesteps)
        self.num_timesteps = timesteps

    def losses(self, clear, foggy, cond, teacher=None, student_out=None) -> dict:
        return {"wae": self.diffusion(clear, foggy, cond)}

    def enhance(self, feat: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Full reverse loop (legacy ``enhancing_feature_representation``)."""
        for t in reversed(range(self.num_timesteps)):
            feat, _ = self._predict(feat, t, cond)
        return feat

    def _predict(self, x: torch.Tensor, t: int, codebook: torch.Tensor):
        """One reverse step (legacy ``MonoWAD.predict``): deterministic 'noise' from the
        model's own x_start estimate instead of fresh gaussian noise."""
        b, *_, device = *x.shape, x.device
        batched_times = torch.full((b,), t, device=device, dtype=torch.long)
        model_mean, _, model_log_variance, x_start = self.diffusion.p_mean_variance(
            x=x, t=batched_times, codebook=codebook, clip_denoised=True
        )
        noise = x - x_start if t > 0 else 0
        pred_img = model_mean + (0.5 * model_log_variance).exp() * noise
        return pred_img, x_start
