"""Sealed frozen teacher for output-level distillation.

ADR 0006: the teacher owns its *own* pretrained WC + diffusion copies — the pretrained
diffusion needs its original WC conditioning to produce in-distribution targets, and the
student-side WC may be fresh or drifting mid-run, so sharing it would silently corrupt
the distillation targets. Training-only, ``no_grad``, contributes no loss terms of its
own; validation never runs it.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .build import freeze_


class FrozenTeacher(nn.Module):
    """Pretrained WC + diffusion fused into a distillation-target generator.

    ``wc`` / ``diffusion`` arrive Hydra-instantiated (via ``load_component`` with their
    pretrained ckpts); sealing (no grads + permanent eval) is enforced here regardless
    of how they were configured.
    """

    def __init__(self, wc: nn.Module, diffusion: nn.Module) -> None:
        super().__init__()
        self.wc = wc
        self.diffusion = diffusion
        freeze_(self)

    def train(self, mode: bool = True):
        # sealed: never leaves eval, whatever the trainer does
        return super().train(False)

    @torch.no_grad()
    def enhance(self, clear_feat: torch.Tensor) -> torch.Tensor:
        return self.diffusion.enhance(clear_feat, self.wc(clear_feat))
