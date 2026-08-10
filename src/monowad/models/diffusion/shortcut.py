"""Shortcut flow-matching enhancer (the distillation student).

Frans et al. shortcut-model formulation on the 256-ch 36x160 neck-feature space: a
(t, d)-conditioned U-Net predicting the flow foggy -> clean, trained with flow-matching
grounding + d/2-recursion self-consistency, plus an output-level ``distill`` term against
the frozen teacher when one is present.

Based on dev_logs/shortcut_diffusion_reference.py with the deliberate deviations recorded
in dev_logs/shortcut_modularization_plan.md ("Shortcut training internals"): paper d/2
recursion instead of the reference's d=0 bootstrap, no [0,1]<->[-1,1] normalization (neck
features, not images), t and d scaled by M before the sinusoidal embeddings, NaN guards
on both loss subsets, grad-enabled ``enhance`` (the distill/head path backprops through
it), and codebook conditioning required.
"""
from __future__ import annotations

from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .denoising_diffusion_pytorch import (
    Attention,
    CrossAttention,
    Downsample,
    LinearAttention,
    ResnetBlock,
    SinusoidalPosEmb,
    Upsample,
    cast_tuple,
    divisible_by,
)


class ShortcutUnet(nn.Module):
    """The diffusion U-Net re-based on (t, d) conditioning: a second sinusoidal MLP
    embeds the step size d and is summed with the time embedding. t and d arrive in
    [0, 1] and are multiplied by ``emb_scale`` (= M) before embedding — base-10000
    sinusoids over raw [0, 1] inputs barely resolve 1/M differences (the legacy
    diffusion embeds integer timesteps 0..14, this restores that resolution).
    Codebook conditioning is required (mid cross-attention)."""

    def __init__(
        self,
        dim: int,
        dim_mults=(1, 2, 4),
        channels: int = 256,
        resnet_block_groups: int = 8,
        attn_dim_head: int = 32,
        attn_heads: int = 4,
        full_attn=(False, False, True),
        flash_attn: bool = True,
        codebook_dim: int = 256,
        emb_scale: float = 16.0,
    ) -> None:
        super().__init__()
        dim_mults = tuple(dim_mults)
        self.channels = channels
        self.emb_scale = float(emb_scale)
        self.init_conv = nn.Conv2d(channels, dim, 7, padding=3)

        dims = [dim, *map(lambda m: dim * m, dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))
        block_klass = partial(ResnetBlock, groups=resnet_block_groups)

        time_dim = dim * 4
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(dim),
            nn.Linear(dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )
        self.step_mlp = nn.Sequential(
            SinusoidalPosEmb(dim),
            nn.Linear(dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )

        num_stages = len(dim_mults)
        full_attn = cast_tuple(tuple(full_attn), num_stages)
        attn_heads = cast_tuple(attn_heads, num_stages)
        attn_dim_head = cast_tuple(attn_dim_head, num_stages)
        assert len(full_attn) == num_stages
        FullAttention = partial(Attention, flash=flash_attn)

        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])
        num_resolutions = len(in_out)

        for ind, ((dim_in, dim_out), layer_full_attn, layer_attn_heads, layer_attn_dim_head) in enumerate(
            zip(in_out, full_attn, attn_heads, attn_dim_head)
        ):
            is_last = ind >= (num_resolutions - 1)
            attn_klass = FullAttention if layer_full_attn else LinearAttention
            self.downs.append(nn.ModuleList([
                block_klass(dim_in, dim_in, time_emb_dim=time_dim),
                block_klass(dim_in, dim_in, time_emb_dim=time_dim),
                attn_klass(dim_in, dim_head=layer_attn_dim_head, heads=layer_attn_heads),
                Downsample(dim_in, dim_out) if not is_last else nn.Conv2d(dim_in, dim_out, 3, padding=1),
            ]))

        mid_dim = dims[-1]
        # the YAML scalars can silently break the cross-attention geometry
        if mid_dim != codebook_dim:
            raise ValueError(
                f"mid_dim ({mid_dim} = dim * dim_mults[-1]) must equal codebook_dim ({codebook_dim})"
            )
        self.mid_block1 = block_klass(mid_dim, mid_dim, time_emb_dim=time_dim)
        self.mid_attn = CrossAttention(
            mid_dim, heads=attn_heads[-1], dim_head=attn_dim_head[-1], codebook_dim=codebook_dim
        )
        self.mid_block2 = block_klass(mid_dim, mid_dim, time_emb_dim=time_dim)

        for ind, ((dim_in, dim_out), layer_full_attn, layer_attn_heads, layer_attn_dim_head) in enumerate(
            zip(*map(reversed, (in_out, full_attn, attn_heads, attn_dim_head)))
        ):
            is_last = ind == (len(in_out) - 1)
            attn_klass = FullAttention if layer_full_attn else LinearAttention
            self.ups.append(nn.ModuleList([
                block_klass(dim_out + dim_in, dim_out, time_emb_dim=time_dim),
                block_klass(dim_out + dim_in, dim_out, time_emb_dim=time_dim),
                attn_klass(dim_out, dim_head=layer_attn_dim_head, heads=layer_attn_heads),
                Upsample(dim_out, dim_in) if not is_last else nn.Conv2d(dim_out, dim_in, 3, padding=1),
            ]))

        self.final_res_block = block_klass(dim * 2, dim, time_emb_dim=time_dim)
        self.final_conv = nn.Conv2d(dim, channels, 1)

    @property
    def downsample_factor(self) -> int:
        return 2 ** (len(self.downs) - 1)

    def forward(self, x, time, codebook, d):
        """x: [B,C,H,W] features; time, d: [B] in [0,1]; codebook: [B,C,H,W]."""
        if codebook is None:
            raise ValueError("ShortcutUnet requires WC conditioning (wc=none is only legal with enhancer=none)")
        if not all(divisible_by(s, self.downsample_factor) for s in x.shape[-2:]):
            raise ValueError(f"input dims {x.shape[-2:]} must be divisible by {self.downsample_factor}")

        x = self.init_conv(x)
        r = x.clone()

        cond_emb = self.time_mlp(time * self.emb_scale) + self.step_mlp(d * self.emb_scale)

        h = []
        for block1, block2, attn, downsample in self.downs:
            x = block1(x, cond_emb)
            h.append(x)
            x = block2(x, cond_emb)
            x = attn(x) + x
            h.append(x)
            x = downsample(x)

        x = self.mid_block1(x, cond_emb)
        x = self.mid_attn(x, codebook) + x
        x = self.mid_block2(x, cond_emb)

        for block1, block2, attn, upsample in self.ups:
            x = torch.cat((x, h.pop()), dim=1)
            x = block1(x, cond_emb)
            x = torch.cat((x, h.pop()), dim=1)
            x = block2(x, cond_emb)
            x = attn(x) + x
            x = upsample(x)

        x = torch.cat((x, r), dim=1)
        x = self.final_res_block(x, cond_emb)
        return self.final_conv(x)


class ShortcutEnhancer(nn.Module):
    """Enhancer-interface wrapper: flow + self_consistency (+ distill) losses and the
    Euler-rollout ``enhance``."""

    def __init__(
        self,
        dim: int = 64,
        dim_mults=(1, 2, 4),
        full_attn=(False, False, True),
        channels: int = 256,
        attn_heads: int = 4,
        attn_dim_head: int = 32,
        resnet_block_groups: int = 8,
        flash_attn: bool = True,
        codebook_dim: int = 256,
        max_steps: int = 16,
        flow_ratio: float = 0.75,
        flow_ratio_warmup_start: float = 1.0,
        flow_ratio_warmup_epochs: int = 0,
        steps: int = 1,
        train_steps: int = 1,
    ) -> None:
        super().__init__()
        if max_steps < 2 or (max_steps & (max_steps - 1)) != 0:
            raise ValueError(f"max_steps (M) must be a power of two >= 2, got {max_steps}")
        self.model = ShortcutUnet(
            dim=dim,
            dim_mults=tuple(dim_mults),
            channels=channels,
            resnet_block_groups=resnet_block_groups,
            attn_dim_head=attn_dim_head,
            attn_heads=attn_heads,
            full_attn=tuple(full_attn),
            flash_attn=flash_attn,
            codebook_dim=codebook_dim,
            emb_scale=max_steps,
        )
        self.M = max_steps
        # flow_ratio anneals warmup_start -> flow_ratio over flow_ratio_warmup_epochs (see
        # set_epoch): early self-consistency targets are built by calling the model on
        # itself (v1/v2 in `losses`), which is a noisy bootstrap before the flow-matching
        # branch has taught it anything like a sane local velocity field.
        self._flow_ratio_final = float(flow_ratio)
        self._flow_ratio_warmup_start = float(flow_ratio_warmup_start)
        self._flow_ratio_warmup_epochs = int(flow_ratio_warmup_epochs)
        self.set_epoch(0)
        self.steps = int(steps)              # val-time Euler steps
        self.train_steps = int(train_steps)  # the differentiable rollout (distill / head input)

    def set_epoch(self, epoch: int) -> None:
        """Called once per train epoch (see MonoWADModule.on_train_epoch_start) to anneal
        flow_ratio linearly from flow_ratio_warmup_start down to the configured flow_ratio
        over flow_ratio_warmup_epochs. flow_ratio_warmup_epochs=0 disables it (flow_ratio
        is constant at the configured value from epoch 0, the old behavior)."""
        if self._flow_ratio_warmup_epochs <= 0:
            self.flow_ratio = self._flow_ratio_final
            return
        frac = min(1.0, epoch / self._flow_ratio_warmup_epochs)
        self.flow_ratio = self._flow_ratio_warmup_start + frac * (
            self._flow_ratio_final - self._flow_ratio_warmup_start
        )

    def enhance(self, feat: torch.Tensor, cond: torch.Tensor, steps: int | None = None) -> torch.Tensor:
        """Euler rollout from t=0. Grad-enabled on purpose: the distill loss and (post-
        warmup, head_input=student) the detection losses backprop through it; validation
        runs under no_grad anyway.

        Each step is wrapped in gradient checkpointing when a graph is actually being
        built (training, grad enabled): the U-Net's intermediate activations for step i
        are freed right after producing x_{i+1} and recomputed on the backward pass,
        instead of all `steps` copies staying resident at once. Trades one extra forward
        pass for O(1) instead of O(steps) activation memory."""
        if steps is None:
            steps = self.train_steps if self.training else self.steps
        b, device = feat.shape[0], feat.device
        dt = 1.0 / steps
        d = torch.full((b,), dt, device=device)
        use_checkpoint = self.training and torch.is_grad_enabled()
        x = feat
        for i in range(steps):
            t = torch.full((b,), i * dt, device=device)
            if use_checkpoint:
                x = x + dt * checkpoint(self.model, x, t, cond, d, use_reentrant=False)
            else:
                x = x + dt * self.model(x, t, cond, d)
        return x

    def _sample_t_d(self, b: int, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """flow_ratio of the batch grounds the flow (d=0, t ~ U[0,1]); the rest trains
        self-consistency with d in {2/M, ..., 1} (powers of two, so d/2 stays on the
        grid) and t = k*d on the grid with t + d <= 1."""
        num_flow = int(b * self.flow_ratio)
        d = torch.zeros(b, device=device)
        num_shortcut = b - num_flow
        if num_shortcut:
            log2_m = int(torch.log2(torch.tensor(float(self.M))).item())
            exponents = torch.randint(1, log2_m + 1, (num_shortcut,), device=device)
            d[num_flow:] = (2.0 ** exponents.float()) / self.M

        t = torch.rand(b, device=device)
        mask = d > 0
        if mask.any():
            # snap t to the d-grid, leaving room for the full jump: t in {0, d, ..., 1-d}
            valid_steps = ((1.0 - d[mask]) / d[mask]).floor()
            k = torch.rand(int(mask.sum()), device=device) * (valid_steps + 1)
            t[mask] = k.floor() * d[mask]
        return t, d, mask

    def losses(self, clear, foggy, cond, teacher=None, student_out=None) -> dict:
        b, device = clear.shape[0], clear.device
        t, d, mask = self._sample_t_d(b, device)
        view = (b, 1, 1, 1)
        x_t = (1 - t.view(view)) * foggy + t.view(view) * clear

        pred = self.model(x_t, t, cond, d)

        with torch.no_grad():
            target = clear - foggy  # grounding target: the straight flow
            if mask.any():
                # d/2 recursion (Frans et al.): the d-jump learns from two d/2-jumps
                half = d[mask] / 2
                half_view = half.view(-1, 1, 1, 1)
                x_s, t_s, cond_s = x_t[mask], t[mask], cond[mask]
                v1 = self.model(x_s, t_s, cond_s, half)
                x_mid = x_s + v1 * half_view
                v2 = self.model(x_mid, t_s + half, cond_s, half)
                target[mask] = 0.5 * (v1 + v2)

        # per-subset MSE with empty-subset guards (int(0.75*b) = 0 at b=1)
        zero = pred.sum() * 0.0
        flow = F.mse_loss(pred[~mask], target[~mask]) if (~mask).any() else zero
        self_consistency = F.mse_loss(pred[mask], target[mask]) if mask.any() else zero
        out = {"flow": flow, "self_consistency": self_consistency}

        if teacher is not None:
            if student_out is None:  # e.g. head_input=teacher, or warmup shares no rollout
                student_out = self.enhance(clear, cond)
            out["distill"] = F.mse_loss(student_out, teacher)
        return out
