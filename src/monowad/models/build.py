"""Component loading + freezing helpers for the slotted MonoWAD core.

``load_component`` is the uniform Hydra entrypoint for slot components (WC, enhancers,
the teacher's internals): Hydra recursively instantiates the ``module`` node, then this
loads its per-component checkpoint (or leaves random init when ``ckpt`` is null) and
optionally freezes it.

Freezing means more than ``requires_grad_(False)``: DLA is full of BatchNorm and
``trainer.fit()`` calls ``module.train()``, which would keep updating running stats in
"frozen" parts. Frozen modules are therefore tagged ``_always_eval``; the ``train()``
overrides on ``MonoWAD`` / ``MonoWAD_3D`` call ``apply_always_eval`` after the default
recursive mode switch to force every tagged subtree back to eval.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def freeze_(module: nn.Module) -> nn.Module:
    """Freeze in place: no grads, eval mode, tagged for the always-eval registry."""
    module.requires_grad_(False)
    module.eval()
    module._always_eval = True
    return module


def apply_always_eval(root: nn.Module) -> None:
    """Force every ``_always_eval``-tagged submodule (and its subtree) back to eval."""
    for m in root.modules():
        if getattr(m, "_always_eval", False):
            m.eval()


def load_state(module: nn.Module, ckpt: str) -> None:
    """Strict full-module load of a per-component file from split_checkpoint.py."""
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    module.load_state_dict(sd)


def load_partial(module: nn.Module, ckpt: str, prefixes: tuple[str, ...]) -> None:
    """Load a per-component file whose keys cover a *subset* of ``module``'s state dict
    (backbone_neck.pth / detection_stack.pth into the core, head.pth into the detector).
    Strict within scope: keys outside ``prefixes``, unexpected keys, or missing keys
    under ``prefixes`` are all errors."""
    # explicit raises, not asserts: load-bearing validation must survive python -O
    prefixes = tuple(prefixes)
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    outside = [k for k in sd if not k.startswith(prefixes)]
    if outside:
        raise RuntimeError(f"{ckpt}: keys outside {prefixes}: {outside[:5]}")
    result = module.load_state_dict(sd, strict=False)
    if result.unexpected_keys:
        raise RuntimeError(f"{ckpt}: unexpected keys: {result.unexpected_keys[:5]}")
    missing = [k for k in result.missing_keys if k.startswith(prefixes)]
    if missing:
        raise RuntimeError(f"{ckpt}: missing keys under {prefixes}: {missing[:5]}")


def load_component(module: nn.Module, ckpt: str | None = None, freeze: bool = False) -> nn.Module:
    if ckpt:
        load_state(module, ckpt)
    if freeze:
        freeze_(module)
    return module
