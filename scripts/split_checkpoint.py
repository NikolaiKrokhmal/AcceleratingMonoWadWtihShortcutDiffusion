"""One-time offline split of MonoWAD_3D.pth into per-component checkpoint files.

Phase 1 of dev_logs/shortcut_modularization_plan.md. Each output file is keyed for the
module that will load it:

    backbone_neck.pth     mono_core.{backbone,neck}.*                    strip "mono_core."
    wc.pth                mono_core.codebook.*                           strip "mono_core.codebook."
    diffusion.pth         mono_core.diffusion.*                          "mono_core." -> "" (keys become
                                                                         "diffusion.*", DiffusionEnhancer layout)
    detection_stack.pth   mono_core.{dfe,dpe,dtr,depth_embed,img_conv}.* strip "mono_core."
    head.pth              bbox_head.*                                    unchanged (MonoWAD_3D layout;
                                                                         depth_loss is a plain object, no params)

The legacy core holds the Unet twice (``mono_core.unet.*`` and ``mono_core.diffusion.model.*``),
so the duplicate view is asserted equal and split from the diffusion view only. The script
asserts full coverage (every source tensor lands in exactly one file or is a verified
duplicate) and verifies a reassembled dict is equal to the original before writing.

Usage (paths relative to my_implementation/):
    python scripts/split_checkpoint.py [--ckpt checkpoints/MonoWAD_3D.pth] [--out checkpoints/components]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

# output file -> (source key prefixes, prefix rewrite (old, new))
GROUPS: dict[str, tuple[tuple[str, ...], tuple[str, str]]] = {
    "backbone_neck.pth": (("mono_core.backbone.", "mono_core.neck."), ("mono_core.", "")),
    "wc.pth": (("mono_core.codebook.",), ("mono_core.codebook.", "")),
    "diffusion.pth": (("mono_core.diffusion.",), ("mono_core.", "")),
    "detection_stack.pth": (
        ("mono_core.dfe.", "mono_core.dpe.", "mono_core.dtr.",
         "mono_core.depth_embed.", "mono_core.img_conv."),
        ("mono_core.", ""),
    ),
    "head.pth": (("bbox_head.", "depth_loss."), ("", "")),
}
# same tensors as mono_core.diffusion.model.* — verified, then dropped
DUPLICATE_PREFIX = "mono_core.unet."
DUPLICATE_TWIN = "mono_core.diffusion.model."


def _check(condition: bool, message: str) -> None:
    """Explicit raise, not assert: these checks are the entire point of this script and
    must survive python -O."""
    if not condition:
        raise RuntimeError(message)


def load_state_dict(ckpt_path: Path) -> dict[str, torch.Tensor]:
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and not any(torch.is_tensor(v) for v in sd.values()):
        for cand in ("state_dict", "model_state_dict", "model", "net"):
            if isinstance(sd.get(cand), dict):
                sd = sd[cand]
                break
    return {(k[len("detector."):] if k.startswith("detector.") else k): v for k, v in sd.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", default="checkpoints/MonoWAD_3D.pth")
    parser.add_argument("--out", default="checkpoints/components")
    args = parser.parse_args()

    sd = load_state_dict(Path(args.ckpt))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. duplicated Unet view: every mono_core.unet.* tensor must equal its
    #    mono_core.diffusion.model.* twin, then it is dropped from the split.
    duplicates = [k for k in sd if k.startswith(DUPLICATE_PREFIX)]
    for k in duplicates:
        twin = DUPLICATE_TWIN + k[len(DUPLICATE_PREFIX):]
        _check(twin in sd, f"duplicate key {k} has no twin {twin}")
        _check(torch.equal(sd[k], sd[twin]), f"duplicate views disagree: {k} != {twin}")

    # 2. split with full-coverage accounting
    claimed: dict[str, str] = {}  # source key -> output file
    outputs: dict[str, dict[str, torch.Tensor]] = {name: {} for name in GROUPS}
    for name, (prefixes, (old, new)) in GROUPS.items():
        for k, v in sd.items():
            if k.startswith(prefixes):
                _check(k not in claimed, f"{k} claimed by both {claimed.get(k)} and {name}")
                claimed[k] = name
                _check(k.startswith(old), f"{k} does not carry rewrite prefix {old!r}")
                outputs[name][new + k[len(old):]] = v

    unclaimed = [k for k in sd if k not in claimed and not k.startswith(DUPLICATE_PREFIX)]
    _check(not unclaimed, f"keys silently dropped: {unclaimed[:10]}")

    # 3. reassemble and compare against the original
    reassembled: dict[str, torch.Tensor] = {}
    for name, (prefixes, (old, new)) in GROUPS.items():
        for k, v in outputs[name].items():
            _check(k.startswith(new), f"{k} does not carry rewrite prefix {new!r}")
            reassembled[old + k[len(new):]] = v
    for k in duplicates:
        reassembled[k] = reassembled[DUPLICATE_TWIN + k[len(DUPLICATE_PREFIX):]]
    _check(
        reassembled.keys() == sd.keys(),
        f"reassembly key drift: missing {set(sd) - set(reassembled)}, "
        f"extra {set(reassembled) - set(sd)}",
    )
    for k in sd:
        _check(torch.equal(reassembled[k], sd[k]), f"reassembly mismatch at {k}")

    for name, tensors in outputs.items():
        path = out_dir / name
        torch.save(tensors, path)
        print(f"{path}: {len(tensors)} tensors")
    print(f"source: {len(sd)} tensors, {len(duplicates)} verified unet duplicates dropped")


if __name__ == "__main__":
    main()
