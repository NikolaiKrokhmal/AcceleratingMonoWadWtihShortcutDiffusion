"""Stage-2A refactor check: the composed slotted detector holds byte-identical weights
to the original monolithic MonoWAD_3D.pth.

Composes the regression-baseline config (wc=pretrained enhancer=diffusion teacher=none),
which loads every per-component file from split_checkpoint.py, then compares every tensor
of the new detector's state_dict against the monolith under the inverse key map:

    mono_core.wc.*                  <-> mono_core.codebook.*
    mono_core.enhancer.diffusion.*  <-> mono_core.diffusion.*
    everything else                 <-> identical keys

Old keys not covered by the map must be exactly the mono_core.unet.* duplicate view.

Usage (from my_implementation/, CPU is fine):
    python scripts/checks/check_weight_equivalence.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import hydra
import torch
from hydra import compose, initialize_config_dir

ROOT = Path(__file__).resolve().parents[2]


def unwrap(sd: dict) -> dict:
    if isinstance(sd, dict) and not any(torch.is_tensor(v) for v in sd.values()):
        for cand in ("state_dict", "model_state_dict", "model", "net"):
            if isinstance(sd.get(cand), dict):
                sd = sd[cand]
                break
    return {(k[len("detector."):] if k.startswith("detector.") else k): v for k, v in sd.items()}


def to_old_key(k: str) -> str:
    if k.startswith("mono_core.wc."):
        return "mono_core.codebook." + k[len("mono_core.wc."):]
    if k.startswith("mono_core.enhancer.diffusion."):
        return "mono_core.diffusion." + k[len("mono_core.enhancer.diffusion."):]
    return k


def main() -> int:
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        cfg = compose(
            config_name="config",
            overrides=["detector/enhancer=diffusion", "detector/teacher=none"],
        )
    det = hydra.utils.instantiate(cfg.detector)
    new_sd = det.state_dict()
    old_sd = unwrap(torch.load(ROOT / "checkpoints/MonoWAD_3D.pth",
                               map_location="cpu", weights_only=False))

    unmapped, mismatched = [], []
    for k, v in new_sd.items():
        ok = to_old_key(k)
        if ok not in old_sd:
            unmapped.append((k, ok))
        elif not torch.equal(v, old_sd[ok]):
            mismatched.append(k)

    covered = {to_old_key(k) for k in new_sd}
    leftover = [k for k in old_sd if k not in covered]
    non_dup_leftover = [k for k in leftover if not k.startswith("mono_core.unet.")]

    print(f"new tensors: {len(new_sd)} | old tensors: {len(old_sd)}")
    print(f"unmapped new keys: {len(unmapped)}  {unmapped[:5]}")
    print(f"value mismatches:  {len(mismatched)}  {mismatched[:5]}")
    print(f"old keys uncovered: {len(leftover)} "
          f"(expected: only the mono_core.unet.* duplicates; non-duplicates: {non_dup_leftover[:5]})")

    ok = not unmapped and not mismatched and not non_dup_leftover
    print("PASS: composed detector is byte-identical to the monolith" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
