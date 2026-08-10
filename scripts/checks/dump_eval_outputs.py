"""Stage-2B refactor check, dump side: run the eval-path graph on a fixed seeded input
and save the intermediate tensors for comparison across codebases.

Works against BOTH the pre-refactor and the slotted codebase (point --configs/PYTHONPATH
at the respective tree): it only relies on the interfaces that are identical across the
two — ``instantiate(cfg.detector)``, ``det.mono_core(dict(image=..., training=False))``
returning ``(feat, depth)``, and ``det.bbox_head(dict(...))`` returning ``(cls, reg)``.

The input is deterministic noise — equivalence here is mathematical (same weights, same
ops => same outputs), so no real data is needed and the data pipeline stays out of scope.
Disable flash attention via --overrides on both sides for reproducible kernels.

Usage:
    # old side (worktree; weights come from the monolith via --ckpt):
    PYTHONPATH=<old>/src PROJECT_ROOT=<old> python scripts/checks/dump_eval_outputs.py \
        --configs <old>/configs --ckpt <old>/checkpoints/MonoWAD_3D.pth --out /tmp/old.pt \
        --overrides detector.network_cfg.mono_backbone.flash_attn=false
    # new side (weights come from the per-component files via the config):
    PYTHONPATH=<new>/src PROJECT_ROOT=<new> python scripts/checks/dump_eval_outputs.py \
        --configs <new>/configs --out /tmp/new.pt \
        --overrides detector/enhancer=diffusion detector/teacher=none \
                    detector.enhancer.module.flash_attn=false
"""
from __future__ import annotations

import argparse

import hydra
import torch
from hydra import compose, initialize_config_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--ckpt", default=None,
                        help="monolithic state_dict to load (pre-refactor side only)")
    parser.add_argument("--overrides", nargs="*", default=[])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    with initialize_config_dir(config_dir=args.configs, version_base=None):
        cfg = compose(config_name="config", overrides=args.overrides)
    det = hydra.utils.instantiate(cfg.detector)

    if args.ckpt:
        sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and not any(torch.is_tensor(v) for v in sd.values()):
            for cand in ("state_dict", "model_state_dict", "model", "net"):
                if isinstance(sd.get(cand), dict):
                    sd = sd[cand]
                    break
        sd = {(k[len("detector."):] if k.startswith("detector.") else k): v for k, v in sd.items()}
        result = det.load_state_dict(sd, strict=False)
        print(f"loaded {args.ckpt}: missing={len(result.missing_keys)} "
              f"unexpected={len(result.unexpected_keys)}")

    det = det.eval().to(args.device)

    torch.manual_seed(0)
    img = torch.randn(1, 3, 288, 1280, device=args.device)
    # a standard KITTI P2 (numerics only matter for determinism, not realism)
    P2 = torch.tensor([[[721.5377, 0.0, 609.5593, 44.85728],
                        [0.0, 721.5377, 172.854, 0.2163791],
                        [0.0, 0.0, 1.0, 0.002745884]]], device=args.device)

    with torch.no_grad():
        feat, depth = det.mono_core(dict(image=img, P2=P2, foggy=None, training=False))
        cls_preds, reg_preds = det.bbox_head(dict(features=feat, P2=P2, image=img))

    torch.save(
        {"feat": feat.cpu(), "depth": depth.cpu(),
         "cls": cls_preds.cpu(), "reg": reg_preds.cpu()},
        args.out,
    )
    print(f"wrote {args.out}: feat {tuple(feat.shape)}, depth {tuple(depth.shape)}, "
          f"cls {tuple(cls_preds.shape)}, reg {tuple(reg_preds.shape)}")


if __name__ == "__main__":
    main()
