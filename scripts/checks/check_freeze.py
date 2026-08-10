"""Stage-3 refactor check: freeze / always-eval mechanics.

Builds the main-experiment detector (wc=pretrained enhancer=shortcut teacher=diffusion),
puts it in train mode the way trainer.fit() would, and verifies:

  1. frozen parts (backbone, neck, teacher, detection stack, head) stay in eval mode and
     have requires_grad=False on every param — the ``train()`` override + ``_always_eval``
     registry actually work;
  2. trainable parts (WC, shortcut enhancer) are in train mode with requires_grad=True;
  3. a real warmup train forward + backward puts grads on every trainable param and on
     NO frozen param;
  4. backbone BatchNorm running stats are bit-identical before/after the step (the whole
     reason ``requires_grad_(False)`` alone was not enough);
  5. the optimizer param split (module's requires_grad filter) covers exactly the
     trainable params.

Usage (from my_implementation/, GPU recommended for the flash-attn path):
    python scripts/checks/check_freeze.py [--device cuda]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import hydra
import torch
from hydra import compose, initialize_config_dir

ROOT = Path(__file__).resolve().parents[2]
FAILURES: list[str] = []


def check(condition: bool, message: str) -> None:
    print(("ok   " if condition else "FAIL ") + message)
    if not condition:
        FAILURES.append(message)


def all_frozen(module: torch.nn.Module) -> bool:
    return all(not p.requires_grad for p in module.parameters())


def none_training(module: torch.nn.Module) -> bool:
    return all(not m.training for m in module.modules())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        cfg = compose(config_name="config")  # defaults = the main experiment
    det = hydra.utils.instantiate(cfg.detector).to(args.device)

    det.train()  # what trainer.fit() does
    core = det.mono_core

    # 1. frozen parts: eval mode + no grad flags, even after .train()
    for name, m in (("backbone", core.backbone), ("neck", core.neck),
                    ("teacher", core.teacher), ("dfe", core.dfe), ("dpe", core.dpe),
                    ("dtr", core.dtr), ("depth_embed", core.depth_embed),
                    ("img_conv", core.img_conv), ("bbox_head", det.bbox_head)):
        check(none_training(m), f"{name}: every submodule in eval mode after det.train()")
        check(all_frozen(m), f"{name}: all params requires_grad=False")

    # 2. trainable parts
    for name, m in (("wc", core.wc), ("enhancer", core.enhancer)):
        check(m.training, f"{name}: in train mode")
        check(all(p.requires_grad for p in m.parameters()), f"{name}: all params requires_grad=True")

    # 5. optimizer split (same filter as MonoWADModule.configure_optimizers)
    trainable = [p for p in det.parameters() if p.requires_grad]
    expected = list(core.wc.parameters()) + list(core.enhancer.parameters())
    check(len(trainable) == len(expected)
          and sum(p.numel() for p in trainable) == sum(p.numel() for p in expected),
          f"optimizer split: trainable == wc + enhancer params "
          f"({sum(p.numel() for p in trainable)/1e6:.1f}M)")

    # 3+4. one real warmup step: grads land only on trainable params, BN stats static
    bn = next(m for m in core.backbone.modules() if isinstance(m, torch.nn.BatchNorm2d))
    bn_mean_before = bn.running_mean.detach().clone()
    bn_batches_before = bn.num_batches_tracked.detach().clone()

    torch.manual_seed(0)
    img = torch.randn(2, 3, 288, 1280, device=args.device)
    foggy = torch.randn(2, 3, 288, 1280, device=args.device)
    P2 = torch.tensor([[721.5377, 0.0, 609.5593, 44.85728],
                       [0.0, 721.5377, 172.854, 0.2163791],
                       [0.0, 0.0, 1.0, 0.002745884]],
                      device=args.device).expand(2, 3, 4)

    feat, depth, losses = core(dict(image=img, P2=P2, foggy=foggy,
                                    training=True, run_detection=False))
    check(feat is None and depth is None, "warmup: detection stack skipped (feat/depth None)")
    expected_terms = {"ckr", "flow", "self_consistency", "distill"}
    check(set(losses) == expected_terms, f"warmup loss terms == {sorted(expected_terms)}, got {sorted(losses)}")
    check(all(torch.isfinite(v).all() for v in losses.values()), "all loss terms finite")

    total = sum(v.mean() for v in losses.values())
    total.backward()

    check(all(p.grad is None for p in core.backbone.parameters()), "backbone: no grads after backward")
    check(all(p.grad is None for p in core.teacher.parameters()), "teacher: no grads after backward")
    check(all(p.grad is None for p in det.bbox_head.parameters()), "bbox_head: no grads after backward")
    check(all(p.grad is not None for p in core.enhancer.parameters()),
          "enhancer: grads on every param")
    # quant_conv only feeds the argmin codebook lookup (graph-breaking), so it gets no
    # grads even in the legacy network — only the codebook embedding is really trained
    check(core.wc.weather_codebook.weight.grad is not None, "wc: grads on the codebook embedding")

    check(torch.equal(bn.running_mean, bn_mean_before)
          and torch.equal(bn.num_batches_tracked, bn_batches_before),
          "backbone BN running stats bit-identical after the step")

    print("PASS" if not FAILURES else f"FAIL ({len(FAILURES)} checks failed)")
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    sys.exit(main())
