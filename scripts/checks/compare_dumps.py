"""Stage-2B refactor check, compare side: assert two dump_eval_outputs.py files agree.

Usage: python scripts/checks/compare_dumps.py /tmp/old.pt /tmp/new.pt [--atol 1e-5]
"""
from __future__ import annotations

import argparse
import sys

import torch


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old")
    parser.add_argument("new")
    parser.add_argument("--atol", type=float, default=1e-5)
    args = parser.parse_args()

    old = torch.load(args.old, map_location="cpu", weights_only=True)
    new = torch.load(args.new, map_location="cpu", weights_only=True)

    ok = True
    for key in old:
        a, b = old[key], new[key]
        if a.shape != b.shape:
            print(f"{key}: SHAPE MISMATCH {tuple(a.shape)} vs {tuple(b.shape)}")
            ok = False
            continue
        diff = (a - b).abs().max().item()
        close = torch.allclose(a, b, atol=args.atol)
        print(f"{key}: max|diff| = {diff:.3e}  {'ok' if close else 'MISMATCH'}")
        ok = ok and close
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
