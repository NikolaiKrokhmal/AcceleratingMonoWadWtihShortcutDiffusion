"""Cosmetic noise suppression shared by scripts/train.py and scripts/eval.py.

Must be called BEFORE the heavy imports (pytorch_lightning, numba-jitted eval kernels,
etc.) in each entrypoint — some of the warnings this silences fire at import time.
Set MONOWAD_VERBOSE=1 to restore everything (e.g. when debugging).
"""
import logging
import os
import warnings


def quiet_noise() -> None:
    if os.environ.get("MONOWAD_VERBOSE"):
        return

    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", module="pytorch_lightning")
    try:
        from numba.core.errors import NumbaPerformanceWarning

        warnings.filterwarnings("ignore", category=NumbaPerformanceWarning)
    except ImportError:
        pass
    # numba's CUDA driver chatter ("init", "add pending dealloc ...") is INFO logging,
    # not warnings — silence it at the logger.
    logging.getLogger("numba").setLevel(logging.WARNING)
    # cuDNN's TF32 kernels for 1x1 convs (e.g. dfe.py's conv2, wc.py's quant_conv) hand
    # back channels_last-strided grads even under plain fp32; DDP's bucket view is
    # contiguous. Harmless here since the spatial dims are both size 1 (channels_last and
    # contiguous address the same memory), so it's just a stride-equality false positive.
    warnings.filterwarnings(
        "ignore",
        message=r"Grad strides do not match bucket view strides",
        category=UserWarning,
    )
    # DDPStrategy(find_unused_parameters=True) (configs/trainer/default.yaml, needed for
    # the detection-head warmup gate in MonoWADModule) makes DDP's Reducer hold
    # AccumulateGrad references across iterations, which trips this stream-mismatch
    # warning every step. Expected given find_unused_parameters, not a bug.
    import torch

    torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch(False)
