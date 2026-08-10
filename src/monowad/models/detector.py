"""MonoWAD top-level detector (the legacy ``MonoWAD_3D``).

Ported from visualDet3D/networks/detectors/Detector.py, now slotted (ADR 0006): the core's
middle stages (WC / enhancer / teacher) arrive as Hydra-instantiated modules via the
nested ``detector/*`` config groups; ``instantiate(cfg.detector)`` calls
``MonoWAD_3D(network_cfg=..., wc=..., enhancer=..., teacher=...)``.

I/O contract:
    train_forward -> (losses: dict, log_dict)   losses holds every weighted term
                                                (cls/reg + component terms); log_dict
                                                holds the head's unweighted breakdown.
    test_forward  -> list[(scores, bboxes, cls_indexes)], one entry per image in the batch

During warmup (``run_detection=False``) the detection stack, head, and anchor assignment
are skipped entirely; only component losses come back.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .MonoWAD import MonoWAD
from .build import apply_always_eval, freeze_, load_partial
from .heads.detection_3d_head import AnchorBasedDetection3DHead
from .losses import DepthFocalLoss, bin_depths


class MonoWAD_3D(nn.Module):
    def __init__(self, network_cfg, wc=None, enhancer=None, teacher=None) -> None:
        super().__init__()
        self.obj_types = network_cfg.obj_types
        self.build_head(network_cfg)
        self.build_core(network_cfg, wc, enhancer, teacher)

        head_load = network_cfg.get("head_load", None)
        if head_load is not None:
            if head_load.get("ckpt"):
                # depth_loss is a plain object (no params); head.pth carries bbox_head.* only
                load_partial(self, head_load["ckpt"], ("bbox_head.",))
            if head_load.get("freeze", False):
                freeze_(self.bbox_head)
        self.network_cfg = network_cfg

    def build_core(self, network_cfg, wc, enhancer, teacher):
        self.mono_core = MonoWAD(
            network_cfg.mono_backbone,
            wc=wc,
            enhancer=enhancer,
            teacher=teacher,
            head_input=network_cfg.get("head_input", "student"),
            backbone_neck=network_cfg.get("backbone_neck", None),
            detection_stack=network_cfg.get("detection_stack", None),
        )

    def build_head(self, network_cfg):
        self.bbox_head = AnchorBasedDetection3DHead(**(network_cfg.head))
        self.depth_loss = DepthFocalLoss(96)

    def train(self, mode=True):
        super().train(mode)
        apply_always_eval(self)
        return self

    def train_forward(self, left_images, annotations, P2, depth_gt=None, foggy_images=None,
                      run_detection=True):
        features, depth_output, losses = self.mono_core(
            dict(image=left_images, P2=P2, foggy=foggy_images, training=True,
                 run_detection=run_detection)
        )
        log_dict = {}
        if not run_detection:
            return losses, log_dict

        cls_preds, reg_preds = self.bbox_head(dict(features=features, P2=P2, image=left_images))
        anchors = self.bbox_head.get_anchor(left_images, P2)
        cls_loss, reg_loss, log_dict = self.bbox_head.loss(cls_preds, reg_preds, anchors, annotations, P2)

        depth_gt = bin_depths(depth_gt, mode="LID", depth_min=1, depth_max=80, num_bins=96, target=True)

        if reg_loss.mean() > 0 and depth_gt is not None and depth_output is not None:
            depth_gt = depth_gt.unsqueeze(1)
            depth_loss = 1.0 * self.depth_loss(depth_output, depth_gt)
            log_dict["depth_loss"] = depth_loss
            reg_loss = reg_loss + depth_loss  # depth folds into reg as today
        else:
            log_dict["depth_loss"] = torch.zeros_like(reg_loss)

        losses["cls"] = cls_loss.mean()
        losses["reg"] = reg_loss.mean()
        return losses, log_dict

    def test_forward(self, left_images, P2, foggy_images=None, eval_weather_type: str = "clear"):
        inputs = left_images if eval_weather_type == "clear" else foggy_images
        features, _ = self.mono_core(dict(image=inputs, P2=P2, foggy=foggy_images, training=False))

        cls_preds, reg_preds = self.bbox_head(dict(features=features, P2=P2, image=left_images))
        anchors = self.bbox_head.get_anchor(left_images, P2)
        return self.bbox_head.get_bboxes(cls_preds, reg_preds, anchors, P2, left_images)

    def forward(self, inputs, eval_weather_type: str = "clear", run_detection: bool = True):
        if isinstance(inputs, list) and len(inputs) >= 4:
            return self.train_forward(*inputs, run_detection=run_detection)
        return self.test_forward(*inputs, eval_weather_type=eval_weather_type)
