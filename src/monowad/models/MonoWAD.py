"""MonoWAD core with slotted middle stages (ADR 0006).

Backbone (DLA-102) + neck (DLAUp) are hard-wired: always built, always loaded from
``backbone_neck.pth`` when given, always frozen. WC / enhancer / teacher arrive as
Hydra-instantiated modules (or ``None`` for an absent slot); DFE/DPE/DTR + depth_embed +
img_conv are always in the graph with per-config load/freeze.

Loss terms are returned as a dict — active components contribute their terms, absent
components' terms never appear; the LightningModule applies ``cfg.loss.weights``.
"""
import torch.nn as nn
import torch

from .backbone.dla import dla102
from .backbone.dlaup import DLAUp
from .build import apply_always_eval, freeze_, load_partial
from .dfe import DepthAwareFE
from .dpe import DepthAwarePosEnc
from .dtr import DepthAwareTransformer


class MonoWAD(nn.Module):
    def __init__(
        self,
        backbone_arguments=dict(),
        wc=None,
        enhancer=None,
        teacher=None,
        head_input="student",
        backbone_neck=None,       # {ckpt: <path or null>}
        detection_stack=None,     # {ckpt: <path or null>, freeze: bool}
    ):
        super(MonoWAD, self).__init__()
        if head_input not in ("student", "teacher"):
            raise ValueError(f"head_input must be 'student' or 'teacher', got {head_input!r}")
        # a mis-packaged `none` slot config composes to an empty dict, which would pass
        # `is not None` checks and blow up mid-forward — refuse anything that isn't a module
        for name, slot in (("wc", wc), ("enhancer", enhancer), ("teacher", teacher)):
            if slot is not None and not isinstance(slot, nn.Module):
                raise TypeError(
                    f"{name} slot must be an nn.Module or None, got {type(slot).__name__} "
                    "(a `none` slot config must compose the key to null, not an empty dict)"
                )
        # both enhancers cross-attend to the codebook; wc=none is only legal with enhancer=none
        if enhancer is not None and wc is None:
            raise ValueError("an enhancer requires a WC (wc=none only composes with enhancer=none)")

        # `pretrained` controls the one-time ImageNet DLA download; irrelevant when a
        # backbone_neck ckpt is loaded (those weights overwrite it anyway).
        self.pretrained = bool(backbone_arguments.get("pretrained", True))
        self.backbone = dla102(pretrained=self.pretrained, return_levels=True)
        channels = self.backbone.channels
        self.first_level = 3
        scales = [2**i for i in range(len(channels[self.first_level:]))]
        self.neck = DLAUp(channels[self.first_level:], scales_list=scales)

        self.output_channel_num = 256
        self.dpe = DepthAwarePosEnc(self.output_channel_num)
        self.depth_embed = nn.Embedding(100, self.output_channel_num)
        self.dtr = DepthAwareTransformer(self.output_channel_num)
        self.dfe = DepthAwareFE(self.output_channel_num)
        self.img_conv = nn.Conv2d(self.output_channel_num, self.output_channel_num, kernel_size=3, padding=1)

        self.wc = wc
        self.enhancer = enhancer
        self.teacher = teacher
        self.head_input = head_input

        if backbone_neck is not None and backbone_neck.get("ckpt"):
            load_partial(self, backbone_neck["ckpt"], ("backbone.", "neck."))
        freeze_(self.backbone)
        freeze_(self.neck)

        if detection_stack is not None:
            if detection_stack.get("ckpt"):
                load_partial(
                    self,
                    detection_stack["ckpt"],
                    ("dfe.", "dpe.", "dtr.", "depth_embed.", "img_conv."),
                )
            if detection_stack.get("freeze", False):
                for m in (self.dfe, self.dpe, self.dtr, self.depth_embed, self.img_conv):
                    freeze_(m)

    def train(self, mode=True):
        super().train(mode)
        apply_always_eval(self)
        return self

    def _extract(self, image):
        feat = self.backbone(image)
        return self.neck(feat[self.first_level:])

    def forward(self, x):
        training = x["training"]
        run_detection = x.get("run_detection", True)
        clear_feat = self._extract(x["image"])
        losses = {}

        if not training:
            cond = self.wc(clear_feat) if self.wc is not None else None
            feat = clear_feat if self.enhancer is None else self.enhancer.enhance(clear_feat, cond)
        else:
            foggy_feat = self._extract(x["foggy"])

            cond = None                                            # 1. conditioning
            if self.wc is not None:
                if self.wc.training:      # trainable WC: paired forward + ckr loss
                    cond, losses["ckr"] = self.wc(clear_feat, foggy_feat)
                else:                     # frozen WC (always-eval): inference path, no ckr
                    cond = self.wc(foggy_feat)

            teacher_feat = None                                    # 2. teacher (train-only)
            if self.teacher is not None:
                with torch.no_grad():
                    teacher_feat = self.teacher.enhance(foggy_feat)

            if self.enhancer is None:                              # 3. enhancement
                feat = clear_feat                                  #    identity when absent
            else:
                student_out = None
                if self.head_input == "teacher" and teacher_feat is not None:
                    feat = teacher_feat   # skip the student rollout for the head
                else:
                    # roll the student only when someone consumes it (head or distill)
                    if run_detection or teacher_feat is not None:
                        student_out = self.enhancer.enhance(foggy_feat, cond)
                    feat = student_out
                losses.update(self.enhancer.losses(
                    clear=clear_feat, foggy=foggy_feat, cond=cond,
                    teacher=teacher_feat, student_out=student_out,
                ))

        if training and not run_detection:  # warmup: no DFE/DPE/DTR (head skipped upstream)
            return None, None, losses

        N, C, H, W = feat.shape                                    # 4. detection stack

        depth, depth_guide, depth_feat = self.dfe(feat)

        depth_feat = depth_feat.permute(0, 2, 3, 1).view(N, H*W, C)

        depth_guide = depth_guide.argmax(1)
        depth_emb = self.depth_embed(depth_guide).view(N, H*W, C)
        depth_emb = self.dpe(depth_emb, (H, W))

        img_feat = feat + self.img_conv(feat)
        img_feat = img_feat.view(N, H*W, C)
        out_feat = self.dtr(depth_feat, img_feat, depth_emb)
        out_feat = out_feat.permute(0, 2, 1).view(N, C, H, W)
        if training:
            return out_feat, depth, losses
        else:
            return out_feat, depth
