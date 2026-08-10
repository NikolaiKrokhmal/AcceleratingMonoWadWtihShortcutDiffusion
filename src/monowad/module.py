"""MonoWADModule — the LightningModule tying detector + optim + eval together.

Inlines the per-step logic that used to live in
``visualDet3D/networks/pipelines/{trainers,evaluators,testers}.py``. Phase 3 of PLAN.md.

What is ported here
-------------------
* ``training_step`` — build the compound annotation, run the detector's train path, and
  compose ``total = Σ cfg.loss.weights[k] · losses[k]`` from the returned loss dict.
  Detection terms (``cls``/``reg``) are gated by the warmup phase: zero before
  ``cfg.loss.detection_start_epoch`` (the detector also skips the detection stack
  forward entirely via ``run_detection=False``), then linearly ramped over
  ``cfg.loss.detection_ramp_epochs``. Gradient clipping is delegated to
  ``Trainer(gradient_clip_val=...)``; the optimizer step/zero_grad are Lightning's job.
* ``configure_optimizers`` — Adam + CosineAnnealingLR via Hydra ``instantiate``.
* ``validation_step`` — runs the detector's test path (``test_forward``) so validation
  exercises the full inference graph and surfaces the detection count. It is a runnable
  sanity pass.

* ``validation_step`` / ``on_validation_epoch_*`` — the body of legacy ``test_one`` +
  ``evaluate_kitti_obj``: run the detector's test path once for the whole batch (only
  the final NMS/decode inside ``get_bboxes`` loops per image), then per frame back-project
  the 3D state to camera coords, remap the 2D box to *original* KITTI resolution via
  ``original_P`` vs the post-resize ``P2``, and write a KITTI result ``.txt``. At epoch
  end the numba KITTI evaluator scores AP and the headline numbers are logged. Controlled
  by ``cfg.eval`` (set ``eval.enabled=false`` for an inference-only sanity pass).
"""
from __future__ import annotations

import glob
import os
import shutil
import time
import traceback

import numpy as np
import hydra
import pytorch_lightning as pl
import torch
from omegaconf import DictConfig

from .utils.annotations import compound_annotation
from .utils.geometry import BackProjection, BBox3dProjector
from .eval.result_writer import write_result_to_file


class MonoWADModule(pl.LightningModule):
    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.cfg = cfg
        self.detector = hydra.utils.instantiate(cfg.detector)
        # ordered class names, used to index labels when compounding annotations
        self.obj_types = list(self.detector.obj_types)
        self._warned_no_ap = False

        # eval-time geometry (back-project 3D state to camera coords + recover yaw).
        # Registered as submodules so Lightning moves their buffers to the right device.
        self.backprojector = BackProjection()
        self.projector = BBox3dProjector()

        # KITTI AP eval config (see configs/config.yaml ``eval``); absent -> disabled.
        eval_cfg = cfg.get("eval", None)
        self._eval_enabled = bool(eval_cfg.enabled) if eval_cfg is not None else False
        if self._eval_enabled:
            self._label_dir = eval_cfg.label_dir
            self._result_dir = eval_cfg.result_dir
            self._score_thr = float(eval_cfg.get("score_thr", 0.4))
            self._eval_gpu = int(eval_cfg.get("gpu", 0))
            self._eval_weather_type = str(eval_cfg.get("weather_type", "clear"))
        self._val_frame_ids: list[str] = []
        self._val_inference_time = 0.0
        self._val_inference_images = 0

        # loss composition + detection warmup gate (configs/loss/default.yaml)
        loss_cfg = cfg.loss
        self.loss_weights = dict(loss_cfg.weights)
        self._det_start = int(loss_cfg.get("detection_start_epoch", 0))
        self._det_ramp = max(1, int(loss_cfg.get("detection_ramp_epochs", 1)))

    # ------------------------------------------------------------------ train
    def _detection_gate(self) -> float:
        """0 before detection_start_epoch, then linear ramp to 1 over ramp epochs."""
        epoch = int(self.current_epoch)
        if epoch < self._det_start:
            return 0.0
        return min(1.0, (epoch - self._det_start + 1) / self._det_ramp)

    def on_train_epoch_start(self) -> None:
        self._epoch_start_time = time.monotonic()
        enhancer = getattr(self.detector.mono_core, "enhancer", None)
        if enhancer is not None and hasattr(enhancer, "set_epoch"):
            enhancer.set_epoch(self.current_epoch)

    def training_step(self, batch, batch_idx):
        # train collate -> (rgb, calib, labels, bbox2d, bbox3d, depth, foggy)
        rgb, calib, labels, bbox2ds, bbox3ds, depth, foggy = batch
        bs = rgb.shape[0]

        det_gate = self._detection_gate()
        run_detection = det_gate > 0

        annotation = None
        if run_detection:
            # max(1, ...) keeps this a valid all-empty [batch, 1, 12] annotation (cls_index
            # == -1) rather than skipping the step — the head already treats empty per-frame
            # annotations as zero cls-loss (detection_3d_head.py), and skipping desyncs DDP
            # ranks when only some of them see an all-empty batch.
            max_length = max(1, int(np.max([len(label) for label in labels])))
            annotation = rgb.new(  # follows rgb's device/dtype
                compound_annotation(labels, max_length, bbox2ds, bbox3ds, self.obj_types)
            )

        losses, log_dict = self.detector(
            [
                rgb.float().contiguous(),
                annotation,
                calib,
                depth.float().contiguous(),
                foggy.float().contiguous(),
            ],
            run_detection=run_detection,
        )

        total = rgb.new_zeros(())
        for name, value in losses.items():
            if isinstance(value, torch.Tensor):
                value = value.mean()
            weight = float(self.loss_weights.get(name, 0.0))  # missing/zero weight = term off
            if name in ("cls", "reg"):
                weight *= det_gate
            self.log(f"train/{name}", value, batch_size=bs, on_epoch=True)
            if weight:
                total = total + weight * value
        self.log("train/detection_weight", det_gate, batch_size=bs, on_epoch=True)
        enhancer = getattr(self.detector.mono_core, "enhancer", None)
        if enhancer is not None and hasattr(enhancer, "flow_ratio"):
            self.log("train/flow_ratio", enhancer.flow_ratio, batch_size=bs, on_epoch=True)

        for name, value in log_dict.items():  # head's unweighted per-term breakdown
            if isinstance(value, torch.Tensor):
                value = value.mean()
            self.log(f"train/{name}", value, batch_size=bs, on_epoch=True)

        # degenerate step (e.g. all anchors ignored, or every active term weighted off)
        if not total.requires_grad or bool(total == 0):
            return None

        self.log("train/loss", total, prog_bar=True, batch_size=bs, on_epoch=True)
        return total

    def on_train_epoch_end(self) -> None:
        # Plain one-line-per-epoch summary for batch job logs, now that the tqdm bar
        # (which overwrites itself via \r and is only useful on a live terminal) is off.
        if not self.trainer.is_global_zero:
            return
        loss = self.trainer.callback_metrics.get("train/loss")
        lr = self.trainer.optimizers[0].param_groups[0]["lr"] if self.trainer.optimizers else None
        elapsed = time.monotonic() - self._epoch_start_time
        parts = [f"epoch={self.current_epoch}"]
        if loss is not None:
            parts.append(f"train/loss={float(loss):.4f}")
        if lr is not None:
            parts.append(f"lr={lr:.2e}")
        parts.append(f"time={elapsed:.1f}s")
        print(" ".join(parts), flush=True)

    # ------------------------------------------------------------------ val
    def on_validation_epoch_start(self) -> None:
        # Fresh result dir each epoch so stale .txt files can't leak into scoring.
        # Under DDP every rank shares this dir on disk, so only rank 0 clears/recreates
        # it — otherwise concurrent `shutil.rmtree` calls race and one rank's `unlink`
        # hits a file the other already removed. The barrier makes every other rank
        # wait until rank 0 is done before their `validation_step` writes into it.
        self._val_inference_time = 0.0
        self._val_inference_images = 0
        if not self._eval_enabled:
            return
        self._val_frame_ids = []
        if self.trainer.is_global_zero:
            if os.path.isdir(self._result_dir):
                shutil.rmtree(self._result_dir)
            os.makedirs(self._result_dir, exist_ok=True)
        self.trainer.strategy.barrier()

    def validation_step(self, batch, batch_idx):
        # val collate -> (rgb, calib, labels, bbox2d, bbox3d, foggy, original_Ps, frame_ids)
        rgb, calib = batch[0], batch[1]
        foggy = batch[5] if len(batch) > 5 else None
        original_Ps = batch[6] if len(batch) > 6 else None
        frame_ids = batch[7] if len(batch) > 7 else None

        # Run the shared backbone/WC/enhancer/detection stack once for the whole
        # batch; only the final NMS/decode (inside get_bboxes) and KITTI-file
        # writing below stay per-image, since that part is cheap next to the
        # 15-step diffusion rollout.
        img = rgb.float().contiguous()
        calib_f = calib.float()
        foggy_f = foggy.float().contiguous() if foggy is not None else None
        weather_type = getattr(self, "_eval_weather_type", "clear")

        if img.is_cuda:
            torch.cuda.synchronize(img.device)
        forward_start = time.perf_counter()
        results = self.detector([img, calib_f, foggy_f], eval_weather_type=weather_type)
        if img.is_cuda:
            torch.cuda.synchronize(img.device)
        self._val_inference_time += time.perf_counter() - forward_start
        self._val_inference_images += img.shape[0]

        num_det = 0
        for i, (scores, bboxes, cls_idx) in enumerate(results):
            num_det += int(scores.shape[0])

            if self._eval_enabled and frame_ids is not None:
                self._write_kitti_result(
                    scores, bboxes, cls_idx, calib_f[i], original_Ps[i], frame_ids[i]
                )

        self.log("val/num_detections", float(num_det), batch_size=rgb.shape[0])

    @staticmethod
    def _remap_2d(bbox_2d: torch.Tensor, P2: torch.Tensor, original_P: torch.Tensor) -> torch.Tensor:
        """Map 2D boxes from the post-resize (288x1280) frame back to original KITTI
        resolution. Folds CropTop + Resize into one affine derived from the two calib
        matrices (legacy ``test_one``); the crop offset falls out of ``shift_top``."""
        scale_x = original_P[0, 0] / P2[0, 0]
        scale_y = original_P[1, 1] / P2[1, 1]
        shift_left = original_P[0, 2] / scale_x - P2[0, 2]
        shift_top = original_P[1, 2] / scale_y - P2[1, 2]
        bbox_2d[:, 0:4:2] += shift_left
        bbox_2d[:, 1:4:2] += shift_top
        bbox_2d[:, 0:4:2] *= scale_x
        bbox_2d[:, 1:4:2] *= scale_y
        return bbox_2d

    def _write_kitti_result(self, scores, bboxes, cls_idx, P2, original_P, frame_id) -> None:
        """Per-frame port of legacy ``test_one``: 3D back-projection + 2D remap, then write
        the KITTI result file named by ``frame_id``."""
        self._val_frame_ids.append(frame_id)
        P2 = P2.detach()  # [3, 4] post-resize calib the model saw

        if bboxes.shape[0] == 0:
            # write an empty file so the frame still participates in (and lowers) recall
            write_result_to_file(self._result_dir, frame_id, [], np.zeros((0, 4), np.float32))
            return

        bbox_2d = bboxes[:, 0:4].clone()
        bbox_3d_state = bboxes[:, 4:]  # [N, 7] proj_cx, proj_cy, z, w, h, l, alpha
        bbox_3d_state_3d = self.backprojector(bbox_3d_state, P2)  # [N, 7] camera coords
        _, _, thetas = self.projector(bbox_3d_state_3d, P2)

        original_P = torch.as_tensor(original_P, dtype=P2.dtype, device=P2.device)
        bbox_2d = self._remap_2d(bbox_2d, P2, original_P)

        obj_names = [self.obj_types[int(c)] for c in cls_idx]
        write_result_to_file(
            self._result_dir,
            frame_id,
            scores.detach().cpu().numpy(),
            bbox_2d.detach().cpu().numpy(),
            bbox_3d_state_3d.detach().cpu().numpy(),
            thetas.detach().cpu().numpy(),
            obj_types=obj_names,
            threshold=self._score_thr,
        )

    def _log_inference_time(self) -> None:
        """Report mean per-image forward-pass latency for the epoch just finished.

        Times only ``self.detector(...)`` (validation_step's KITTI-file writing is I/O,
        not inference) with a CUDA sync bracketing the call so async kernel launches don't
        make the wall-clock read artificially low. Under DDP each rank times its own shard
        in parallel, so summing time and images across ranks (rather than averaging wall
        clock) still yields the right mean per-image latency.
        """
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            stats = torch.tensor(
                [self._val_inference_time, float(self._val_inference_images)],
                device=self.device,
            )
            torch.distributed.all_reduce(stats, op=torch.distributed.ReduceOp.SUM)
            total_time, total_images = stats[0].item(), stats[1].item()
        else:
            total_time = self._val_inference_time
            total_images = float(self._val_inference_images)

        if total_images == 0:
            return
        ms_per_image = total_time / total_images * 1000
        self.log("val/inference_time_ms", ms_per_image, rank_zero_only=True)
        if self.trainer.is_global_zero:
            print(
                f"[MonoWADModule] inference time: {ms_per_image:.2f} ms/image "
                f"({total_images / total_time:.1f} FPS) over {int(total_images)} images"
            )

    def on_validation_epoch_end(self) -> None:
        self._log_inference_time()

        if not self._eval_enabled:
            if not self._warned_no_ap:
                print("[MonoWADModule] eval.enabled=false; validation ran inference only.")
                self._warned_no_ap = True
            return

        # Under DDP, DistributedSampler hands each rank a disjoint shard of the val
        # set, so `self._val_frame_ids` only holds *this* rank's frames even though
        # every rank's result .txt files land in the same shared `result_dir`. Gather
        # everyone's ids first (a collective op — every rank must call this, even one
        # with an empty shard) so rank 0 scores the whole val set, not just its own
        # slice against a directory that also contains other ranks' files.
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            gathered: list = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(gathered, self._val_frame_ids)
            all_frame_ids = [fid for shard in gathered for fid in shard]
        else:
            all_frame_ids = self._val_frame_ids

        # Every rank's result files must be flushed to disk before rank 0 reads the dir.
        self.trainer.strategy.barrier()

        if not self.trainer.is_global_zero or not all_frame_ids:
            return

        # Lazy import: pulls in the GPU-only numba rotated-IoU kernels (see kitti_eval).
        from .eval.kitti_eval import evaluate_kitti, parse_ap

        current_classes = list(range(len(self.obj_types)))
        try:
            result_texts = evaluate_kitti(
                self._result_dir, self._label_dir, all_frame_ids,
                current_classes, gpu=self._eval_gpu,
            )
        except Exception:  # don't let a scoring hiccup kill the whole run
            # A bare `assert len(gt_annos) == len(dt_annos)` in eval.py stringifies to ""
            # on failure, so surface the counts and full traceback instead of str(exc).
            num_result_files = len(glob.glob(os.path.join(self._result_dir, "*.txt")))
            print(
                f"[MonoWADModule] KITTI AP scoring failed "
                f"(frame_ids={len(all_frame_ids)}, result_files={num_result_files}):"
            )
            print(traceback.format_exc())
            return

        for cls_i, text in zip(current_classes, result_texts):
            cls_name = self.obj_types[cls_i]
            print(text)
            ap = parse_ap(text)
            for metric in ("3d", "bev", "bbox"):
                vals = ap.get(metric)
                if vals and len(vals) == 3:
                    easy, mod, hard = vals
                    self.log(f"val/{cls_name}_{metric}_easy", easy)
                    self.log(f"val/{cls_name}_{metric}_mod", mod, prog_bar=(metric == "3d"))
                    self.log(f"val/{cls_name}_{metric}_hard", hard)

    # ------------------------------------------------------------------ optim
    def configure_optimizers(self):
        # every trainable param from step 0 — the warmup phase boundary lives purely in
        # the loss weights, never in optimizer surgery. Frozen components stay out.
        params = [p for p in self.parameters() if p.requires_grad]
        optimizer = hydra.utils.instantiate(self.cfg.optimizer, params=params)
        scheduler = hydra.utils.instantiate(self.cfg.scheduler, optimizer=optimizer)
        return {"optimizer": optimizer, "lr_scheduler": scheduler}
