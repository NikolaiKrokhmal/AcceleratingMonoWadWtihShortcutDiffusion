ohno# Bug fixes and training analysis — 2026-07-21

## Context

Analysed run-6665 (`outputs/monowad/9w3dtyls/`, 100 epochs, shortcut enhancer, pretrained
frozen WC, no teacher, detection warmup at epoch 70). Identified four bugs in the training
and evaluation pipeline and fixed them all.

---

## Run-6665 results (before fixes)

Validation runs every 20 epochs on **clear images only** (hardcoded — see bug 3).

| Epoch | 3d AP Easy | 3d AP Mod | 3d AP Hard | Note |
|-------|-----------|-----------|-----------|------|
| 0     | 0.00      | 0.00      | 0.00      | frozen detection head, untrained enhancer |
| 18    | 0.71      | 1.11      | 1.25      | |
| 38    | 1.00      | 1.43      | 1.56      | |
| 58    | 1.25      | 1.50      | 1.59      | |
| 78    | 25.70     | 18.85     | 15.90     | detection head unfrozen at epoch 70 |
| 98    | 26.79     | 19.35     | 16.21     | final |

Strict IoU threshold (@0.70, 0.70, 0.70). The jump at epoch 78 is the detection warmup
working as intended — the head adapted quickly from its pretrained initialisation.

The loss before epoch 70 was flat at ~0.0006 from epoch 1 onward. All four bugs below
contributed to this.

---

## Bug 1 — Student enhance received clear features, not foggy

**File:** `src/monowad/models/MonoWAD.py:127`

```python
# before
student_out = self.enhancer.enhance(clear_feat, cond)

# after
student_out = self.enhancer.enhance(foggy_feat, cond)
```

**Phase affected:** epochs 70–99 (when `run_detection=True`).

**Consequence:** the detection head was trained on `enhance(clear_feat)` outputs but
evaluated on `enhance(foggy_feat)` outputs — a train/test distribution mismatch that
directly hurt foggy AP. The enhancer's job is to map foggy features to the clear
distribution; it should always receive foggy features as its starting point.

Note: during epochs 0–69 (`run_detection=False`, `teacher=None`), `enhance()` is never
called at all. Only `losses(clear=clear_feat, foggy=foggy_feat)` runs, which is correct.

---

## Bug 2 — Teacher enhance received clear features, not foggy

**File:** `src/monowad/models/MonoWAD.py:116`

```python
# before
teacher_feat = self.teacher.enhance(clear_feat)

# after
teacher_feat = self.teacher.enhance(foggy_feat)
```

**Phase affected:** any run with `detector/teacher=diffusion` (unused in run-6665).

**Consequence:** same class of bug as above — the teacher would produce enhanced-clear
features rather than enhanced-foggy features, making the distillation loss train the
student on the wrong distribution.

---

## Bug 3 — Evaluation hardcoded to clear weather only

**Files:** `src/monowad/module.py`, `configs/config.yaml`

```python
# before
results = self.detector([img, calib_f, foggy_f], eval_weather_type="clear")

# after
weather_type = getattr(self, "_eval_weather_type", "clear")
results = self.detector([img, calib_f, foggy_f], eval_weather_type=weather_type)
```

Added `eval.weather_type: clear` to `config.yaml` (default preserves old behaviour).
Override with `eval.weather_type=foggy` to get foggy AP.

**Consequence:** foggy AP was never measured during training or standalone eval. All AP
numbers from run-6665 are clear-weather only. To compare with the MonoWAD paper, two
separate eval runs are needed — one per weather condition.

---

## Bug 4 — WC conditioning came from clear features, enabling a trivial shortcut

**Files:** `src/monowad/models/MonoWAD.py:111`, `src/monowad/models/wc.py:44`

```python
# MonoWAD.py — frozen WC path
# before
cond = self.wc(clear_feat)
# after
cond = self.wc(foggy_feat)

# wc.py — trainable WC path
# before
return weather_reference_feat_clear, l_ckr
# after
return weather_reference_feat_adverse, l_ckr
```

**Root cause of the loss plateau.**

The WC performs element-wise nearest-codebook-entry lookup. With `cond = WC(clear_feat)`,
the conditioning tensor approximates the clear features (`cond ≈ clear_feat` up to
quantization error). The ShortcutUnet cross-attends to `cond` at its bottleneck. Given
this, the model can learn the trivial solution:

```
velocity = (cond - x_t) / (1 - t)  ≈  (clear - x_t) / (1 - t)  =  clear - foggy
```

This is the correct flow-matching velocity, but derived without understanding fog at all —
just by pointing from the current interpolated position toward the clear codebook entry.
The residual loss is then purely the WC quantization error (a fixed constant), which is
the observed 0.0006 floor.

With `cond = WC(foggy_feat)`, the same trick gives:

```
(cond - x_t) / (1 - t)  ≈  (foggy - x_t) / (1 - t)
                         =  -t / (1 - t) * (clear - foggy)
```

Wrong sign and wrong magnitude — the shortcut no longer works and the model must
genuinely learn the fog→clear velocity field.

**Secondary consequence:** using `WC(clear_feat)` during training but `WC(foggy_feat)` at
foggy eval time (because `x["image"]` is set to the foggy image in that case) was an
additional train/eval conditioning mismatch.

---

## Summary table

| Bug | File | Phase | Consequence |
|-----|------|-------|-------------|
| `enhance(clear_feat)` → student | `MonoWAD.py:127` | Epochs 70–99 | Head trains on wrong distribution → hurt foggy AP |
| `enhance(clear_feat)` → teacher | `MonoWAD.py:116` | Any run with teacher | Distill loss trained on wrong distribution |
| `eval_weather_type` hardcoded | `module.py:189` | All validation | Foggy AP never measured |
| `cond = WC(clear_feat)` | `MonoWAD.py:111`, `wc.py:44` | Epochs 0–99 | Trivial shortcut → enhancer learned nothing → loss plateau at epoch 1 |

---

## Recommended next run

Key changes relative to run-6665:

- All four bugs above are fixed
- Remove the 70-epoch detection gate (`loss.detection_start_epoch=0` or small value) —
  with the enhancer now forced to learn a genuine fog→clear mapping, joint training from
  the start gives the detection loss a chance to focus the enhancer on object-relevant
  feature corrections
- `loss.weights.wae=0` — WAE is a diffusion-only loss term; the shortcut enhancer never
  emits it so the weight was a no-op
- Run two eval passes after training: `eval.weather_type=clear` and
  `eval.weather_type=foggy` to get both halves of the paper comparison
