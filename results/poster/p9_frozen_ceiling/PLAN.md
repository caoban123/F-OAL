# P9: cost of the frozen backbone, near vs far from the pre-training data

Pre-registered on 2026-12-01, before any P9 run. Committed on its own, before the code.

## Claim under test (poster weakness 2)

F-OAL never updates the ViT. By P1 (strength 1), its classifier equals a ridge classifier
fitted once on all frozen features, so the only way to do better is to change the features.
The prediction: what freezing costs grows when the data move away from the pre-training
images.

## Data

* **Near:** CIFAR-100 (Hugging Face `uoft-cs/cifar100`, A0 protocol: bilinear resize to 224,
  raw [0, 1] input), 10 tasks of 10 classes.
* **Far:** ImageNet-R (Hugging Face `axiong/imagenet-r`, 30,000 renditions of 200 ImageNet
  classes: art, cartoons, sketches, toys...). Labels = sorted `wnid`. No official split:
  stratified 80/20 split per class with seed 0, saved with the results. Same preprocessing as
  CIFAR-100. 10 tasks of 20 classes.
* Class orders: seeds 42, 123, 2026. Batch 10. Backbone `vit_base_patch16_224.augreg2_in21k_ft_in1k`
  (as in the paper). F-OAL as in P2: feature fusion, D = 1000, official uniform projection,
  gamma = 1.

## Arms

* **A. F-OAL, frozen ViT** (the paper's method), 3 seeds.
* **C. Ceiling: joint full fine-tune** of the same ViT on all training images of the dataset
  (offline, not incremental, 1 run, seed 0). Classifier: one linear layer on the FF feature
  (LayerNorm of the mean of the 12 block CLS tokens), so the feature path is F-OAL's.
  Recipe fixed here and identical for both datasets, never tuned on test: AdamW, lr 3e-5,
  weight decay 0.05, batch 64, 5 epochs, cosine decay with 5 % linear warm-up, fp16 autocast,
  label smoothing 0.1, train augmentation RandomResizedCrop(224, scale 0.6-1) + horizontal flip.
  The model after epoch 5 is used (no epoch selection).
* **B. Hướng phát triển 2: first-task adaptation**, 3 seeds. The same recipe on the training
  images of task 1 only, then the ViT is frozen again, features are re-extracted and F-OAL runs
  on the whole stream. This breaks single-pass on task 1 only; stated on the poster.

Frozen and adapted features are extracted by the same script, in float32, with the same
preprocessing.

## Metrics

* A_last and A_avg as in the paper (mean over tasks of per-task accuracy).
* The ceiling is scored on each seed's task partition the same way (mean over the 10 task
  groups of per-task test accuracy), so `gap = ceiling - A_last(A)` is paired per seed.

## Rules (fixed before running)

* **Gate:** CIFAR-100 arm A must reproduce A_last 85.71 % (P2, mean of 3 seeds) within
  0.3 points. If not, stop and fix before reading anything else.
* **Weakness 2 stands** if, averaged over the 3 seeds, `gap_ImageNet-R - gap_CIFAR >= 5` points
  **and** `gap_ImageNet-R >= 5` points.
  Otherwise it is rejected and poster weakness 2 becomes "gamma, D chosen on the test set" (P6).
* **Direction 2 helps** if `A_last(B) - A_last(A) >= 2` points on ImageNet-R (mean of 3 seeds).
  Reported either way; it does not decide weakness 2.

## Tracking

Offline W&B runs, tags `poster`, `P9_frozen_ceiling`, dataset, arm; one summary run per
dataset from `log_summary_runs.py`.
