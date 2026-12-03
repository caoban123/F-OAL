# P10: forgetting of two replay methods vs F-OAL, same harness

Pre-registered on 2026-12-03, before any P10 run. Committed on its own, before the code.

## Why

Poster strength 2 says F-OAL keeps no old data and still forgets little. Until now the only
replay baseline was ER from the reproduction (`xlcme1c3`, single seed, another code path and
another GPU). A reviewer asked for a second replay method. P10 runs ER and DER++ in the P2
harness (`src/foal/poster/stream.py: run_stream`), so all heads see the same features,
class order, task split, batch order and metric, and are timed on the same machine.

## Setup

* Features: cached FF features (mean of the 12 block CLS tokens + LayerNorm, 768-d) of
  `vit_base_patch16_224.augreg2_in21k_ft_in1k`, A0 preprocessing, as in P2.
* Datasets: CIFAR-100 (10 tasks of 10 classes) and DTD (10 tasks of 4 classes, 40 images per class).
* Seeds 42, 123, 2026 (class order and batch order). Online batch 10, one pass.
* **ER** (Chaudhry et al. 2019): `src/foal/baselines/er.py` unchanged. Linear head on the
  768-d feature with output expansion, reservoir buffer of 5,000 features, each step mixes
  the stream batch with an equal number of buffer samples, AdamW lr 1e-3, weight decay 1e-4.
* **DER++** (Buzzega et al., NeurIPS 2020): the same head, buffer, optimizer and sampling as
  ER; the buffer also stores the logits at insertion time. Loss = CE(stream) +
  alpha * MSE(logits(buffer batch 1), stored logits) + beta * CE(buffer batch 2), on the
  logit columns that existed when the sample was stored. alpha = 0.1, beta = 0.5, fixed here,
  not tuned.
* F-OAL: P2 numbers (`P2_head_swap`, same harness, same seeds), not rerun.

Buffer of 5,000 on DTD is larger than the 1,600 training images, so on DTD replay keeps every
image it has seen. This favours replay; stated, not changed.

## Metrics

Forgetting = `forgetting_past_tasks` (paper Eq. 17-18), A_avg, A_last, wall time of the whole
stream (same CPU as P2's CPU heads), memory of the buffer.

## Rules (fixed before running)

* **Sanity:** harness ER on CIFAR-100 should forget 16.7 +- 5 points (the reproduction's ER,
  `xlcme1c3`). If outside, report the harness number and do not put `xlcme1c3` next to it.
* **Strength 2 holds** if ER and DER++ both forget more than F-OAL on CIFAR-100 in each of the
  3 seeds. If either forgets less in any seed, the poster says so and strength 2 is reworded
  (F-OAL's claim becomes "close to replay without storing data").
* Numbers on the poster are 3-seed means from this harness only (F-OAL from P2).
