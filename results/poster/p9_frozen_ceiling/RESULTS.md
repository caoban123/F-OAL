# P9 results (run 2026-12-01, rules from PLAN.md unchanged)

Mean of seeds 42 / 123 / 2026. A_last and A_avg in %, as in the paper.

| | CIFAR-100 (near) | ImageNet-R (far) |
|---|---|---|
| A. F-OAL, frozen ViT, A_last | 85.71 | 70.06 |
| C. Ceiling, joint full fine-tune, A_last on the same partition | 93.00 | 85.81 |
| gap = C - A | 7.29 | 15.75 |
| B. Direction 2, fine-tune on task 1 then freeze, A_last | 86.69 | 74.44 |
| gain = B - A | +0.98 | +4.38 |
| A_avg: A / B | 90.59 / 91.54 | 76.83 / 81.53 |

* Gate: CIFAR-100 A_last 85.71 = P2 (85.71 +- 0.3): passed.
* Weakness 2: gap_ImageNet-R - gap_CIFAR = 8.46 >= 5 and gap_ImageNet-R = 15.75 >= 5: **stands**.
* Direction 2: +4.38 >= 2 on ImageNet-R: **helps**. It breaks single-pass on task 1 only.
* Ceiling test accuracy (full test set): CIFAR-100 93.00, ImageNet-R 85.90.

Kernels (private, T4): `buiphuongquyen/foal-poster-p9-cifar-ceiling`,
`vnthng2604/foal-poster-p9-cifar-adapt`, `caokimkhnh/foal-poster-p9-imagenet-r`
(commands and seconds in `kernel_*_commands.log`, training logs in `finetune_*.json`).

## W&B runs (tags `poster`, `P9_frozen_ceiling`)

| Run | ID |
|---|---|
| Summary CIFAR-100 | 7vxtw5kg |
| Summary ImageNet-R | mgdaw99i |
| C ceiling CIFAR-100 / ImageNet-R | jhfo9q9b / jbtg86y2 |
| A frozen CIFAR-100 seed 42 / 123 / 2026 | svr3cym4 / tzlfmu0o / 2x32w3ch |
| B adapt CIFAR-100 seed 42 / 123 / 2026 | e5g2bgoq / lz2y8701 / fzgp3bhh |
| A frozen ImageNet-R seed 42 / 123 / 2026 | ncq4vu8b / vvclnh3k / a5zyn1rz |
| B adapt ImageNet-R seed 42 / 123 / 2026 | j3l0s394 / n40ku8lo / 57c9gktw |
