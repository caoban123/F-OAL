"""Extract frozen ViT features for every train/test image once (poster experiments, P1).

For each image the script stores:
  * ``ff``:   LayerNorm(mean of the 12 block CLS tokens)   -> feature used by F-OAL with FF
  * ``last``: LayerNorm(CLS token of the last block)       -> feature used by F-OAL without FF
  * ``blocks`` (optional, float16): the 12 raw CLS tokens, for feature-fusion variants

These are exactly the encoder outputs of ``src.foal.backbone.FrozenViT`` with
``feature_fusion=True`` / ``False``; caching them per sample index lets every later
experiment (class orders, seeds, heads, gamma/D grids) run on CPU without the ViT.

Data are loaded programmatically from Hugging Face through the repository loaders
(``load_cifar100``, ``load_dtd``, ``load_fgvc_aircraft``). Preprocessing follows the
A0 configs: resize to 224 with the chosen interpolation, no normalization ("raw").

Usage:
    python scripts/poster/extract_features.py --dataset aircraft --interpolation lanczos \
        --backbone vit_base_patch16_224.augreg2_in21k_ft_in1k --out features/
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.foal.datasets import cifar100_transforms, load_cifar100  # noqa: E402
from src.foal.dtd_datasets import load_dtd  # noqa: E402
from src.foal.dataset_adapters.fgvc_aircraft import load_fgvc_aircraft  # noqa: E402
from src.foal.poster.imagenet_r import load_imagenet_r  # noqa: E402


class AllImages(Dataset):
    """Every sample of one split, returned as (transformed image, original label, index)."""

    def __init__(self, source, transform):
        self.source = source
        self.transform = transform

    def __len__(self) -> int:
        return len(self.source)

    def __getitem__(self, index: int):
        sample = self.source[index]
        image = sample['img'].convert('RGB')
        return self.transform(image), int(sample['fine_label']), index


class Corrupted:
    """Apply a fixed image corruption after resize + ToTensor (raw [0, 1] images, poster P5).

    Used to build the domains of the domain-incremental stream of L3:
    ``blur`` (Gaussian, sigma 4), ``noise`` (additive Gaussian, std 0.15, seeded by the image
    content so it is reproducible), ``gray`` (3-channel grayscale), ``lowres`` (down to
    32x32 and back to 224 with bilinear resizing). Must run before any normalization.
    """

    def __init__(self, transform, kind: str):
        self.transform = transform
        self.kind = kind

    def __call__(self, image):
        import torchvision.transforms.functional as TF
        x = self.transform(image)
        if self.kind == 'blur':
            return TF.gaussian_blur(x, kernel_size=25, sigma=4.0)
        if self.kind == 'noise':
            gen = torch.Generator().manual_seed(int(x.sum().item() * 1000) % (2 ** 31))
            return (x + 0.15 * torch.randn(x.shape, generator=gen)).clamp(0, 1)
        if self.kind == 'gray':
            return TF.rgb_to_grayscale(x, num_output_channels=3)
        if self.kind == 'lowres':
            small = TF.resize(x, [32, 32], antialias=True)
            return TF.resize(small, [224, 224], antialias=True)
        raise ValueError(f'Unknown corruption {self.kind}')


def load_sources(dataset: str, limit: int | None = None):
    """Return (train_source, test_source) for ``cifar100``, ``aircraft``, ``dtd`` or ``imagenet_r``."""
    if dataset == 'imagenet_r':
        return load_imagenet_r(limit)
    if dataset == 'cifar100':
        return load_cifar100()
    if dataset == 'aircraft':
        return load_fgvc_aircraft()
    if dataset == 'dtd':
        return load_dtd()
    raise ValueError(f'Unknown dataset {dataset}')


@torch.no_grad()
def extract_split(network, source, transform, batch_size: int, num_workers: int,
                  device: str, keep_blocks: bool) -> dict[str, torch.Tensor]:
    """Run the frozen ViT over one split and collect ff/last (and optionally block) features.

    Args:
        network: timm ViT in eval mode (``num_classes=0``).
        source: Indexable dataset yielding ``{'img', 'fine_label'}``.
        transform: Image transform (resize + ToTensor [+ normalize]).
        batch_size: Images per forward pass.
        num_workers: DataLoader workers.
        device: Torch device string.
        keep_blocks: Also return the 12 raw CLS tokens as float16.

    Returns:
        Dict with ``ff``, ``last`` (float32, [N, 768]), ``labels`` (int64, [N]) and
        optionally ``blocks`` (float16, [N, 12, 768]); rows follow the split's index order.
    """
    loader = DataLoader(AllImages(source, transform), batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=device.startswith('cuda'))
    ff_chunks, last_chunks, block_chunks, label_chunks, index_chunks = [], [], [], [], []
    collected: list[torch.Tensor] = []

    def save_block(_module, _inputs, output):
        collected.append(output if isinstance(output, torch.Tensor) else output[0])

    hooks = [block.register_forward_hook(save_block) for block in network.blocks]
    try:
        for step, (images, labels, indices) in enumerate(loader):
            collected.clear()
            network.forward_features(images.to(device, non_blocking=True))
            cls = torch.stack([b[:, 0, :] for b in collected])  # [12, B, 768]
            ff = network.norm(cls.mean(dim=0))
            last = network.norm(cls[-1])
            ff_chunks.append(ff.float().cpu())
            last_chunks.append(last.float().cpu())
            if keep_blocks:
                block_chunks.append(cls.permute(1, 0, 2).half().cpu())
            label_chunks.append(labels)
            index_chunks.append(indices)
            if step % 50 == 0:
                print(f'  batch {step}/{len(loader)}', flush=True)
    finally:
        for hook in hooks:
            hook.remove()
    order = torch.cat(index_chunks)
    if not torch.equal(order, torch.arange(len(order))):
        raise RuntimeError('Loader returned samples out of index order')
    out = {'ff': torch.cat(ff_chunks), 'last': torch.cat(last_chunks), 'labels': torch.cat(label_chunks)}
    if keep_blocks:
        out['blocks'] = torch.cat(block_chunks)
    return out


def sha(t: torch.Tensor) -> str:
    """SHA-256 of a tensor's raw bytes (provenance of cached features)."""
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()


def main() -> None:
    """Parse CLI arguments, extract both splits and save one ``.pt`` file per split."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--dataset', required=True, choices=['cifar100', 'aircraft', 'dtd', 'imagenet_r'])
    parser.add_argument('--interpolation', default='bilinear', choices=['bilinear', 'bicubic', 'lanczos'])
    parser.add_argument('--backbone', default='vit_base_patch16_224.augreg2_in21k_ft_in1k')
    parser.add_argument('--normalize', action='store_true', help='Normalize with mean=std=0.5 (default: raw)')
    parser.add_argument('--timm-norm', action='store_true',
                        help="Normalize with the backbone's own pretrained mean/std (P3 backbones)")
    parser.add_argument('--model-kwargs', default='{}', help='JSON kwargs for timm.create_model, e.g. {"img_size": 224}')
    parser.add_argument('--keep-blocks', action='store_true', help='Also save the 12 raw CLS tokens (float16)')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--out', default='features')
    parser.add_argument('--corruption', default='none', choices=['none', 'blur', 'noise', 'gray', 'lowres'],
                        help='Image corruption for the domain-incremental stream (P5); raw images only')
    parser.add_argument('--checkpoint', default=None,
                        help='Backbone state_dict to load before extraction (P9 adapted ViT)')
    parser.add_argument('--tag-suffix', default='', help='Appended to the backbone tag of the file name')
    parser.add_argument('--limit', type=int, default=None, help='Smoke tests: first N images of each split')
    args = parser.parse_args()

    import timm
    import timm.data
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(0)
    network = timm.create_model(args.backbone, pretrained=True, num_classes=0,
                                **json.loads(args.model_kwargs)).to(device).eval()
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location='cpu')
        missing, unexpected = network.load_state_dict({k: v.float() for k, v in state.items()}, strict=False)
        if missing or unexpected:
            raise RuntimeError(f'checkpoint mismatch: missing {missing[:5]}, unexpected {unexpected[:5]}')
    for p in network.parameters():
        p.requires_grad_(False)
    if args.timm_norm:
        cfg = timm.data.resolve_model_data_config(network)
        mean, std = tuple(cfg['mean']), tuple(cfg['std'])
        transform = cifar100_transforms(size=224, mean=mean, std=std, interpolation=args.interpolation,
                                        normalize=True)
        args.normalize = True
    else:
        mean = std = (0.5, 0.5, 0.5)
        transform = cifar100_transforms(size=224, interpolation=args.interpolation, normalize=args.normalize)
    if args.corruption != 'none':
        if args.normalize:
            raise ValueError('--corruption expects raw [0, 1] images')
        transform = Corrupted(transform, args.corruption)
    train_source, test_source = load_sources(args.dataset, args.limit)
    if args.limit and args.dataset != 'imagenet_r':
        train_source, test_source = (src.select(range(min(args.limit, len(src)))) for src in (train_source, test_source))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    bb_tag = args.backbone.split('.')[-1] if '.' in args.backbone else args.backbone
    if args.corruption != 'none':
        bb_tag = f'{bb_tag}_{args.corruption}'
    if args.tag_suffix:
        bb_tag = f'{bb_tag}_{args.tag_suffix}'
    prep = {'image_size': 224, 'interpolation': args.interpolation, 'normalize': args.normalize,
            'corruption': args.corruption, 'checkpoint': args.checkpoint,
            'mean': list(mean) if args.normalize else None, 'std': list(std) if args.normalize else None}
    for split, source in (('train', train_source), ('test', test_source)):
        t0 = time.monotonic()
        print(f'{args.dataset}/{split}: {len(source)} images on {device}', flush=True)
        feats = extract_split(network, source, transform, args.batch_size, args.num_workers,
                              device, args.keep_blocks)
        meta = {
            'dataset': args.dataset, 'split': split, 'backbone': args.backbone,
            'preprocessing': prep, 'num_samples': len(source), 'device': device,
            'torch': torch.__version__, 'timm': timm.__version__,
            'seconds': round(time.monotonic() - t0, 2),
            'sha256_ff': sha(feats['ff']), 'sha256_last': sha(feats['last']),
            'sha256_labels': sha(feats['labels']),
        }
        name = f'{args.dataset}_{args.interpolation}_{"norm" if args.normalize else "raw"}_{bb_tag}_{split}.pt'
        torch.save({**feats, 'meta': meta}, out_dir / name)
        print(json.dumps(meta), flush=True)


if __name__ == '__main__':
    main()
