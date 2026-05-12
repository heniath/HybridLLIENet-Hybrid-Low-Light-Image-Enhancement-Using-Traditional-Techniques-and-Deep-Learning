"""
train.py — HybridLLIENet training script with DistributedDataParallel (DDP).

DDP replaces DataParallel for proper multi-GPU utilisation:
  - Each GPU runs its own process with an equal share of the batch.
  - No GPU-0 bottleneck; loss/gradient aggregation is symmetric via NCCL.
  - Validation and checkpointing run on rank 0 only.
  - Checkpoints are saved as plain (unwrapped) state_dicts.

Usage:
    # Baseline (wo_perc) — best PSNR
    torchrun --nproc_per_node=2 train.py \\
        --dataset v1 --batchSize 16 --nEpochs 1000 --patience 80 --gamma

    # Perceptual variant (w_perc) — best LPIPS
    torchrun --nproc_per_node=2 train.py \\
        --dataset v1 --batchSize 16 --nEpochs 1000 --patience 80 --gamma --perc

    # Single-GPU fallback
    python train.py --dataset v1 --batchSize 8 --nEpochs 1000 --patience 80 --gamma

Notes:
    batchSize is the total batch across all GPUs (16 = 8 per GPU with 2 GPUs).
    LR scales linearly with effective batch; default 1e-4 is tuned for bs=16.
"""

import argparse
import math
import os
import random

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision.utils import save_image
from tqdm import tqdm
from skimage.metrics import peak_signal_noise_ratio as psnr_metric

from datasets import LOLDataset, get_image_pairs
from losses import HybridLoss
from models import HybridLLIENet, count_parameters
from utils import (
    CosineAnnealingRestartLR, GradualWarmupScheduler,
    calculate_metrics, cleanup_ddp, get_rank, get_world_size,
    is_main, load_ckpt, save_ckpt, save_sample_grid, setup_ddp,
)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description='HybridLLIENet trainer')

    p.add_argument('--dataset', default='v1', choices=['v1', 'v2_real', 'v2_sync'])
    p.add_argument('--data_root', default='~/llie/data')

    p.add_argument('--cropSize',    type=int,   default=256)
    p.add_argument('--batchSize',   type=int,   default=16)
    p.add_argument('--nEpochs',     type=int,   default=1000)
    p.add_argument('--lr',          type=float, default=1e-4)
    p.add_argument('--num_workers', type=int,   default=8)

    p.add_argument('--lambda_l1',   type=float, default=0.8)
    p.add_argument('--lambda_ssim', type=float, default=0.2)
    p.add_argument('--lambda_edge', type=float, default=50.0)
    p.add_argument('--lambda_perc', type=float, default=0.01)

    p.add_argument('--perc', action='store_true', default=False,
                   help='enable VGG perceptual loss (w_perc variant)')

    p.add_argument('--snapshots',   type=int,   default=10)
    p.add_argument('--patience',    type=int,   default=80)
    p.add_argument('--start_epoch', type=int,   default=0)
    p.add_argument('--image_every', type=int,   default=10)

    p.add_argument('--checkpoint_dir', default='~/llie/checkpoints')
    p.add_argument('--results_dir',    default='~/llie/results')

    p.add_argument('--grad_clip',     type=float, default=0.01)
    p.add_argument('--val_split',     type=float, default=0.85)
    p.add_argument('--warmup_epochs', type=int,   default=3,
                   help='linear LR warmup epochs (0 to disable)')

    p.add_argument('--gamma',       action='store_true', default=False,
                   help='enable random gamma augmentation during training')
    p.add_argument('--start_gamma', type=int, default=60,
                   help='lower bound of random gamma range ×100')
    p.add_argument('--end_gamma',   type=int, default=140,
                   help='upper bound of random gamma range ×100')

    return p.parse_args()


# ---------------------------------------------------------------------------
# Train / validate one epoch
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, optimizer, loss_fn, grad_clip=0.01,
                    use_gamma=False, start_gamma=60, end_gamma=140):
    """Run one training epoch.

    Random gamma augmentation is applied to RGB channels only (indices 0–2);
    the luminance priors (L, V, Y) remain unchanged so they always reflect
    the real scene structure.

    Raises RuntimeError if the DataLoader produces zero batches, which can
    happen when drop_last=True removes all batches on a very small shard, or
    when all DataLoader workers crash.
    """
    model.train()
    total_loss = 0.0
    n_batches = 0

    try:
        for low_6, high_3, _ in tqdm(loader, desc='  train', leave=False):
            low_6 = low_6.to(DEVICE)
            high_3 = high_3.to(DEVICE)

            if use_gamma:
                gamma_val = random.randint(start_gamma, end_gamma) / 100.0
                low_6 = low_6.clone()
                low_6[:, :3] = low_6[:, :3].pow(gamma_val)

            optimizer.zero_grad()
            pred = model(low_6)
            loss = loss_fn(pred, high_3)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

    except StopIteration:
        # Python ≥3.7 propagates StopIteration from inside a generator as
        # RuntimeError, but a DataLoader worker exception can still surface here.
        if n_batches == 0:
            raise RuntimeError(
                '[train_one_epoch] DataLoader produced 0 batches — '
                'check for corrupted images or a batch_size larger than the dataset.'
            )
        print(f'[train_one_epoch] WARNING: StopIteration after {n_batches} batches; '
              f'partial epoch loss will be used.')

    if n_batches == 0:
        raise RuntimeError(
            '[train_one_epoch] 0 batches processed. '
            'Possible causes: drop_last=True with batch_size > shard size, '
            'or all DataLoader workers crashed.'
        )

    return total_loss / n_batches


def validate(model, loader, loss_fn):
    """Evaluate on full-resolution validation images.

    Runs with batch_size=1 and crop_size=None so PSNR reflects complete images.

    Returns:
        (avg_loss, avg_psnr): floats.
    """
    model.eval()
    total_loss = total_psnr = 0.0
    count = 0

    with torch.no_grad():
        for low_6, high_3, _ in loader:
            low_6 = low_6.to(DEVICE)
            high_3 = high_3.to(DEVICE)

            pred = model(low_6)
            total_loss += loss_fn(pred, high_3).item()

            for b in range(pred.shape[0]):
                enh_np = pred[b].cpu().numpy().transpose(1, 2, 0).clip(0, 1)
                high_np = high_3[b].cpu().numpy().transpose(1, 2, 0).clip(0, 1)
                total_psnr += psnr_metric(high_np, enh_np, data_range=1.0)
                count += 1

    if count == 0:
        raise RuntimeError('[validate] 0 images processed — val_loader is empty.')
    return total_loss / max(len(loader), 1), total_psnr / count


# ---------------------------------------------------------------------------
# Evaluation loop
# ---------------------------------------------------------------------------

def evaluation_loop(model, dataloader, checkpoint=None, save_dir=None):
    """Full test-set evaluation.

    Args:
        model:      the network (already on device).
        dataloader: DataLoader over the test set.
        checkpoint: optional path to a .pth file to load before evaluation.
        save_dir:   optional directory to save enhanced images.

    Returns:
        Dict with keys avg_psnr, avg_ssim, avg_lpips.
    """
    if checkpoint is not None:
        if os.path.exists(checkpoint):
            state = torch.load(checkpoint, map_location=DEVICE, weights_only=False)
            if isinstance(state, dict) and 'model_state_dict' in state:
                state = state['model_state_dict']
            model.load_state_dict(state)
            print(f'[eval] Loaded checkpoint: {checkpoint}')
        else:
            print(f'[eval] WARNING: checkpoint not found at "{checkpoint}". '
                  f'Using current weights.')
    else:
        print('[eval] No checkpoint provided — using currently loaded weights.')

    model.to(DEVICE).eval()
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    total_psnr = total_ssim = total_lpips = 0.0
    count = 0

    print(f'[eval] Evaluating {len(dataloader.dataset)} images...\n')

    with torch.no_grad():
        for low_6, high_3, names in dataloader:
            low_6 = low_6.to(DEVICE)
            high_3 = high_3.to(DEVICE)
            enhanced = model(low_6)

            for b in range(enhanced.shape[0]):
                enh_np = enhanced[b].cpu().numpy().transpose(1, 2, 0).clip(0, 1)
                high_np = high_3[b].cpu().numpy().transpose(1, 2, 0).clip(0, 1)
                fname = names[b] if isinstance(names, (list, tuple)) else names

                m = calculate_metrics(enh_np, high_np)
                total_psnr += m['PSNR']
                total_ssim += m['SSIM']
                total_lpips += m['LPIPS']
                count += 1

                print(
                    f'  [{count:>3}/{len(dataloader.dataset)}] {fname:<14}'
                    f'  PSNR {m["PSNR"]:>6.2f}'
                    f'  SSIM {m["SSIM"]:>5.3f}'
                    f'  LPIPS {m["LPIPS"]:>5.3f}'
                )

                if save_dir:
                    save_image(
                        enhanced[b].unsqueeze(0).cpu(),
                        os.path.join(save_dir, fname),
                    )

    avg_psnr = total_psnr / count
    avg_ssim = total_ssim / count
    avg_lpips = total_lpips / count

    print('\n' + '-' * 55)
    print(f'  Average PSNR  : {avg_psnr :.4f} dB')
    print(f'  Average SSIM  : {avg_ssim :.4f}')
    print(f'  Average LPIPS : {avg_lpips:.4f}')
    print('-' * 55)

    return dict(avg_psnr=avg_psnr, avg_ssim=avg_ssim, avg_lpips=avg_lpips)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    opt = parse_args()

    global DEVICE
    DEVICE, using_ddp = setup_ddp()
    rank = get_rank()
    world_size = get_world_size()

    cudnn.benchmark = True
    torch.manual_seed(42 + rank)
    np.random.seed(42 + rank)

    data_root = os.path.expanduser(opt.data_root)
    checkpoint_dir = os.path.expanduser(opt.checkpoint_dir)
    results_dir = os.path.expanduser(opt.results_dir)
    vis_dir = os.path.join(results_dir, 'training')

    if is_main():
        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(vis_dir, exist_ok=True)

    dataset_folder = {
        'v1':      'LOLv1',
        'v2_real': 'LOLv2_real',
        'v2_sync': 'LOLv2_sync',
    }[opt.dataset]
    ds_root = os.path.join(data_root, dataset_folder)

    # Datasets
    all_train = get_image_pairs(ds_root, split='Train')
    test_pairs = get_image_pairs(ds_root, split='Test')

    rng = np.random.default_rng(42)
    idx = rng.permutation(len(all_train)).tolist()
    split = math.floor(opt.val_split * len(all_train))
    train_pairs = [all_train[i] for i in idx[:split]]
    val_pairs = [all_train[i] for i in idx[split:]]

    train_ds = LOLDataset(train_pairs, crop_size=opt.cropSize, augment=True)
    val_ds = LOLDataset(val_pairs, crop_size=None, augment=False)

    if using_ddp:
        train_sampler = DistributedSampler(
            train_ds, num_replicas=world_size, rank=rank,
            shuffle=True, drop_last=True,
        )
        per_gpu_workers = opt.num_workers // world_size
        train_loader = DataLoader(
            train_ds,
            batch_size=opt.batchSize // world_size,
            sampler=train_sampler,
            num_workers=per_gpu_workers,
            pin_memory=True,
            persistent_workers=per_gpu_workers > 0,
            prefetch_factor=2 if per_gpu_workers > 0 else None,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=opt.batchSize,
            shuffle=True,
            num_workers=opt.num_workers,
            pin_memory=True,
            persistent_workers=opt.num_workers > 0,
            prefetch_factor=2 if opt.num_workers > 0 else None,
        )

    # Validation only on rank 0 to avoid duplicate metric reporting.
    val_loader = (
        DataLoader(val_ds, batch_size=1, shuffle=False,
                   num_workers=opt.num_workers, pin_memory=True)
        if is_main() else None
    )

    if is_main():
        print(f'Dataset : LOL-{opt.dataset}  '
              f'train={len(train_ds)}  val={len(val_ds)}  test={len(test_pairs)}')
        if using_ddp:
            print(f'DDP     : {world_size} GPUs  '
                  f'(effective batch={opt.batchSize}, {opt.batchSize // world_size} per GPU)')

    # Model
    in_ch = getattr(opt, 'in_channels', 6)
    model = HybridLLIENet(in_channels=in_ch, base=64).to(DEVICE)
    if using_ddp:
        model = DDP(model, device_ids=[rank], find_unused_parameters=False)
    if is_main():
        count_parameters(model)

    # Loss
    loss_fn = HybridLoss(
        lambda_l1=opt.lambda_l1,
        lambda_ssim=opt.lambda_ssim,
        lambda_edge=opt.lambda_edge,
        lambda_perc=opt.lambda_perc,
        use_perc=opt.perc,
        device=DEVICE,
    ).to(DEVICE)

    # Optimiser + scheduler
    optimizer = optim.Adam(model.parameters(), lr=opt.lr)
    cosine_scheduler = CosineAnnealingRestartLR(
        optimizer,
        periods=[opt.nEpochs - opt.warmup_epochs],
        restart_weights=[1],
        eta_min=1e-7,
    )
    scheduler = GradualWarmupScheduler(
        optimizer,
        warmup_epochs=opt.warmup_epochs,
        after_scheduler=cosine_scheduler,
    )

    # Resume
    start_epoch = 0
    if opt.start_epoch > 0:
        resume_path = os.path.join(checkpoint_dir, f'epoch_{opt.start_epoch:04d}.pth')
        start_epoch, _ = load_ckpt(resume_path, model, optimizer)
        if is_main():
            print(f'Resumed from {resume_path}  (epoch {start_epoch})')

    cfg_dict = vars(opt)
    best_ckpt = os.path.join(checkpoint_dir, 'best_checkpoint.pth')
    best_psnr = -float('inf')
    patience_cnt = 0
    variant = 'w_perc' if opt.perc else 'wo_perc'

    if is_main():
        print(f'\nStarting training [{variant}] — {opt.nEpochs} epochs, '
              f'patience={opt.patience}, device={DEVICE}')
        print('-' * 70)

    for epoch in range(start_epoch + 1, opt.nEpochs + 1):

        if using_ddp:
            train_sampler.set_epoch(epoch)

        train_loss = train_one_epoch(
            model, train_loader, optimizer, loss_fn, opt.grad_clip,
            use_gamma=opt.gamma,
            start_gamma=opt.start_gamma,
            end_gamma=opt.end_gamma,
        )

        if is_main():
            val_loss, val_psnr = validate(model, val_loader, loss_fn)
            current_lr = optimizer.param_groups[0]['lr']
            scheduler.step()

            if epoch % opt.snapshots == 0:
                ckpt_path = os.path.join(checkpoint_dir, f'epoch_{epoch:04d}.pth')
                save_ckpt(ckpt_path, model, optimizer, epoch, val_psnr, val_loss, cfg_dict)

            marker = ''
            if val_psnr > best_psnr:
                best_psnr = val_psnr
                patience_cnt = 0
                save_ckpt(best_ckpt, model, optimizer, epoch, val_psnr, val_loss, cfg_dict)
                marker = '  ← best'
            else:
                patience_cnt += 1

            if epoch == 1 or epoch % opt.image_every == 0:
                save_sample_grid(model, val_loader, vis_dir, epoch)

            print(
                f'Ep {epoch:>4}/{opt.nEpochs}  '
                f'train={train_loss:.5f}  val={val_loss:.5f}  '
                f'val_PSNR={val_psnr:.3f}  lr={current_lr:.2e}{marker}'
            )

            stop = patience_cnt >= opt.patience
        else:
            scheduler.step()
            stop = False

        if using_ddp:
            stop_tensor = torch.tensor(int(stop), device=DEVICE)
            dist.broadcast(stop_tensor, src=0)
            stop = bool(stop_tensor.item())

        if stop:
            if is_main():
                print(f'\nEarly stop at epoch {epoch} (patience={opt.patience} exceeded).')
            break

    if is_main():
        print('-' * 70)
        print(f'Training done [{variant}].  Best val PSNR: {best_psnr:.3f} dB')
        print(f'Best checkpoint: {best_ckpt}')

    if is_main():
        load_ckpt(best_ckpt, model)
        test_ds = LOLDataset(test_pairs, crop_size=None, augment=False)
        test_loader = DataLoader(test_ds, batch_size=1, shuffle=False,
                                 num_workers=opt.num_workers, pin_memory=True)
        final_save = os.path.join(results_dir, opt.dataset, variant)
        final_metrics = evaluation_loop(model, test_loader, checkpoint=None, save_dir=final_save)
        print(
            f'\nFinal test [{variant}]  '
            f'PSNR={final_metrics["avg_psnr"]:.4f}  '
            f'SSIM={final_metrics["avg_ssim"]:.4f}  '
            f'LPIPS={final_metrics["avg_lpips"]:.4f}'
        )

    cleanup_ddp()


if __name__ == '__main__':
    main()
