"""
utils.py — Schedulers, DDP helpers, metrics, and file I/O for HybridLLIENet.

Provides:
  Schedulers  : CosineAnnealingRestartLR, GradualWarmupScheduler
  DDP helpers : is_ddp(), get_rank(), get_world_size(), is_main(),
                setup_ddp(), cleanup_ddp()
  Metrics     : get_lpips(), calculate_metrics()
  File I/O    : save_ckpt(), load_ckpt(), save_sample_grid()
"""

import math
import os

import lpips
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from skimage.metrics import structural_similarity as ssim_metric
from torch.optim.lr_scheduler import _LRScheduler
from torchvision.utils import save_image


# ---------------------------------------------------------------------------
# Schedulers
# ---------------------------------------------------------------------------

class CosineAnnealingRestartLR(_LRScheduler):
    """Cosine annealing with optional warm restarts.

    Args:
        optimizer:       wrapped optimiser.
        periods:         list of epoch counts per cosine cycle.
        restart_weights: peak LR scale at each restart; must match len(periods).
        eta_min:         minimum learning rate.
        last_epoch:      last completed epoch (−1 to start fresh).
    """

    def __init__(self, optimizer, periods, restart_weights=(1,),
                 eta_min=1e-7, last_epoch=-1):
        self.periods = periods
        self.restart_weights = restart_weights
        self.eta_min = eta_min
        assert len(self.periods) == len(self.restart_weights), \
            'periods and restart_weights must have the same length.'
        self.cumulative_period = [
            sum(self.periods[:i + 1]) for i in range(len(self.periods))
        ]
        super().__init__(optimizer, last_epoch)

    def _get_position(self):
        for i, period in enumerate(self.cumulative_period):
            if self.last_epoch <= period:
                return i
        return len(self.cumulative_period) - 1

    def get_lr(self):
        idx = self._get_position()
        weight = self.restart_weights[idx]
        nearest_restart = 0 if idx == 0 else self.cumulative_period[idx - 1]
        progress = (self.last_epoch - nearest_restart) / self.periods[idx]
        cos_scale = 0.5 * (1.0 + math.cos(math.pi * progress))
        return [
            self.eta_min + weight * (base_lr - self.eta_min) * cos_scale
            for base_lr in self.base_lrs
        ]


class GradualWarmupScheduler(_LRScheduler):
    """Linear LR warmup for warmup_epochs, then delegates to after_scheduler.

    Args:
        optimizer:       wrapped optimiser.
        warmup_epochs:   number of linear warm-up epochs.
        after_scheduler: scheduler to hand off to after warm-up.
        last_epoch:      last completed epoch.
    """

    def __init__(self, optimizer, warmup_epochs, after_scheduler, last_epoch=-1):
        self.warmup_epochs = warmup_epochs
        self.after_scheduler = after_scheduler
        self.finished = False
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            scale = (self.last_epoch + 1) / self.warmup_epochs
            return [base_lr * scale for base_lr in self.base_lrs]
        if not self.finished:
            self.after_scheduler.base_lrs = self.base_lrs
            self.finished = True
        self.after_scheduler.last_epoch = self.last_epoch - self.warmup_epochs
        return self.after_scheduler.get_lr()

    def step(self, epoch=None):
        if self.finished and self.after_scheduler:
            self.after_scheduler.step()
        super().step(epoch)


# ---------------------------------------------------------------------------
# DDP helpers
# ---------------------------------------------------------------------------

def is_ddp():
    """Return True when running in a multi-process torchrun job."""
    return dist.is_available() and dist.is_initialized()

def get_rank():
    return dist.get_rank() if is_ddp() else 0

def get_world_size():
    return dist.get_world_size() if is_ddp() else 1

def is_main():
    """Return True for rank 0 (the only process that logs, saves, and validates)."""
    return get_rank() == 0

def setup_ddp():
    """Initialise the NCCL process group when launched via torchrun.

    Falls back gracefully to single-GPU / CPU when torchrun env vars are absent.

    Returns:
        (device, using_ddp): the torch.device for this process and a bool.
    """
    local_rank = int(os.environ.get('LOCAL_RANK', -1))
    if local_rank == -1:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        return device, False
    dist.init_process_group(backend='nccl')
    torch.cuda.set_device(local_rank)
    return torch.device(f'cuda:{local_rank}'), True

def cleanup_ddp():
    if is_ddp():
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Globals — set properly in main() after setup_ddp()
# ---------------------------------------------------------------------------

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
LPIPS_FN = None


def get_lpips():
    """Return a cached LPIPS network (Alex backbone), creating it on first call."""
    global LPIPS_FN
    if LPIPS_FN is None:
        LPIPS_FN = lpips.LPIPS(net='alex').to(DEVICE)
    return LPIPS_FN


def calculate_metrics(img_enh, img_gt):
    """Compute PSNR, SSIM, and LPIPS for a single image pair.

    Args:
        img_enh: float32 numpy array (H, W, 3) in [0, 1].
        img_gt:  float32 numpy array (H, W, 3) in [0, 1].

    Returns:
        Dict with keys 'PSNR', 'SSIM', 'LPIPS'.
    """
    img_enh = img_enh.astype(np.float32)
    img_gt = img_gt.astype(np.float32)

    psnr_val = psnr_metric(img_gt, img_enh, data_range=1.0)
    ssim_val = ssim_metric(img_gt, img_enh, channel_axis=-1, data_range=1.0)

    def to_lpips(x):
        t = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float()
        return (t * 2.0 - 1.0).to(DEVICE)

    with torch.no_grad():
        lpips_val = get_lpips()(to_lpips(img_enh), to_lpips(img_gt)).item()

    return {'PSNR': psnr_val, 'SSIM': ssim_val, 'LPIPS': lpips_val}


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def _unwrap(model):
    """Strip DDP or DataParallel wrapper to access the bare module."""
    if isinstance(model, (nn.parallel.DistributedDataParallel, nn.DataParallel)):
        return model.module
    return model


def save_ckpt(path, model, optimizer, epoch, val_psnr, val_loss, cfg_dict):
    """Save a checkpoint as a plain state_dict (DDP-unwrapped)."""
    torch.save({
        'epoch': epoch,
        'model_state_dict': _unwrap(model).state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_psnr': val_psnr,
        'val_loss': val_loss,
        'cfg': cfg_dict,
    }, path)


def load_ckpt(path, model, optimizer=None):
    """Load a checkpoint, handling legacy 'module.' prefixes transparently.

    Returns:
        (epoch, val_psnr) from the saved state.
    """
    state = torch.load(path, map_location=DEVICE, weights_only=False)
    sd = state.get('model_state_dict', state)
    if any(k.startswith('module.') for k in sd):
        sd = {k[len('module.'):]: v for k, v in sd.items()}
    _unwrap(model).load_state_dict(sd)
    if optimizer and 'optimizer_state_dict' in state:
        optimizer.load_state_dict(state['optimizer_state_dict'])
    return state.get('epoch', 0), state.get('val_psnr', 0.0)


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def save_sample_grid(model, loader, save_dir, epoch):
    """Save a 3-row grid of (low RGB | prediction | ground truth) for 4 samples."""
    model.eval()
    low_6, high_3, _ = next(iter(loader))
    low_6 = low_6[:4].to(DEVICE)
    with torch.no_grad():
        pred = model(low_6)
    grid_imgs = torch.stack(
        [low_6[:4, :3].cpu(), pred.cpu(), high_3[:4].cpu()],
        dim=1,
    ).flatten(0, 1)
    os.makedirs(save_dir, exist_ok=True)
    save_image(grid_imgs, os.path.join(save_dir, f'epoch_{epoch:04d}.png'),
               nrow=4, normalize=False, value_range=(0, 1))
