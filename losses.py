"""
losses.py — Objective functions for HybridLLIENet.

Provides:
  - SSIMLoss
  - EdgeLoss
  - VGGFeatureExtractor
  - PerceptualLoss
  - HybridLoss
"""

from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import vgg19


class SSIMLoss(nn.Module):
    """Differentiable SSIM loss: 1 − SSIM(pred, target)."""

    def __init__(self, window_size=11, sigma=1.5):
        super().__init__()
        self.window_size = window_size
        self.register_buffer('window', self._gaussian_window(window_size, sigma))

    @staticmethod
    def _gaussian_window(size, sigma):
        coords = torch.arange(size, dtype=torch.float32) - size // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g = g / g.sum()
        return (g.unsqueeze(1) * g.unsqueeze(0)).unsqueeze(0).unsqueeze(0)

    def _ssim(self, x, y):
        C1, C2 = 0.01 ** 2, 0.03 ** 2
        C = x.shape[1]
        win = self.window.expand(C, 1, -1, -1).to(x.device)
        pad = self.window_size // 2

        mu_x = F.conv2d(x, win, padding=pad, groups=C)
        mu_y = F.conv2d(y, win, padding=pad, groups=C)
        mu_xx = mu_x * mu_x
        mu_yy = mu_y * mu_y
        mu_xy = mu_x * mu_y

        sig_xx = F.conv2d(x * x, win, padding=pad, groups=C) - mu_xx
        sig_yy = F.conv2d(y * y, win, padding=pad, groups=C) - mu_yy
        sig_xy = F.conv2d(x * y, win, padding=pad, groups=C) - mu_xy

        num = (2 * mu_xy + C1) * (2 * sig_xy + C2)
        den = (mu_xx + mu_yy + C1) * (sig_xx + sig_yy + C2)
        return (num / den).mean()

    def forward(self, pred, target):
        return 1.0 - self._ssim(pred, target)


class EdgeLoss(nn.Module):
    """Laplacian pyramid edge loss penalising high-frequency structural errors.

    Adds an explicit supervision signal on texture and edges, preventing the
    network from producing over-smoothed outputs. loss_weight=50.0 matches
    HVI-CIDNet's default E_weight.
    """

    def __init__(self, loss_weight=50.0):
        super().__init__()
        k = torch.Tensor([[.05, .25, .4, .25, .05]])
        self.kernel = torch.matmul(k.t(), k).unsqueeze(0).repeat(3, 1, 1, 1)
        self.weight = loss_weight

    def conv_gauss(self, img):
        n_channels, _, kw, kh = self.kernel.shape
        kernel = self.kernel.to(img.device)
        img = F.pad(img, (kw // 2, kh // 2, kw // 2, kh // 2), mode='replicate')
        return F.conv2d(img, kernel, groups=n_channels)

    def laplacian_kernel(self, current):
        filtered = self.conv_gauss(current)
        down = filtered[:, :, ::2, ::2]
        new_filter = torch.zeros_like(filtered)
        new_filter[:, :, ::2, ::2] = down * 4
        filtered = self.conv_gauss(new_filter)
        return current - filtered

    def forward(self, x, y):
        return F.mse_loss(self.laplacian_kernel(x), self.laplacian_kernel(y)) * self.weight


# VGG-19 layer names in order, used for index-based slicing.
_VGG19_NAMES = [
    'conv1_1', 'relu1_1', 'conv1_2', 'relu1_2', 'pool1',
    'conv2_1', 'relu2_1', 'conv2_2', 'relu2_2', 'pool2',
    'conv3_1', 'relu3_1', 'conv3_2', 'relu3_2', 'conv3_3', 'relu3_3', 'conv3_4', 'relu3_4', 'pool3',
    'conv4_1', 'relu4_1', 'conv4_2', 'relu4_2', 'conv4_3', 'relu4_3', 'conv4_4', 'relu4_4', 'pool4',
    'conv5_1', 'relu5_1', 'conv5_2', 'relu5_2', 'conv5_3', 'relu5_3', 'conv5_4', 'relu5_4', 'pool5',
]


class VGGFeatureExtractor(nn.Module):
    """VGG-19 feature extractor for perceptual loss.

    Only instantiates layers up to the last requested layer to avoid loading
    unused weights. Inputs are expected to be in [0, 1]; ImageNet
    normalisation is applied internally when use_input_norm=True.

    Args:
        layer_name_list: list of VGG layer names to return features for.
        use_input_norm: normalise input with ImageNet mean/std before VGG.
        requires_grad: if False, freeze all VGG weights.
    """

    def __init__(self, layer_name_list, use_input_norm=True, requires_grad=False):
        super().__init__()
        self.layer_name_list = layer_name_list
        self.use_input_norm = use_input_norm

        max_idx = max(_VGG19_NAMES.index(v) for v in layer_name_list)
        features = vgg19(weights='IMAGENET1K_V1').features[:max_idx + 1]

        modified = OrderedDict(zip(_VGG19_NAMES, features))
        self.vgg_net = nn.Sequential(modified)

        if not requires_grad:
            self.vgg_net.eval()
            for p in self.parameters():
                p.requires_grad = False

        if use_input_norm:
            self.register_buffer('mean', torch.Tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer('std', torch.Tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        if self.use_input_norm:
            x = (x - self.mean) / self.std
        output = {}
        for key, layer in self.vgg_net._modules.items():
            x = layer(x)
            if key in self.layer_name_list:
                output[key] = x.clone()
        return output


class PerceptualLoss(nn.Module):
    """VGG-19 perceptual loss — MSE between intermediate feature maps.

    Layer weights and perceptual_weight=1.0 match HVI-CIDNet's P_loss.
    Combined with lambda_perc=0.01 in HybridLoss this gives the same
    effective weight as HVI-CIDNet's opt.P_weight * P_loss.
    """

    def __init__(self, layer_weights=None, perceptual_weight=1.0):
        super().__init__()
        if layer_weights is None:
            layer_weights = {'conv1_2': 1, 'conv2_2': 1, 'conv3_4': 1, 'conv4_4': 1}
        self.layer_weights = layer_weights
        self.perceptual_weight = perceptual_weight
        self.vgg = VGGFeatureExtractor(list(layer_weights.keys()))

    def forward(self, x, gt):
        x_feat = self.vgg(x)
        gt_feat = self.vgg(gt.detach())
        loss = sum(
            F.mse_loss(x_feat[k], gt_feat[k]) * self.layer_weights[k]
            for k in x_feat
        )
        return loss * self.perceptual_weight


class HybridLoss(nn.Module):
    """Combined training loss.

    L = λ_l1   · L1(pred, gt)
      + λ_ssim · SSIMLoss(pred, gt)
      + EdgeLoss(pred, gt)
      [+ λ_perc · PerceptualLoss(pred, gt)  if use_perc=True]

    Two variants:
      wo_perc (use_perc=False): optimises PSNR.
      w_perc  (use_perc=True):  optimises LPIPS at a small PSNR cost (~0.4 dB).

    Args:
        lambda_l1:   weight for L1 loss.
        lambda_ssim: weight for SSIM loss.
        lambda_edge: weight inside EdgeLoss (passed to its constructor).
        lambda_perc: outer weight scaling PerceptualLoss.
        use_perc:    enable perceptual loss (w_perc variant).
        device:      device for PerceptualLoss VGG weights.
    """

    def __init__(self, lambda_l1=0.8, lambda_ssim=0.2, lambda_edge=50.0,
                 lambda_perc=0.01, use_perc=False, device='cuda'):
        super().__init__()
        self.lambda_l1 = lambda_l1
        self.lambda_ssim = lambda_ssim
        self.lambda_perc = lambda_perc
        self.use_perc = use_perc

        self.l1 = nn.L1Loss()
        self.ssim = SSIMLoss()
        self.edge = EdgeLoss(lambda_edge)

        if use_perc:
            self.perc = PerceptualLoss(
                layer_weights={'conv1_2': 1, 'conv2_2': 1, 'conv3_4': 1, 'conv4_4': 1},
                perceptual_weight=1.0,
            ).to(device)
            print('[Loss] PerceptualLoss ENABLED  (w_perc variant)')
        else:
            self.perc = None
            print('[Loss] PerceptualLoss DISABLED (wo_perc variant)')

    def forward(self, pred, target):
        loss = (
            self.lambda_l1 * self.l1(pred, target)
            + self.lambda_ssim * self.ssim(pred, target)
            + self.edge(pred, target)
        )
        if self.use_perc and self.perc is not None:
            loss = loss + self.lambda_perc * self.perc(pred, target)
        return loss
