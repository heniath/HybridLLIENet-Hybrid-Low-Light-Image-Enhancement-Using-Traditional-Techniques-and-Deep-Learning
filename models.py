"""
models.py — Neural network architecture for HybridLLIENet.

Provides:
  - DoubleConv
  - PriorFusionSE
  - HybridLLIENet
  - count_parameters()
"""

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """Two 3×3 convolutions: (Conv → GroupNorm → GELU) × 2.

    GroupNorm replaces BatchNorm to avoid train/eval stat mismatch when
    validating on full-resolution images with batch_size=1.
    """

    def __init__(self, in_ch, out_ch):
        super().__init__()
        num_groups = min(8, out_ch)
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(num_groups, out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(num_groups, out_ch),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


class PriorFusionSE(nn.Module):
    """Learned 1×1 projection stem followed by Squeeze-and-Excitation attention.

    The stem projects the fixed preprocessing channels into a learned embedding
    space before SE computes attention weights. This allows the model to adapt
    the prior representation to dataset statistics rather than treating it as
    immutable. The stem costs channels² extra parameters.
    """

    def __init__(self, channels=6, reduction=2):
        super().__init__()
        mid = max(channels // reduction, 1)
        self.stem = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=True),
            nn.GELU(),
        )
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x = self.stem(x)
        w = self.se(x).view(x.shape[0], -1, 1, 1)
        return x * w


class HybridLLIENet(nn.Module):
    """Hybrid Low-Light Image Enhancement Network.

    Architecture: SE prior fusion → 3-level U-Net → residual RGB output.

    Design choices:
      - Strided Conv2d downsampling (learnable) instead of MaxPool2d.
      - Learned scalar residual gate α blending network output with the
        original RGB input; initialised to 0 so sigmoid(0) = 0.5.
      - Output clamped to [0, 1] (not passed through sigmoid).

    Args:
        in_channels: number of input channels (6 for full model: R,G,B,L,V,Y).
        base: base feature width; encoder stages use base, base×2, base×4.

    Input:  (B, in_channels, H, W)
    Output: (B, 3, H, W) — enhanced RGB in [0, 1].
    """

    def __init__(self, in_channels=6, base=64):
        super().__init__()

        self.fusion = PriorFusionSE(channels=in_channels)

        self.enc1 = DoubleConv(in_channels, base)
        self.enc2 = DoubleConv(base, base * 2)
        self.enc3 = DoubleConv(base * 2, base * 4)

        self.down1 = nn.Conv2d(base, base, kernel_size=2, stride=2, bias=False)
        self.down2 = nn.Conv2d(base * 2, base * 2, kernel_size=2, stride=2, bias=False)
        self.down3 = nn.Conv2d(base * 4, base * 4, kernel_size=2, stride=2, bias=False)

        self.bottleneck = DoubleConv(base * 4, base * 8)

        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = DoubleConv(base * 8, base * 4)

        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = DoubleConv(base * 4, base * 2)

        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = DoubleConv(base * 2, base)

        self.head = nn.Conv2d(base, 3, 1)

        # Learned residual gate; sigmoid(0) = 0.5 at initialisation.
        self.res_gate = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        rgb_in = x[:, :3]

        x = self.fusion(x)

        e1 = self.enc1(x)
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        b = self.bottleneck(self.down3(e3))

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        alpha = torch.sigmoid(self.res_gate)
        out = self.head(d1) * (1.0 - alpha) + rgb_in * alpha
        return torch.clamp(out, 0.0, 1.0)


def count_parameters(model):
    """Print total and trainable parameter counts, plus the initial res_gate α."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Parameters — total: {total:,}  trainable: {trainable:,}')

    gate_param = next(
        (p for name, p in model.named_parameters() if name.split('.')[-1] == 'res_gate'),
        None,
    )
    if gate_param is not None:
        print(f'  res_gate α (initial): {torch.sigmoid(gate_param).item():.4f}')
