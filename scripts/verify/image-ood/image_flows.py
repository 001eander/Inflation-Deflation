"""Real NVP and M-flow pieces matching the archived experiment description.

Assumptions where the public archive does not spell out the layer internals:

* A two-scale Real NVP means two channel-squeezing stages: 3x32x32 -> 12x16x16
  -> 48x8x8.  Each stage applies ``blocks_per_scale`` affine coupling blocks.
* Couplings use a channel split and a small convolutional network of width 48
  (one hidden layer by default, configurable).  Consecutive blocks alternate
  which half is transformed so every channel changes across a scale.
* The latent base distribution is standard normal in the flow's output space.
* M-flow takes the first 8x8 channel (64 values) of the outer flow output as u
  and maps it back through the outer inverse with the other 47 channels zeroed.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class Squeeze(nn.Module):
    """Space-to-depth bijection with trivial Jacobian determinant."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        if h % 2 or w % 2:
            raise ValueError(f"spatial size must be even, got {h}x{w}")
        x = x.view(b, c, h // 2, 2, w // 2, 2)
        x = x.permute(0, 1, 3, 5, 2, 4).contiguous()
        return x.view(b, 4 * c, h // 2, w // 2)

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        b, c4, h, w = x.shape
        c = c4 // 4
        x = x.view(b, c, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).contiguous()
        return x.view(b, c, 2 * h, 2 * w)


class AffineCoupling2d(nn.Module):
    """Channel-split affine coupling layer for 2-D tensors."""

    def __init__(
        self,
        channels: int,
        width: int = 48,
        hidden_layers: int = 1,
        scale_clip: float = 1.0,
        zero_init: bool = True,
        reverse: bool = False,
    ):
        super().__init__()
        if channels < 2:
            raise ValueError("coupling needs at least two channels")
        self.channels = channels
        self.split = channels // 2
        self.rest = channels - self.split
        self.scale_clip = scale_clip
        self.reverse = reverse
        layers: list[nn.Module] = [
            nn.Conv2d(self.split, width, 3, padding=1),
            nn.ReLU(),
        ]
        for _ in range(hidden_layers - 1):
            layers.extend([nn.Conv2d(width, width, 3, padding=1), nn.ReLU()])
        self.net = nn.Sequential(*layers)
        self.out = nn.Conv2d(width, 2 * self.rest, 3, padding=1)
        if zero_init:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x1, x2 = x[:, : self.split], x[:, self.split :]
        if self.reverse:
            s, t = self.out(self.net(x2)).chunk(2, dim=1)
            s = torch.clamp(s, -self.scale_clip, self.scale_clip)
            y1 = x1 * torch.exp(s) + t
            out = torch.cat([y1, x2], dim=1)
        else:
            s, t = self.out(self.net(x1)).chunk(2, dim=1)
            s = torch.clamp(s, -self.scale_clip, self.scale_clip)
            y2 = x2 * torch.exp(s) + t
            out = torch.cat([x1, y2], dim=1)
        return out, s.sum(dim=(1, 2, 3))

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        y1, y2 = y[:, : self.split], y[:, self.split :]
        if self.reverse:
            s, t = self.out(self.net(y2)).chunk(2, dim=1)
            s = torch.clamp(s, -self.scale_clip, self.scale_clip)
            x1 = (y1 - t) * torch.exp(-s)
            return torch.cat([x1, y2], dim=1)
        s, t = self.out(self.net(y1)).chunk(2, dim=1)
        s = torch.clamp(s, -self.scale_clip, self.scale_clip)
        x2 = (y2 - t) * torch.exp(-s)
        return torch.cat([y1, x2], dim=1)


class ImageRealNVP(nn.Module):
    """Two-scale Real NVP on 3x32x32 images, output shape (B, 48, 8, 8)."""

    def __init__(
        self,
        width: int = 48,
        blocks_per_scale: int = 4,
        hidden_layers: int = 1,
        scale_clip: float = 1.0,
        zero_init: bool = True,
        in_channels: int = 3,
        scales: int = 2,
    ):
        super().__init__()
        self.squeeze = Squeeze()
        self.out_channels = in_channels * (4**scales)
        channels = in_channels
        blocks_by_scale = []
        for _ in range(scales):
            channels *= 4
            blocks_by_scale.append(
                nn.ModuleList(
                    [
                        AffineCoupling2d(
                            channels,
                            width=width,
                            hidden_layers=hidden_layers,
                            scale_clip=scale_clip,
                            zero_init=zero_init,
                            reverse=bool(block_index % 2),
                        )
                        for block_index in range(blocks_per_scale)
                    ]
                )
            )
        self.blocks_by_scale = nn.ModuleList(blocks_by_scale)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logdet = x.new_zeros(x.shape[0])
        h = x
        for blocks in self.blocks_by_scale:
            h = self.squeeze(h)
            for block in blocks:
                h, ld = block(h)
                logdet = logdet + ld
        return h, logdet

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        h = z
        for blocks in reversed(self.blocks_by_scale):
            for block in reversed(blocks):
                h = block.inverse(h)
            h = self.squeeze.inverse(h)
        return h


class AffineCoupling1d(nn.Module):
    """Affine coupling for the 64-dimensional M-flow latent density."""

    def __init__(
        self,
        dim: int,
        hidden: int = 128,
        hidden_layers: int = 2,
        scale_clip: float = 1.0,
        zero_init: bool = True,
        reverse: bool = False,
    ):
        super().__init__()
        if dim < 2:
            raise ValueError("coupling needs dim >= 2")
        self.dim = dim
        self.split = dim // 2
        self.rest = dim - self.split
        self.scale_clip = scale_clip
        self.reverse = reverse
        layers: list[nn.Module] = [nn.Linear(self.split, hidden), nn.ReLU()]
        for _ in range(hidden_layers - 1):
            layers.extend([nn.Linear(hidden, hidden), nn.ReLU()])
        self.net = nn.Sequential(*layers)
        self.out = nn.Linear(hidden, 2 * self.rest)
        if zero_init:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x1, x2 = x[:, : self.split], x[:, self.split :]
        if self.reverse:
            s, t = self.out(self.net(x2)).chunk(2, dim=1)
            s = torch.clamp(s, -self.scale_clip, self.scale_clip)
            y1 = x1 * torch.exp(s) + t
            out = torch.cat([y1, x2], dim=1)
        else:
            s, t = self.out(self.net(x1)).chunk(2, dim=1)
            s = torch.clamp(s, -self.scale_clip, self.scale_clip)
            y2 = x2 * torch.exp(s) + t
            out = torch.cat([x1, y2], dim=1)
        return out, s.sum(dim=1)

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        y1, y2 = y[:, : self.split], y[:, self.split :]
        if self.reverse:
            s, t = self.out(self.net(y2)).chunk(2, dim=1)
            s = torch.clamp(s, -self.scale_clip, self.scale_clip)
            x1 = (y1 - t) * torch.exp(-s)
            return torch.cat([x1, y2], dim=1)
        s, t = self.out(self.net(y1)).chunk(2, dim=1)
        s = torch.clamp(s, -self.scale_clip, self.scale_clip)
        x2 = (y2 - t) * torch.exp(-s)
        return torch.cat([y1, x2], dim=1)


class LatentFlow(nn.Module):
    """Four affine coupling blocks on the low-dimensional M-flow coordinates."""

    def __init__(
        self,
        dim: int = 64,
        blocks: int = 4,
        hidden: int = 128,
        hidden_layers: int = 2,
        scale_clip: float = 1.0,
        zero_init: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.blocks = nn.ModuleList(
            [
                AffineCoupling1d(
                    dim,
                    hidden=hidden,
                    hidden_layers=hidden_layers,
                    scale_clip=scale_clip,
                    zero_init=zero_init,
                    reverse=bool(block_index % 2),
                )
                for block_index in range(blocks)
            ]
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logdet = x.new_zeros(x.shape[0])
        h = x
        for block in self.blocks:
            h, ld = block(h)
            logdet = logdet + ld
        return h, logdet

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        h = z
        for block in reversed(self.blocks):
            h = block.inverse(h)
        return h


def standard_normal_log_prob(z: torch.Tensor) -> torch.Tensor:
    flat = z.reshape(z.shape[0], -1)
    return -0.5 * (flat.pow(2) + math.log(2.0 * math.pi)).sum(dim=1)


def flow_log_prob(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Total log density of x under a flow with standard normal output base."""
    z, logdet = model.forward(x)
    return standard_normal_log_prob(z) + logdet


def project_u(outer: ImageRealNVP, u: torch.Tensor) -> torch.Tensor:
    """Decode 64-dimensional coordinates u into a 3x32x32 image."""
    if u.shape[1] != 64:
        raise ValueError(f"expected 64 coordinates, got {u.shape[1]}")
    b = u.shape[0]
    z = torch.zeros(b, outer.out_channels, 8, 8, dtype=u.dtype, device=u.device)
    z[:, 0] = u.reshape(b, 8, 8)
    return outer.inverse(z)


def jacobian_logdet(outer: ImageRealNVP, u: torch.Tensor) -> torch.Tensor:
    """Return 0.5 * log det(J^T J) for g: R^64 -> R^3072 at each row of u.

    Uses forward-mode automatic differentiation through the outer inverse.  The
    matrix is tiny (64x64) and evaluated in float64 for stable slogdet.
    """
    try:
        from torch.func import jacfwd, vmap

        def g_single(u_single: torch.Tensor) -> torch.Tensor:
            first = u_single.view(1, 1, 8, 8)
            rest = torch.zeros(
                1,
                outer.out_channels - 1,
                8,
                8,
                dtype=u_single.dtype,
                device=u_single.device,
            )
            z = torch.cat([first, rest], dim=1)
            return outer.inverse(z).reshape(-1)

        jac = vmap(jacfwd(g_single))(u)  # (B, 3072, 64)
    except Exception:  # noqa: BLE001  # pragma: no cover - fallback for unusual torch builds

        def g_batch(u_batch: torch.Tensor) -> torch.Tensor:
            b = u_batch.shape[0]
            first = u_batch.reshape(b, 1, 8, 8)
            rest = torch.zeros(
                b,
                outer.out_channels - 1,
                8,
                8,
                dtype=u_batch.dtype,
                device=u_batch.device,
            )
            z = torch.cat([first, rest], dim=1)
            return outer.inverse(z).reshape(b, -1)

        from torch.func import jvp

        columns = []
        for i in range(u.shape[1]):
            tangent = torch.zeros_like(u)
            tangent = tangent.clone()
            tangent[:, i] = 1.0
            _, col = jvp(g_batch, (u,), (tangent,))
            columns.append(col)
        jac = torch.stack(columns, dim=-1)

    jac64 = jac.double()
    gram = jac64.transpose(-1, -2) @ jac64  # (B, 64, 64)
    diag_mean = torch.diagonal(gram, dim1=-2, dim2=-1).mean(dim=-1, keepdim=True)
    scale = torch.clamp(diag_mean, min=1e-8, max=None)
    eye = torch.eye(64, dtype=torch.float64, device=gram.device).unsqueeze(0)
    logdet = torch.full(
        (gram.shape[0],), float("nan"), dtype=torch.float64, device=gram.device
    )
    pending = torch.arange(gram.shape[0], device=gram.device)
    for mult in (1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2):
        if pending.numel() == 0:
            break
        jittered = gram[pending] + (mult * scale[pending].unsqueeze(-1)) * eye
        sign, value = torch.linalg.slogdet(jittered)
        ok = (sign > 0) & torch.isfinite(value)
        if ok.any():
            logdet[pending[ok]] = value[ok]
        pending = pending[~ok]
    if pending.numel():
        # Singular Gram matrix: floor eigenvalues instead of returning NaN.
        eigen = torch.linalg.eigvalsh(gram[pending])
        floor = 1e-12 * scale[pending]
        eigen = torch.clamp(eigen, min=floor)
        logdet[pending] = torch.log(eigen).sum(dim=-1)
    return 0.5 * logdet
