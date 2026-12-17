"""Photometric and geometric supervision for GSR²."""

from functools import lru_cache
from math import exp

import torch
import torch.nn.functional as F

from .gaussians import smallest_axis
from .renderer import render


@lru_cache
def gaussian_window(device, dtype):
    g = torch.tensor([exp(-i * i / 4.5) for i in range(-5, 6)])
    g = (g / g.sum()).to(device=device, dtype=dtype)
    return torch.outer(g, g).expand(3, 1, 11, 11).contiguous()


def ssim(x, y):
    window = gaussian_window(x.device, x.dtype)

    def blur(a):
        return F.conv2d(a, window, padding=5, groups=3)

    u, v = blur(x), blur(y)
    cov = blur(x * y) - u * v
    var = blur(x * x) - u * u + (blur(y * y) - v * v)
    return (
        ((2 * u * v + 0.01**2) * (2 * cov + 0.03**2))
        / ((u * u + v * v + 0.01**2) * (var + 0.03**2))
    ).mean()


def photometric(rgb, target):
    """Shared by the PBR and radiance branches (Eqs. 10 and 12)."""
    return 0.8 * F.l1_loss(rgb, target) + 0.2 * (1 - ssim(rgb, target))


def geometry(cam, model, pred, degree, cfg, axis_weight):
    """Eqs. 5–6. Compare learned world normals to depth and shortest-axis normals."""

    def standardize(x):
        return (x - x.mean()) / (x.std() + 1e-6)

    # The rasterizer derives a fixed normal target from median-filtered depth.
    axis = render(cam, model, degree, normal=smallest_axis(model)).normal
    n = pred.normal
    tv = sum(
        (n.diff(dim=d).square() * (-cam.rgb.diff(dim=d).abs().mean(0)).exp()).mean() for d in (1, 2)
    )
    pearson = (standardize(cam.depth_prior) * standardize(pred.depth)).mean()
    return (
        cfg.depth * (1 - pearson)
        + cfg.normal * F.l1_loss(n, cam.normal_prior)
        + cfg.consistency * F.l1_loss(n, pred.depth_normal)
        + cfg.tv * tv
        + axis_weight * F.l1_loss(n, axis)
    )
