"""Shared rasterization for radiance, reflectance and geometry."""

from math import exp
from typing import NamedTuple

import torch
import torch.nn.functional as F
from diff_gaussian_rasterization import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
)


class Render(NamedTuple):
    rgb: torch.Tensor
    depth: torch.Tensor
    normal: torch.Tensor
    depth_normal: torch.Tensor
    screen: torch.Tensor
    radii: torch.Tensor


def render(cam, model, degree=3, color=None, normal=None, test=False, derive=False):
    _, h, w = cam.rgb.shape
    settings = GaussianRasterizationSettings(
        image_height=h,
        image_width=w,
        tanfovx=cam.tx,
        tanfovy=cam.ty,
        bg=cam.rgb.new_zeros(3),
        scale_modifier=1.0,
        viewmatrix=cam.view,
        projmatrix=cam.proj,
        sh_degree=degree,
        campos=cam.center,
        prefiltered=False,
        debug=False,
        inference=test,
        argmax_depth=False,
    )
    screen = torch.zeros_like(model["xyz"], requires_grad=True)
    rgb, radii, alpha, depth, dn, n, *_ = GaussianRasterizer(settings)(
        means3D=model["xyz"],
        means2D=screen,
        opacities=model["opacity"].sigmoid(),
        normal=F.normalize(model["normal"]) if normal is None else normal,
        albedo=model["albedo"].sigmoid(),
        roughness=model["roughness"].sigmoid(),
        metallic=model["metallic"].sigmoid(),
        scales=model["scaling"].exp(),
        rotations=F.normalize(model["rotation"]),
        colors_precomp=color,
        shs=torch.cat((model["dc"], model["rest"]), 1) if color is None else None,
        derive_normal=derive,
    )
    if test:
        alpha = torch.where(alpha < 0.004, 0.0, torch.where(alpha > 0.996, 1.0, alpha))
        n = n * alpha + (1 - alpha) * n.new_tensor([0, 0, 1])[:, None, None]
    return Render(rgb, depth[0], F.normalize(n, dim=0), F.normalize(dn, dim=0), screen, radii)


def ssim(x, y):
    g = torch.tensor([exp(-i * i / 4.5) for i in range(-5, 6)])
    g = (g / g.sum()).to(x)
    window = torch.outer(g, g).expand(3, 1, 11, 11).contiguous()

    def blur(a):
        return F.conv2d(a, window, padding=5, groups=3)

    u, v = blur(x), blur(y)
    cov = blur(x * y) - u * v
    var = blur(x * x) - u * u + (blur(y * y) - v * v)
    return (
        ((2 * u * v + 0.01**2) * (2 * cov + 0.03**2))
        / ((u * u + v * v + 0.01**2) * (var + 0.03**2))
    ).mean()
