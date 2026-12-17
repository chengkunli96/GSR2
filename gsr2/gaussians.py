"""Gaussian initialization and adaptive density control adapted from 3DGS (Inria, 2023)."""

import math

import numpy as np
import torch
import torch.nn.functional as F
from plyfile import PlyData
from simple_knn._C import distCUDA2
from torch import nn


def initialize(path, extent):
    vertices = PlyData.read(path)["vertex"]

    def columns(names):
        values = np.stack([vertices[k] for k in names], axis=1)
        return torch.tensor(values, dtype=torch.float32, device="cuda")

    xyz = columns("xyz")
    dc = (columns(("red", "green", "blue")) / 255 - 0.5) / 0.28209479177387814
    scale = distCUDA2(xyz).clamp_min(1e-7).sqrt().log()
    n = len(xyz)
    params = {
        "xyz": xyz,
        "dc": dc[:, None],
        "rest": xyz.new_zeros(n, 15, 3),
        "scaling": scale[:, None].repeat(1, 3),
        "rotation": xyz.new_tensor([1, 0, 0, 0]).repeat(n, 1),
        "opacity": xyz.new_full((n, 1), math.log(1 / 9)),
        "normal": xyz.new_tensor([0, 0, 1]).repeat(n, 1),
        "albedo": torch.ones_like(xyz),
        "roughness": xyz.new_ones(n, 1),
        "metallic": xyz.new_ones(n, 1),
    }
    model = {k: nn.Parameter(v) for k, v in params.items()}
    rates = {
        "xyz": 0.00016 * extent,
        "dc": 0.0025,
        "rest": 0.0025 / 20,
        "scaling": 0.005,
        "rotation": 0.001,
    }
    groups = [{"params": [v], "name": k, "lr": rates.get(k, 0.05)} for k, v in model.items()]
    return model, torch.optim.Adam(groups, lr=0.0, eps=1e-15)


def rotations(model):
    w, x, y, z = F.normalize(model["rotation"]).unbind(1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ],
        dim=1,
    ).reshape(-1, 3, 3)


def smallest_axis(model):
    axis = model["scaling"].argmin(1)
    return rotations(model).gather(2, axis[:, None, None].expand(-1, 3, 1)).squeeze(2)


@torch.no_grad()
def densify(model, optimizer, gradient, extent, step):
    """Clone small Gaussians and replace large ones by two samples. Keep Adam moments for survivors."""
    scales = model["scaling"].exp()
    size = scales.amax(1)
    active = gradient >= 0.0002
    split = active & (size > 0.01 * extent)
    clone = active & ~split
    children = split.nonzero().flatten().repeat(2)
    keep = (~split).nonzero().flatten()
    ids = torch.cat([keep, clone.nonzero().flatten(), children])
    new = {k: v[ids] for k, v in model.items()}
    if len(children):
        noise = torch.normal(torch.zeros_like(scales[children]), scales[children])
        new["xyz"][-len(children) :] += (rotations(model)[children] @ noise[..., None]).squeeze(2)
        new["scaling"][-len(children) :] -= math.log(1.6)

    valid = new["opacity"].sigmoid().flatten() >= 0.005
    if step > 3000:
        valid &= new["scaling"].exp().amax(1) <= 0.1 * extent
    reset = step % 3000 == 0
    if reset:
        new["opacity"].clamp_max_(math.log(0.01 / 0.99))

    for group in optimizer.param_groups:
        key = group["name"]
        old = model[key]
        param = nn.Parameter(new[key][valid])
        state = optimizer.state.pop(old, None)
        if state:
            for name in ("exp_avg", "exp_avg_sq"):
                moments = state[name][ids]
                moments[len(keep) :] = 0
                if reset and key == "opacity":
                    moments.zero_()
                state[name] = moments[valid]
            optimizer.state[param] = state
        group["params"][0] = model[key] = param


@torch.no_grad()
def update_density(model, optimizer, stats, pred, extent, step):
    """Accumulate screen-space gradients over visible views during initialization."""
    visible = pred.radii > 0
    stats[visible, 0] += pred.screen.grad[visible, :2].norm(dim=1)
    stats[visible, 1] += 1
    if step > 500 and step % 100 == 0:
        gradient = stats[:, 0] / stats[:, 1].clamp_min(1)
        densify(model, optimizer, gradient, extent, step)
        return stats.new_zeros(len(model["xyz"]), 2)
    return stats
