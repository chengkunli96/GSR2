"""Train a single GSR2 scene from its initial point cloud."""

import argparse
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import trange

from gaussians import densify, initialize, smallest_axis
from reflectance import Light
from render import render, ssim
from scene import SCENES, Preset, cameras


def photometric(rgb, target):
    return 0.8 * F.l1_loss(rgb, target) + 0.2 * (1 - ssim(rgb, target))


def geometry(cam, model, pred, degree, cfg, axis_weight):
    def standardize(x):
        return (x - x.mean()) / (x.std() + 1e-6)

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


def train(root, output, seed, smoke, prior):
    random.seed(seed)
    torch.manual_seed(seed)
    cfg = SCENES[root.name]
    warmup = Preset(cfg.dataset, cfg.scale, normal=0.2, tv=0.1)
    if prior != "dn":
        if cfg.dataset == "SCARED" or (cfg.dataset == "SimCol3D" and prior != "depth"):
            raise ValueError("No archived preset for this combination")
        depth = 0.02 if prior == "depth" else 0.0
        warmup = warmup._replace(normal=0.0, depth=depth)
        cfg = Preset(cfg.dataset, cfg.scale, normal=0.0, depth=depth)
    start, stop, end = (600, 603, 606) if smoke else (7000, cfg.stop, 20000)
    views = cameras(root, "train")
    random.shuffle(views)
    centers = torch.stack([v.center for v in views])
    extent = float((centers - centers.mean(0)).norm(dim=1).max()) * 1.1
    model, optimizer = initialize(root / "points3d.ply", extent)
    light = Light()
    lighting = torch.optim.Adam(light.parameters(), lr=0.05)
    stats = centers.new_zeros(len(model["xyz"]), 2)
    stack = []
    bar = trange(1, end + 1)
    for step in bar:
        if not stack:
            stack = views.copy()
        cam = stack.pop(random.randrange(len(stack)))
        degree = min(3, step // 1000)
        if step <= start:
            pred = render(cam, model, degree, derive=True)
            loss = photometric(pred.rgb, cam.rgb) + geometry(cam, model, pred, degree, warmup, 1.0)
        elif step <= stop:
            pred = render(cam, model, degree, color=light(cam, model), derive=True)
            loss = photometric(pred.rgb, cam.rgb) + geometry(cam, model, pred, degree, cfg, 0.1)
            if cfg.rgb:
                loss = loss + cfg.rgb * photometric(render(cam, model, degree).rgb, cam.rgb)
        else:
            # Final radiance refinement updates spherical harmonics only.
            frozen = {k: v if k in ("dc", "rest") else v.detach() for k, v in model.items()}
            loss = photometric(render(cam, frozen, degree).rgb, cam.rgb)
        loss.backward()

        with torch.no_grad():
            if step <= start:
                visible = pred.radii > 0
                stats[visible, 0] += pred.screen.grad[visible, :2].norm(dim=1)
                stats[visible, 1] += 1
                if step > 500 and step % 100 == 0:
                    densify(model, optimizer, stats[:, 0] / stats[:, 1].clamp_min(1), extent, step)
                    stats = centers.new_zeros(len(model["xyz"]), 2)
            if step not in (start, end):
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer.param_groups[0]["lr"] = 0.00016 * extent * 0.01 ** (step / 30000)
            if start < step <= stop and step < end:
                lighting.step()
                lighting.zero_grad(set_to_none=True)
                light.cube.clamp_(min=0.0)
            if step % 100 == 0 or step == end:
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at step {step}")
                bar.set_postfix(loss=float(loss), points=len(model["xyz"]))

    tensors = dict(model, light=light.intensity, cube=light.cube.base)
    weights = {k: v.detach().cpu() for k, v in tensors.items()}
    if not all(torch.isfinite(x).all() for x in weights.values()):
        raise FloatingPointError("Non-finite model parameters")
    output.parent.mkdir(exist_ok=True, parents=True)
    torch.save(
        {"scene": root.name, "iteration": end, "degree": degree, "prior": prior, "model": weights},
        output,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prior", choices=["dn", "depth", "none"], default="dn")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--smoke", action="store_true", help="Exercise densification, PBR and SH refinement"
    )
    args = parser.parse_args()
    train(args.scene, args.output, args.seed, args.smoke, args.prior)
