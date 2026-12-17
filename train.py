"""Train GSR² on a single prepared scene."""

import argparse
import random
from pathlib import Path

import torch
from tqdm import trange

from gsr2.gaussians import initialize, update_density
from gsr2.losses import geometry, photometric
from gsr2.reflectance import Light
from gsr2.renderer import render
from gsr2.scene import cameras, training_presets


def save(path, model, light, metadata):
    tensors = dict(model, light=light.intensity, cube=light.cube.base)
    weights = {k: v.detach().cpu() for k, v in tensors.items()}
    if not all(torch.isfinite(x).all() for x in weights.values()):
        raise FloatingPointError("Non-finite model parameters")
    torch.save(dict(metadata, model=weights), path)


def train(root, output, seed, smoke, prior):
    rng = random.Random(seed)
    torch.manual_seed(seed)
    warmup, joint = training_presets(root.name, prior)
    warmup_end, joint_end, end = (600, 603, 606) if smoke else (7000, joint.stop, 20000)
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "scene": root.name,
        "prior": prior,
        "seed": seed,
        "schedule": [warmup_end, joint_end, end],
        "warmup": warmup._asdict(),
        "joint": joint._asdict(),
    }
    views = cameras(root, "train")
    rng.shuffle(views)
    sampling_state = rng.getstate()
    centers = torch.stack([v.center for v in views])
    extent = float((centers - centers.mean(0)).norm(dim=1).max()) * 1.1
    model, optimizer = initialize(root / "points3d.ply", extent)
    light = Light()
    lighting = torch.optim.Adam(light.parameters(), lr=0.05)
    stats = centers.new_zeros(len(model["xyz"]), 2)
    stack = []
    bar = trange(1, end + 1, mininterval=2)
    for step in bar:
        if step == warmup_end + 1:
            # The original second stage restarted the same seeded camera sampler.
            rng.setstate(sampling_state)
            stack.clear()
        if not stack:
            stack = views.copy()
        cam = stack.pop(rng.randrange(len(stack)))
        degree = min(3, step // 1000)

        if step <= warmup_end:
            # Stage 1 (Eq. 11). Initialize geometry and radiance together.
            pred = render(cam, model, degree, derive=True)
            loss = photometric(pred.rgb, cam.rgb) + geometry(cam, model, pred, degree, warmup, 1.0)
        elif step <= joint_end:
            # Stage 2 (Eq. 13). Both branches share positions, opacity and shape.
            pbr = render(cam, model, degree, color=light(cam, model), derive=True)
            loss = photometric(pbr.rgb, cam.rgb) + geometry(cam, model, pbr, degree, joint, 0.1)
            if joint.rgb:
                radiance = render(cam, model, degree)
                loss = loss + joint.rgb * photometric(radiance.rgb, cam.rgb)
        else:
            # Finish with SH-only refinement, preserving the optimized geometry.
            frozen = {k: v if k in ("dc", "rest") else v.detach() for k, v in model.items()}
            loss = photometric(render(cam, frozen, degree).rgb, cam.rgb)
        loss.backward()

        if step <= warmup_end:
            stats = update_density(model, optimizer, stats, pred, extent, step)
        # The original stage checkpoints were saved before the final optimizer step.
        if step not in (warmup_end, end):
            optimizer.step()
            optimizer.param_groups[0]["lr"] = 0.00016 * extent * 0.01 ** (step / 30000)
        optimizer.zero_grad(set_to_none=True)
        if warmup_end < step <= joint_end and step < end:
            lighting.step()
            lighting.zero_grad(set_to_none=True)
            with torch.no_grad():
                light.cube.clamp_(min=0.0)
        if step % 100 == 0 or step == end:
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step}")
            bar.set_postfix(loss=float(loss.detach()), points=len(model["xyz"]), refresh=False)

        if step in (warmup_end, end):
            filename = "initial.pt" if step == warmup_end else "model.pt"
            save(output / filename, model, light, dict(metadata, iteration=step, degree=degree))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-s", "--source", type=Path, required=True)
    parser.add_argument("-m", "--model", type=Path, required=True, help="Output directory")
    parser.add_argument("--prior", choices=["dn", "depth", "none"], default="dn")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true", help="Run a shortened 606-step check")
    args = parser.parse_args()
    train(args.source, args.model, args.seed, args.smoke, args.prior)
