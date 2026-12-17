"""Render held-out views and report scene means using the original evaluation conventions."""

import argparse
import json
from pathlib import Path

import lpips
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.utils import save_image

from render import render, ssim
from scene import SCENES, cameras


@torch.no_grad()
def evaluate(root, weights, perceptual, output=None, pbr=False):
    checkpoint = torch.load(weights, weights_only=True, map_location="cuda")
    if checkpoint["scene"] != root.name:
        raise ValueError(f"{weights} is for {checkpoint['scene']}, got {root.name}")
    cfg = SCENES[root.name]
    model = checkpoint["model"]
    if not all(torch.isfinite(x).all() for x in model.values()):
        raise ValueError(f"Non-finite parameters in {weights}")
    if pbr:
        from reflectance import Light

        light = Light()
        light.intensity.copy_(model["light"])
        light.cube.base.copy_(model["cube"])
    if output:
        output.mkdir(parents=True, exist_ok=True)
    rows = []
    for cam in cameras(root, "test"):
        color = light(cam, model) if pbr else None
        pred = render(cam, model, degree=checkpoint.get("degree", 3), color=color, test=True)
        units = 10 if cfg.dataset == "SimCol3D" else 1
        depth_mm = pred.depth * cfg.scale * units
        if output:
            save_image(pred.rgb, output / f"{cam.name}.png")
            save_image(0.5 * (pred.normal + 1), output / f"{cam.name}_normal.png")
            np.save(output / f"{cam.name}_depth.npy", depth_mm.cpu().numpy())
        # Historical PSNR averages three channel scores. LPIPS used unscaled RGB.
        mse = (pred.rgb - cam.rgb).square().mean((1, 2))
        valid = cam.depth < (500 if cfg.dataset == "SCARED" else 50)
        error = depth_mm - cam.depth * units
        row = {
            "psnr": -10 * mse.log10().mean(),
            "ssim": ssim(cam.rgb, pred.rgb),
            "lpips": perceptual(cam.rgb, pred.rgb).mean(),
            "mse": error[valid].square().mean(),
        }
        if cfg.dataset == "C3VD":
            rotation = cam.view.T.inverse()[:3, :3].T
            normal = pred.normal.permute(1, 2, 0) @ rotation.T
            cosine = F.cosine_similarity(normal, cam.normal, dim=-1)
            angle = cosine.clamp(-1, 1).acos().rad2deg()
            row["normal_deg"] = angle[angle < 180].mean()
        rows.append(row)
    scores = {k: torch.stack([r[k] for r in rows]).mean() for k in rows[0]}
    scores["rmse_mm"] = scores.pop("mse").sqrt()
    return {k: float(v) for k, v in scores.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--pbr", action="store_true", help="Evaluate the auxiliary shading branch")
    args = parser.parse_args()
    metric = lpips.LPIPS(net="vgg", verbose=False).cuda().eval()
    print(
        json.dumps(
            evaluate(args.scene, args.weights, metric, args.images, args.pbr),
            indent=2,
            allow_nan=False,
        )
    )
