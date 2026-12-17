"""Render the test poses as RGB, depth in millimeters and world-space normals."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torchvision.utils import save_image

from gsr2.renderer import render
from gsr2.scene import SCENES, cameras


def view_args(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "-m", "--model", type=Path, required=True, help="Training directory or .pt checkpoint"
    )
    parser.add_argument(
        "-s", "--source", type=Path, help="Scene path (default: data/<checkpoint scene>)"
    )
    parser.add_argument("--pbr", action="store_true", help="Use the auxiliary reflectance branch")
    return parser


def predict(weights, root=None, *, pbr=False, evaluate=False):
    """Yield the same floating-point renders for export and evaluation."""
    if weights.is_dir():
        weights = weights / "model.pt"
    checkpoint = torch.load(weights, weights_only=True, map_location="cuda")
    scene = checkpoint["scene"]
    root = root or Path("data") / scene
    if scene != root.name:
        raise ValueError(f"{weights} is for {scene}, got {root.name}")
    cfg = SCENES[scene]
    model = checkpoint["model"]
    if not all(torch.isfinite(x).all() for x in model.values()):
        raise ValueError(f"Non-finite parameters in {weights}")
    if pbr:
        if checkpoint["iteration"] == checkpoint.get("schedule", [7000])[0]:
            raise ValueError("The initialization checkpoint has no trained reflectance branch")
        from gsr2.reflectance import Light

        light = Light().eval()
        light.intensity.copy_(model["light"])
        light.cube.base.copy_(model["cube"])
        light.cube.build_mips()

    for cam in cameras(root, "test" if evaluate else "render"):
        color = light(cam, model) if pbr else None
        pred = render(cam, model, degree=checkpoint.get("degree", 3), color=color, test=True)
        depth_mm = pred.depth * cfg.scale * cfg.mm_per_unit
        yield cam, pred, depth_mm, cfg


@torch.no_grad()
def export(weights, root, output, pbr):
    output.mkdir(parents=True, exist_ok=True)
    for cam, pred, depth_mm, _ in predict(weights, root, pbr=pbr):
        save_image(pred.rgb, output / f"{cam.name}.png")
        save_image(0.5 * (pred.normal + 1), output / f"{cam.name}_normal.png")
        np.save(output / f"{cam.name}_depth.npy", depth_mm.cpu().numpy())


if __name__ == "__main__":
    parser = view_args(__doc__)
    parser.add_argument("-o", "--output", type=Path, help="Directory for rendered images")
    args = parser.parse_args()
    base = args.model if args.model.is_dir() else Path("output") / args.model.stem
    folder = args.output or base / ("pbr" if args.pbr else "renders")
    export(args.model, args.source, folder, args.pbr)
    print(f"Saved renders to {folder}")
