"""Evaluate a checkpoint on the complete test split using the paper's metric conventions."""

import json

import lpips
import torch
import torch.nn.functional as F

from gsr2.losses import ssim
from render import predict, view_args


def normal_mae(cam, world_normal):
    """Camera-space angular error in degrees. Preserve the original 180° exclusion."""
    rotation = cam.view.T.inverse()[:3, :3].T
    normal = world_normal.permute(1, 2, 0) @ rotation.T
    cosine = F.cosine_similarity(normal, cam.normal, dim=-1)
    angle = cosine.clamp(-1, 1).acos().rad2deg()
    return angle[angle < 180].mean()


@torch.no_grad()
def evaluate(root, weights, perceptual, pbr=False):
    rows = []
    for cam, pred, depth_mm, cfg in predict(weights, root, pbr=pbr, evaluate=True):
        # Average channel PSNRs. LPIPS receives unscaled RGB before PNG clipping.
        mse = (pred.rgb - cam.rgb).square().mean((1, 2))
        valid = cam.depth < cfg.depth_cutoff
        error = depth_mm - cam.depth * cfg.mm_per_unit
        row = {
            "psnr": -10 * mse.log10().mean(),
            "ssim": ssim(cam.rgb, pred.rgb),
            "lpips": perceptual(cam.rgb, pred.rgb).mean(),
            "mse": error[valid].square().mean(),
        }
        if cfg.dataset == "C3VD":
            row["normal_deg"] = normal_mae(cam, pred.normal)
        rows.append(row)
    scores = {key: torch.stack([r[key] for r in rows]).mean() for key in rows[0]}
    scores["rmse_mm"] = scores.pop("mse").sqrt()
    return {key: float(value) for key, value in scores.items()}


if __name__ == "__main__":
    args = view_args(__doc__).parse_args()
    metric = lpips.LPIPS(net="vgg", verbose=False).cuda().eval()
    scores = evaluate(args.source, args.model, metric, args.pbr)
    print(json.dumps(scores, indent=2, allow_nan=False))
