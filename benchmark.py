"""Verify an entire dataset against the re-evaluated release checkpoints."""

import argparse
import json
from pathlib import Path
from statistics import mean

import lpips

from evaluate import evaluate
from scene import SCENES


def benchmark(data, weights, dataset, prior):
    reference = json.loads(Path(__file__).with_name("reference.json").read_text())
    if (dataset == "SCARED" and prior != "dn") or (dataset == "SimCol3D" and prior == "none"):
        raise ValueError(f"No reference weights for {dataset} with --prior {prior}")
    metric = lpips.LPIPS(net="vgg", verbose=False).cuda().eval()
    results = {}
    failures = []
    for scene, cfg in SCENES.items():
        if cfg.dataset != dataset:
            continue
        path = Path("" if prior == "dn" else prior) / (scene + ".pt")
        expected = reference[path.as_posix()]
        scores = evaluate(data / scene, weights / path, metric)
        results[scene] = scores
        for key, target in expected.items():
            tolerance = 0.001 if key in ("lpips", "ssim") else 0.01
            if not abs(scores[key] - target) <= tolerance:
                failures.append(f"{scene} {key} expected {target}, measured {scores[key]}")
    rows = list(results.values())
    results["mean"] = {k: mean(r[k] for r in rows) for k in rows[0]}
    print(json.dumps(results, indent=2, allow_nan=False))
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["C3VD", "SCARED", "SimCol3D"])
    parser.add_argument("--prior", choices=["dn", "depth", "none"], default="dn")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    args = parser.parse_args()
    benchmark(args.data, args.weights, args.dataset, args.prior)
