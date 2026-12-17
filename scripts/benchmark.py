"""Evaluate all scenes and check archived weights against measured reference scores."""

import argparse
import json
import sys
from pathlib import Path
from statistics import mean

import lpips

# Running this file directly puts scripts/ on the import path instead of the repo root.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate import evaluate
from gsr2.scene import SCENES


def benchmark(args):
    prior = args.prior or "dn"
    directory = args.weights / "initial" if args.initial else args.weights
    if prior != "dn":
        directory /= prior
    reference = json.loads(Path(__file__).with_name("reference.json").read_text())
    results, failures = {}, []
    metric = lpips.LPIPS(net="vgg", verbose=False).cuda().eval()
    for scene, cfg in SCENES.items():
        if cfg.dataset != args.dataset:
            continue
        if args.runs:
            path = args.runs / scene / ("initial.pt" if args.initial else "model.pt")
        else:
            path = directory / f"{scene}.pt"
            key = path.relative_to(args.weights).as_posix()
            if key not in reference:
                raise ValueError(f"No archived results for {key}")
        scores = evaluate(args.data / scene, path, metric)
        results[scene] = scores
        if not args.runs:
            for name, target in reference[key].items():
                tolerance = 0.001 if name in ("lpips", "ssim") else 0.01
                if not abs(scores[name] - target) <= tolerance:
                    failures.append(f"{scene} {name} expected {target}, measured {scores[name]}")
    rows = list(results.values())
    results["mean"] = {k: mean(r[k] for r in rows) for k in rows[0]}
    print(json.dumps(results, indent=2, allow_nan=False))
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["C3VD", "SCARED", "SimCol3D"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--initial", action="store_true", help="Evaluate before regularization")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--prior", choices=["dn", "depth", "none"], help="Archived variant")
    source.add_argument("--runs", type=Path, help="New training runs, one directory per scene")
    benchmark(parser.parse_args())
