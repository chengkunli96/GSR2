"""Half-resolution NeRF cameras and presets recovered from the experiment scripts."""

import json
import math
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import torch
from PIL import Image


class Preset(NamedTuple):
    dataset: str
    scale: float
    normal: float = 0.1
    depth: float = 0.02
    tv: float = 5.0
    rgb: float = 1.0
    consistency: float = 1.0
    stop: int = 15000

    @property
    def mm_per_unit(self):
        return 10 if self.dataset == "SimCol3D" else 1

    @property
    def depth_cutoff(self):
        return 500 if self.dataset == "SCARED" else 50


SCENES = {
    "desc_t4_a": Preset("C3VD", 1.5, normal=0),
    "sigmoid_t2_a": Preset("C3VD", 1.5, normal=0),
    "trans_t1_a": Preset("C3VD", 1.5),
    "dataset6k1": Preset("SCARED", 1.2, tv=1),
    "dataset8k0": Preset("SCARED", 1.0, rgb=0.5),
    "dataset9k1": Preset("SCARED", 1.2, rgb=0, consistency=0),
    "SyntheticColon_I": Preset("SimCol3D", 1.75, normal=0.05, depth=0.1, tv=1, stop=20000),
}


def training_presets(scene, prior):
    """Return the initialization and reflectance-stage loss weights."""
    cfg = SCENES[scene]
    warmup = Preset(cfg.dataset, cfg.scale, normal=0.2, tv=0.1)
    if prior == "dn":
        return warmup, cfg
    if cfg.dataset == "SCARED" or (cfg.dataset == "SimCol3D" and prior != "depth"):
        raise ValueError(f"No {prior} preset for {scene}")
    depth = 0.02 if prior == "depth" else 0.0
    return warmup._replace(normal=0.0, depth=depth), Preset(
        cfg.dataset, cfg.scale, normal=0.0, depth=depth
    )


class Camera:
    def __init__(self, root, meta, frame, mode):
        self.name = Path(frame["file_path"]).stem
        with Image.open(root / (frame["file_path"] + ".png")) as image:
            w, h = image.size
            size = round(w / 2), round(h / 2)
            pixels = torch.from_numpy(np.array(image.resize(size))).cuda() / 255.0
        self.rgb = pixels[..., :3].permute(2, 0, 1)
        if pixels.shape[-1] == 4:
            self.rgb *= pixels[..., 3]

        # Blender camera to OpenCV. The CUDA rasterizer takes transposed matrices.
        pose = np.array(frame["transform_matrix"], dtype=float)
        pose[:3, 1:3] *= -1
        self.view = torch.tensor(np.linalg.inv(pose), dtype=torch.float32, device="cuda").T
        self.center = self.view.inverse()[3, :3]
        self.tx = math.tan(meta["camera_angle_x"] / 2)
        self.ty = self.tx * h / w
        z = 100 / (100 - 0.01)
        proj = self.view.new_tensor(
            [[1 / self.tx, 0, 0, 0], [0, 1 / self.ty, 0, 0], [0, 0, z, -0.01 * z], [0, 0, 1, 0]]
        )
        self.proj = self.view @ proj.T

        if mode == "train":
            depth = np.load(root / "mono_depth" / (self.name + ".npy"))
            normal = cv2.imread(str(root / "normals_from_pretrain_opencv" / (self.name + ".png")))
            self.depth_prior = torch.from_numpy(cv2.resize(depth, size)).float().cuda()
            normal = cv2.cvtColor(cv2.resize(normal, size), cv2.COLOR_BGR2RGB)
            self.normal_prior = torch.from_numpy(normal).cuda().permute(2, 0, 1) / 127.5 - 1
        elif mode == "test":

            def read(key, mode):
                a = cv2.imread(str(root / (frame[key] + ".png")), cv2.IMREAD_UNCHANGED)
                return (
                    torch.from_numpy(
                        cv2.resize(a, size, interpolation=mode).astype("float32")
                    ).cuda()
                    / 65535
                )

            depth = read("depth_path", cv2.INTER_NEAREST)
            self.depth = depth[..., 0] if depth.ndim == 3 else depth
            self.depth = self.depth * meta["depth_scale"]
            if depth.ndim == 3 and depth.shape[-1] == 4:
                self.depth = self.depth * depth[..., 3] + 1000 * (1 - depth[..., 3])
            self.normal = None
            if "normal_path" in frame:
                self.normal = read("normal_path", cv2.INTER_LINEAR)[..., [2, 1, 0]] * 2 - 1


def cameras(root, split):
    """Render mode uses the test poses without reading any geometric ground truth."""
    mode = split
    if mode == "render":
        split = "test"
    meta = json.loads((root / f"transforms_{split}.json").read_text())
    if not meta["frames"]:
        raise ValueError(f"Empty {split} split for {root}")
    return [Camera(root, meta, f, mode) for f in meta["frames"]]
