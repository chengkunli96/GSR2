# GSR²

**Gaussian Splatting with Reflectance Regularization for Endoscopic Scene Reconstruction**

Chengkun Li, Kai Chen, Shi Qiu, Jason Ying-Kuen Chan and Qi Dou · IROS 2025

[Project](https://med-air.github.io/GSR2/) · [Paper](https://doi.org/10.1109/IROS60139.2025.11247248) · [Data and metrics](DATA.md)

GSR² learns a radiance field and per-Gaussian material parameters. A camera-mounted
light and a differentiable shading branch regularize geometry during optimization.
Novel views use the standard spherical harmonic radiance branch.

## Install

Tested on Linux with an A800, Python 3.10, PyTorch 2.7.1 and CUDA 12.8.
Install a matching CUDA toolkit with `nvcc`, a C++ compiler, Git and curl.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip 'setuptools<81' wheel ninja
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install --no-build-isolation -r requirements.txt
bash install.sh
```

The installer verifies a pinned GS-IR archive and builds its rasterizer and simple-knn.
The first training run compiles the shading kernels. LPIPS downloads VGG16 on first use.

## Evaluate

Start with the C3VD data and weights archives. Put them and their checksum file in
the repository root. Use `unzip -o` for the shared data notice.

```bash
sha256sum -c SHA256SUMS
unzip -o C3VD-data.zip
unzip -o C3VD-weights.zip
python evaluate.py data/desc_t4_a weights/desc_t4_a.pt --images output/views
python benchmark.py C3VD
```

The evaluator writes RGB, world-space normals and depth in mm when given `--images`.
Use `--pbr` to inspect the auxiliary shading branch. The benchmark checks every scene
against [measured checkpoint scores](reference.json) and exits with a nonzero status
on drift greater than 0.001 for SSIM/LPIPS or 0.01 for PSNR, RMSE or normal MAE.

## Train

```bash
python train.py data/desc_t4_a output/desc_t4_a.pt
python evaluate.py data/desc_t4_a output/desc_t4_a.pt
```

Use `--smoke` for a 606-step pipeline check. The full run initializes and densifies
Gaussians through step 7,000, adds reflectance regularization through step 15,000
and refines radiance through step 20,000. Scene-specific weights and exceptions
are in [scene.py](scene.py). For example, SimCol3D keeps the shading loss through
step 20,000. The compact implementation combines the original separate training runs.
Fresh training can vary with the GPU, sampling order and CUDA kernels.

The compatibility implementation in `reflectance.py` follows the archived code.
It rotates normals to the camera frame but uses the world-space point-to-camera
direction in the reflection calculation.
It clamps the cosine for the lookup and does not explicitly zero the back-facing
specular term. These conventions differ from a literal implementation of Eq. 9.

C3VD supports `--prior none`, `--prior depth` and `--prior dn` (default) for both
training and benchmarking. These control the monocular priors. All presets share the
stored RGB-D initialization described in [DATA.md](DATA.md). Checkpoints contain
inference tensors including the lighting and materials. They omit optimizer state.

## Verified C3VD weights

| Prior | Paper variant | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Depth RMSE (mm) ↓ | Normal MAE (°) ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| none | 3GS + RR | 34.426 | 0.898 | 0.282 | 3.480 | 35.772 |
| depth | 3GS-Dep. + RR | 34.860 | 0.901 | 0.273 | 3.202 | 34.854 |
| dn | 3GS-DN + RR | 34.142 | 0.899 | 0.280 | 3.378 | 35.274 |

All three rows reproduce Table III to the displayed precision. For the default model,
the C3VD RGB and depth scores match Tables I and II. Table II reports 35.772° for
normals, which we measure for the variant without monocular priors.

The SCARED and SimCol3D presets are included for transparency. Their archived RGB
results differ from Table I. Reference values describe measured checkpoints only.

## Acknowledgments and citation

We use [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting),
[GS-IR](https://github.com/lzhnb/GS-IR) and
[nvdiffrast](https://github.com/NVlabs/nvdiffrast). See [LICENSE.md](LICENSE.md)
for the original Gaussian Splatting non-commercial research and evaluation terms.
Third-party packages and datasets retain their own terms.

```bibtex
@inproceedings{li2025gsr2,
  title={Gaussian Splatting with Reflectance Regularization for Endoscopic Scene Reconstruction},
  author={Li, Chengkun and Chen, Kai and Qiu, Shi and Chan, Jason Ying-Kuen and Dou, Qi},
  booktitle={IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  year={2025},
  doi={10.1109/IROS60139.2025.11247248}
}
```
