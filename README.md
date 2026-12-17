# GSR² · Gaussian Splatting with Reflectance Regularization for Endoscopic Scene Reconstruction

> **GSR²** uses the light that moves with an endoscope to recover scene geometry.
> During training, a reflectance model constrains depth and surface normals. At inference, standard 3D Gaussian Splatting renders novel views.

Chengkun Li, Kai Chen, Shi Qiu, Jason Ying-Kuen Chan, Qi Dou<br>
*The Chinese University of Hong Kong · IROS 2025*

[![Project Page](https://img.shields.io/badge/Project-Page-6C49DE.svg)](https://med-air.github.io/GSR2/)
[![IROS 2025 Paper](https://img.shields.io/badge/IROS%202025-Paper-B31B1B.svg)](https://doi.org/10.1109/IROS60139.2025.11247248)
[![Hugging Face Models](https://img.shields.io/badge/Hugging%20Face-23%20Checkpoints-FFCC4D.svg)](https://huggingface.co/chengkunli96/GSR2)

![Two rows of synchronized RGB, depth and surface normal comparisons. The left three columns show two C3VD scenes and the right three show two SCARED scenes.](assets/teaser-2x6.gif)

*Each divider shows **3DGS** (7k steps) on the left and **GSR²** (20k steps) on the right. Both methods share the same camera path and depth color scale within each scene.*

## 🌟 Highlights

- **Camera-mounted lighting.** The light follows the camera, so its distance to each Gaussian changes across views. The resulting brightness changes provide a cue for depth.
- **Shared geometry.** The radiance and reflectance branches use the same Gaussians. The reflectance branch learns albedo, roughness and metallicity alongside the scene geometry.
- **Standard rendering at inference.** Novel views use spherical harmonics (SH). The lighting model is only needed during training or when inspecting the reflectance branch.

<details>
<summary>Method overview and implementation details</summary>

![Radiance and reflectance branches sharing Gaussian geometry](assets/method.png)

[train.py](train.py) implements the two stages in Eqs. 11 and 13. [losses.py](gsr2/losses.py) combines photometric supervision with normals derived from depth and the shortest Gaussian axis.

For compatibility with the archived weights, [reflectance.py](gsr2/reflectance.py) uses camera-space normals and world-space viewing directions. It clamps the lookup cosine and retains the specular term on back faces. Relative to Eq. 9, metallicity affects the Fresnel term and the diffuse term omits the factor `1 − m`. The diffuse cubemap convolution includes the Lambertian normalization.

</details>

## 🚀 Quick Start

### Installation

Tested on Linux with an NVIDIA A800, Python 3.10, PyTorch 2.7.1 and CUDA 12.8. Install a matching CUDA toolkit with `nvcc`, a C++ compiler, curl and unzip.

```bash
git clone https://github.com/chengkunli96/GSR2.git
cd GSR2
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install pip==25.3 setuptools==79.0.1 wheel ninja
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install --no-build-isolation -r requirements.txt
bash install.sh
```

The installer verifies a pinned GS-IR archive and builds the rasterizer and simple-knn. The first reflectance run compiles the shading kernels.

### Pretrained models

[Hugging Face](https://huggingface.co/chengkunli96/GSR2) hosts **23 scene-specific checkpoints** from the original experiments. The [manifest](https://huggingface.co/chengkunli96/GSR2/blob/main/manifest.json) lists the training step, prior, SHA-256 and measured scores for each file.

| Dataset | Scenes | 20k models | 7k baselines |
|:--|:--|--:|--:|
| C3VD | `desc_t4_a`, `sigmoid_t2_a`, `trans_t1_a` | 9 | 9 |
| SCARED | `dataset6k1`, `dataset8k0`, `dataset9k1` | 3 | 0 |
| SimCol3D | `SyntheticColon_I` | 2 | 0 |

Download the default C3VD model for the top-left scene from the repository root.

```bash
python -m pip install -U huggingface_hub
hf download chengkunli96/GSR2 weights/trans_t1_a.pt --local-dir .
```

<details>
<summary>Download and verify all 23 checkpoints (2.23 GB)</summary>

```bash
hf download chengkunli96/GSR2 --include 'weights/*' --include SHA256SUMS --local-dir .
sha256sum -c SHA256SUMS
```

The default 20k models are in `weights/`. Monocular prior variants are in `weights/depth/` and `weights/none/`. The 7k C3VD baselines follow the same layout under `weights/initial/`.

</details>

### Rendering

The checkpoints require [matching scene files](docs/DATA.md). Prepared data are not included in the model download. The C3VD data link is pending. If you have `C3VD-data.zip`, extract it with `unzip -o C3VD-data.zip 'data/*'`.

With `data/trans_t1_a/` in place, run the following.

```bash
python render.py -m weights/trans_t1_a.pt
```

[render.py](render.py) saves RGB and world-space normal PNGs and depth arrays in millimeters under `output/trans_t1_a/renders/`. Use `-o` to change the output directory. Add `--pbr` to render the auxiliary branch of a 20k checkpoint.

## 📊 Experimental Results

C3VD results from the archived checkpoints. All variants use the original RGB-D point clouds, which can include held-out geometry.

| Method | Steps | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | Depth RMSE (mm) ↓ | Normal MAE (°) ↓ |
|:--|--:|--:|--:|--:|--:|--:|
| 3DGS | 7k | 31.880 | 0.879 | 0.327 | 5.339 | 40.646 |
| **GSR²** | 20k | **34.142** | **0.899** | **0.280** | **3.378** | **35.274** |

<details>
<summary>C3VD ablation and differences from the paper</summary>

The baseline uses no monocular priors. The default GSR² model uses depth and normal priors (`dn`) at initialization and adds reflectance regularization (RR) during joint training.

| Prior | Steps | RR | PSNR ↑ | SSIM ↑ | LPIPS ↓ | RMSE (mm) ↓ | Normal MAE (°) ↓ |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| none | 7k | | 31.880 | 0.879 | 0.327 | 5.339 | 40.646 |
| depth | 7k | | 32.042 | 0.880 | 0.317 | 4.637 | 37.296 |
| dn | 7k | | 31.453 | 0.879 | 0.325 | 4.965 | 40.143 |
| none | 20k | ✓ | 34.426 | 0.898 | 0.282 | 3.480 | 35.772 |
| depth | 20k | ✓ | 34.860 | 0.901 | 0.273 | 3.202 | 34.854 |
| dn | 20k | ✓ | 34.142 | 0.899 | 0.280 | 3.378 | 35.274 |

All three 20k rows match Table III at the displayed precision.

- **Table III.** The 7k `dn` LPIPS is 0.324542, which rounds to 0.325. The paper reports 0.324.
- **Table II.** The reported C3VD normal error of 35.772° matches the `none` variant. The default `dn` checkpoint gives 35.274°.
- **Other datasets.** The SCARED and SimCol3D checkpoints differ from Table I. See the [model card](https://huggingface.co/chengkunli96/GSR2) for measured scores and known limitations.

</details>

## 🛠️ Training

Train one scene with the default depth and normal priors.

```bash
python train.py -s data/trans_t1_a -m output/trans_t1_a
python render.py -m output/trans_t1_a
```

For a 606-step pipeline check, use `--smoke` with a separate output directory. Full C3VD training saves two inference checkpoints without optimizer state.

| Steps | Optimization | Checkpoint |
|:--|:--|:--|
| 1–7k | Initialize geometry and SH radiance with adaptive density control | `initial.pt` |
| 7k–15k | Jointly optimize radiance, geometry, materials and lighting | |
| 15k–20k | Freeze geometry and refine SH coefficients | `model.pt` |

<details>
<summary>Train all C3VD scenes with different priors</summary>

Set `prior` to `none`, `depth` or `dn`. These settings control the monocular priors. The [scene presets](gsr2/scene.py) use both priors at initialization for `dn` and set the normal prior weight to zero during joint training for `desc_t4_a` and `sigmoid_t2_a`.

```bash
prior=dn
for scene in desc_t4_a sigmoid_t2_a trans_t1_a; do
    python train.py -s "data/$scene" -m "output/$prior/$scene" --prior "$prior"
done
```

The default seed is 42. The camera sampler restarts after 7k as in the original two training jobs. CUDA kernels and adaptive density control can cause run-to-run variation.

</details>

## 📝 Citation

```bibtex
@inproceedings{li2025gsr2,
  title={Gaussian Splatting with Reflectance Regularization for Endoscopic Scene Reconstruction},
  author={Li, Chengkun and Chen, Kai and Qiu, Shi and Chan, Jason Ying-Kuen and Dou, Qi},
  booktitle={IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  pages={544--550},
  year={2025},
  doi={10.1109/IROS60139.2025.11247248}
}
```

## Acknowledgments

We build on [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting), [GS-IR](https://github.com/lzhnb/GS-IR) and [nvdiffrast](https://github.com/NVlabs/nvdiffrast). See the [upstream research license](LICENSE.md) and [dataset terms](docs/DATA.md).

The teaser pairs `trans_t1_a` with `dataset9k1` in the top row and `desc_t4_a` with `dataset8k0` in the bottom row. It uses our renderings of [C3VD](https://durrlab.github.io/C3VD/) by Bobrow et al. ([CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)) and [SCARED](https://endovissub2019-scared.grand-challenge.org/) (EndoVis 2019). The method figure by Li et al. is reproduced from the [project page](https://med-air.github.io/GSR2/) under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
