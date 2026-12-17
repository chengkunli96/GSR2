# GSR² · Gaussian Splatting with Reflectance Regularization for Endoscopic Scene Reconstruction

**IROS 2025** · [Paper](https://doi.org/10.1109/IROS60139.2025.11247248) · [Project page](https://med-air.github.io/GSR2/) · [Data and metrics](DATA.md)

Chengkun Li¹, Kai Chen¹, Shi Qiu¹, Jason Ying-Kuen Chan², Qi Dou¹

¹ Department of Computer Science and Engineering · ² Department of Otorhinolaryngology, Head and Neck Surgery<br>
The Chinese University of Hong Kong

![Endoscopic reconstruction results from GSR²](assets/teaser.png)

GSR² learns geometry from multiple endoscopic views. During training, a camera-mounted
light and per-Gaussian materials provide an additional rendering loss. At inference,
the standard spherical harmonic (SH) branch renders novel views.

## Installation

Tested on Linux with an NVIDIA A800, Python 3.10 and CUDA 12.8. Install a matching
CUDA toolkit with `nvcc`, a C++ compiler, curl and unzip. Run commands from the repository root.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install pip==25.3 setuptools==79.0.1 wheel ninja
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install --no-build-isolation -r requirements.txt
bash install.sh
```

The installer verifies a pinned GS-IR source archive and builds the rasterizer and
simple-knn. The first use of the reflectance branch compiles additional CUDA kernels.
LPIPS downloads VGG16 on first use.

## C3VD data and checkpoints

The bundles below are prepared for release. Public download links are pending.

| Archive | Contents |
| --- | --- |
| `C3VD-data.zip` | Three prepared scenes, 248 training views and 26 test views |
| `C3VD-weights.zip` | Nine 20k checkpoints including the main model and two prior ablations |
| `C3VD-initial.zip` (optional) | Nine 7k checkpoints before reflectance regularization (RR) |

Put the first two archives and `SHA256SUMS` in the repository root. The archives
share the same [data notice](DATA.md). All variants use the original RGB-D point
cloud, built before the final split. This initialization can include test geometry.

```bash
sha256sum -c SHA256SUMS
unzip -o C3VD-data.zip
unzip -o C3VD-weights.zip
python render.py -m weights/desc_t4_a.pt
python evaluate.py -m weights/desc_t4_a.pt
python benchmark.py C3VD
```

Rendering saves RGB and world-space normal PNGs and depth arrays in mm under
`output/desc_t4_a/renders/`. Use `-o` to change the directory. Add `--pbr` to render
or evaluate the auxiliary branch of a 20k checkpoint. The 7k models have no trained
reflectance branch. Evaluation uses floating-point renders directly. The benchmark
weights all scenes equally.

## Training

```bash
python train.py -s data/desc_t4_a -m output/desc_t4_a
python render.py -m output/desc_t4_a
python evaluate.py -m output/desc_t4_a
```

Use `--smoke` with a separate output directory for a 606-step pipeline check.
A full run saves `initial.pt` at 7k steps and `model.pt` at 20k. Both are inference
checkpoints without optimizer state. The default seed is 42.
The camera sampler restarts after 7k as in the original two training jobs. CUDA
kernels and adaptive density control can still cause run-to-run variation.

![Shared Gaussian geometry and the radiance and reflectance branches](assets/method.png)

Follow [train.py](train.py) for the two stages and [losses.py](losses.py) for the objectives.

- **1–7k** · Optimize geometry and SH radiance with adaptive density control (Eq. 11).
- **7k–15k** · Add the [reflectance branch](reflectance.py) to regularize shared geometry (Eq. 13).
- **15k–20k** · Freeze geometry and refine SH coefficients on C3VD.

The [scene presets](scene.py) specify the loss weights for each stage. The `dn`
preset uses both monocular priors at initialization. During joint training, the
normal prior weight is zero for `desc_t4_a` and `sigmoid_t2_a`. The other presets
are `depth` (depth only) and `none` (no monocular priors).

To train and score the full C3VD split, choose a prior and run the following.

```bash
prior=dn
for scene in desc_t4_a sigmoid_t2_a trans_t1_a; do
    python train.py -s "data/$scene" -m "output/$prior/$scene" --prior "$prior"
done
python benchmark.py C3VD --runs "output/$prior" --initial
python benchmark.py C3VD --runs "output/$prior"
```

## Reproducing Table III

```bash
bash scripts/c3vd.sh
# Optional 7k baselines
sha256sum -c C3VD-initial.zip.sha256
unzip -o C3VD-initial.zip
bash scripts/c3vd.sh --initial
```

These are **remeasured archived checkpoints**. The benchmark checks each scene against
[reference scores](reference.json) within 0.001 for SSIM and LPIPS and 0.01 for
other metrics. Use `--runs` to report fresh results independently.

| Prior | Steps | RR | PSNR ↑ | SSIM ↑ | LPIPS ↓ | RMSE (mm) ↓ | Normal MAE (°) ↓ |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| none | 7k | | 31.880 | 0.879 | 0.327 | 5.339 | 40.646 |
| depth | 7k | | 32.042 | 0.880 | 0.317 | 4.637 | 37.296 |
| dn | 7k | | 31.453 | 0.879 | 0.325 | 4.965 | 40.143 |
| none | 20k | ✓ | 34.426 | 0.898 | 0.282 | 3.480 | 35.772 |
| depth | 20k | ✓ | 34.860 | 0.901 | 0.273 | 3.202 | 34.854 |
| dn | 20k | ✓ | 34.142 | 0.899 | 0.280 | 3.378 | 35.274 |

All three 20k rows match Table III at the displayed precision. The 7k `dn` LPIPS
is 0.324542 (Table III reports 0.324). Table II reports 35.772° for C3VD normals,
which matches the `none` checkpoint. The default `dn` checkpoint gives 35.274°.
The SCARED and SimCol3D presets are included for reference. Their archived results
differ from Table I and their data and weights are outside this release.

**Fresh training.** One complete run of the default `dn` preset on the three C3VD
scenes (A800, seed 42, 20k steps) gave 34.060 dB PSNR, 0.899 SSIM, 0.278 LPIPS,
3.604 mm depth RMSE and 36.720° normal MAE. The largest depth difference was on
`trans_t1_a` (4.851 mm retrained, 3.492 mm archived).

### Reflectance conventions

For compatibility with the archived weights, [reflectance.py](reflectance.py) uses
camera-space normals and world-space viewing directions. It clamps the lookup cosine
and retains the specular term on back faces. In Eq. 9, the implementation uses
metallicity in the Fresnel term and omits the diffuse factor `1 − m`. The diffuse
cubemap convolution includes the Lambertian normalization.

## Citation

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

We build on [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting),
[GS-IR](https://github.com/lzhnb/GS-IR) and [nvdiffrast](https://github.com/NVlabs/nvdiffrast).
See the [upstream research license](LICENSE.md) and [dataset terms](DATA.md).
Figures by Li et al. are reproduced unchanged from the [project page](https://med-air.github.io/GSR2/)
under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
