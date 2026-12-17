# Data and evaluation protocol

The processed scenes retain the original train and test lists. The two lists share no image
IDs within a scene. Training reads the initial point cloud, training images, camera poses and
precomputed monocular priors. The historical preprocessing built the initial point clouds
from RGB-D frames before the final split. This protocol does not demonstrate RGB-only
initialization or strict exclusion of held-out geometry from initialization.

| Source | Scene | Train | Test | Depth multiplier |
| --- | --- | ---: | ---: | ---: |
| C3VD | desc_t4_a | 97 | 6 | 1.5 |
| C3VD | sigmoid_t2_a | 103 | 13 | 1.5 |
| C3VD | trans_t1_a | 48 | 7 | 1.5 |
| SCARED | dataset6k1 | 85 | 15 | 1.2 |
| SCARED | dataset8k0 | 76 | 16 | 1.0 |
| SCARED | dataset9k1 | 80 | 15 | 1.2 |
| SimCol3D | SyntheticColon_I | 90 | 4 | 1.75 |

## Files in a scene

- `transforms_{train,test}.json` contain OpenGL camera-to-world poses and image paths without extensions. The renderer uses the horizontal field of view, square pixels, a centered principal point and half-resolution images.
- `points3d.ply` is the exact initialization saved by the corresponding training run. `images/` contains RGB or RGBA PNGs.
- Training priors use `mono_depth/<id>.npy` and `normals_from_pretrain_opencv/<id>.png`.
- Test depths in `depths/` use 16-bit PNG values scaled by `depth_scale / 65535`. C3VD test normals in `normals/` use RGB components mapped to [−1, 1]. Training does not open the test maps. Unused paths in training metadata are retained for traceability.

## Metrics

Use the radiance branch for novel-view results. Average PSNR over RGB channels per view.
SSIM uses an 11-pixel Gaussian window with standard deviation 1.5. LPIPS uses VGG with
the original image tensors, without conversion to [−1, 1]. Predictions are scored before
PNG quantization or clipping. The PBR branch is available separately using `--pbr`.

Multiply rendered depths by the fixed factors above. Exclude invalid depth pixels using
alpha and the original cutoffs of 50 for C3VD and SimCol3D and 500 for SCARED in native
units. SimCol3D depths are in cm and are converted to mm. Take the square root of the
mean of per-view MSEs. C3VD normal MAE compares the padded, camera-space normals
over the image, excluding angles of 180 degrees as in the original evaluator.
Average the resulting scene metrics with equal scene weights.

## Sources and attribution

- [C3VD](https://durrlab.github.io/C3VD/), Taylor L. Bobrow, Mayank Golhar, Rohan Vijayan, Venkata S. Akshintala, Juan R. Garcia and Nicholas J. Durr. *Colonoscopy 3D video dataset with paired depth from 2D-3D registration* (2023). [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
- [SimCol3D](https://doi.org/10.5522/04/24077763.v1), Anita Rau, Sophia Bano, Yueming Jin and Danail Stoyanov. *Simcol3D – 3D Reconstruction during Colonoscopy Challenge Dataset*. [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
- [SCARED](https://endovissub2019-scared.grand-challenge.org/), EndoVis 2019. Obtain access from the challenge organizers. SCARED data are excluded from the public distribution.

Changes for GSR2 include frame selection, camera conversion, RGB-D point-cloud
initialization, depth and normal encoding, train/test splits and precomputed priors.
Adapted C3VD and SimCol3D data retain their respective CC BY-NC-SA 4.0 terms.
The software license does not grant rights to third-party data or models.
