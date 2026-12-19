# Third-party notices

The original ORDO-GS source code is licensed under the [MIT License](LICENSE).
That license does not replace the terms governing the components and assets below.

## FreeTimeGS++

The Gaussian checkpoint class, camera and data utilities, preprocessing and configuration helpers in `ftgspp/` are adapted from [FreeTimeGS++](https://github.com/yklcs/FreeTimeGSPlusPlus). Modified upstream files carry a notice at the top. Changes include the explicit-velocity checkpoint interface, a scene-based data configuration and concurrent video extraction for post-training compression.

Copyright (c) 2026, Visual & Geometric Intelligence (VGI) Lab, Seoul National University and Electronics and Telecommunications Research Institute (ETRI). All rights reserved.

Files carrying the `Adapted from FreeTimeGS++` header remain subject to the
[FreeTimeGS++ Research and Educational Use License](licenses/FreeTimeGS++.txt),
which permits non-commercial research and educational use under its stated
conditions. These files are excluded from the MIT grant for original ORDO-GS code.

## External software and assets

The following components are installed separately and retain their upstream terms.

| Use | Project |
| --- | --- |
| Tensor computation and evaluation | [PyTorch](https://github.com/pytorch/pytorch), [torchvision](https://github.com/pytorch/vision), [TorchMetrics](https://github.com/Lightning-AI/torchmetrics), [LPIPS](https://github.com/richzhang/PerceptualSimilarity) |
| CUDA rendering and optimization | [gsplat](https://github.com/nerfstudio-project/gsplat), [tiny-cuda-nn](https://github.com/NVlabs/tiny-cuda-nn), [optimized fused SSIM](https://github.com/MrNeRF/optimized-fused-ssim) |
| Vector quantization and entropy coding | [cuML](https://github.com/rapidsai/cuml), [CuPy](https://github.com/cupy/cupy), [dahuffman](https://github.com/soxofaan/dahuffman) |
| Video and cameras | [FFmpeg](https://ffmpeg.org/), [OpenCV](https://github.com/opencv/opencv), [COLMAP](https://github.com/colmap/colmap), [TensorDict](https://github.com/pytorch/tensordict) |
| Optional deformation fields and renderers | [4DGS](https://github.com/hustvl/4DGaussians), [Swift4D](https://github.com/WuJH2001/Swift4d) |

The source distribution excludes datasets, pretrained models and external CUDA binaries. Access to [N3DV](https://github.com/facebookresearch/Neural_3D_Video) and [SelfCap](https://huggingface.co/datasets/zju3dv/SelfCap-Dataset) is governed by the respective dataset providers. See [pyproject.toml](pyproject.toml) and [uv.lock](uv.lock) for dependency sources and pinned versions.

## Project-page font

The numeral font subsets in `docs/assets/fonts/` are Manrope, distributed under the [SIL Open Font License](docs/assets/fonts/OFL-Manrope.txt). The license notice is included alongside the font files.
