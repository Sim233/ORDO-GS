# ORDO-GS: Spend Bits Where the Renderer Looks

*Observability-Guided Rate–Distortion Optimization for Dynamic Gaussian Splatting Compression*

[![arXiv](https://img.shields.io/badge/arXiv-2612.32499-b31b1b.svg?style=flat-square)](https://arxiv.org/abs/2612.32499)
[![Project Page](https://img.shields.io/badge/Project-Page-173c51.svg?style=flat-square)](https://sim233.github.io/ORDO-GS/)

**ICLR 2027** · [arXiv](https://arxiv.org/abs/2612.32499) · [Project page](https://sim233.github.io/ORDO-GS/) · [Paper](docs/assets/paper.pdf) · [Pretrained models](https://github.com/Sim233/ORDO-GS/releases)

Simo Zhu, Hengyu Zhou, Hao Pan, Weikai Chen, Hui Zhang, Bin Wang

[Quickstart](#quickstart) · [Diagnosis](#diagnosis) · [4DGS and Swift4D](transfer/README.md) · [Citation](#citation)


https://github.com/user-attachments/assets/c0a30d91-a6ba-4599-b41a-c0a3465cdc64


Official implementation of ORDO-GS, a post-training compression framework that studies dynamic Gaussian redundancy through two questions:

- **Which parameter changes are visible to the renderer?** Render-space observability diagnoses attribute sensitivity and predicts the precision needed for positions.
- **When can another Gaussian preserve a contribution?** Reconstruction importance and projected-trajectory compatibility guide structural reduction. A no-fine-tuning probe selects between prune-only and delete–merge reduction.

![ORDO-GS compresses a trained scene through structural reduction, recovery and attribute coding](assets/overview.png)

On N3DV, positions account for **97.6%** of normalized observability despite occupying only **4.7%** of FTGS attribute storage. The resulting compression preserves near-teacher rendering quality in a few megabytes per scene:

| Dataset | Gaussians | PSNR ↑ | Size ↓ |
| --- | ---: | ---: | ---: |
| N3DV | 250K | 32.70 dB | 4.36 MB |
| N3DV | 90K | 32.52 dB | 1.76 MB |
| SelfCap | 250K | 27.14 dB | 4.60 MB |
| SelfCap | 90K | 26.92 dB | 1.87 MB |

At matched 90K primitives on N3DV, ORDO-GS improves PSNR by **0.30 dB** with **12.6% less storage** than the officially released OMG4-S. The framework also transfers to shared-deformation representations; see the [4DGS and Swift4D guide](transfer/README.md).

## Repository structure

| Path | Contents |
| --- | --- |
| `ordogs/` | CLI, observability diagnosis, structural reduction, recovery, appearance fitting and standalone codec |
| `ftgspp/` | Gaussian checkpoint format, rendering, scene loading, cameras, preprocessing and configuration |
| `transfer/` | 4DGS and Swift4D adapters using their native deformation fields and rasterizers |
| `config.toml` | Single-scene compression configuration |
| `docs/` | Project page, comparison videos and paper PDF |
| `licenses/`, `THIRD_PARTY.md` | Third-party license texts and attribution |

`ordo compress` runs branch selection, structural reduction and recovery, followed by attribute fitting and encoding. `ordo diagnose`, `ordo decode`, `ordo render` and `ordo evaluate` are separate commands.

## Quickstart

Start with a trained [FreeTimeGS++](https://github.com/yklcs/FreeTimeGSPlusPlus) checkpoint and its prepared scene. The included [config.toml](config.toml) compresses SelfCap `bike1` to 90K primitives. For raw captures, follow [Data preparation](#data-preparation) first.

### Install

We tested Linux x86-64, Python 3.12, PyTorch 2.9.1+cu128, torchvision 0.24.1, CUDA Toolkit 12.6 and an RTX 4090 (24 GB). Use a CUDA driver compatible with the PyTorch build, a C++ compiler, Git and [uv](https://github.com/astral-sh/uv). Make `nvcc` available on `PATH` and set `CUDA_HOME` to the toolkit directory if needed.

```sh
git clone https://github.com/Sim233/ORDO-GS.git
cd ORDO-GS
uv sync --locked --no-editable
source .venv/bin/activate
```

The install builds tiny-cuda-nn and fused-SSIM from pinned sources. gsplat 1.5.3 builds its CUDA extension on first use. Let the first run finish building before starting other processes. Evaluation downloads [AlexNet weights](https://download.pytorch.org/models/alexnet-owt-7be5be79.pth) on first use. For offline evaluation, place that file in `$TORCH_HOME/hub/checkpoints/` before running.

### Compress, decode and render

Set `teacher` and `data` in `config.toml` to your checkpoint and prepared scene. Relative paths in the file resolve from its directory.

```toml
dataset = "selfcap"
scene = "bike1"
base = "ftgspp"
teacher = "gaussians.pt"
data = "memmap"
target_count = 90000
output = "output"
```

```sh
ordo compress --config config.toml
ordo decode output/model.ordo output/decoded.pt
ordo render --config config.toml
ordo evaluate --config config.toml
```

| Output | Contents |
| --- | --- |
| `model.ordo` | Standalone compressed scene |
| `compression.json` | Branch scores, selected branch, primitive count and position calibration |
| `decoded.pt` | Reconstructed FTGS-family checkpoint |
| `rendered/c009/` | Held-out RGB frames for `bike1` |
| `metrics.csv` and `frames.json` | Run-level metrics and per-frame quality |

`ordo decode` reconstructs a scene from the compressed file without the teacher checkpoint. CUDA and the installed extensions are required. Load only trusted model files.

`render` and `evaluate` decode the container directly. They need the prepared cameras and images, and can run without the teacher or `decoded.pt`. Use `--model path/to/model.ordo` to read a different file. Choose a new output directory for each run.

## Pretrained models

The model bundle contains **24 compressed models**: all twelve N3DV and SelfCap scenes at both 90K and 250K primitives. Download `ORDO-GS-weights-90K-250K.zip` from [GitHub Releases](https://github.com/Sim233/ORDO-GS/releases).

Prepare the matching scene and set `data` in `config.toml`, then render or evaluate a downloaded model:

```sh
unzip ORDO-GS-weights-90K-250K.zip -d checkpoints
ordo render --config config.toml --model checkpoints/ORDO-GS-weights/selfcap/bike1/90k.ordo
ordo evaluate --config config.toml --model checkpoints/ORDO-GS-weights/selfcap/bike1/90k.ordo
```

Each checkpoint is an individual evaluated run. The paper reports three-run means; `metrics.csv` in the model bundle provides the released checkpoints' metrics, complete file sizes and SHA-256 checksums.

## Diagnosis

Run this independently with a trained teacher and the prepared scene. It requires no recovery or encoding.

```sh
ordo diagnose --config config.toml
```

Read `output/observability.json`. Each group has a share of parameter bytes (`storage_fraction`) and a share of render sensitivity (`observability_fraction`). A large sensitivity share relative to the byte share suggests protecting that attribute from coarse quantization. The report estimates image-space Jacobian energy with one random sign projection per training query. It scales each coordinate by its interquartile range across primitives before summing energies, so attributes in different units can be compared.

During compression, the position predictor uses unscaled coordinate sensitivity and the actual quantization range. It initializes a search over bit depths, which checks the PSNR drop on training views. The standalone diagnosis file is optional.

## Teachers and data

| Representation | Teacher input | Interface |
| --- | --- | --- |
| FTGS | FreeTimeGS++ `Gaussians` checkpoint with explicit velocities and exponential durations | `base = "ftgs"` |
| FTGS++ | Same checkpoint class with explicit velocities, marginal gates and bounded durations | `base = "ftgspp"` |
| 4DGS | Upstream iteration directory with PLY and deformation weights | [Transfer guide](transfer/README.md) |
| Swift4D | Upstream iteration directory with PLY and hash-field weights | [Transfer guide](transfer/README.md) |

The FTGS-family loader expects a trained `ftgspp.models.gaussians.Gaussians` object with degree-3 spherical harmonics and a velocity tensor of shape `[N, 3]`. Use the explicit-velocity configuration in the upstream training repository. The checkpoint supplies the duration cap. The paper also studies [Ex4DGS](https://github.com/juno181/Ex4DGS) separately. This release supports the four representations above.

### Data preparation

If you already have the teacher’s FreeTimeGS++ `MultiViewData` directory, point `data` at the directory containing `meta.json`, `rgb.memmap`, `intrinsic.memmap`, `time.memmap`, `w2c.memmap` and the camera and frame indices. Use the same camera order, calibration, resolution and time interval as the teacher.

Otherwise, install FFmpeg with `libwebp` support. Set `data` to an empty destination and `output` to a scene-specific workspace. Camera videos must sort in calibration order.

```text
n3dv_scene/                   selfcap_capture/
  cam00.mp4                     videos/
  cam01.mp4                       <camera>.mp4
  ...                           optimized/
  poses_bounds.npy                intri.yml
                                  extri.yml
```

```sh
ordo prepare --config config.toml --capture selfcap_capture
```

For [N3DV](https://github.com/facebookresearch/Neural_3D_Video), use `dataset = "n3dv"`, the appropriate scene name and `--capture n3dv_scene`. For [SelfCap](https://huggingface.co/datasets/zju3dv/SelfCap-Dataset), select the capture containing the interval below. Preparation writes extracted frames and calibration under `output` and the memory-mapped scene under `data`.

For SelfCap, we use the same six sequence segments and frame intervals as [FreeTimeGS++](https://github.com/yklcs/FreeTimeGSPlusPlus).

On N3DV, we follow the official FreeTimeGS++ per-scene camera configurations, using 17–20 training cameras and holding out camera 0. Camera indices follow the sorted source-video order used during preprocessing.

| Dataset | Scene | Frames, inclusive | Held-out camera | Scale |
| --- | --- | --- | --- | --- |
| N3DV | `coffee_martini`, `cook_spinach`, `cut_roasted_beef`, `flame_salmon`, `flame_steak`, `sear_steak` | 0–299 | 0 | 0.5 |
| SelfCap | `corgi1` / `corgi2` | 200–259 / 2950–3009 | 7 | 0.5 |
| SelfCap | `dance1` / `dance2` | 4120–4179 / 5530–5589 | 15 | 0.5 |
| SelfCap | `bike1` / `bike2` | 8900–8959 / 30020–30079 | 9 | 1.0 |

### Protocol

The FTGS-family probe compares the two branches without fine-tuning at half the teacher count, then applies the selected branch at `target_count` (default 250,000). Recovery uses 16,000 steps with real and interpolated views. Appearance fitting and joint refinement use 12,000 and 6,000 steps. The position calibration tolerance is 0.05 dB. Selection and calibration use training cameras only.

Evaluation averages per-frame PSNR, SSIM and AlexNet LPIPS on the held-out camera. RGB is in `[0, 1]` and LPIPS uses `normalize=False`. `metrics.csv` reports the complete compressed file in bytes and decimal MB (1 MB = 1,000,000 bytes).

The paper compares against released [OMG4](https://github.com/MinShirley/OMG4) models on N3DV. On SelfCap, OMG4+interp. uses the same teachers, target counts, recovery budget and teacher supervision on interpolated views as ORDO-GS. The commands here run ORDO-GS. See the upstream repositories for teacher training and baseline implementations.

## Acknowledgments

We thank the authors of [FreeTimeGS++](https://github.com/yklcs/FreeTimeGSPlusPlus), [gsplat](https://github.com/nerfstudio-project/gsplat), [OMG4](https://github.com/MinShirley/OMG4), [4DGS](https://github.com/hustvl/4DGaussians) and [Swift4D](https://github.com/WuJH2001/Swift4d). See [third-party notices](THIRD_PARTY.md) for attribution and the [FreeTimeGS++ research and educational use license](licenses/FreeTimeGS++.txt) for the adapted components.

## License

The original ORDO-GS code is released under the [MIT License](LICENSE). Adapted FreeTimeGS++ components retain their [research and educational use license](licenses/FreeTimeGS++.txt); other third-party components retain their upstream terms. See [THIRD_PARTY.md](THIRD_PARTY.md) for scope and attribution.

## Citation

```bibtex
@inproceedings{zhu2027ordogs,
  title     = {Spend Bits Where the Renderer Looks:
               Observability-Guided Rate--Distortion Optimization
               for Dynamic Gaussian Splatting Compression},
  author    = {Zhu, Simo and Zhou, Hengyu and Pan, Hao and
               Chen, Weikai and Zhang, Hui and Wang, Bin},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://arxiv.org/abs/2612.32499}
}
```
