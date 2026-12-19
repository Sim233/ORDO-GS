# ORDO-GS for 4DGS and Swift4D

These adapters evaluate Gaussian attributes through the upstream deformation field and rasterizer. They keep the shared field fixed, optimize the retained Gaussian attributes and store the field weights in the compressed file.

## Install one backend

Follow the [main installation guide](../README.md#install), then install the PLY reader and one upstream renderer. The two rasterizers share the Python module name `diff_gaussian_rasterization`. Use separate environments if you need both. Run the commands below from the repository root.

```sh
uv sync --locked --no-editable --extra transfer
source .venv/bin/activate
```

**4DGS** requires a Python installation with `tkinter` for the upstream deformation module.

```sh
git clone https://github.com/hustvl/4DGaussians.git external/4DGaussians
git -C external/4DGaussians checkout 843d5ac636c37e4b611242287754f3d4ed150144
git -C external/4DGaussians submodule update --init --recursive
uv pip install --no-build-isolation --no-deps -e external/4DGaussians/submodules/depth-diff-gaussian-rasterization
```

**Swift4D**

```sh
git clone https://github.com/WuJH2001/Swift4d.git external/Swift4d
git -C external/Swift4d checkout 5cc270897a4af2e6148b1951d2721bdc286a6e4d
git -C external/Swift4d submodule update --init --recursive
uv pip install --no-build-isolation --no-deps -e external/Swift4d/submodules/diff-gaussian-rasterization
```

## Inputs

Use a trained upstream teacher with degree-3 spherical harmonics. Set `teacher` to the directory of the selected iteration. The adapter reads the upstream scene settings from `arguments/dynerf`, using `default.py` on SelfCap.

| Backend | Checkpoint files |
| --- | --- |
| [4DGS](https://github.com/hustvl/4DGaussians) | `point_cloud.ply` and `deformation.pth` |
| [Swift4D](https://github.com/WuJH2001/Swift4d) | `point_cloud.ply` with `dynamic` values and `FDHash.pth` |

Prepare images using the [data guide](../README.md#data-preparation). For N3DV, also provide the original `poses_bounds.npy` for the upstream camera transform. Example `field.toml` for 4DGS on N3DV:

```toml
dataset = "n3dv"
scene = "cook_spinach"
teacher = "point_cloud/iteration_14000"
data = "memmap"
calibration = "capture/poses_bounds.npy"
output = "output"
```

## Run

```sh
python -m transfer diagnose --representation 4dgs --repository external/4DGaussians --config field.toml
python -m transfer compress --representation 4dgs --repository external/4DGaussians --config field.toml
python -m transfer evaluate --representation 4dgs --repository external/4DGaussians --config field.toml
python -m transfer render --representation 4dgs --repository external/4DGaussians --config field.toml
```

For Swift4D, use `--representation swift4d --repository external/Swift4d` with the corresponding scene and checkpoint. The field adapters set the budget with `--retention` (default 0.5), rounded down to a multiple of 1,000 primitives. Each writes to a separate subdirectory of `output` named after the backend.

The diagnostic computes sensitivity shares over canonical Gaussian attributes through the deformed renderer. It reports shared-field storage separately as `shared_field_bytes`. The final `metrics.csv` counts the entire file, including the field.

To reconstruct from the file in a fresh process, supply the upstream implementation. The teacher directory and training images are unnecessary for this step.

```python
from pathlib import Path
from transfer.pipeline import decode

model = decode(Path("output/4dgs/model.ordo"), Path("external/4DGaussians").resolve())
print(model.representation, len(model))
```
