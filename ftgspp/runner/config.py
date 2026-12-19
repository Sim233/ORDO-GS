from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import msgspec

from ftgspp.utils import Config
from ftgspp.utils.config import DataConfig, Interval

SCENES = {
    "n3dv": (
        "coffee_martini",
        "cook_spinach",
        "cut_roasted_beef",
        "flame_salmon",
        "flame_steak",
        "sear_steak",
    ),
    "selfcap": ("corgi1", "corgi2", "dance1", "dance2", "bike1", "bike2"),
}
N3DV_TRAIN_CAMERA_COUNTS = {
    "coffee_martini": 17,
    "cook_spinach": 19,
    "cut_roasted_beef": 19,
    "flame_salmon": 18,
    "flame_steak": 20,
    "sear_steak": 20,
}
SELF_CAP = {
    "corgi1": (200, 260, 24, 7, 0.5),
    "corgi2": (2950, 3010, 24, 7, 0.5),
    "dance1": (4120, 4180, 24, 15, 0.5),
    "dance2": (5530, 5590, 24, 15, 0.5),
    "bike1": (8900, 8960, 22, 9, 1.0),
    "bike2": (30020, 30080, 22, 9, 1.0),
}


@dataclass(frozen=True)
class Recovery:
    steps: int = 16000
    learning_rate: float = 1e-3


@dataclass(frozen=True)
class Appearance:
    steps: int = 12000
    joint_steps: int = 6000
    learning_rate: float = 3e-3
    joint_learning_rate: float = 1e-3
    validation_interval: int = 400


@dataclass(frozen=True)
class Settings:
    target_count: int = 250000
    seed: int = 0
    position_tolerance: float = 0.05
    recovery: Recovery = field(default_factory=Recovery)
    appearance: Appearance = field(default_factory=Appearance)


DEFAULTS = Settings()


class RunConfig(msgspec.Struct, forbid_unknown_fields=True):
    dataset: Literal["n3dv", "selfcap"]
    scene: str
    data: Path
    output: Path
    base: Literal["ftgs", "ftgspp"] | None = None
    teacher: Path | None = None
    target_count: int = DEFAULTS.target_count
    calibration: Path | None = None

    @classmethod
    def load(cls, path):
        path = path.resolve()

        def resolve(kind, value):
            if kind is Path:
                return (path.parent / Path(value).expanduser()).resolve()
            raise TypeError(kind)

        run = msgspec.toml.decode(path.read_bytes(), type=cls, dec_hook=resolve)
        if run.scene not in SCENES[run.dataset]:
            raise ValueError(f"Unknown scene {run.scene} for {run.dataset}")
        if run.target_count < 1:
            raise ValueError("target_count must be positive")
        return run

    def scene_config(self, capture=None):
        n3dv = self.dataset == "n3dv"
        if n3dv:
            start, stop, held_out, scale = 0, 300, 0, 0.5
            train_cameras = list(range(1, N3DV_TRAIN_CAMERA_COUNTS[self.scene] + 1))
        else:
            start, stop, cameras, held_out, scale = SELF_CAP[self.scene]
            train_cameras = [i for i in range(cameras) if i != held_out]
        capture = capture.resolve() if capture else self.data.parent
        calibration = self.calibration or capture / (
            "poses_bounds.npy" if n3dv else "optimized"
        )
        data = DataConfig(
            fps=30.0 if n3dv else 60.0,
            video_path=capture if n3dv else capture / "videos",
            calibration_path=calibration,
            extracted_path=self.output / "images",
            memmap_path=self.data,
            colmap_path=self.output / "calibration",
            scale=scale,
            frames=Interval(start, stop),
            train_cameras=train_cameras,
            eval_cameras=[held_out],
        )
        return Config(data=data)


def geometry_codebooks(dataset):
    if dataset not in SCENES:
        raise ValueError("Unknown dataset")
    return {
        "scales": (1, 256 if dataset == "n3dv" else 512),
        "quats": (2, 8192 if dataset == "n3dv" else 16384),
        "durations": (1, 512),
        "velocity_model": (1, 512),
    }
