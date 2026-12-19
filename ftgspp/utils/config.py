# Adapted from FreeTimeGS++; license: licenses/FreeTimeGS++.txt.
from pathlib import Path

import msgspec


class ConfigBase(
    msgspec.Struct,
    forbid_unknown_fields=True,
): ...


class Interval(ConfigBase):
    start: int
    stop: int

    def into_range(self) -> range:
        return range(self.start, self.stop)

    def into_slice(self) -> slice:
        return slice(self.start, self.stop)


CameraSelection = Interval | list[int]


def camera_indexer(cameras: CameraSelection) -> slice | list[int]:
    if isinstance(cameras, Interval):
        return cameras.into_slice()
    return list(cameras)


class DataConfig(ConfigBase):
    fps: float
    video_path: Path
    calibration_path: Path
    extracted_path: Path
    memmap_path: Path
    colmap_path: Path

    scale: float
    eval_cameras: CameraSelection
    train_cameras: CameraSelection
    frames: Interval


class Config(ConfigBase):
    data: DataConfig
