from dataclasses import dataclass

import torch

from ftgspp.data.utils import MultiViewData
from ftgspp.utils import Config, camera_indexer


@dataclass
class Query:
    time: float
    w2c: torch.Tensor
    intrinsic: torch.Tensor
    shape: tuple[int, int]
    image: torch.Tensor


class Scene:
    def __init__(self, config: Config, device: str = "cuda"):
        self.config = config
        self.device = torch.device(device)
        self.data = MultiViewData.load(str(config.data.memmap_path)).flatten()
        self.index = {}
        for i in range(len(self.data)):
            sample = self.data[i]
            key = int(sample.camera), int(sample.frame)
            if key in self.index:
                raise ValueError(f"Duplicate camera/frame: {key}")
            self.index[key] = i
        cameras = sorted({c for c, _ in self.index})
        requested = set(config.data.frames.into_range())
        self.frames = sorted({f for _, f in self.index} & requested)
        if set(self.frames) != requested:
            raise ValueError("Dataset does not contain the configured frame range")
        self.train_cameras = self._select(config.data.train_cameras, cameras)
        self.test_cameras = self._select(config.data.eval_cameras, cameras)
        missing = (set(self.train_cameras) | set(self.test_cameras)) - set(cameras)
        if missing:
            raise ValueError(f"Missing cameras in prepared data: {sorted(missing)}")
        if set(self.train_cameras) & set(self.test_cameras):
            raise ValueError("Training and test cameras overlap")
        if len(self.train_cameras) < 4 or not self.test_cameras:
            raise ValueError(
                "At least four training cameras and one test camera are required"
            )
        n = len(self.train_cameras)
        self.validation_cameras = [
            self.train_cameras[i] for i in (n // 4, n // 2, 3 * n // 4)
        ]
        self.fitting_cameras = [
            c for c in self.train_cameras if c not in self.validation_cameras
        ]

    @staticmethod
    def _select(selection, available):
        index = camera_indexer(selection)
        chosen = (
            list(range(index.start, index.stop))
            if isinstance(index, slice)
            else list(index)
        )
        if not set(chosen).issubset(available):
            raise ValueError("Configured camera is missing from the dataset")
        return chosen

    def query(self, camera: int, frame: int) -> Query:
        sample = self.data[self.index[camera, frame]]
        image = sample.rgb.to(self.device).float() / 255
        return Query(
            float(sample.time),
            sample.w2c.to(self.device).reshape(1, 4, 4),
            sample.intrinsic.to(self.device).reshape(1, 3, 3),
            tuple(image.shape[:2]),
            image,
        )

    def grid(self, *, frame_stride: int):
        cameras = self.train_cameras[:: max(1, len(self.train_cameras) // 4)]
        return [(c, f) for f in self.frames[::frame_stride] for c in cameras]

    def validation_queries(self):
        return [(c, f) for c in self.validation_cameras for f in self.frames[::6]]

    def test_queries(self):
        return [(c, f) for c in self.test_cameras for f in self.frames]
