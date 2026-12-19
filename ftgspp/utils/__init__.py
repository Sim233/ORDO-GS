# Adapted from FreeTimeGS++; license: licenses/FreeTimeGS++.txt.
import os

from .config import Config, Interval, camera_indexer
from .sys import PathLike


def num_workers():
    return min(8, len(os.sched_getaffinity(0)))


__all__ = ["Config", "Interval", "PathLike", "camera_indexer", "num_workers"]
