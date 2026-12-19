# Adapted from FreeTimeGS++; license: licenses/FreeTimeGS++.txt.
from ftgspp.data.extract import extract
from ftgspp.data.sfm import calibrate
from ftgspp.data.utils import MultiViewData


def prepare(data):
    if data.memmap_path.exists() and any(data.memmap_path.iterdir()):
        raise FileExistsError(f"Choose an empty data directory: {data.memmap_path}")
    extract(data)
    calibrate(data)
    MultiViewData.new(
        image_path=data.extracted_path,
        out_path=data.memmap_path,
        colmap_path=data.colmap_path,
        fps=data.fps,
        scale=data.scale,
        frame_range=data.frames,
    )
