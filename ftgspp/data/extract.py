# Adapted from FreeTimeGS++; license: licenses/FreeTimeGS++.txt.
import subprocess
from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm

from ftgspp.data.utils.images import FRAME_INDEX_WIDTH, to_image_name
from ftgspp.utils import num_workers


def extract(data):
    videos = sorted(data.video_path.glob("*.mp4"))
    expected = len(data.train_cameras) + len(data.eval_cameras)
    if len(videos) < expected:
        raise ValueError(
            f"Expected at least {expected} camera videos in {data.video_path}"
        )
    data.extracted_path.mkdir(parents=True, exist_ok=True)
    start, stop = data.frames.start, data.frames.stop

    def extract_camera(item):
        camera, path = item
        frames = [
            data.extracted_path / to_image_name(i, camera) for i in range(start, stop)
        ]
        if all(frame.is_file() for frame in frames):
            return
        pattern = to_image_name(f"%0{FRAME_INDEX_WIDTH}d", camera)
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-y",
                "-i",
                str(path),
                "-vf",
                f"trim=start_frame={start}:end_frame={stop},format=rgb24",
                "-vcodec",
                "libwebp",
                "-lossless",
                "1",
                "-compression_level",
                "0",
                "-quality",
                "20",
                "-start_number",
                str(start),
                str(data.extracted_path / pattern),
            ],
            check=True,
        )
        if not all(frame.is_file() for frame in frames):
            raise ValueError(
                f"{path} did not yield the requested frame interval [{start}, {stop})"
            )

    with ThreadPoolExecutor(max_workers=num_workers()) as pool:
        for _ in tqdm(
            pool.map(extract_camera, enumerate(videos)),
            total=len(videos),
            desc="Cameras",
        ):
            pass
