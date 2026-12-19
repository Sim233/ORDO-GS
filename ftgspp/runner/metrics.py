import statistics

import torch

from .model import render


def chw(image):
    return image.permute(2, 0, 1).unsqueeze(0).contiguous()


def reconstruction_loss(prediction, target):
    from fused_ssim import fused_ssim

    return 0.8 * (prediction - target).abs().mean() + 0.2 * (
        1 - fused_ssim(chw(prediction), chw(target), padding="valid")
    )


@torch.no_grad()
def psnr(model, scene, queries, attributes=None):
    values = []
    for camera, frame in queries:
        query = scene.query(camera, frame)
        pred = render(model, query, attributes)
        values.append(
            float(
                -10 * torch.log10((pred - query.image).square().mean().clamp_min(1e-12))
            )
        )
    return statistics.mean(values)


@torch.no_grad()
def evaluate(model, scene):
    return evaluate_renderer(lambda query: render(model, query), scene)


@torch.no_grad()
def evaluate_renderer(predict, scene):
    from torchmetrics.image import (
        LearnedPerceptualImagePatchSimilarity,
        StructuralSimilarityIndexMeasure,
    )

    ssim = StructuralSimilarityIndexMeasure(data_range=1).to(scene.device)
    lpips = (
        LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=False)
        .to(scene.device)
        .eval()
    )
    rows = []
    for camera, frame in scene.test_queries():
        query = scene.query(camera, frame)
        pred = predict(query)
        p, g = chw(pred), chw(query.image)
        rows.append(
            {
                "camera": camera,
                "frame": frame,
                "psnr": float(
                    -10
                    * torch.log10((pred - query.image).square().mean().clamp_min(1e-12))
                ),
                "ssim": float(ssim(p, g)),
                "lpips": float(lpips(p, g)),
            }
        )
        ssim.reset()
        lpips.reset()
    return {
        k: statistics.mean(r[k] for r in rows) for k in ("psnr", "ssim", "lpips")
    }, rows
