import time
from dataclasses import replace

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from ftgspp.models import Gaussians
from ftgspp.runner.config import DEFAULTS
from ftgspp.runner.metrics import psnr
from ftgspp.runner.model import FIELDS, clone, render

from .recovery import recover


def gradient_importance(model, scene):
    names = ("means", "opacities", "sh_0", "scales", "quats")
    parameters = [getattr(model, name) for name in names]
    for parameter in parameters:
        parameter.requires_grad_(True)
    score = torch.zeros(len(model), device=model.means.device)
    queries = scene.grid(frame_stride=min(15, max(1, len(scene.frames) // 6)))
    for camera, frame in tqdm(queries, desc="Prune scores", mininterval=10):
        query = scene.query(camera, frame)
        loss = (render(model, query) - query.image).abs().mean()
        gradients = torch.autograd.grad(loss, parameters)
        for gradient in gradients:
            score += gradient.detach().reshape(len(model), -1).square().sum(1)
    for parameter in parameters:
        parameter.requires_grad_(False)
    return score / len(queries)


@torch.no_grad()
def nearest(source, target, exclude_self=False):
    block = max(1, min(4096, 512 * 1024**2 // (4 * len(target))))
    distances, indices = [], []
    for start in range(0, len(source), block):
        stop = min(start + block, len(source))
        matrix = torch.cdist(source[start:stop], target)
        if exclude_self:
            matrix[
                torch.arange(stop - start, device=source.device),
                torch.arange(start, stop, device=source.device),
            ] = float("inf")
        distance, index = matrix.min(1)
        distances.append(distance)
        indices.append(index)
    return torch.cat(distances), torch.cat(indices)


@torch.no_grad()
def trajectory_cost(model, scene):
    features = []
    cost = torch.zeros(len(model), device=model.means.device)
    scale = model.scales.exp().mean(1)
    scale = scale.clamp(max=scale.quantile(0.99))
    queries = scene.grid(frame_stride=max(1, len(scene.frames) // 6))
    for camera, frame in tqdm(queries, desc="Trajectory scores", mininterval=10):
        query = scene.query(camera, frame)
        w2c, intrinsic = query.w2c[0], query.intrinsic[0]
        height, width = query.shape
        points = model.means_t(query.time) @ w2c[:3, :3].T + w2c[:3, 3]
        front = points[:, 2] > 0.01
        depth = points[:, 2].clamp_min(0.01)
        u = ((intrinsic[0, 0] * points[:, 0] / depth + intrinsic[0, 2]) / width).clamp(
            -0.5, 1.5
        )
        v = ((intrinsic[1, 1] * points[:, 1] / depth + intrinsic[1, 2]) / height).clamp(
            -0.5, 1.5
        )
        radius = (intrinsic[0, 0] / depth * scale / width).clamp(1e-4, 1)
        residual = (render(model, query) - query.image).square().sum(-1)[None, None]
        grid = torch.stack([2 * u - 1, 2 * v - 1], -1).clamp(-1, 1)[None, None]
        error = F.grid_sample(
            residual, grid, padding_mode="border", align_corners=False
        ).flatten()
        cost += (
            front
            * model.opacities_t(query.time).flatten().square()
            * radius.square()
            * error
        )
        features.append(torch.stack([u, v], 1))
    deletion = (cost / len(queries)).clamp_min(1e-12)
    return torch.cat(features, 1), deletion / (deletion.mean() + 1e-12)


@torch.no_grad()
def transfer(model, keep, removed, owner):
    members = torch.cat([keep, removed])
    labels = torch.cat([torch.arange(len(keep), device=keep.device), owner])
    opacity = model.opacities[members].sigmoid().flatten().clamp(1e-6, 1 - 1e-6)
    weight = torch.zeros(len(keep), device=keep.device).index_add_(0, labels, opacity)
    attributes = {}
    for name in FIELDS:
        value = getattr(model, name)
        flat = value[members].reshape(len(members), -1)
        merged = torch.zeros(len(keep), flat.shape[1], device=keep.device)
        merged.index_add_(0, labels, opacity[:, None] * flat)
        attributes[name] = (merged / weight[:, None]).reshape(
            (len(keep),) + value.shape[1:]
        )
    log_transparency = torch.zeros(len(keep), device=keep.device)
    log_transparency.index_add_(0, labels, torch.log1p(-opacity))
    attributes["opacities"] = torch.logit(
        (-log_transparency.expm1()).clamp(1e-6, 1 - 1e-6)
    )[:, None]
    attributes["quats"] = F.normalize(attributes["quats"], dim=-1)
    return Gaussians(**attributes, max_duration=model.max_duration).requires_grad_(
        False
    )


def delete_merge(model, scene, target_count=DEFAULTS.target_count, tau_m=1.0):
    if not 0 < target_count < len(model):
        raise ValueError("Reduction target must be smaller than the teacher")
    if tau_m < 0:
        raise ValueError("The transfer threshold must be nonnegative")
    features, deletion = trajectory_cost(model, scene)
    distance, _ = nearest(features, features, exclude_self=True)
    merge = (
        model.opacities.detach().sigmoid().flatten().clamp_min(1e-6).square()
        * distance.square()
    )
    merge /= merge.mean() + 1e-12

    keep = torch.minimum(deletion / (deletion.mean() + 1e-12), merge).argsort(
        descending=True
    )[:target_count]
    mask = torch.ones(len(model), dtype=torch.bool, device=features.device)
    mask[keep] = False
    removed = mask.nonzero().flatten()
    distance, owner = nearest(features[removed], features[keep])
    accepted = distance < tau_m * distance.median().clamp_min(1e-9)
    print(
        f"Delete–merge: retain {len(keep)}, transfer {int(accepted.sum())}, delete {int((~accepted).sum())}",
        flush=True,
    )
    return transfer(model, keep, removed[accepted], owner[accepted])


def prune(model, scene, target_count=DEFAULTS.target_count):
    if not 0 < target_count < len(model):
        raise ValueError("Reduction target must be smaller than the teacher")
    return model.mask(
        gradient_importance(model, scene).argsort(descending=True)[:target_count]
    ).requires_grad_(False)


def pruning_counts(count, target_count=DEFAULTS.target_count):
    counts = []
    if not 0 < target_count < count:
        raise ValueError("Reduction target must be smaller than the teacher")
    while count > target_count:
        count = max(target_count, int(count * 0.6))
        counts.append(count)
    return counts


def progressive_prune_without_recovery(
    model, scene, target_count=DEFAULTS.target_count
):
    for count in pruning_counts(len(model), target_count):
        model = prune(model, scene, count)
    return model


def progressive_prune(
    model,
    scene,
    target_count=DEFAULTS.target_count,
    recovery=DEFAULTS.recovery,
    ranking=gradient_importance,
):
    counts = pruning_counts(len(model), target_count)
    budgets = [recovery.steps // (len(counts) + 1)] * (len(counts) + 1)
    budgets[-1] += recovery.steps - sum(budgets)
    if min(budgets) < 1:
        raise ValueError(
            "Recovery budget is smaller than the number of reduction stages"
        )
    reduced = clone(model)
    for count, steps in zip(counts, budgets):
        scores = ranking(reduced, scene)
        reduced = reduced.mask(scores.argsort(descending=True)[:count]).requires_grad_(
            False
        )
        recover(reduced, model, scene, replace(recovery, steps=steps))
    recover(reduced, model, scene, replace(recovery, steps=budgets[-1]))
    return reduced


def reduce(
    model, scene, target_count=DEFAULTS.target_count, recovery=DEFAULTS.recovery
):
    if not 0 < target_count < len(model):
        raise ValueError("Target count must be smaller than the teacher")
    start = time.perf_counter()
    selection = probe(model, scene)
    branch = selection["selected"]
    probe_seconds = time.perf_counter() - start
    if branch == "delete_merge":
        reduced = recover(
            delete_merge(model, scene, target_count), model, scene, recovery
        )
    else:
        reduced = progressive_prune(model, scene, target_count, recovery)
    return reduced, {
        "branch": branch,
        "probe": selection,
        "probe_seconds": probe_seconds,
        "recovery_steps": recovery.steps,
        "seconds": time.perf_counter() - start,
    }


def probe(model, scene):
    target_count = len(model) // 2
    frames = scene.frames[:: max(1, len(scene.frames) // 50)]
    queries = [
        (camera, frame) for camera in scene.validation_cameras for frame in frames
    ]
    scores = {}
    for name, operation in (
        ("prune", progressive_prune_without_recovery),
        ("delete_merge", delete_merge),
    ):
        candidate = operation(clone(model), scene, target_count)
        scores[name] = psnr(candidate, scene, queries)
        del candidate
    return {
        "reference_count": target_count,
        "psnr": scores,
        "selected": max(scores, key=scores.get),
        "prune_counts": pruning_counts(len(model), target_count),
        "delete_merge_minus_prune": scores["delete_merge"] - scores["prune"],
    }
