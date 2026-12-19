import json
import lzma
import math
import pickle
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from tqdm.auto import trange

from ftgspp.runner.camera import interpolate
from ftgspp.runner.config import DEFAULTS, geometry_codebooks
from ftgspp.runner.metrics import reconstruction_loss
from ftgspp.runner.random import seed_all
from ordogs.appearance import AppearanceDecoder, CompressedAttributes, VectorQuantizer
from ordogs.codec import (
    calibrate_position_bits,
    decode_indices,
    dequantize,
    encode_indices,
    morton_order,
    position_queries,
    quantize,
)
from ordogs.reduction import nearest, pruning_counts

from .model import FIELDS, Model, load_teacher, make_field


@torch.no_grad()
def quality(model, scene, attributes=None):
    values = []
    for camera, frame in scene.validation_queries():
        query = scene.query(camera, frame)
        error = (model.render(query, attributes) - query.image).square().mean()
        values.append(-10 * error.clamp_min(1e-12).log10())
    return float(torch.stack(values).mean())


def scores(model, scene):
    parameters = [
        getattr(model, name)
        for name in ("means", "opacities", "sh_0", "scales", "quats")
    ]
    for parameter in parameters:
        parameter.requires_grad_(True)
    queries = scene.grid(frame_stride=max(1, len(scene.frames) // 6))
    importance = torch.zeros(len(model), device=model.means.device)
    for camera, frame in queries:
        query = scene.query(camera, frame)
        loss = (model.render(query) - query.image).abs().mean()
        for gradient in torch.autograd.grad(loss, parameters):
            importance += gradient.detach().flatten(1).square().sum(1)
    for parameter in parameters:
        parameter.requires_grad_(False)
    return importance / len(queries)


@torch.no_grad()
def decimate(model, scene, target_count, tau_m=1.0):
    features = []
    deletion = torch.zeros(len(model), device=model.means.device)
    energy = torch.zeros_like(deletion)
    for camera, frame in scene.grid(frame_stride=max(1, len(scene.frames) // 6)):
        query = scene.query(camera, frame)
        means, scales, _, opacity, _ = model.deformed(query.time)
        points = means @ query.w2c[0, :3, :3].T + query.w2c[0, :3, 3]
        depth = points[:, 2].clamp_min(0.01)
        height, width = query.shape
        k = query.intrinsic[0]
        u = ((k[0, 0] * points[:, 0] / depth + k[0, 2]) / width).clamp(-0.5, 1.5)
        v = ((k[1, 1] * points[:, 1] / depth + k[1, 2]) / height).clamp(-0.5, 1.5)
        scale = scales.exp().mean(1)
        scale = scale.clamp(max=scale.quantile(0.99))
        radius = (k[0, 0] / depth * scale / width).clamp(1e-4, 1)
        residual = (model.render(query) - query.image).square().sum(-1)[None, None]
        grid = torch.stack([2 * u - 1, 2 * v - 1], -1).clamp(-1, 1)[None, None]
        error = F.grid_sample(
            residual, grid, align_corners=False, padding_mode="border"
        ).flatten()
        alpha = opacity.sigmoid().flatten()
        deletion += (points[:, 2] > 0.01) * alpha.square() * radius.square() * error
        energy += alpha.square()
        features.append(torch.stack([u, v], 1))
    features = torch.cat(features, 1)
    distance, _ = nearest(features, features, exclude_self=True)
    merge = energy * distance.square()
    cost = torch.minimum(
        deletion / (deletion.mean() + 1e-12), merge / (merge.mean() + 1e-12)
    )
    keep = cost.argsort(descending=True)[:target_count]
    mask = torch.ones(len(model), device=model.means.device, dtype=torch.bool)
    mask[keep] = False
    removed = mask.nonzero().flatten()
    distance, owner = nearest(features[removed], features[keep])
    accepted = distance < tau_m * distance.median().clamp_min(1e-9)
    accepted &= model.dynamic[removed] == model.dynamic[keep[owner]]
    members = torch.cat([keep, removed[accepted]])
    labels = torch.cat(
        [torch.arange(target_count, device=keep.device), owner[accepted]]
    )
    weight = energy.sqrt()[members].clamp_min(1e-6)
    total = torch.zeros(target_count, device=keep.device).index_add_(0, labels, weight)
    reduced = model.subset(keep)
    for name in ("scales", "quats", "sh_0", "sh_n"):
        values = getattr(model, name)[members]
        summed = torch.zeros(
            target_count, values.flatten(1).shape[1], device=keep.device
        )
        summed.index_add_(0, labels, values.flatten(1) * weight[:, None])
        getattr(reduced, name).copy_(
            (summed / total[:, None]).reshape_as(getattr(reduced, name))
        )
    reduced.quats.copy_(F.normalize(reduced.quats, dim=1))
    alpha = model.opacities[members].sigmoid().flatten().clamp(1e-6, 1 - 1e-6)
    transparency = torch.zeros(target_count, device=keep.device).index_add_(
        0, labels, torch.log1p(-alpha)
    )
    reduced.opacities.copy_(
        torch.logit((-transparency.expm1()).clamp(1e-6, 1 - 1e-6))[:, None]
    )
    return reduced


def recover(model, teacher, scene, settings=DEFAULTS.recovery):
    parameters = [getattr(model, name) for name in FIELDS]
    for parameter in parameters:
        parameter.requires_grad_(True)
    optimizer = torch.optim.Adam(parameters, lr=settings.learning_rate, eps=1e-15)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, settings.steps, eta_min=settings.learning_rate * 0.05
    )
    for step in trange(settings.steps, desc="Recovery", mininterval=10):
        frame = scene.frames[torch.randint(len(scene.frames), ()).item()]
        camera = scene.train_cameras[torch.randint(len(scene.train_cameras), ()).item()]
        query = scene.query(camera, frame)
        if step % 2:
            other = scene.train_cameras[
                torch.randint(len(scene.train_cameras), ()).item()
            ]
            query = interpolate(query, scene.query(other, frame), torch.rand(()).item())
        with torch.no_grad():
            target = (
                teacher.render(query)
                if step % 2
                else (teacher.render(query) + query.image) * 0.5
            )
        loss = reconstruction_loss(model.render(query), target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
    for parameter in parameters:
        parameter.requires_grad_(False)
    return model


def prune(model, scene, count):
    for target in pruning_counts(len(model), count):
        model = model.subset(scores(model, scene).argsort(descending=True)[:target])
    return model


def reduce(teacher, scene, target_count, recovery=DEFAULTS.recovery):
    probe = {}
    reference = max(1, len(teacher) // 2000 * 1000)
    for branch, operation in (("prune", prune), ("delete_merge", decimate)):
        candidate = operation(teacher, scene, reference)
        probe[branch] = quality(candidate, scene)
        del candidate
    selected = max(probe, key=probe.get)
    if selected == "delete_merge":
        model = recover(
            decimate(teacher, scene, target_count), teacher, scene, recovery
        )
    else:
        counts = pruning_counts(len(teacher), target_count)
        budgets = [recovery.steps // (len(counts) + 1)] * (len(counts) + 1)
        budgets[-1] += recovery.steps - sum(budgets)
        model = teacher
        for count, steps in zip(counts, budgets):
            model = model.subset(scores(model, scene).argsort(descending=True)[:count])
            recover(model, teacher, scene, replace(recovery, steps=steps))
        recover(model, teacher, scene, replace(recovery, steps=budgets[-1]))
    return model, {"branch": selected, "probe_psnr": probe}


def optimize(
    model,
    scene,
    parameters,
    reconstruct,
    steps,
    learning_rate,
    validation_interval,
):
    optimizer = torch.optim.Adam(parameters, lr=learning_rate, eps=1e-8)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=learning_rate * 0.05
    )
    best_score, best = -float("inf"), None
    cameras = scene.fitting_cameras
    for step in trange(steps, desc="Appearance", mininterval=10):
        camera = cameras[torch.randint(len(cameras), ()).item()]
        frame = scene.frames[torch.randint(len(scene.frames), ()).item()]
        query = scene.query(camera, frame)
        with torch.no_grad():
            target = model.render(query)
        loss = reconstruction_loss(model.render(query, reconstruct()), target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1)
        optimizer.step()
        schedule.step()
        if (step + 1) % validation_interval == 0 or step + 1 == steps:
            with torch.no_grad():
                score = quality(model, scene, reconstruct())
            if score > best_score:
                best_score, best = (
                    score,
                    [parameter.detach().clone() for parameter in parameters],
                )
    with torch.no_grad():
        for parameter, value in zip(parameters, best):
            parameter.copy_(value)


def fit(model, scene, settings=DEFAULTS.appearance, seed=DEFAULTS.seed):
    decoder = AppearanceDecoder().cuda()
    sh = model.sh_n.detach().flatten(1)
    centered = sh - sh.mean(0)
    basis = torch.linalg.svd(centered, full_matrices=False).Vh[:3]
    latent = nn.Parameter(
        torch.cat([model.sh_0.detach().flatten(1), centered @ basis.T], 1)
    )
    optimize(
        model,
        scene,
        [*decoder.parameters(), latent],
        lambda: decoder(model.means, latent),
        settings.steps,
        settings.learning_rate,
        settings.validation_interval,
    )
    geometry = {
        name: geometry_codebooks(scene.dataset)[name] for name in ("scales", "quats")
    }
    quantizers = {
        name: VectorQuantizer.fit(getattr(model, name), width, count, seed)
        for name, (width, count) in geometry.items()
    }
    quantizers["appearance"] = VectorQuantizer.fit(latent, 2, 1024, seed)
    compressed = CompressedAttributes(decoder, quantizers)
    optimize(
        model,
        scene,
        list(compressed.parameters()),
        lambda: compressed(model.means),
        settings.joint_steps,
        settings.joint_learning_rate,
        settings.validation_interval,
    )
    with torch.no_grad():
        for parameter in compressed.parameters():
            parameter.copy_(parameter.half().float())
    return compressed.requires_grad_(False)


def encode(model, compressed, scene, path, seed=DEFAULTS.seed):
    reference = quality(model, scene, compressed(model.means))
    means = model.means.detach().clone().requires_grad_(True)
    energy = torch.zeros(3, device=means.device)
    generator = torch.Generator(device=means.device).manual_seed(seed)
    queries = position_queries(scene, generator)
    for camera, frame in queries:
        query = scene.query(camera, frame)
        image = model.render(query, dict(means=means, **compressed(means)))
        signs = (
            torch.randint(2, image.shape, generator=generator, device=means.device) * 2
            - 1
        )
        (gradient,) = torch.autograd.grad(
            (image * signs).sum() / math.sqrt(image.numel()), means
        )
        energy += gradient.square().sum(0) / len(queries)
    extent = model.means.amax(0) - model.means.amin(0)
    epsilon = 10 ** (-reference / 10) * (10 ** (DEFAULTS.position_tolerance / 10) - 1)
    prior = math.ceil(
        0.5
        * math.log2(
            max(float((energy * extent.square()).sum()), 1e-30) / (12 * epsilon)
        )
    )

    def measure(bits):
        positions = dequantize(quantize(model.means, bits))
        with torch.no_grad():
            value = quality(
                model, scene, dict(means=positions, **compressed(positions))
            )
        return {"psnr": value, "loss": reference - value}

    bits, candidates = calibrate_position_bits(prior, measure)
    positions = quantize(model.means, bits)
    order = morton_order(positions)
    positions["values"] = positions["values"][order]
    precision = {"prior_bits": prior, "position_bits": bits, "candidates": candidates}
    payload = {
        "format": "shared-field",
        "representation": model.representation,
        "method": "ours",
        "count": len(model),
        "positions": positions,
        "dynamic": np.packbits(model.dynamic.cpu().numpy()[order]),
        "field": {
            name: value.detach().cpu().numpy()
            for name, value in model.field.state_dict().items()
        },
        "settings": model.settings,
        "white_background": model.white_background,
        "quantizers": {},
        "networks": {
            name: value.half().cpu().numpy()
            for name, value in compressed.decoder.state_dict().items()
        },
    }
    for name, item in compressed.quantizers.items():
        labels = item.indices.cpu().numpy()[order]
        payload["quantizers"][name] = {
            "shape": item.shape,
            "codebooks": [
                book.detach().half().cpu().numpy() for book in item.codebooks
            ],
            "indices": [encode_indices(labels[:, i]) for i in range(labels.shape[1])],
        }
    Path(path).write_bytes(lzma.compress(pickle.dumps(payload, protocol=5), preset=9))
    return precision


@torch.no_grad()
def decode(path, repository):
    payload = pickle.loads(lzma.decompress(Path(path).read_bytes()))
    if payload["format"] != "shared-field" or payload["method"] != "ours":
        raise ValueError("Expected a shared-field container")
    field = make_field(
        payload["representation"],
        payload["settings"],
        {
            name: torch.as_tensor(value, device="cuda")
            for name, value in payload["field"].items()
        },
        repository,
    )
    decoder = AppearanceDecoder().cuda()
    decoder.load_state_dict(
        {
            name: torch.as_tensor(value, device="cuda")
            for name, value in payload["networks"].items()
        }
    )
    means = dequantize(payload["positions"])
    attributes = {}
    for name, item in payload["quantizers"].items():
        columns = [
            torch.as_tensor(book, device="cuda").float()[
                torch.as_tensor(decode_indices(stream), device="cuda")
            ]
            for book, stream in zip(item["codebooks"], item["indices"], strict=True)
        ]
        attributes[name] = torch.cat(columns, 1).reshape(item["shape"])
    attributes.update(decoder(means, attributes.pop("appearance")))
    attributes["means"] = means
    if set(attributes) != set(FIELDS) or any(
        len(v) != payload["count"] for v in attributes.values()
    ):
        raise ValueError("Incomplete shared-field container")
    dynamic = torch.as_tensor(
        np.unpackbits(payload["dynamic"])[: payload["count"]].copy(), device="cuda"
    ).bool()
    return Model(
        payload["representation"],
        attributes,
        dynamic,
        field,
        payload["settings"],
        payload["white_background"],
    )


def compress(
    representation,
    teacher_path,
    scene,
    repository,
    output,
    retention=0.5,
    recovery=DEFAULTS.recovery,
    appearance=DEFAULTS.appearance,
    seed=DEFAULTS.seed,
):
    seed_all(seed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "model.ordo"
    if path.exists():
        raise FileExistsError(path)
    teacher = load_teacher(
        representation, teacher_path, scene.dataset, scene.name, repository
    )
    target = int(len(teacher) * retention) // 1000 * 1000
    if not 0 < target < len(teacher):
        raise ValueError("Retention must give a nonempty reduction")
    model, selection = reduce(teacher, scene, target, recovery)
    seed_all(seed)
    compressed = fit(model, scene, appearance, seed)
    temporary = path.with_suffix(".tmp")
    precision = encode(model, compressed, scene, temporary, seed)
    temporary.replace(path)
    result = {
        "representation": representation,
        "seed": seed,
        "primitives": len(model),
        "bytes": path.stat().st_size,
        "reduction": selection,
        "coding": precision,
    }
    (output / "compression.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
