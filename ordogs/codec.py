import lzma
import math
import pickle
import time
from bisect import bisect_left
from pathlib import Path

import numpy as np
import torch
from dahuffman import HuffmanCodec

from ftgspp.models import Gaussians
from ftgspp.runner.config import DEFAULTS
from ftgspp.runner.metrics import psnr
from ftgspp.runner.model import FIELDS, render

from .appearance import AppearanceDecoder

FORMAT_VERSION = 2
POSITION_BITS = (14, 16, 18, 20, 22, 24)


@torch.no_grad()
def quantize_gates(logits):
    return (torch.sigmoid(20 * logits) * 255).round().to(torch.uint8).cpu().numpy()


def restore_gates(values, device="cuda"):
    integers = torch.as_tensor(values, device=device)
    probability = integers.float() / 255
    logits = torch.logit(probability.clamp(1e-6, 1 - 1e-6)) / 20
    logits = torch.where(integers == 0, -100.0, logits)
    return torch.where(integers == 255, 100.0, logits)


def _timestamp(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def quantize(values, bits):
    if not 1 <= bits <= 24:
        raise ValueError("Uniform quantization supports 1–24 bits")
    lo = values.amin(0, keepdim=True)
    step = (values.amax(0, keepdim=True) - lo).clamp_min(1e-9) / (2**bits - 1)
    integers = ((values - lo) / step).round().clamp(0, 2**bits - 1)
    dtype = torch.uint8 if bits <= 8 else torch.int32
    return {
        "values": integers.to(dtype).cpu().numpy(),
        "lo": lo.cpu().numpy(),
        "step": step.cpu().numpy(),
        "bits": bits,
    }


def dequantize(stream, device="cuda"):
    values = torch.as_tensor(stream["values"], device=device).float()
    lo = torch.as_tensor(stream["lo"], device=device)
    step = torch.as_tensor(stream["step"], device=device)
    return lo + values * step


def morton_order(positions):
    coordinates = positions["values"].astype(np.uint64)
    low = np.zeros(len(coordinates), dtype=np.uint64)
    high = np.zeros(len(coordinates), dtype=np.uint64)
    for bit in range(positions["bits"]):
        for axis in range(3):
            offset = 3 * bit + axis
            value = (coordinates[:, axis] >> bit) & 1
            if offset < 64:
                low |= value << offset
            else:
                high |= value << (offset - 64)
    return np.lexsort((low, high))


def encode_indices(indices):
    codec = HuffmanCodec.from_data(indices.tolist())
    return {
        "data": codec.encode(indices.tolist()),
        "table": codec.get_code_table(),
        "count": len(indices),
    }


def decode_indices(stream):
    values = HuffmanCodec(code_table=stream["table"]).decode(stream["data"])
    if len(values) != stream["count"]:
        raise ValueError("Invalid Huffman stream length")
    return np.asarray(values, dtype=np.int64)


@torch.no_grad()
def pack(model, compressed, order):
    quantizers = {}
    for name, quantizer in compressed.quantizers.items():
        labels = quantizer.indices.cpu().numpy()[order]
        quantizers[name] = {
            "codebooks": [
                code.detach().half().cpu().numpy() for code in quantizer.codebooks
            ],
            "indices": [encode_indices(labels[:, i]) for i in range(labels.shape[1])],
            "shape": quantizer.shape,
        }
    times = quantize(model.times, 8)
    times["values"] = times["values"][order]
    return {
        "version": FORMAT_VERSION,
        "count": len(model),
        "max_duration": model.max_duration,
        "duration_mode": "exp" if math.isinf(model.max_duration) else "bounded_sigmoid",
        "sh_degree": model.sh_degree,
        "quantizers": quantizers,
        "times": times,
        "gate_probabilities": quantize_gates(model.marginal_gates)[order],
        "networks": {
            name: value.half().cpu().numpy()
            for name, value in compressed.decoder.state_dict().items()
        },
    }


@torch.no_grad()
def unpack(payload, device="cuda"):
    if payload["version"] != FORMAT_VERSION or payload["sh_degree"] != 3:
        raise ValueError("Unsupported ORDO container version or SH degree")
    mode = "exp" if math.isinf(payload["max_duration"]) else "bounded_sigmoid"
    if payload.get("duration_mode", mode) != mode:
        raise ValueError("Inconsistent duration metadata")
    attributes = {
        "means": dequantize(payload["positions"], device),
        "times": dequantize(payload["times"], device),
        "marginal_gates": restore_gates(payload["gate_probabilities"], device),
    }
    count = payload["count"]
    for name, quantizer in payload["quantizers"].items():
        parts = []
        for code, stream in zip(
            quantizer["codebooks"], quantizer["indices"], strict=True
        ):
            indices = torch.as_tensor(decode_indices(stream), device=device)
            codebook = torch.as_tensor(code, device=device).float()
            parts.append(codebook[indices])
        attributes[name] = torch.cat(parts, 1).reshape(quantizer["shape"])
    decoder = AppearanceDecoder().to(device)
    decoder.load_state_dict(
        {
            name: torch.as_tensor(value, device=device)
            for name, value in payload["networks"].items()
        },
        strict=True,
    )
    attributes.update(decoder(attributes["means"], attributes.pop("appearance")))
    if set(attributes) != set(FIELDS) or any(
        len(value) != count for value in attributes.values()
    ):
        raise ValueError("Container attributes do not match its declared model")
    return (
        Gaussians(**attributes, max_duration=payload["max_duration"])
        .requires_grad_(False)
        .eval()
    )


def position_queries(scene, generator):
    frames = scene.frames[:: max(1, len(scene.frames) // 6)][:6]
    cameras = torch.randint(
        len(scene.train_cameras),
        (len(frames),),
        device=generator.device,
        generator=generator,
    ).tolist()
    return [
        (scene.train_cameras[camera], frame) for camera, frame in zip(cameras, frames)
    ]


def position_prior(
    model, scene, tolerance=DEFAULTS.position_tolerance, seed=DEFAULTS.seed
):
    reference_started = _timestamp(model.means.device)
    errors = []
    with torch.no_grad():
        for camera, frame in scene.validation_queries():
            query = scene.query(camera, frame)
            errors.append(
                (render(model, query) - query.image).square().mean().clamp_min(1e-12)
            )
    errors = torch.stack(errors)
    reference = float((-10 * errors.log10()).mean())
    reference_mse = float(errors.mean())
    reference_finished = _timestamp(model.means.device)
    generator = torch.Generator(device=model.means.device).manual_seed(seed)
    energy = torch.zeros(3, device=model.means.device)
    means = model.means.detach().requires_grad_(True)
    queries = position_queries(scene, generator)
    observability_started = _timestamp(model.means.device)
    for camera, frame in queries:
        query = scene.query(camera, frame)
        prediction = render(model, query, {"means": means})
        signs = (
            torch.randint(
                2, prediction.shape, generator=generator, device=prediction.device
            )
            * 2
            - 1
        )
        (gradient,) = torch.autograd.grad(
            (prediction * signs).sum() / math.sqrt(prediction.numel()), means
        )
        energy += gradient.square().sum(0)
    energy /= len(queries)
    extent = model.means.detach().amax(0) - model.means.detach().amin(0)
    epsilon = reference_mse * (10 ** (tolerance / 10) - 1)
    sensitivity = float((energy * extent.square()).sum())
    continuous = 0.5 * math.log2(max(sensitivity, 1e-30) / (12 * epsilon))
    return {
        "bits": max(12, min(24, math.ceil(continuous))),
        "continuous_bits": continuous,
        "observability": energy.tolist(),
        "extent": extent.tolist(),
        "epsilon": epsilon,
        "reference_psnr": reference,
        "reference_seconds": reference_finished - reference_started,
        "observability_seconds": _timestamp(model.means.device) - observability_started,
    }


def calibrate_position_bits(
    prior_bits, evaluate, tolerance=DEFAULTS.position_tolerance
):
    start = min(bisect_left(POSITION_BITS, prior_bits), len(POSITION_BITS) - 1)
    candidates = []

    def test(index):
        bits = POSITION_BITS[index]
        result = dict(bits=bits, **evaluate(bits))
        candidates.append(result)
        return result["loss"] <= tolerance

    if test(start):
        selected = start
        for index in range(start - 1, -1, -1):
            if not test(index):
                break
            selected = index
        return POSITION_BITS[selected], candidates
    for index in range(start + 1, len(POSITION_BITS)):
        if test(index):
            return POSITION_BITS[index], candidates
    raise RuntimeError(f"No position precision satisfies {tolerance} dB: {candidates}")


def encode(
    model,
    compressed,
    scene,
    path,
    tolerance=DEFAULTS.position_tolerance,
    seed=DEFAULTS.seed,
):
    payload = pack(model, compressed, np.arange(len(model)))
    search_started = _timestamp(model.means.device)

    with torch.no_grad():
        attributes = {name: getattr(model, name).detach() for name in FIELDS}
        attributes.update(compressed(model.means))
        attributes["marginal_gates"] = restore_gates(
            quantize_gates(model.marginal_gates), model.means.device
        )
        reference_model = Gaussians(
            **attributes, max_duration=model.max_duration
        ).requires_grad_(False)
    prior = position_prior(reference_model, scene, tolerance, seed)
    reference = prior["reference_psnr"]
    del reference_model

    def positions(bits):
        with torch.no_grad():
            stream = quantize(model.means, bits)
        return stream

    def evaluate(bits):
        started = _timestamp(model.means.device)
        decoded = unpack(dict(payload, positions=positions(bits)), model.means.device)
        with torch.no_grad():
            decoded.times.copy_(model.times)
        score = psnr(decoded, scene, scene.validation_queries())
        seconds = _timestamp(model.means.device) - started
        del decoded
        print(
            f"Position {bits} bits: validation loss {reference - score:+.5f} dB",
            flush=True,
        )
        return {"psnr": score, "loss": reference - score, "seconds": seconds}

    bits, candidates = calibrate_position_bits(prior["bits"], evaluate, tolerance)
    stream = positions(bits)
    order = morton_order(stream)
    payload = pack(model, compressed, order)
    stream["values"] = stream["values"][order]
    payload["positions"] = stream
    search_seconds = _timestamp(model.means.device) - search_started
    Path(path).write_bytes(lzma.compress(pickle.dumps(payload, protocol=5), preset=9))
    return {
        "position_bits": bits,
        "position_prior": prior,
        "validation_psnr": reference,
        "candidates": candidates,
        "position_candidate_evaluations": len(candidates),
        "position_search_seconds": search_seconds,
        "position_calibration_seconds": sum(
            candidate["seconds"] for candidate in candidates
        ),
        "bytes": Path(path).stat().st_size,
    }


def decode(path, device="cuda"):
    payload = pickle.loads(lzma.decompress(Path(path).read_bytes()))
    return unpack(payload, device)
