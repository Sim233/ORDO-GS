import copy
import math

import gsplat
import torch

from ftgspp.models import Gaussians

FIELDS = (
    "means",
    "scales",
    "quats",
    "opacities",
    "sh_0",
    "sh_n",
    "times",
    "durations",
    "velocity_model",
    "marginal_gates",
)


def render(model, query, attributes=None):
    values = {} if attributes is None else dict(attributes)
    values.update({name: getattr(model, name) for name in FIELDS if name not in values})
    gate = torch.sigmoid(20 * values["marginal_gates"])
    duration = (
        values["durations"].exp()
        if model.max_duration == float("inf")
        else model.max_duration / 6 * values["durations"].sigmoid()
    )
    delta = query.time - values["times"]
    temporal = gate + (1 - gate) * torch.exp(-0.5 * (delta / duration).square())
    image, _, _ = gsplat.rasterization(
        means=values["means"] + delta * values["velocity_model"],
        quats=values["quats"],
        scales=values["scales"].exp(),
        opacities=(values["opacities"].sigmoid() * temporal).flatten(),
        colors=torch.cat([values["sh_0"], values["sh_n"]], dim=1),
        viewmats=query.w2c,
        Ks=query.intrinsic,
        sh_degree=model.sh_degree,
        height=query.shape[0],
        width=query.shape[1],
    )
    return image[0].clamp(0, 1)


def clone(model):
    return copy.deepcopy(model).requires_grad_(False)


def representation(model, expected=None):
    base = "ftgspp" if math.isfinite(model.max_duration) else "ftgs"
    if expected is not None and expected != base:
        raise ValueError(
            f"Checkpoint uses {base} durations, but the configuration specifies {expected}"
        )
    return base


def load_model(path, device="cuda", *, base=None):
    model = Gaussians.load(path).to(device).eval().requires_grad_(False)
    if not isinstance(model.velocity_model, torch.Tensor) or model.sh_degree != 3:
        raise ValueError("ORDO requires explicit velocities and degree-3 SH")
    if set(model._parameters) != set(FIELDS):
        raise ValueError("Expected a native FTGS-family checkpoint")
    representation(model, base)
    return model
