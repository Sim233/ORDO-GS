import math

import torch

from ftgspp.runner.model import FIELDS, render

GROUPS = {
    "position": ("means",),
    "time_center": ("times",),
    "velocity": ("velocity_model",),
    "geometry_opacity_dc": ("scales", "quats", "opacities", "sh_0", "marginal_gates"),
    "duration": ("durations",),
    "higher_order_sh": ("sh_n",),
}


def diagnose(model, scene, seed=0, representation="ftgs_family"):
    if representation == "ftgs_family":
        names = [
            name
            for name in FIELDS
            if name != "marginal_gates" or math.isfinite(model.max_duration)
        ]
        groups = GROUPS
        predict = lambda query: render(model, query)
    else:
        from transfer.model import FIELDS as PRIMITIVE_FIELDS

        names = list(PRIMITIVE_FIELDS)
        groups = {name: (name,) for name in names}
        predict = model.render
    parameters = [getattr(model, name) for name in names]
    scales = {}
    with torch.no_grad():
        for name, parameter in zip(names, parameters):
            values = parameter.flatten(1)
            scales[name] = torch.quantile(values, 0.75, dim=0) - torch.quantile(
                values, 0.25, dim=0
            )
    for parameter in parameters:
        parameter.requires_grad_(True)
    energy = {name: torch.zeros((), device=model.means.device) for name in names}
    generator = torch.Generator(device=model.means.device).manual_seed(seed)
    queries = scene.grid(frame_stride=max(1, len(scene.frames) // 6))
    for camera, frame in queries:
        query = scene.query(camera, frame)
        prediction = predict(query)
        signs = (
            torch.randint(
                2, prediction.shape, device=prediction.device, generator=generator
            )
            * 2
            - 1
        )
        gradients = torch.autograd.grad(
            (prediction * signs).sum() / math.sqrt(prediction.numel()), parameters
        )
        for name, gradient in zip(names, gradients):
            energy[name] += (gradient.detach().flatten(1) * scales[name]).square().sum()
    model.requires_grad_(False)
    field_energy = {name: float(value / len(queries)) for name, value in energy.items()}
    storage = {
        name: getattr(model, name).numel() * getattr(model, name).element_size()
        for name in names
    }
    total_energy, total_storage = sum(field_energy.values()), sum(storage.values())
    result = {}
    for group, members in groups.items():
        members = [name for name in members if name in field_energy]
        value = sum(field_energy[name] for name in members)
        size = sum(storage[name] for name in members)
        result[group] = {
            "fields": members,
            "observability": value,
            "observability_fraction": value / total_energy if total_energy else 0.0,
            "tensor_bytes": size,
            "storage_fraction": size / total_storage,
        }
    record = {
        "primitives": len(model),
        "queries": len(queries),
        "hutchinson_probes": 1,
        "normalization": "per-coordinate primitive IQR; RGB mean MSE; sum over parameters",
        "groups": result,
        "field_observability": field_energy,
    }
    if representation != "ftgs_family":
        record["shared_field_bytes"] = sum(
            value.numel() * value.element_size()
            for value in model.field.state_dict().values()
        )
    return record
