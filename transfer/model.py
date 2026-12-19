import argparse
import functools
import importlib
import importlib.util
import runpy
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from plyfile import PlyData
from torch import nn

from ftgspp.runner.data import Scene as BaseScene

FIELDS = ("means", "scales", "quats", "opacities", "sh_0", "sh_n")


def configuration(path):
    values = runpy.run_path(str(path))
    result = configuration(path.parent / values["_base_"]) if "_base_" in values else {}

    def merge(target, incoming):
        for name, value in incoming.items():
            if isinstance(value, dict) and isinstance(target.get(name), dict):
                merge(target[name], value)
            else:
                target[name] = value

    merge(result, {k: v for k, v in values.items() if not k.startswith("_")})
    return result


def field_configuration(representation, dataset, scene, repository):
    definitions = runpy.run_path(str(repository / "arguments/__init__.py"))
    parser = argparse.ArgumentParser()
    definitions["ModelHiddenParams"](parser)
    if representation == "swift4d":
        definitions["OptimizationParams"](parser)
    arguments = vars(parser.parse_args([]))
    name = scene if dataset == "n3dv" else "default"
    if representation == "4dgs" and name == "flame_salmon":
        name = "flame_salmon_1"
    values = configuration(repository / "arguments/dynerf" / (name + ".py"))
    arguments.update(values.get("ModelHiddenParams", {}))
    if representation == "swift4d":
        arguments.update(values.get("OptimizationParams", {}))
        keys = (
            "n_levels",
            "n_features_per_level",
            "base_resolution",
            "n_neurons",
            "hashmap_size",
            "activation",
        )
        field = {name: arguments[name] for name in keys}
        threshold = arguments["dynamic_thro"]
    else:
        field, threshold = arguments, 0.0
    white = values.get("ModelParams", {}).get("white_background", True)
    return field, threshold, white


@functools.lru_cache
def field_class(representation, repository):
    repository = Path(repository)
    rasterizer = (
        "depth-diff-gaussian-rasterization"
        if representation == "4dgs"
        else "diff-gaussian-rasterization"
    )
    extension = repository / "submodules" / rasterizer
    if list((extension / "diff_gaussian_rasterization").glob("_C*.so")):
        sys.path.insert(0, str(extension))
    if representation == "4dgs":
        for name in ("scene", "utils"):
            package = types.ModuleType(name)
            package.__path__ = [str(repository / name)]
            sys.modules[name] = package
        return importlib.import_module("scene.deformation").deform_network
    spec = importlib.util.spec_from_file_location(
        "swift_field", repository / "scene/hash_deform.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Field(module.SpaceTimeHashingField):
        def get_contracted_xyz(self, xyz):
            return (xyz - self.xyz_bound_min) / (
                self.xyz_bound_max - self.xyz_bound_min
            )

    return Field


def make_field(representation, settings, state, repository):
    cls = field_class(representation, str(repository))
    if representation == "4dgs":
        field = cls(SimpleNamespace(**settings)).cuda()
    else:
        field = cls(state["xyz_bound_min"], state["xyz_bound_max"], **settings).cuda()
    field.load_state_dict(state, strict=True)
    return field.requires_grad_(False).eval()


class Scene(BaseScene):
    def __init__(self, config, dataset, name, device="cuda"):
        super().__init__(config, device)
        self.dataset, self.name = dataset, name
        if dataset == "n3dv":
            raw = np.load(config.data.calibration_path)[:, :-2].reshape(-1, 3, 5)
            poses = np.concatenate([raw[..., 1:2], -raw[..., :1], raw[..., 2:4]], -1)
            self.views = {}
            for camera in self.train_cameras + self.test_cameras:
                pose = poses[camera]
                rotation = -pose[:, :3].copy()
                rotation[:, 0] *= -1
                matrix = np.eye(4, dtype=np.float32)
                matrix[:3, :3] = rotation.T
                matrix[:3, 3] = -pose[:, 3].dot(rotation)
                self.views[camera] = matrix
            self.focal = float(raw[0, 2, 4]) * config.data.scale

    def query(self, camera, frame):
        query = super().query(camera, frame)
        query.time = (frame - self.frames[0]) / len(self.frames)
        if self.dataset == "n3dv":
            height, width = query.shape
            query.w2c = torch.as_tensor(self.views[camera], device=self.device)[None]
            query.intrinsic = torch.tensor(
                [[self.focal, 0, width / 2], [0, self.focal, height / 2], [0, 0, 1]],
                device=self.device,
            )[None]
        return query


def projection(query):
    height, width = query.shape
    k = query.intrinsic[0]
    matrix = torch.zeros(4, 4, device=k.device)
    matrix[0, 0], matrix[1, 1] = 2 * k[0, 0] / width, 2 * k[1, 1] / height
    matrix[0, 2], matrix[1, 2] = 2 * k[0, 2] / width - 1, 2 * k[1, 2] / height - 1
    matrix[2, 2], matrix[2, 3], matrix[3, 2] = 100 / 99.99, -1 / 99.99, 1
    return matrix


class Model(nn.Module):
    def __init__(
        self,
        representation,
        attributes,
        dynamic,
        field,
        settings,
        white_background=True,
    ):
        super().__init__()
        self.representation, self.field, self.settings = representation, field, settings
        self.white_background = white_background
        for name in FIELDS:
            setattr(
                self, name, nn.Parameter(attributes[name].float(), requires_grad=False)
            )
        self.register_buffer("dynamic", dynamic.bool())

    def __len__(self):
        return len(self.means)

    def subset(self, indices):
        return Model(
            self.representation,
            {name: getattr(self, name).detach()[indices].clone() for name in FIELDS},
            self.dynamic[indices],
            self.field,
            self.settings,
            self.white_background,
        )

    def deformed(self, time, attributes=None):
        values = {name: getattr(self, name) for name in FIELDS}
        if attributes is not None:
            values.update(attributes)
        raw = [
            values["means"],
            values["scales"],
            values["quats"],
            values["opacities"],
            torch.cat([values["sh_0"], values["sh_n"]], 1),
        ]
        result = [value.clone() for value in raw]
        indices = self.dynamic.nonzero().flatten()
        if len(indices):
            times = torch.full((len(indices), 1), float(time), device=self.means.device)
            output = self.field(*[value[indices] for value in raw], times)
            for target, value in zip(result, output[:5]):
                target[indices] = value
        return result

    def render(self, query, attributes=None):
        from diff_gaussian_rasterization import (
            GaussianRasterizationSettings,
            GaussianRasterizer,
        )

        means, scales, quats, opacity, sh = self.deformed(query.time, attributes)
        height, width = query.shape
        view = query.w2c[0].T.contiguous()
        k = query.intrinsic[0]
        settings = {
            "image_height": height,
            "image_width": width,
            "tanfovx": width / (2 * float(k[0, 0])),
            "tanfovy": height / (2 * float(k[1, 1])),
            "bg": torch.full((3,), float(self.white_background), device=means.device),
            "scale_modifier": 1.0,
            "viewmatrix": view,
            "projmatrix": (view @ projection(query).T).contiguous(),
            "sh_degree": 3,
            "campos": query.w2c[0].inverse()[:3, 3].contiguous(),
            "prefiltered": False,
            "debug": False,
        }
        if self.representation == "swift4d":
            settings.update(bwd_depth=False, bwd_dynamic=False)
        screen = torch.zeros_like(means)
        values = {
            "means3D": means.contiguous(),
            "means2D": screen,
            "shs": sh.contiguous(),
            "colors_precomp": None,
            "opacities": opacity.sigmoid().contiguous(),
            "scales": scales.exp().contiguous(),
            "rotations": F.normalize(quats, dim=1).contiguous(),
            "cov3D_precomp": None,
        }
        if self.representation == "swift4d":
            values["dynamics"] = self.dynamic.float()[:, None]
        result = GaussianRasterizer(GaussianRasterizationSettings(**settings))(**values)
        return result[0].permute(1, 2, 0).clamp(0, 1)


def load_teacher(representation, checkpoint, dataset, scene, repository):
    settings, threshold, white = field_configuration(
        representation, dataset, scene, repository
    )
    field_name = "deformation.pth" if representation == "4dgs" else "FDHash.pth"
    state = torch.load(checkpoint / field_name, map_location="cuda", weights_only=False)
    field = make_field(representation, settings, state, repository)
    data = PlyData.read(checkpoint / "point_cloud.ply").elements[0].data

    def tensor(names):
        return torch.as_tensor(
            np.stack([data[name] for name in names], 1), device="cuda"
        ).float()

    attributes = {
        "means": tensor(["x", "y", "z"]),
        "scales": tensor([f"scale_{i}" for i in range(3)]),
        "quats": tensor([f"rot_{i}" for i in range(4)]),
        "opacities": tensor(["opacity"]),
        "sh_0": tensor([f"f_dc_{i}" for i in range(3)]).reshape(-1, 1, 3),
        "sh_n": tensor([f"f_rest_{i}" for i in range(45)])
        .reshape(-1, 3, 15)
        .transpose(1, 2)
        .contiguous(),
    }
    dynamic = (
        torch.ones(len(data), device="cuda", dtype=torch.bool)
        if representation == "4dgs"
        else tensor(["dynamic"]).flatten() > threshold
    )
    return Model(representation, attributes, dynamic, field, settings, white)
