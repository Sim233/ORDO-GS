# Adapted from FreeTimeGS++; license: licenses/FreeTimeGS++.txt.
from math import isqrt
from typing import Self

import gsplat
import torch
from torch import Tensor, nn

from ftgspp.models.velocity import ExplicitVelocities
from ftgspp.utils import PathLike


class Gaussians(nn.Module):
    means: nn.Parameter
    scales: nn.Parameter
    quats: nn.Parameter
    opacities: nn.Parameter
    sh_0: nn.Parameter
    sh_n: nn.Parameter
    times: nn.Parameter
    durations: nn.Parameter
    velocity_model: ExplicitVelocities
    marginal_gates: nn.Parameter
    sh_degree: int
    max_duration: float

    def __init__(
        self,
        means: Tensor,
        scales: Tensor,
        quats: Tensor,
        opacities: Tensor,
        sh_0: Tensor,
        sh_n: Tensor,
        times: Tensor,
        durations: Tensor,
        velocity_model: Tensor,
        max_duration: float,
        marginal_gates: Tensor | None = None,
    ):
        super().__init__()
        self.means = nn.Parameter(means.float())
        self.scales = nn.Parameter(scales.float())
        self.quats = nn.Parameter(quats.float())
        self.opacities = nn.Parameter(opacities.float())
        self.sh_0 = nn.Parameter(sh_0.float())
        self.sh_n = nn.Parameter(sh_n.float())
        self.times = nn.Parameter(times.float())
        self.durations = nn.Parameter(durations.float())
        if isinstance(velocity_model, Tensor):
            velocity_model = nn.Parameter(velocity_model)
        self.velocity_model = velocity_model
        if marginal_gates is None:
            self.marginal_gates = nn.Parameter(torch.full((len(self), 1), -1).float())
        else:
            self.marginal_gates = nn.Parameter(marginal_gates)
        self.sh_degree = isqrt(sh_n.shape[1] + 1) - 1
        self.max_duration = max_duration

    def means_t(self, t: float | Tensor) -> Tensor:
        return self.means + (t - self.times) * self.velocities_t(t)

    def velocities_t(self, t: float | Tensor):
        return self.velocity_model

    def gate(self):
        return torch.sigmoid(20 * self.marginal_gates)

    def temporal_opacity(self, t: float | Tensor):
        gate = self.gate()
        if self.max_duration == float("inf"):
            tscale = torch.exp(self.durations)
        else:
            tscale = self.max_duration / 6 * torch.sigmoid(self.durations)
        return gate + (1 - gate) * torch.exp(-0.5 * ((t - self.times) / tscale) ** 2)

    def opacities_t(self, t: float | Tensor) -> Tensor:
        return self.opacities.sigmoid() * self.temporal_opacity(t)

    def forward(
        self,
        t: float | Tensor,
        w2c: Tensor,
        intrinsic: Tensor,
        shape: tuple[int, int],
        clamp: bool = True,
        sh_degree: int | None = None,
    ):
        if not isinstance(t, Tensor):
            t = torch.tensor(t).to(self.means)
        t = t.view(1, 1)
        if sh_degree is None:
            sh_degree = self.sh_degree
        image, alpha, meta = gsplat.rasterization(
            means=self.means_t(t),
            quats=self.quats,
            scales=self.scales.exp(),
            opacities=self.opacities_t(t).squeeze(-1),
            colors=torch.cat([self.sh_0, self.sh_n], dim=1),
            viewmats=w2c,
            Ks=intrinsic,
            sh_degree=sh_degree,
            width=shape[1],
            height=shape[0],
        )
        if clamp:
            image = image.clone().clamp(0, 1)
        return (image, alpha, meta)

    def mask(self, mask: Tensor) -> Self:
        v = self.velocity_model[mask]
        return self.__class__(
            means=self.means[mask],
            scales=self.scales[mask],
            quats=self.quats[mask],
            opacities=self.opacities[mask],
            sh_0=self.sh_0[mask],
            sh_n=self.sh_n[mask],
            times=self.times[mask],
            durations=self.durations[mask],
            velocity_model=v,
            marginal_gates=self.marginal_gates[mask],
            max_duration=self.max_duration,
        )

    def __len__(self) -> int:
        return len(self.means)

    def save(self, path: PathLike):
        torch.save(self, path)

    @classmethod
    def load(cls, path: PathLike) -> Self:
        return torch.load(path, map_location="cpu", weights_only=False)
