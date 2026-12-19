import torch
from torch import nn
from tqdm.auto import trange

from ftgspp.runner.config import DEFAULTS, geometry_codebooks
from ftgspp.runner.metrics import psnr, reconstruction_loss
from ftgspp.runner.model import render


class AppearanceDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        import tinycudann as tcnn

        network = {
            "otype": "FullyFusedMLP",
            "activation": "LeakyReLU",
            "output_activation": "None",
            "n_neurons": 64,
            "n_hidden_layers": 2,
        }
        self.context = tcnn.NetworkWithInputEncoding(
            3,
            13,
            {"otype": "Frequency", "n_frequencies": 16},
            dict(network, activation="ReLU"),
        )
        self.dc = tcnn.Network(16, 3, network)
        self.view = tcnn.Network(16, 45, network)
        self.opacity = tcnn.Network(16, 1, network)

    def forward(self, means, latent):
        lo, hi = means.amin(0), means.amax(0)
        positions = ((means - lo) / (hi - lo).clamp_min(1e-6)).clamp(0, 1)
        dc, view, opacity = [], [], []
        for start in range(0, len(means), 262144):
            stop = start + 262144
            context = self.context(positions[start:stop]).float()
            shared = torch.cat([context, latent[start:stop, :3]], 1)
            directional = torch.cat([context, latent[start:stop, 3:]], 1)
            dc.append(self.dc(shared).float())
            view.append(self.view(directional).float())
            opacity.append(self.opacity(shared).float())
        return {
            "sh_0": torch.cat(dc).reshape(-1, 1, 3),
            "sh_n": torch.cat(view).reshape(-1, 15, 3),
            "opacities": torch.cat(opacity),
        }


class VectorQuantizer(nn.Module):
    def __init__(self, codebooks, indices, shape):
        super().__init__()
        self.codebooks = nn.ParameterList([nn.Parameter(c) for c in codebooks])
        self.register_buffer("indices", indices)
        self.shape = tuple(shape)

    @classmethod
    def fit(cls, values, slice_width, count, seed=DEFAULTS.seed):
        import cupy as cp
        from cuml.cluster import KMeans

        flat = values.detach().reshape(len(values), -1)
        if flat.shape[1] % slice_width:
            raise ValueError(
                "Attribute dimension must be divisible by the VQ slice width"
            )
        codebooks, labels = [], []
        for part in flat.split(slice_width, dim=1):
            array = cp.asarray(part.contiguous())
            kmeans = KMeans(
                n_clusters=min(count, len(values)),
                max_iter=1000,
                n_init=5,
                random_state=seed,
            )
            label = kmeans.fit_predict(array)
            codebooks.append(
                torch.as_tensor(
                    cp.asarray(kmeans.cluster_centers_), device=values.device
                ).float()
            )
            labels.append(
                torch.as_tensor(cp.asarray(label), device=values.device).long()
            )
        cp.get_default_memory_pool().free_all_blocks()
        return cls(codebooks, torch.stack(labels, 1), values.shape)

    def forward(self):
        return torch.cat(
            [code[self.indices[:, i]] for i, code in enumerate(self.codebooks)], 1
        ).reshape(self.shape)


class CompressedAttributes(nn.Module):
    def __init__(self, decoder, quantizers):
        super().__init__()
        self.decoder = decoder
        self.quantizers = nn.ModuleDict(quantizers)

    def forward(self, means):
        attributes = {name: quantizer() for name, quantizer in self.quantizers.items()}
        latent = attributes.pop("appearance")
        attributes.update(self.decoder(means, latent))
        return attributes


def optimize(
    model, scene, parameters, reconstruct, steps, learning_rate, validation_interval
):
    optimizer = torch.optim.Adam(parameters, lr=learning_rate, eps=1e-8)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=learning_rate * 0.05
    )
    best_score, best = -float("inf"), None
    for step in trange(steps, desc="Appearance", mininterval=10):
        camera = scene.fitting_cameras[
            torch.randint(len(scene.fitting_cameras), ()).item()
        ]
        frame = scene.frames[torch.randint(len(scene.frames), ()).item()]
        query = scene.query(camera, frame)
        with torch.no_grad():
            target = render(model, query)
        loss = reconstruction_loss(render(model, query, reconstruct()), target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1)
        optimizer.step()
        schedule.step()
        if (step + 1) % validation_interval == 0 or step + 1 == steps:
            with torch.no_grad():
                score = psnr(model, scene, scene.validation_queries(), reconstruct())
            if score > best_score:
                best_score = score
                best = [parameter.detach().clone() for parameter in parameters]
    with torch.no_grad():
        for parameter, value in zip(parameters, best):
            parameter.copy_(value)
    return best_score


def fit(model, scene, dataset, settings=DEFAULTS.appearance, seed=DEFAULTS.seed):
    decoder = AppearanceDecoder().to(model.means.device)
    sh = model.sh_n.detach().reshape(len(model), -1)
    centered = sh - sh.mean(0)
    basis = torch.linalg.svd(centered, full_matrices=False).Vh[:3]
    latent = nn.Parameter(
        torch.cat([model.sh_0.detach().reshape(-1, 3), centered @ basis.T], 1)
    )
    parameters = list(decoder.parameters()) + [latent]
    score = optimize(
        model,
        scene,
        parameters,
        lambda: decoder(model.means, latent),
        settings.steps,
        settings.learning_rate,
        settings.validation_interval,
    )
    print(f"Appearance validation PSNR: {score:.4f}", flush=True)
    quantizers = {
        name: VectorQuantizer.fit(getattr(model, name), width, count, seed)
        for name, (width, count) in geometry_codebooks(dataset).items()
    }
    quantizers["appearance"] = VectorQuantizer.fit(latent, 2, 1024, seed)
    compressed = CompressedAttributes(decoder, quantizers)
    score = optimize(
        model,
        scene,
        list(compressed.parameters()),
        lambda: compressed(model.means),
        settings.joint_steps,
        settings.joint_learning_rate,
        settings.validation_interval,
    )
    print(f"Joint validation PSNR: {score:.4f}", flush=True)
    with torch.no_grad():
        for parameter in compressed.parameters():
            parameter.copy_(parameter.half().float())
    return compressed.requires_grad_(False)
