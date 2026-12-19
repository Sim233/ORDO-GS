import torch
from tqdm.auto import trange

from ftgspp.runner.camera import interpolate
from ftgspp.runner.config import DEFAULTS
from ftgspp.runner.metrics import reconstruction_loss
from ftgspp.runner.model import render


def recover(model, teacher, scene, settings=DEFAULTS.recovery):
    model.requires_grad_(True)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=settings.learning_rate, eps=1e-15
    )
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
            target = render(teacher, query)
            if step % 2 == 0:
                target = (target + query.image) * 0.5
        loss = reconstruction_loss(render(model, query), target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
    return model.requires_grad_(False)
