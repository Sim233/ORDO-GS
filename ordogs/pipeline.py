import json
from pathlib import Path

from ftgspp.runner.config import DEFAULTS
from ftgspp.runner.model import load_model
from ftgspp.runner.random import seed_all

from .appearance import fit
from .codec import encode
from .reduction import reduce


def compress(
    teacher_path,
    scene,
    dataset,
    output,
    target_count=DEFAULTS.target_count,
    seed=DEFAULTS.seed,
    *,
    base=None,
):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "model.ordo"
    if path.exists():
        raise FileExistsError(f"{path} exists. Choose a new output directory.")
    teacher = load_model(teacher_path, base=base)
    seed_all(seed)
    reduced, structure = reduce(teacher, scene, target_count)
    del teacher
    seed_all(seed)
    compressed = fit(reduced, scene, dataset, seed=seed)
    temporary = path.with_suffix(".tmp")
    coding = encode(reduced, compressed, scene, temporary, seed=seed)
    temporary.replace(path)
    report = {
        "seed": seed,
        "primitives": len(reduced),
        "reduction": structure,
        "coding": coding,
    }
    (output / "compression.json").write_text(json.dumps(report, indent=2) + "\n")
    return path
