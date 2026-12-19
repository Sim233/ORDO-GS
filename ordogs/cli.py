import argparse
import csv
import json
from pathlib import Path

from ftgspp.runner.config import DEFAULTS, RunConfig


def parser():
    cli = argparse.ArgumentParser(description="ORDO-GS post-training compression")
    commands = cli.add_subparsers(dest="command", required=True)
    for name in ("prepare", "diagnose", "compress", "render", "evaluate"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--config", type=Path, default=Path("config.toml"))
        if name == "prepare":
            cmd.add_argument("--capture", type=Path, required=True)
        elif name in ("render", "evaluate"):
            cmd.add_argument("--model", type=Path)
        else:
            cmd.add_argument("--seed", type=int, default=DEFAULTS.seed)
    cmd = commands.add_parser(
        "decode", help="Recover a standalone FTGS-family checkpoint"
    )
    cmd.add_argument("model", type=Path)
    cmd.add_argument("checkpoint", type=Path)
    return cli


def write_evaluation(output, model_file, predict, scene, dataset, name, representation):
    from ftgspp.runner.metrics import evaluate_renderer

    metrics, frames = evaluate_renderer(predict, scene)
    size = model_file.stat().st_size
    row = dict(
        dataset=dataset,
        scene=name,
        representation=representation,
        file=model_file.name,
        bytes=size,
        size_mb=size / 1e6,
        **metrics,
    )
    output.mkdir(parents=True, exist_ok=True)
    with (output / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    (output / "frames.json").write_text(json.dumps(frames, indent=2) + "\n")
    print(json.dumps(row, indent=2))


def render_sequence(predict, scene, output):
    import torch
    from PIL import Image

    with torch.no_grad():
        for camera, frame in scene.test_queries():
            folder = output / "rendered" / f"c{camera:03d}"
            folder.mkdir(parents=True, exist_ok=True)
            image = predict(scene.query(camera, frame)).clamp(0, 1)
            Image.fromarray((image * 255).round().byte().cpu().numpy()).save(
                folder / f"{frame:06d}.png"
            )


def main():
    cli = parser()
    args = cli.parse_args()
    if args.command == "decode":
        from .codec import decode

        if args.checkpoint.exists():
            cli.error(f"{args.checkpoint} already exists")
        model = decode(args.model)
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        model.cpu().save(args.checkpoint)
        print(f"Decoded {len(model):,} primitives to {args.checkpoint}")
        return
    run = RunConfig.load(args.config)
    if args.command == "prepare":
        from ftgspp.data.prep import prepare

        prepare(run.scene_config(args.capture).data)
        return

    from ftgspp.runner.data import Scene
    from ftgspp.runner.model import load_model, render, representation

    scene = Scene(run.scene_config())
    if args.command in ("diagnose", "compress") and run.teacher is None:
        cli.error("Set teacher in the configuration")
    if args.command == "diagnose":
        from .diagnosis import diagnose

        report = diagnose(load_model(run.teacher, base=run.base), scene, seed=args.seed)
        run.output.mkdir(parents=True, exist_ok=True)
        text = json.dumps(report, indent=2)
        (run.output / "observability.json").write_text(text + "\n")
        print(text)
    elif args.command == "compress":
        from .pipeline import compress

        path = compress(
            run.teacher,
            scene,
            run.dataset,
            run.output,
            run.target_count,
            args.seed,
            base=run.base,
        )
        print(f"Saved {path} ({path.stat().st_size:,} bytes)")
    else:
        from .codec import decode

        path = args.model or run.output / "model.ordo"
        model = decode(path)
        base = representation(model, run.base)

        def predict(query):
            return render(model, query)

        if args.command == "render":
            render_sequence(predict, scene, run.output)
        else:
            write_evaluation(
                run.output, path, predict, scene, run.dataset, run.scene, base
            )


if __name__ == "__main__":
    main()
