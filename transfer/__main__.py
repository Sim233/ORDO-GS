import argparse
import json
from pathlib import Path

from ftgspp.runner.config import DEFAULTS, RunConfig
from ordogs.cli import render_sequence, write_evaluation
from ordogs.diagnosis import diagnose

from .model import Scene, load_teacher
from .pipeline import compress, decode


def main():
    parser = argparse.ArgumentParser(
        description="ORDO-GS for shared deformation fields"
    )
    parser.add_argument(
        "command", choices=("compress", "diagnose", "evaluate", "render")
    )
    parser.add_argument("--config", type=Path, default=Path("config.toml"))
    parser.add_argument("--representation", choices=("4dgs", "swift4d"), required=True)
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--retention", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=DEFAULTS.seed)
    args = parser.parse_args()
    run = RunConfig.load(args.config)
    scene = Scene(run.scene_config(), run.dataset, run.scene)
    repository = args.repository.resolve()
    output = run.output / args.representation
    if args.command in ("compress", "diagnose") and run.teacher is None:
        parser.error("Set teacher to the upstream checkpoint directory")
    if args.command == "compress":
        result = compress(
            args.representation,
            run.teacher,
            scene,
            repository,
            output,
            retention=args.retention,
            seed=args.seed,
        )
        print(json.dumps(result, indent=2))
    elif args.command == "diagnose":
        teacher = load_teacher(
            args.representation, run.teacher, run.dataset, run.scene, repository
        )
        result = diagnose(teacher, scene, args.seed, args.representation)
        output.mkdir(parents=True, exist_ok=True)
        text = json.dumps(result, indent=2)
        (output / "observability.json").write_text(text + "\n")
        print(text)
    else:
        path = args.model or output / "model.ordo"
        model = decode(path, repository)
        if model.representation != args.representation:
            parser.error("The container representation differs from --representation")
        if args.command == "render":
            render_sequence(model.render, scene, output)
        else:
            write_evaluation(
                output,
                path,
                model.render,
                scene,
                run.dataset,
                run.scene,
                args.representation,
            )


if __name__ == "__main__":
    main()
