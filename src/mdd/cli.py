"""Command-line entry point: ``mdd <command>``."""

import argparse
import json
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from mdd import __version__
from mdd.data.generators import load_catalogue
from mdd.data.ingest import tiny_genimage
from mdd.data.ingest.report import summarise, write_report
from mdd.data.pipeline import (
    StagePaths,
    run_dedup,
    run_materialise,
    run_shortcut_audit,
    run_split,
    run_validation,
)
from mdd.data.registry import load_registry
from mdd.data.schema import write_manifest
from mdd.data.settings import DEFAULT_DATA_CONFIG, load_data_settings
from mdd.errors import MDDError
from mdd.utils.config import DEFAULT_CONFIG, PROJECT_ROOT, AppConfig, load_config
from mdd.utils.env import load_dotenv
from mdd.utils.environment import Status, run_checks
from mdd.utils.logging import setup_logging

INGESTERS = {tiny_genimage.DATASET_ID: tiny_genimage}
FACE_DATASET = "faceforensics_pp"
FEATURE_DATASETS = sorted([*INGESTERS, FACE_DATASET])
DEFAULT_WORKERS = max(1, min(4, (os.cpu_count() or 2) - 1))


def _doctor(config: AppConfig) -> int:
    """Print the machine check. Returns 1 when something must be fixed."""
    results = run_checks(config.paths.data_dir)
    for result in results:
        print(f"[{result.status:<4}] {result.name:<14} {result.detail}")
    failures = [result.name for result in results if result.status is Status.FAIL]
    if failures:
        print(f"\nFix before continuing: {', '.join(failures)}")
        return 1
    print("\nEnvironment is ready.")
    return 0


def _registry() -> int:
    registry = load_registry()
    print(f"{'Dataset':<18} {'Status':<14} {'Commercial':<11} Licence")
    for entry in registry.datasets:
        print(f"{entry.id:<18} {entry.status.value:<14} {entry.commercial_use:<11} {entry.licence}")
    return 0


def _print_summary(summary: dict[str, Any]) -> None:
    print(
        f"\nRows read: {summary['rows_read']}   records: {summary['records']}   "
        f"rejected: {summary['rejected']}   decode failures: {summary['decode_failures']}"
    )
    print(f"By split and label: {summary['by_split_and_label']}")
    print(f"By generator: {summary['by_generator']}")
    if summary["empty_generator_classes"]:
        print(f"Generator classes with no samples: {summary['empty_generator_classes']}")
    for label, stats in summary["per_label"].items():
        print(f"{label}: formats {stats['formats']}, JPEG quality {stats['jpeg_quality']}")


def _ingest(config: AppConfig, args: argparse.Namespace, logger: logging.Logger) -> int:
    module = INGESTERS[args.dataset]
    entry = load_registry().require_available(args.dataset)
    logger.info("terms of use", extra={"dataset": entry.id, "licence": entry.licence})

    data_root = config.paths.data_dir
    suffix = ".smoke" if args.limit_per_shard else ""
    output = data_root / "processed" / "manifests" / f"{args.dataset}{suffix}.parquet"
    if output.exists() and not args.force:
        print(f"error: {output} exists; add --force to replace it", file=sys.stderr)
        return 2

    result = module.ingest(
        dataset_dir=data_root / "raw" / args.dataset,
        data_root=data_root,
        catalogue=load_catalogue(),
        workers=args.workers,
        limit_per_shard=args.limit_per_shard,
    )
    written = write_manifest(result.records, output)
    summary = summarise(result)
    write_report(summary, output.with_suffix(".report.json"))
    logger.info("manifest written", extra={"path": str(output), "records": written})
    _print_summary(summary)
    print(f"\nManifest: {output}\nReport:   {output.with_suffix('.report.json')}")
    return 0


def _run_stage(config: AppConfig, args: argparse.Namespace) -> int:
    """Run validate, dedup, split or audit for one dataset."""
    settings = load_data_settings(args.data_config)
    paths = StagePaths(config.paths.data_dir, args.dataset)

    if args.command == "validate":
        report = run_validation(paths, settings)
        for issue in report["issues"]:
            print(f"[{issue['level'].upper():<7}] {issue['check']}: {issue['message']}")
        print(f"\nValidation {'passed' if report['passed'] else 'FAILED'}.")
        print(f"Report: {paths.validation}\nTable:  {paths.validation.with_suffix('.md')}")
        return 0 if report["passed"] else 1

    if args.command == "dedup":
        summary = run_dedup(paths, settings, args.workers)
        keys = (
            "exact_duplicate_sets",
            "near_duplicate_pairs",
            "duplicate_groups",
            "samples_in_groups",
            "groups_spanning_labels",
            "groups_spanning_source_splits",
            "unhashable",
        )
        for key in keys:
            print(f"{key.replace('_', ' ').capitalize():<32} {summary[key]}")
        print(f"\nReport: {paths.dedup_report}")
        return 0

    if args.command == "materialise":
        summary = run_materialise(paths, settings, config.seed, args.workers)
        print(f"Files written: {summary['files']} {summary['by_split']}")
        print(f"Fake compression aligned: {summary['aligned']}")
        print(f"\nImages: {summary['images']}\nIndex:  {summary['index']}")
        return 0

    if args.command == "split":
        summary = run_split(paths, settings, config.seed)
        print(f"Counts: {summary['counts']}")
        print(f"Exclusions: {summary['exclusions'] or 'none'}")
        print("Leakage check passed.")
        print(f"\nSplits: {paths.splits}\nReport: {paths.split_report}")
        return 0

    report = run_shortcut_audit(paths, settings, config.seed)
    variants = [key for key in report if key.startswith("after_preprocessing")]
    for stage in ("raw_files", *variants):
        for name in ("val", "test"):
            result = report[stage].get(name)
            if result:
                print(f"{stage:<38} {name:<5} AUC {result['auc']}  accuracy {result['accuracy']}")
    generators = list(report[variants[0]]["per_generator_file_size_separability"])
    print("\nFile-size separability per generator:")
    print(f"  {'variant':<38}" + "".join(f"{g[:10]:>11}" for g in generators))
    for stage in variants:
        values = report[stage]["per_generator_file_size_separability"]
        print(f"  {stage:<38}" + "".join(f"{values[g]:>11}" for g in generators))
    print(f"\nReport: {paths.audit}")
    return 0


def _train(config: AppConfig, args: argparse.Namespace) -> int:
    # Imported here so commands that do not train never load PyTorch.
    from mdd.evaluation.evaluate import evaluate_run
    from mdd.training.config import load_train_config
    from mdd.training.run import train_run

    loaded = load_dotenv(PROJECT_ROOT / ".env")
    if loaded:
        print(f"Loaded from .env: {', '.join(loaded)}")
    train_config = load_train_config(args.train_config)
    seed = config.seed if args.seed is None else args.seed
    if args.holdout_family or args.seed is not None:
        data = train_config.data.model_copy(
            update={
                "holdout_families": tuple(args.holdout_family or train_config.data.holdout_families)
            }
        )
        name = train_config.name + "".join(f"_holdout-{f}" for f in args.holdout_family or ())
        if args.seed is not None:
            name += f"_seed{args.seed}"
        train_config = train_config.model_copy(update={"data": data, "name": name})
    if args.wandb_mode or args.epochs or args.max_train_samples or args.max_eval_samples:
        updates: dict[str, object] = {}
        if args.epochs:
            updates["optimisation"] = train_config.optimisation.model_copy(
                update={"epochs": args.epochs}
            )
        if args.max_train_samples or args.max_eval_samples:
            limits = train_config.data.model_dump(mode="json")
            limits["max_train_samples"] = args.max_train_samples or limits["max_train_samples"]
            limits["max_eval_samples"] = args.max_eval_samples or limits["max_eval_samples"]
            updates["data"] = type(train_config.data).model_validate(limits)
        if args.wandb_mode:
            updates["tracking"] = train_config.tracking.model_copy(
                update={"wandb_mode": args.wandb_mode}
            )
        train_config = train_config.model_copy(update=updates)

    paths = StagePaths(config.paths.data_dir, train_config.dataset)
    run_dir = train_run(
        train_config,
        load_data_settings(args.data_config),
        paths,
        config.paths.runs_dir,
        seed,
        PROJECT_ROOT,
        resume=args.resume,
    )
    print(f"\nRun folder: {run_dir}")
    if args.no_evaluate:
        return 0
    return _print_results(evaluate_run(run_dir, paths), run_dir)


def _print_results(results: dict[str, object], run_dir: Path) -> int:
    from mdd.evaluation.metrics import describe

    test = results["test"]
    assert isinstance(test, dict)
    print("\nTest results (threshold frozen on validation), 95% intervals:")
    for metric in ("auc", "eer", "accuracy", "f1", "precision", "recall"):
        print(f"  {metric:<10} {describe(test, metric)}")
    print(f"\nFull results: {run_dir / 'results.md'}")
    return 0


def _features(config: AppConfig, args: argparse.Namespace) -> int:
    from mdd.models.clip_probe import extract_features

    settings = load_data_settings(args.data_config)
    paths = StagePaths(config.paths.data_dir, args.dataset)
    path = extract_features(
        paths,
        args.model,
        settings.preprocess,
        config.seed,
        args.batch_size,
        args.workers,
        augment_train=args.augment_train,
    )
    print(f"Features: {path}")
    return 0


def _probe(config: AppConfig, args: argparse.Namespace) -> int:
    from mdd.evaluation.compare import comparison_table
    from mdd.evaluation.metrics import describe
    from mdd.models.clip_probe import fake_families, run_probe

    paths = StagePaths(config.paths.data_dir, args.dataset)
    if args.leave_one_family_out:
        plans = [(), *((family,) for family in fake_families(paths))]
    else:
        plans = [tuple(args.holdout_family or ())]
    run_dirs = []
    for holdout in plans:
        run_dir, results = run_probe(
            paths,
            args.model,
            holdout,
            config.paths.runs_dir,
            config.seed,
            PROJECT_ROOT,
            augmented=args.augmented,
        )
        unseen = results["by_seen"].get("unseen")
        print(
            f"held out {', '.join(holdout) or 'none':<18} test AUC "
            f"{describe(results['test'], 'auc')}"
            + (f"   unseen AUC {describe(unseen, 'auc')}" if unseen else "")
        )
        run_dirs.append(run_dir)
    if len(run_dirs) > 1:
        table = comparison_table(run_dirs)
        output = config.paths.runs_dir / f"lofo_{args.model}.md"
        output.write_text(table, encoding="utf-8")
        print(f"\n{table}\nTable saved to {output}")
    else:
        print(f"\nFull results: {run_dirs[0] / 'results.md'}")
    return 0


def _robustness(config: AppConfig, args: argparse.Namespace) -> int:
    from mdd.evaluation.robustness import run_robustness

    paths = StagePaths(config.paths.data_dir, args.dataset)
    table_path, _ = run_robustness(
        paths, args.probe_dirs, config.paths.runs_dir, config.seed, args.batch_size, args.workers
    )
    print(table_path.read_text(encoding="utf-8"))
    print(f"Saved to {table_path}")
    return 0


def _image_v2(config: AppConfig, args: argparse.Namespace) -> int:
    from mdd.models.multiview import extract_all, find_sources, train_detector

    load_registry().require_available("openfake")
    legacy = load_data_settings(DEFAULT_DATA_CONFIG).preprocess
    data_root = config.paths.data_dir
    sources = find_sources(
        args.openfake_dir, StagePaths(data_root, "tiny_genimage"), config.seed, args.limit
    )
    print("Sources: " + ", ".join(f"{s.name} ({s.role})" for s in sources))
    files = extract_all(sources, data_root, config.seed, args.limit, legacy, args.workers)
    run_dir, _ = train_detector(
        files, args.old_run, config.paths.runs_dir, config.seed, PROJECT_ROOT
    )
    print("\n" + (run_dir / "results.md").read_text(encoding="utf-8"))
    print(f"Run folder: {run_dir}")
    return 0


def _faces(config: AppConfig, args: argparse.Namespace) -> int:
    from mdd.data.ingest.faceforensics import prepare_faces

    load_registry().require_available(FACE_DATASET)
    paths = StagePaths(config.paths.data_dir, FACE_DATASET)
    report = prepare_faces(
        args.ff_dir, paths, config.seed, args.frames, args.train_fakes_per_method, args.workers
    )
    print(f"\nVideos used: {report['videos']}")
    print(f"Face images: {report['face_images']}")
    print(f"Undecodable videos: {len(report['undecodable'])} {report['undecodable'][:3]}")
    print(f"Videos with no face found: {len(report['no_face_found'])}")
    print(f"AUC from file properties only: {report['properties_only_auc']}")
    return 0


def _video_eval(config: AppConfig, args: argparse.Namespace) -> int:
    from mdd.data.ingest.faceforensics import UNSEEN_METHOD
    from mdd.evaluation.video import evaluate_videos

    for run_dir in args.run_dirs:
        evaluate_videos(run_dir, UNSEEN_METHOD, seed=config.seed)
        print((run_dir / "video_results.md").read_text(encoding="utf-8"))
    return 0


def _predict_video(args: argparse.Namespace) -> int:
    from mdd.inference.video import FaceScorer, predict_video

    scorer = FaceScorer(args.run)
    print(f"\nScore: 0 = real, 1 = fake. Threshold: {scorer.threshold:.3f}\n")
    for path in args.videos:
        item = predict_video(path, scorer)
        score = "  -  " if item.score is None else f"{item.score:.3f}"
        print(f"{score}  {item.verdict:<13} {path.name}  (faces: {item.faces})")
        if item.note:
            print(f"       {item.note}")
    return 0


def _predict(config: AppConfig, args: argparse.Namespace) -> int:
    from mdd.inference.image import predict_images

    predictions, threshold = predict_images(args.images, args.run, config.paths.data_dir)
    print(f"\nScore: 0 = real, 1 = AI-generated. Threshold: {threshold:.3f}\n")
    for item in predictions:
        score = "  -  " if item.score is None else f"{item.score:.3f}"
        print(f"{score}  {item.verdict:<13} {item.path.name}")
        for warning in item.warnings:
            print(f"       note: {warning}")
    return 0


def _compare(args: argparse.Namespace) -> int:
    from mdd.evaluation.compare import comparison_table

    table = comparison_table(args.run_dirs)
    print(table)
    if args.output:
        args.output.write_text(table, encoding="utf-8")
        print(f"Saved to {args.output}")
    return 0


def _evaluate(config: AppConfig, args: argparse.Namespace) -> int:
    from mdd.evaluation.evaluate import evaluate_run

    saved = json.loads((args.run_dir / "config.json").read_text(encoding="utf-8"))
    paths = StagePaths(config.paths.data_dir, saved["train"]["dataset"])
    return _print_results(evaluate_run(args.run_dir, paths, args.checkpoint), args.run_dir)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mdd", description="Multimodal deepfake detection")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="YAML config file")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="check that this machine can run the project")
    commands.add_parser("registry", help="list datasets, their access status and terms")

    ingest = commands.add_parser("ingest", help="build the manifest for a downloaded dataset")
    ingest.add_argument("dataset", choices=sorted(INGESTERS))
    ingest.add_argument(
        "--workers", type=int, default=DEFAULT_WORKERS, help="parallel processes (up to 4)"
    )
    ingest.add_argument(
        "--limit-per-shard",
        type=int,
        help="read only this many rows per shard, for a quick test run",
    )
    ingest.add_argument("--force", action="store_true", help="replace an existing manifest")

    stages = {
        "validate": "check the manifest and profile each generator",
        "dedup": "find exact and near-duplicate samples",
        "split": "build leakage-safe train, validation and test splits",
        "audit": "measure how well file properties alone predict the label",
        "materialise": "write training-ready image files and their index",
    }
    for name, help_text in stages.items():
        stage = commands.add_parser(name, help=help_text)
        stage.add_argument("dataset", choices=sorted(INGESTERS))
        stage.add_argument(
            "--data-config", type=Path, default=DEFAULT_DATA_CONFIG, help="data settings YAML"
        )
        if name in {"dedup", "materialise"}:
            stage.add_argument(
                "--workers", type=int, default=DEFAULT_WORKERS, help="parallel processes"
            )

    train = commands.add_parser("train", help="train a detector, then evaluate it")
    train.add_argument("train_config", type=Path, help="YAML file in configs/train/")
    train.add_argument("--data-config", type=Path, default=DEFAULT_DATA_CONFIG)
    train.add_argument("--epochs", type=int, help="override the number of epochs")
    train.add_argument("--max-train-samples", type=int, help="train on a subset, for testing")
    train.add_argument("--max-eval-samples", type=int, help="evaluate on a subset")
    train.add_argument("--wandb-mode", choices=["online", "offline", "disabled"])
    train.add_argument("--resume", type=Path, help="run folder to continue from last.pt")
    train.add_argument("--no-evaluate", action="store_true", help="skip test evaluation")
    train.add_argument("--seed", type=int, help="override the seed (adds _seedN to the name)")
    train.add_argument(
        "--holdout-family",
        action="append",
        help="remove this generator family from train and val; repeat for several",
    )

    features = commands.add_parser("features", help="extract frozen CLIP features once")
    features.add_argument("dataset", choices=FEATURE_DATASETS)
    features.add_argument("--model", default="clip_vitl14", choices=["clip_vitl14"])
    features.add_argument("--data-config", type=Path, default=DEFAULT_DATA_CONFIG)
    features.add_argument("--batch-size", type=int, default=64)
    features.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    features.add_argument(
        "--augment-train",
        action="store_true",
        help="embed one degraded copy of each training image, for the augmented probe",
    )

    probe = commands.add_parser("probe", help="fit a linear classifier on saved features")
    probe.add_argument("dataset", choices=FEATURE_DATASETS)
    probe.add_argument("--model", default="clip_vitl14", choices=["clip_vitl14"])
    probe.add_argument("--holdout-family", action="append")
    probe.add_argument(
        "--augmented",
        action="store_true",
        help="also train on degraded copies (needs 'mdd features --augment-train')",
    )
    probe.add_argument(
        "--leave-one-family-out",
        action="store_true",
        help="one run with nothing held out, then one run per held-out family",
    )

    robust = commands.add_parser("robustness", help="score probes on damaged test images")
    robust.add_argument("dataset", choices=sorted(INGESTERS))
    robust.add_argument("probe_dirs", type=Path, nargs="+", help="probe run folders")
    robust.add_argument("--batch-size", type=int, default=64)
    robust.add_argument("--workers", type=int, default=DEFAULT_WORKERS)

    v2 = commands.add_parser(
        "image-v2", help="train the multi-view image detector on OpenFake and Tiny GenImage"
    )
    v2.add_argument("--openfake-dir", type=Path, required=True)
    v2.add_argument("--old-run", type=Path, required=True, help="v1 probe run, to compare with")
    v2.add_argument("--limit", type=int, default=4000, help="most images to use per source file")
    v2.add_argument("--workers", type=int, default=3)

    faces = commands.add_parser("faces", help="crop faces from FaceForensics++ videos")
    faces.add_argument("--ff-dir", type=Path, required=True)
    faces.add_argument("--frames", type=int, default=8, help="frames per video")
    faces.add_argument("--train-fakes-per-method", type=int, default=360)
    faces.add_argument("--workers", type=int, default=DEFAULT_WORKERS)

    video_eval = commands.add_parser("video-eval", help="per-video results for face runs")
    video_eval.add_argument("run_dirs", type=Path, nargs="+")

    predict_video = commands.add_parser("predict-video", help="score your own videos")
    predict_video.add_argument("videos", type=Path, nargs="+")
    predict_video.add_argument("--run", type=Path, required=True)

    predict = commands.add_parser("predict", help="score your own image files")
    predict.add_argument("images", type=Path, nargs="+", help="image files or folders")
    predict.add_argument(
        "--run", type=Path, required=True, help="run folder with probe.npz or detector.npz"
    )

    compare = commands.add_parser("compare", help="per-generator table across runs")
    compare.add_argument("run_dirs", type=Path, nargs="+")
    compare.add_argument("--output", type=Path, help="also save the table to this file")

    evaluate = commands.add_parser("evaluate", help="score a finished run on val and test")
    evaluate.add_argument("run_dir", type=Path)
    evaluate.add_argument("--checkpoint", default="best", choices=["best", "last"])
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
        log_file = config.paths.runs_dir / "mdd.jsonl" if config.logging.json_file else None
        logger = setup_logging(config.logging.level, log_file)
        logger.info("command started", extra={"command": args.command, "seed": config.seed})
        if args.command == "registry":
            return _registry()
        if args.command == "ingest":
            return _ingest(config, args, logger)
        if args.command in {"validate", "dedup", "split", "audit", "materialise"}:
            return _run_stage(config, args)
        if args.command == "train":
            return _train(config, args)
        if args.command == "evaluate":
            return _evaluate(config, args)
        if args.command == "features":
            return _features(config, args)
        if args.command == "probe":
            return _probe(config, args)
        if args.command == "compare":
            return _compare(args)
        if args.command == "image-v2":
            return _image_v2(config, args)
        if args.command == "faces":
            return _faces(config, args)
        if args.command == "video-eval":
            return _video_eval(config, args)
        if args.command == "predict-video":
            return _predict_video(args)
        if args.command == "predict":
            return _predict(config, args)
        if args.command == "robustness":
            return _robustness(config, args)
        return _doctor(config)
    except MDDError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
