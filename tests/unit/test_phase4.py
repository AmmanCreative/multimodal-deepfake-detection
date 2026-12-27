"""Held-out families, the CLIP probe and the comparison table, on tiny data."""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from mdd.data.pipeline import StageError, StagePaths  # noqa: E402
from mdd.evaluation.compare import comparison_table  # noqa: E402
from mdd.models import clip_probe  # noqa: E402
from mdd.training.run import train_run  # noqa: E402
from tests.unit.test_training import CONFIG, SETTINGS, prepared  # noqa: E402, F401


def tiny_clip(_: str) -> torch.nn.Module:
    config = transformers.CLIPVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        image_size=32,
        patch_size=8,
        projection_dim=16,
    )
    return transformers.CLIPVisionModelWithProjection(config)


def test_holdout_family_is_removed_from_training_only(
    prepared: StagePaths,  # noqa: F811
    tmp_path: Path,
) -> None:
    from mdd.evaluation.evaluate import evaluate_run

    config = CONFIG.model_copy(
        update={
            "data": CONFIG.data.model_copy(update={"holdout_families": ("gan",)}),
            "optimisation": CONFIG.optimisation.model_copy(update={"epochs": 1}),
        }
    )
    run_dir = train_run(config, SETTINGS, prepared, tmp_path / "runs", 0, tmp_path)
    import json

    samples = json.loads((run_dir / "metadata.json").read_text())["data"]["samples"]
    assert samples["train"] < 48 * 0.85  # BigGAN fakes left out of train
    results = evaluate_run(run_dir, prepared)
    assert results["per_generator"]["ADM"]["seen"] is True
    assert "BigGAN" not in results["per_generator"]  # no BigGAN in the tiny test split
    assert set(results["by_seen"]) == {"seen"}


def test_unknown_family_is_refused(prepared: StagePaths, tmp_path: Path) -> None:  # noqa: F811
    config = CONFIG.model_copy(
        update={"data": CONFIG.data.model_copy(update={"holdout_families": ("made_up",)})}
    )
    with pytest.raises(StageError, match="Unknown generator families"):
        train_run(config, SETTINGS, prepared, tmp_path / "runs", 0, tmp_path)


def test_probe_with_and_without_holdout(prepared: StagePaths, tmp_path: Path) -> None:  # noqa: F811
    path = clip_probe.extract_features(
        prepared,
        "clip_vitl14",
        SETTINGS.preprocess,
        0,
        batch_size=8,
        num_workers=0,
        loader_fn=tiny_clip,
    )
    ids, embeddings, meta = clip_probe.load_features(path)
    assert embeddings.shape == (len(ids), 16) and meta["seed"] == 0

    runs = tmp_path / "runs"
    full_dir, full = clip_probe.run_probe(prepared, "clip_vitl14", (), runs, 0, tmp_path, 20)
    held_dir, held = clip_probe.run_probe(
        prepared, "clip_vitl14", ("pixel_diffusion",), runs, 0, tmp_path, 20
    )
    assert full["per_generator"]["ADM"]["seen"] is True
    assert held["per_generator"]["ADM"]["seen"] is False  # ADM is pixel diffusion
    assert set(held["by_seen"]) == {"unseen"}
    assert (held_dir / "results.md").read_text().count("**no**") == 1

    table = comparison_table([full_dir, held_dir])
    assert "0." in table and "*" in table.splitlines()[3]


def test_saved_probe_reproduces_scores_and_robustness_runs(
    prepared: StagePaths,  # noqa: F811
    tmp_path: Path,
) -> None:
    import json

    import numpy as np

    from mdd.evaluation.robustness import run_robustness
    from mdd.preprocessing.perturb import Level

    for augment in (False, True):
        clip_probe.extract_features(
            prepared,
            "clip_vitl14",
            SETTINGS.preprocess,
            0,
            batch_size=8,
            num_workers=0,
            loader_fn=tiny_clip,
            augment_train=augment,
        )
    runs = tmp_path / "runs"
    plain_dir, _ = clip_probe.run_probe(prepared, "clip_vitl14", (), runs, 0, tmp_path, 20)
    aug_dir, aug = clip_probe.run_probe(
        prepared, "clip_vitl14", (), runs, 0, tmp_path, 20, augmented=True
    )
    assert aug["augmented"] is True and "_aug" in aug_dir.name

    # The saved weights give exactly the scores the run reported.
    ids, embeddings, _ = clip_probe.load_features(clip_probe.features_path(prepared, "clip_vitl14"))
    probe = clip_probe.LinearProbe(plain_dir / "probe.npz")
    predictions = json.loads((plain_dir / "results.json").read_text())
    from mdd.utils.io import read_parquet_rows

    predictions_rows = read_parquet_rows(plain_dir / "predictions.parquet")
    saved = [r for r in predictions_rows if r["split"] == "test"]
    recomputed = probe.score(embeddings[[ids[r["sample_id"]] for r in saved]])
    assert np.allclose(recomputed, [r["score"] for r in saved], atol=1e-6)
    assert probe.threshold == predictions["threshold"]["value"]

    table, report = run_robustness(
        prepared,
        [plain_dir, aug_dir],
        tmp_path / "out",
        0,
        batch_size=8,
        num_workers=0,
        loader_fn=tiny_clip,
        levels=(Level("jpeg", 50), Level("noise", 10)),
    )
    assert set(report["results"]) == {"clean", "jpeg_50", "noise_10"}
    assert set(report["results"]["clean"]) == {plain_dir.name, aug_dir.name}
    assert "| jpeg_50 |" in table.read_text()
    # A second run reuses the cached damaged-image features.
    cached = list((prepared.data_root / "processed" / "features" / "robustness").glob("*.npz"))
    assert len(cached) == 2


def test_probe_needs_features(prepared: StagePaths, tmp_path: Path) -> None:  # noqa: F811
    with pytest.raises(StageError, match="mdd features"):
        clip_probe.run_probe(prepared, "clip_vitl14", (), tmp_path, 0, tmp_path)
