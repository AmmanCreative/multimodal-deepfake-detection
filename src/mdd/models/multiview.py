"""Image detector v2: frozen CLIP over several views, trained on newer generators.

Embeddings are computed once per source file and cached, so adding another
OpenFake file later only costs the time for that file. Test sources are never
used to choose the views, the regularisation or any threshold.
"""

import hashlib
import json
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from numpy.typing import NDArray
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from mdd.data.hashing import near_duplicate_pairs, phash
from mdd.data.media import inspect_image
from mdd.data.pipeline import StageError, StagePaths
from mdd.data.settings import PreprocessSettings
from mdd.evaluation.metrics import auc, bootstrap, choose_threshold, describe
from mdd.evaluation.shortcuts import run_audit
from mdd.models.clip_probe import (
    ALPHA_GRID,
    CLIP_MEAN,
    CLIP_MODELS,
    CLIP_STD,
    LinearProbe,
    Loader,
    _fit,
    load_clip_vision,
    load_encoder,
)
from mdd.preprocessing.image import preprocess, sample_rng
from mdd.preprocessing.perturb import random_degradation
from mdd.preprocessing.views import CROPS, VIEW_SIZE, VIEWS, make_views, sharpness, standardise
from mdd.training.run import load_index, new_run_dir
from mdd.utils.env import git_state
from mdd.utils.io import write_json, write_text

logger = logging.getLogger(__name__)

MODEL_KEY = "clip_vitl14"
VERSION = 1  # increase when the views change, so old caches are not reused
MODES = ("crops", "whole", "both")
# OpenFake folder -> how we use it.
OPENFAKE_ROLES = {
    "core/validation": "train",
    "core/train": "train",
    "core/test": "openfake_test",
    "reddit/test": "reddit_test",
}
# Extra training fakes from OpenFake's Civitai supplement: only these recent
# generators, which the main files hardly contain. It has no real photos.
SUPPLEMENT_GLOB = "supplement/civitai/*/*.parquet"
RECENT_GENERATORS = ("chatgpt", "nano banana", "grok", "seedream")
MAX_NSFW_SCORE = 0.5
PROPERTY_FEATURES = ["shorter_side", "aspect_ratio", "is_jpeg"]
Array = NDArray[Any]


@dataclass(frozen=True)
class Source:
    """One file of images, or one split of the materialised Tiny GenImage."""

    name: str
    role: str
    shard: Path | None = None
    rows: tuple[tuple[str, str, str, str], ...] = ()  # id, path, label, generator
    only: tuple[str, ...] = ()  # keep only generators whose name contains one of these


def find_sources(openfake_dir: Path, paths: StagePaths, seed: int, limit: int) -> list[Source]:
    sources = []
    for folder, role in OPENFAKE_ROLES.items():
        parent, prefix = folder.split("/")
        for shard in sorted((openfake_dir / parent).glob(f"{prefix}-*.parquet")):
            sources.append(Source(f"openfake.{parent}-{shard.stem}", role, shard=shard))
    for shard in sorted(openfake_dir.glob(SUPPLEMENT_GLOB)):
        sources.append(
            Source(f"openfake.{shard.stem}", "train", shard=shard, only=RECENT_GENERATORS)
        )
    roles = {s.role for s in sources}
    missing = {"train", "openfake_test"} - roles
    if missing:
        raise StageError(f"No OpenFake files for {sorted(missing)} under {openfake_dir}")

    index = load_index(paths)
    rng = np.random.default_rng(seed)
    for split, role in (("train", "train"), ("test", "tiny_test")):
        rows = index[split]
        picked = sorted(rng.permutation(len(rows))[:limit].tolist())
        sources.append(
            Source(
                f"tiny.{split}",
                role,
                rows=tuple(
                    (
                        rows[i]["sample_id"],
                        str(paths.data_root / rows[i]["path"]),
                        rows[i]["label"],
                        rows[i]["generator"],
                    )
                    for i in picked
                ),
            )
        )
    return sources


def _wanted(item: dict[str, Any], only: tuple[str, ...]) -> bool:
    if not only:
        return True
    name = str(item["model"]).lower()
    return any(part in name for part in only) and (item.get("nsfw_score") or 0) < MAX_NSFW_SCORE


def _iter_shard(
    shard: Path, worker: int, workers: int, only: tuple[str, ...] = ()
) -> Iterator[tuple[str, bytes, str, str]]:
    """Rows of one OpenFake file. Workers share row groups, or rows if there are few."""
    parquet = pq.ParquetFile(shard, pre_buffer=False, buffer_size=1 << 20)
    columns = ["image", "label", "model"]
    if only and "nsfw_score" in parquet.schema_arrow.names:
        columns.append("nsfw_score")
    groups = parquet.num_row_groups
    by_group = groups >= workers
    offset = 0
    for group in range(groups):
        count = parquet.metadata.row_group(group).num_rows
        if not by_group or group % workers == worker:
            row = offset
            for batch in parquet.iter_batches(batch_size=16, row_groups=[group], columns=columns):
                for item in batch.to_pylist():
                    if (by_group or row % workers == worker) and _wanted(item, only):
                        image = item["image"]
                        data = image["bytes"] if isinstance(image, dict) else image
                        yield f"{shard.stem}/{row}", data, item["label"], item["model"]
                    row += 1
        offset += count


class ViewDataset(IterableDataset):  # type: ignore[misc]
    """Yields all views of each readable image, plus its metadata."""

    def __init__(self, source: Source, limit: int, seed: int, legacy: PreprocessSettings) -> None:
        self.source, self.limit, self.seed, self.legacy = source, limit, seed, legacy

    def _items(self, worker: int, workers: int) -> Iterator[tuple[str, bytes, str, str]]:
        if self.source.shard is not None:
            yield from _iter_shard(self.source.shard, worker, workers, self.source.only)
            return
        for sample_id, path, label, generator in self.source.rows[worker::workers]:
            yield sample_id, Path(path).read_bytes(), label, generator

    def __iter__(self) -> Iterator[tuple[torch.Tensor, dict[str, Any]]]:
        info = get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        quota = self.limit // workers + (worker < self.limit % workers)
        done = 0
        for sample_id, data, label, generator in self._items(worker, workers):
            if done >= quota:
                return
            checked = inspect_image(data) if data else None
            if checked is None or not checked.ok or label not in {"real", "fake"}:
                continue
            views, meta = build_views(data, self.seed, self.source.role == "train", self.legacy)
            meta |= {
                "id": sample_id,
                "fake": label == "fake",
                "generator": generator if label == "fake" else f"real:{generator}",
                "width": checked.width,
                "height": checked.height,
                "is_jpeg": checked.format == "JPEG",
            }
            done += 1
            yield torch.from_numpy(views), meta


def build_views(
    data: bytes, seed: int, train: bool, legacy: PreprocessSettings
) -> tuple[Array, dict[str, Any]]:
    """Clean views, then degraded views (train) or the v1 centre crop (test)."""
    content = hashlib.sha256(data).hexdigest()
    image = standardise(data, seed, content)
    views = [make_views(image)]
    if train:
        damaged = random_degradation(seed)(data, content)
        views.append(make_views(standardise(damaged, seed, content)))
    else:
        old = preprocess(data, legacy, sample_rng(seed, content), train=False).image
        old = old.resize((VIEW_SIZE, VIEW_SIZE)) if old.size != (VIEW_SIZE, VIEW_SIZE) else old
        views.append(np.asarray(old, dtype=np.uint8)[None])
    return np.concatenate(views), {"sharpness": sharpness(image), "phash": phash(image)}


def _collate(
    items: list[tuple[torch.Tensor, dict[str, Any]]],
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    return torch.stack([v for v, _ in items]), [m for _, m in items]


def embed_views(model: nn.Module, views: torch.Tensor) -> Array:
    """(images, views, H, W, 3) uint8 -> (images, views, dim) L2-normalised."""
    device = next(model.parameters()).device
    count, per_image = views.shape[:2]
    x = views.flatten(0, 1).to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255
    mean = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)
    with (
        torch.no_grad(),
        torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"),
    ):
        out = model(pixel_values=(x - mean) / std).image_embeds.float()
    out = nn.functional.normalize(out, dim=1)
    result: Array = out.view(count, per_image, -1).cpu().numpy()
    return result


def combine(views: Array) -> Array:
    """(n, 6, dim) -> (n, 2, dim): the averaged crops, and the whole image."""
    crops = views[:, :CROPS].mean(axis=1)
    crops /= np.linalg.norm(crops, axis=1, keepdims=True)
    return np.stack([crops, views[:, CROPS]], axis=1)


def select(features: Array, mode: str) -> Array:
    if mode == "crops":
        return features[:, 0]
    if mode == "whole":
        return features[:, 1]
    return features.reshape(len(features), -1)


def cache_path(data_root: Path, source: Source, limit: int, seed: int) -> Path:
    name = f"{source.name}.v{VERSION}.n{limit}.s{seed}.npz"
    return data_root / "processed" / "multiview" / name


def extract(
    source: Source,
    path: Path,
    model: nn.Module,
    seed: int,
    limit: int,
    legacy: PreprocessSettings,
    workers: int,
    batch_images: int = 8,
) -> int:
    dataset = ViewDataset(source, limit, seed, legacy)
    loader = DataLoader(dataset, batch_size=batch_images, num_workers=workers, collate_fn=_collate)
    clean, extra, metas = [], [], []
    for views, meta in loader:
        output = embed_views(model, views)
        clean.append(combine(output[:, :VIEWS]))
        rest = output[:, VIEWS:]
        extra.append(combine(rest) if source.role == "train" else rest[:, 0])
        metas += meta
        if len(metas) % 400 < batch_images:
            logger.info("%s: %d images", source.name, len(metas))
    if not metas:
        raise StageError(f"No usable images in {source.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez(
        temporary,
        clean=np.concatenate(clean).astype(np.float16),
        extra=np.concatenate(extra).astype(np.float16),
        role=np.array(source.role),
        phash=np.array([m["phash"] for m in metas], dtype=np.uint64),
        **{  # type: ignore[arg-type]
            key: np.array([m[key] for m in metas])
            for key in ("id", "fake", "generator", "width", "height", "is_jpeg", "sharpness")
        },
    )
    temporary.replace(path)
    return len(metas)


def extract_all(
    sources: list[Source],
    data_root: Path,
    seed: int,
    limit: int,
    legacy: PreprocessSettings,
    workers: int = 3,
    loader_fn: Loader = load_clip_vision,
) -> list[Path]:
    """Embed every source that is not cached yet."""
    model: nn.Module | None = None
    outputs = []
    for source in sources:
        path = cache_path(data_root, source, limit, seed)
        outputs.append(path)
        if path.exists():
            logger.info("%s: already done", source.name)
            continue
        if model is None:
            model = load_encoder(MODEL_KEY, loader_fn)
        count = extract(source, path, model, seed, limit, legacy, workers)
        logger.info("%s: finished, %d images", source.name, count)
    return outputs


def _load(files: list[Path]) -> dict[str, dict[str, Array]]:
    """Cached arrays, joined per role."""
    parts: dict[str, list[dict[str, Array]]] = {}
    for file in files:
        with np.load(file) as data:
            arrays = {k: data[k] for k in data.files if k != "role"}
            parts.setdefault(str(data["role"]), []).append(arrays)
    return {
        role: {k: np.concatenate([p[k] for p in group]) for k in group[0]}
        for role, group in parts.items()
    }


def _in_validation(sample_id: str, seed: int, fraction: float = 0.15) -> bool:
    digest = hashlib.sha256(f"mv:{seed}:{sample_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < fraction


def drop_near_copies(keep: Array, others: Array, max_distance: int = 4) -> NDArray[np.bool_]:
    """Mask of ``keep`` rows whose image is not a near-copy of any in ``others``."""
    pairs = near_duplicate_pairs(np.concatenate([keep, others]), max_distance)
    mask = np.ones(len(keep), dtype=bool)
    for a, b in pairs:
        if a < len(keep) <= b:
            mask[a] = False
    return mask


def _properties(d: dict[str, Array]) -> Array:
    short = np.minimum(d["width"], d["height"])
    ratio = np.maximum(d["width"], d["height"]) / short
    return np.stack([short, ratio, d["is_jpeg"]], axis=1).astype(np.float64)


class MultiViewDetector:
    """The saved v2 detector, as used for new files."""

    def __init__(self, path: Path) -> None:
        with np.load(path) as data:
            self.coef = data["coef"]
            self.intercept = float(data["intercept"])
            self.threshold = float(data["threshold"])
            self.min_sharpness = float(data["min_sharpness"])
            self.mode = str(data["mode"])
            self.seed = int(data["seed"])

    def score(self, features: Array) -> NDArray[np.float64]:
        logits = select(features, self.mode).astype(np.float64) @ self.coef + self.intercept
        scores: NDArray[np.float64] = 1 / (1 + np.exp(-logits))
        return scores


def train_detector(
    files: list[Path],
    old_probe: Path,
    runs_dir: Path,
    seed: int,
    project_root: Path,
    resamples: int = 1000,
) -> tuple[Path, dict[str, Any]]:
    data = _load(files)
    tests = {role: d for role, d in data.items() if role != "train"}
    pool = data["train"]
    is_val = np.array([_in_validation(str(i), seed) for i in pool["id"]])
    test_hashes = np.concatenate([d["phash"] for d in tests.values()])
    clear_of_test = drop_near_copies(pool["phash"], test_hashes)
    val = is_val & clear_of_test
    train = ~is_val & clear_of_test
    train[train] = drop_near_copies(pool["phash"][train], pool["phash"][val])
    removed = int(len(train) - train.sum() - val.sum())
    y = pool["fake"].astype(np.int_)
    logger.info("train %d, val %d, near-copies removed %d", train.sum(), val.sum(), removed)

    def both(mask: NDArray[np.bool_], mode: str) -> tuple[Array, Array]:
        """Clean and degraded versions of the same images."""
        x = np.vstack([select(pool["clean"][mask], mode), select(pool["extra"][mask], mode)])
        return x.astype(np.float32), np.concatenate([y[mask], y[mask]])

    search: dict[str, float] = {}
    best: tuple[float, str, float] = (-1.0, MODES[0], ALPHA_GRID[0])
    for mode in MODES:
        x_train, y_train = both(train, mode)
        x_val, y_val = both(val, mode)
        for alpha in ALPHA_GRID:
            candidate = _fit(x_train, y_train, alpha, seed)
            value = float(roc_auc_score(y_val, candidate.predict_proba(x_val)[:, 1]))
            search[f"{mode}/{alpha}"] = round(value, 4)
            if value > best[0]:
                best = (value, mode, alpha)
        logger.info("%s: best val AUC %.4f", mode, max(v for k, v in search.items() if mode in k))
    _, mode, alpha = best
    x_train, y_train = both(train, mode)
    x_val, y_val = both(val, mode)
    model = _fit(x_train, y_train, alpha, seed)
    threshold = choose_threshold(y_val, model.predict_proba(x_val)[:, 1]).value
    # The blurriest 1% of validation photos set the limit for "inconclusive".
    min_sharpness = float(np.percentile(pool["sharpness"][val], 1))

    run_dir = new_run_dir(runs_dir, "image_v2")
    np.savez(
        run_dir / "detector.npz",
        coef=model.coef_[0].astype(np.float64),
        intercept=np.array(model.intercept_[0], dtype=np.float64),
        threshold=np.array(threshold),
        min_sharpness=np.array(min_sharpness),
        mode=np.array(mode),
        seed=np.array(seed),
    )
    detector = MultiViewDetector(run_dir / "detector.npz")
    old = LinearProbe(old_probe / "probe.npz")

    properties = run_audit(
        (_properties(pool)[train], y[train]),
        {role: (_properties(d), d["fake"].astype(np.int_)) for role, d in tests.items()},
        PROPERTY_FEATURES,
        seed,
    )
    results: dict[str, Any] = {
        "run": run_dir.name,
        "old_run": old_probe.name,
        "feature_model": CLIP_MODELS[MODEL_KEY],
        "mode": mode,
        "alpha": alpha,
        "threshold": threshold,
        "min_sharpness": min_sharpness,
        "seed": seed,
        "samples": {
            "train": int(train.sum()),
            "val": int(val.sum()),
            "near_copies_removed": removed,
            **{role: len(d["id"]) for role, d in tests.items()},
        },
        "val_auc": best[0],
        "search": search,
        "train_generators": sorted(set(pool["generator"][train & (y == 1)].tolist())),
        "tests": {},
    }
    seen = set(results["train_generators"])
    for role, d in tests.items():
        labels = d["fake"].astype(np.int_)
        new_scores = detector.score(d["clean"].astype(np.float32))
        old_scores = old.score(d["extra"].astype(np.float32))
        generators = {}
        real = labels == 0
        for generator in sorted(set(d["generator"][~real].tolist())):
            chosen = real | (d["generator"] == generator)
            fakes = int(chosen.sum() - real.sum())
            if fakes < 30:
                continue
            generators[generator] = {
                "fakes": fakes,
                "in_training": generator in seen,
                "old_auc": round(auc(labels[chosen], old_scores[chosen]), 4),
                "new_auc": round(auc(labels[chosen], new_scores[chosen]), 4),
            }
        results["tests"][role] = {
            "old": bootstrap(labels, old_scores, old.threshold, resamples, seed=seed),
            "new": bootstrap(labels, new_scores, threshold, resamples, seed=seed),
            "properties_only_auc": properties[role]["auc"],
            "inconclusive_share": round(float((d["sharpness"] < min_sharpness).mean()), 4),
            "generators": generators,
        }
    # Recent generators are checked on validation images, which training never saw,
    # but which did help to choose the settings. This is weaker evidence than a test.
    x_clean = pool["clean"][val].astype(np.float32)
    val_scores, val_names = detector.score(x_clean), pool["generator"][val]
    val_real = y[val] == 0
    recent = {}
    for name in sorted(set(val_names[~val_real].tolist())):
        mine = val_names == name
        text = name.lower().replace("-", " ")
        if mine.sum() >= 10 and any(p in text for p in (*RECENT_GENERATORS, "gpt image")):
            recent[name] = {
                "images": int(mine.sum()),
                "detected": round(float((val_scores[mine] >= threshold).mean()), 3),
            }
    results["validation_recent_generators"] = recent
    results["validation_real_called_fake"] = round(
        float((val_scores[val_real] >= threshold).mean()), 3
    )
    write_json(results, run_dir / "results.json")
    write_json({"git": git_state(project_root)}, run_dir / "metadata.json")
    write_text(to_markdown(results), run_dir / "results.md")
    return run_dir, results


def to_markdown(results: dict[str, Any]) -> str:
    lines = [
        f"# Results: {results['run']}",
        "",
        f"Views: {results['mode']}, alpha {results['alpha']}, threshold "
        f"{results['threshold']:.4f}; all chosen on validation.  ",
        f"Samples: {json.dumps(results['samples'])}  ",
        "'Old' is the v1 centre-crop probe scored on the same test images. 95% bootstrap",
        "intervals in brackets. Every image is scored here, including any that",
        "'mdd predict' would call inconclusive.",
        "",
        "| Test | Model | AUC | Accuracy | Recall on fakes | Real called fake |",
        "|---|---|---|---|---|---|",
    ]
    for role, test in results["tests"].items():
        for name in ("old", "new"):
            r = test[name]
            cells = [describe(r, m) for m in ("auc", "accuracy", "recall", "false_positive_rate")]
            lines.append(f"| {role} | {name} | " + " | ".join(cells) + " |")
    lines += ["", "| Test | AUC from size and format only | Too blurry |", "|---|---|---|"]
    for role, test in results["tests"].items():
        lines.append(
            f"| {role} | {test['properties_only_auc']} | {test['inconclusive_share']:.1%} |"
        )
    if results["validation_recent_generators"]:
        lines += ["", "## Recent generators, on validation images (weaker evidence)", ""]
        lines += ["| Generator | Images | Detected |", "|---|---|---|"]
        for name, r in results["validation_recent_generators"].items():
            lines.append(f"| {name} | {r['images']} | {r['detected']:.1%} |")
        lines += ["", f"Real called fake: {results['validation_real_called_fake']:.1%}"]
    for role, test in results["tests"].items():
        lines += ["", f"## {role}: AUC per generator", ""]
        lines += ["| Generator | Fakes | In training | Old | New |", "|---|---|---|---|---|"]
        for generator, g in test["generators"].items():
            known = "yes" if g["in_training"] else "**no**"
            lines.append(
                f"| {generator} | {g['fakes']} | {known} "
                f"| {g['old_auc']:.4f} | {g['new_auc']:.4f} |"
            )
    return "\n".join(lines) + "\n"


def score_files(
    files: list[bytes], detector: MultiViewDetector, loader_fn: Loader = load_clip_vision
) -> list[tuple[float, bool]]:
    """(score, too blurry) for each readable image."""
    model = load_encoder(MODEL_KEY, loader_fn)
    results = []
    for data in files:
        image = standardise(data, detector.seed, hashlib.sha256(data).hexdigest())
        views = torch.from_numpy(make_views(image)[None])
        score = float(detector.score(combine(embed_views(model, views)))[0])
        results.append((score, sharpness(image) < detector.min_sharpness))
    return results
