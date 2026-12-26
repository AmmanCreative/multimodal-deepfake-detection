# Data pipeline

```text
ingest -> validate -> dedup -> split -> audit
                                     \-> materialise -> (training)
```

Each stage is a `mdd` command and a DVC stage. `make data` (or `dvc repro`) runs
only the stages whose inputs, code or settings changed. Settings live in
`configs/data.yaml`; the seed lives in `configs/base.yaml`.

| Stage | Command | Writes to `data/processed/` | Fails when |
|---|---|---|---|
| Ingest | `mdd ingest tiny_genimage` | `manifests/` | Files missing or revision not pinned |
| Validate | `mdd validate tiny_genimage` | `validation/` (JSON and Markdown) | A record breaks the manifest rules |
| Deduplicate | `mdd dedup tiny_genimage` | `dedup/` | |
| Split | `mdd split tiny_genimage` | `splits/` | The leakage check finds a problem |
| Audit | `mdd audit tiny_genimage` | `audit/` | |
| Materialise | `mdd materialise tiny_genimage` | `index/`, plus image files in `data/interim/` | |

## Validation

Re-checks every record against the manifest rules, counts samples per split,
label and generator, and profiles each generator's files. It also flags
**shortcuts**: file properties (format, colour mode, size, shape) whose common
values almost always belong to one label. Shortcuts are warnings, not errors,
because they are a property of the dataset that later stages must handle.

## Deduplication

- **Exact copies:** identical SHA-256 of the file bytes.
- **Near copies:** 64-bit perceptual hashes (pHash) that differ in at most
  `dedup.phash_max_distance` bits. This catches re-compressed and resized copies.

Linked samples form a **duplicate group**. A chain A-B, B-C puts all three in one
group even if A and C are not close, so a loose threshold can create very large
groups; the report lists the largest ones and warns above `warn_group_size`.

## Splits

Rules, applied in order:

1. Files that do not decode are excluded.
2. Groups containing both real and fake samples are excluded (ambiguous label).
3. The published validation split becomes the frozen **test** set. Training
   samples that duplicate a test sample are excluded.
4. Exact copies keep one member.
5. The published training split is divided into **train** and **val** by whole
   groups, balanced per label and generator, ordered by a seeded hash.

An independent check then confirms that no duplicate group and no identical
file appears in more than one split. If it fails, no split file is written.

## Shortcut audit

A gradient-boosted classifier is trained on file properties only (never pixels):

- **Raw files:** format, colour mode, width, height, aspect ratio, file size,
  bytes per pixel and JPEG quality, as stored in the dataset.
- **After preprocessing:** file size and JPEG quality of each image after the
  shared preprocessing (RGB, 224x224 crop, JPEG at a random quality).
- **After preprocessing, aligned:** the same, but each fake first gets one JPEG
  pass at a quality drawn from the real training images, so both labels are
  compressed twice. Training uses this version when `align_fake_compression`
  is true.

- **After preprocessing, aligned and resized:** one extra result for each value
  in `audit.resize_candidates`, with every image scaled so its shorter side has
  that many pixels before the crop.

Every preprocessing result includes **per-generator file-size separability**:
how well file size alone separates real images from each generator's fakes.

### Why resizing is tested

Cropping without resizing keeps each image's native zoom level. A 224-pixel
crop covers about 5% of a 1024-pixel Midjourney image, about 77% of a 256-pixel
ADM or GLIDE image, and about 27% of a typical 500x375 real photo. The amount of
detail in a crop, and so its file size, then depends on the generator's output
size rather than on generation traces. Resizing to a common shorter side gives
every crop a similar field of view, but its filtering also blurs fine traces,
and each generator is scaled by a different factor. Neither choice is free,
which is why both are trained and compared (ablations A and B).

AUC near 0.5 means file properties reveal nothing; near 1.0 means the label can
be read from the file alone. The second number is the baseline every image
model must beat. It does not measure pixel-level traces such as double JPEG
compression or BigGAN's upscaling, which Phase 4 tests with ablations.

## DVC set-up (once per machine)

```bash
uv run dvc init
uv run dvc config core.analytics false
uv run dvc config cache.type hardlink,symlink   # avoids a second copy of the data
uv run dvc remote add --local -d dstore /mnt/d/dvc-store/mdd
uv run dvc add data/raw/tiny_genimage           # hashes 7.8 GB once
git add .dvc .dvcignore data/raw/.gitignore data/raw/tiny_genimage.dvc
git commit -m "chore: track Tiny GenImage with DVC"
```

The remote is set with `--local` because its path is specific to this machine;
it is stored in the untracked `.dvc/config.local`. After `make data`, run
`uv run dvc push` to back up the data and outputs to D:, then commit `dvc.lock`.

With hardlinks, files under `data/raw/tiny_genimage` become read-only. That is
intended: raw data must never be edited.
