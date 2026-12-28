# Training and evaluation

## Before training

```bash
make data            # runs every data stage, including 'materialise'
git status           # commit first: each run records the exact commit
```

`materialise` writes every non-excluded image to its own file under
`data/interim/tiny_genimage/images/`, because training reads samples in random
order and that is slow from Parquet shards. With `align_fake_compression: true`,
each fake is stored after one JPEG pass at a quality drawn from the real
training images, so both labels have been compressed before the shared
preprocessing. This is a fixed property of each sample, the same in every split
and epoch; it defines the "aligned" benchmark and never shows the label to the
model.

## Commands

```bash
# Quick check that everything runs (a few minutes)
uv run mdd train configs/train/image_resnet50.yaml \
  --epochs 1 --max-train-samples 2000 --max-eval-samples 1000 --wandb-mode disabled

# Full run, tracked in Weights & Biases
uv run mdd train configs/train/image_resnet50.yaml

# Continue an interrupted run from its last checkpoint
uv run mdd train configs/train/image_resnet50.yaml --resume runs/<run folder>

# Score a finished run again
uv run mdd evaluate runs/<run folder>
```

`WANDB_API_KEY` is read from `.env`. Online tracking stops with a clear error if
the key is missing; `--wandb-mode offline` logs locally to sync later.

## Ablations A and B

| Config | Preprocessing | Question it answers |
|---|---|---|
| `image_resnet50.yaml` (A) | Crop at native resolution | How well does a detector do with each generator's native zoom level? |
| `image_resnet50_resize256.yaml` (B) | Shorter side to 256, then crop | Does performance hold once the zoom-level difference is removed? |

A training config can override `resize_shorter_side`, `crop_size` and the JPEG
quality range in a `preprocess:` section, on top of `configs/data.yaml`. The
values used are saved in the run's `config.json`. Fake-compression alignment
cannot be overridden per run, because it is fixed when images are
materialised. Compare A and B per generator: if A is much better than B on the
generators whose file size stands out in the audit, A was probably using the
zoom-level shortcut.

## Unseen generators (Phase 4)

A detector that only works on generators it was trained on is of little use, so
whole **generator families** are held out of train and validation. Test still
contains them, and results mark each generator as seen or not seen.

| Family | Generators |
|---|---|
| `pixel_diffusion` | ADM, GLIDE |
| `latent_diffusion` | SD15, Wukong |
| `vq_diffusion` | VQDM |
| `gan` | BigGAN |
| `proprietary` | Midjourney |

```bash
# Fine-tuned ResNet-50 with one family held out (about 10 minutes each)
uv run mdd train configs/train/image_resnet50.yaml --holdout-family latent_diffusion

# Frozen CLIP ViT-L/14: extract features once, then every hold-out in seconds
uv run mdd features tiny_genimage
uv run mdd probe tiny_genimage --leave-one-family-out

# Repeat a run with another seed
uv run mdd train configs/train/image_resnet50.yaml --seed 1

# One table across runs, held-out generators marked *
uv run mdd compare runs/<run A> runs/<run B> --output docs/results_table.md
```

The probe tries five regularisation strengths and keeps the one with the best
validation AUC; with a family held out, validation contains only seen
generators, so nothing about the unseen family leaks into that choice.

## Robustness: damaged test images

```bash
uv run mdd features tiny_genimage --augment-train      # degraded copies of train images
uv run mdd probe tiny_genimage --augmented             # probe trained on clean + degraded
uv run mdd robustness tiny_genimage runs/<clean probe> runs/<augmented probe>
```

Every test image is damaged at each level below, before the normal
preprocessing. Embeddings of the damaged images are cached per level, so later
runs and extra probes are fast.

| Kind | Levels | Used in training augmentation? |
|---|---|---|
| JPEG | quality 90, 70, 50, 30 | Yes (random quality 30-95) |
| Resize | scale 0.75, 0.5, 0.25 | Yes (random scale 0.25-1) |
| Blur | Gaussian sigma 1, 2, 3 | Yes (random sigma 0.5-3) |
| Noise | std 5, 10, 20 | **No**: tests damage the model never saw |
| Social | scale 0.5, then JPEG 60 | Its parts, not the combination |

Augmentation applies each kind with probability 0.5, fixed per image, as one
extra degraded copy of each training image. Validation and test stay clean for
choosing alpha and the threshold. Recall and false-positive rate under damage
use the threshold frozen on clean validation, as a deployed detector would.

Each probe run saves its classifier as `probe.npz` (weights, intercept,
threshold), plain numbers with no pickle, for the API to load.

## Image detector v2: several views, newer generators

Version 1 did well on its own benchmark but failed on a first try with phone
photos and ChatGPT images (3 of 6 correct). It had seen only ImageNet photos and
older generators, and it looked only at the centre 224x224 pixels.

```bash
uv run mdd image-v2 --openfake-dir /mnt/d/datasets/openfake --old-run runs/<v1 probe>
```

Version 2 keeps CLIP frozen and changes three things:

- **Data:** OpenFake (newer generators; LAION and Pexels photos) plus part of
  Tiny GenImage. Each training image also gets one degraded copy.
- **Views:** five crops and the whole image, after shrinking the shorter side to
  at most 512 pixels. Validation decides between crops, whole image or both.
- **Blur check:** images less sharp than 99% of validation images are reported
  as inconclusive by `mdd predict`.

Any OpenFake `supplement/civitai` files present add training fakes from ChatGPT
Images, Nano Banana, Grok and Seedream. That source has no real photos, so the
model could learn the source instead of the generator: watch the false alarms on
the Reddit test. Images with a high NSFW score are skipped.

`mdd predict` also reads the AI label that some tools write into their original
files. If it is there, it decides the verdict. It is easy to remove and its
signature is not checked, and it is never used in any measured result.

Tests are OpenFake `core/test`, OpenFake `reddit/test` and Tiny GenImage test,
each scored by both versions. Training images that nearly match a test image are
removed. The table also shows how well image size and file format alone predict
the label, which is the shortcut a detector must beat. Reddit labels come from
the dataset authors, and some may be wrong.

## Try your own images

```bash
uv run mdd predict my_photo.jpg folder_of_images/ --run runs/<probe run>
```

Each file goes through the evaluation preprocessing and gets a score, a verdict
at the frozen threshold, and warnings. Only a 224x224 centre crop is checked, so
images much larger than the training data (shorter side above 1024 pixels) get
a warning. The model detects fully AI-generated images, not face swaps or edits.

## What one run produces

| File in `runs/<date>-<name>/` | Contents |
|---|---|
| `config.json` | Training config, preprocessing settings and seed |
| `metadata.json` | Git commit, uncommitted changes, library and GPU versions, data fingerprints |
| `metrics.jsonl` | Loss, learning rate, validation AUC, speed and peak GPU memory |
| `checkpoints/best.pt`, `last.pt` | Best validation AUC, and the latest epoch for resuming |
| `predictions.parquet` | Score of every validation and test sample |
| `results.json`, `results.md` | Metrics with 95% bootstrap intervals, per generator |

## Rules the evaluation follows

- The **best checkpoint is chosen on validation AUC**, never on test.
- The **decision threshold is chosen on validation** at the equal-error point,
  then frozen. Test accuracy, precision, recall and F1 use that threshold.
- Intervals come from 1,000 bootstrap resamples, resampling real and fake
  images separately so each resample keeps the class balance.
- **Per-generator AUC** compares all real test images with one generator's
  fakes. It shows which generators the model handles worst.
- Results are compared with the **file-property baseline** from the shortcut
  audit. A detector is only meaningful if it clearly beats it. The baseline is
  measured on the full test set, so compare it with full runs, not quick runs.

## Memory on a 6 GB GPU

ResNet-50 at 224x224 with mixed precision and batch 32 is expected to fit;
`gpu/peak_memory_gib` in the logs gives the measured value. If you run out of
memory, halve `batch_size` and set `gradient_accumulation: 2` to keep the same
effective batch.
