# Multimodal Deepfake Detection

Detects AI-generated and manipulated images, video and audio, with a focus on
data quality and on testing against generators and datasets the models have not seen.

**Status:** in development. Image detection is measured, video detection is being
measured, and audio and the API come next. See [docs/model_cards/](docs/model_cards/)
and [docs/video.md](docs/video.md).

## Quick start

Needs Linux or WSL2, an NVIDIA GPU, [uv](https://docs.astral.sh/uv/), `make` and
`ffmpeg`. Windows users should start with [docs/setup_wsl.md](docs/setup_wsl.md).

```bash
make setup    # install the locked dependencies
make doctor   # check GPU, RAM, disk and tools
make check    # lint, type check and test
```

## Data

```bash
uv run mdd registry   # datasets, access status and licences
make data             # ingest, validate, deduplicate, split and audit
```

## Training

```bash
uv run mdd train configs/train/image_resnet50.yaml   # train, then evaluate on test
```

See [docs/training.md](docs/training.md) for run outputs and evaluation rules,
[docs/model_cards/](docs/model_cards/) for each model,
[docs/data_pipeline.md](docs/data_pipeline.md) for the stages and DVC set-up,
[docs/manifest.md](docs/manifest.md) for the manifest columns and
[docs/dataset_cards/](docs/dataset_cards/) for each dataset.

## Roadmap

- [x] 0. Foundation: environment, config, logging, tests, CI
- [x] 1. Manifest, licence registry and ingestion
- [x] 2. Validation, deduplication, leakage-safe splits and DVC
- [x] 3. Image baseline and metrics
- [x] 4. CLIP detector, unseen-generator and bias tests
- [ ] 5. Audio detectors
- [ ] 6. Face and video detectors
- [ ] 7. Calibration and audio-video fusion
- [ ] 8. Robustness, generated test set and failure analysis
- [ ] 9. ONNX, FastAPI and Docker
- [ ] 10. Documentation and demo

See [docs/architecture.md](docs/architecture.md) for the design.

## Data and licence

The code is MIT-licensed. Datasets keep their own terms, several of which allow
only non-commercial research, and none of their media is stored in this repository.
