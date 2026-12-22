# Multimodal Deepfake Detection

Detects AI-generated and manipulated images, video and audio, with a focus on
data quality and on testing against generators and datasets the models have not seen.

**Status:** Phase 0 of 10, project foundation. No model has been trained yet, so
there are no results to report.

## Quick start

Needs Linux or WSL2, an NVIDIA GPU, [uv](https://docs.astral.sh/uv/), `make` and
`ffmpeg`. Windows users should start with [docs/setup_wsl.md](docs/setup_wsl.md).

```bash
make setup    # install the locked dependencies
make doctor   # check GPU, RAM, disk and tools
make check    # lint, type check and test
```

## Roadmap

- [x] 0. Foundation: environment, config, logging, tests, CI
- [ ] 1. Manifest, licence registry and ingestion
- [ ] 2. Validation, deduplication, leakage-safe splits and DVC
- [ ] 3. Image baseline and metrics
- [ ] 4. CLIP detector, unseen-generator and bias tests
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
