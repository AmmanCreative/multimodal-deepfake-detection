# Architecture

## Flow

```text
OFFLINE
Sources -> Licence registry -> Ingest -> Manifest (Parquet)
        -> Validate -> Leakage-safe splits -> Preprocess -> DVC
        -> Train (image | face/video | audio) -> Calibrate -> Fusion
        -> Benchmark -> Leaderboard + report -> ONNX

ONLINE
Upload -> FastAPI -> File checks -> Router
   |- image -> whole-image detector + face detector (if a face is found)
   |- video -> face crops -> video detector --+
   |           audio track -> audio detector -+-> fusion
   `- audio -> audio detector
```

## Decisions

| Decision | Reason |
|---|---|
| Two image detectors | Fully generated images and face swaps leave different traces |
| Weights & Biases | Experiment tracking with little setup |
| Audio before video | The audio datasets need no approval form |
| Frozen large backbones with cached features | Training must fit in 6 GB of GPU memory |
| Development in WSL2 | Linux matches CI and the final container |

## Evaluation rules

1. Split by identity, speaker and source video. A fake stays with its original.
2. Celeb-DF, DFDC and In-the-Wild are used for testing only.
3. Choose thresholds on validation data, then freeze them.
4. Hold out whole generator families: SD 1.4 and 1.5 are too similar to count as
   unseen relative to each other.
5. Score video per video, not per frame.
6. Build the leaderboard only from saved run files.

## Disk budget

| Location | Contents |
|---|---|
| WSL disk (stored on C:) | Code and the data in active use |
| D: | Downloaded archives and data not in use |

Keep at least 50 GB free on C:. `make doctor` sees the space inside WSL, not the
space on C:, so check C: in Windows as well.
