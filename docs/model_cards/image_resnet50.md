# Model card: image_resnet50

| | |
|---|---|
| Task | Real photograph vs fully AI-generated image |
| Architecture | ResNet-50 (torchvision), single-logit head |
| Initialisation | ImageNet-1k weights (`IMAGENET1K_V2`) |
| Training data | Tiny GenImage, aligned benchmark, train split |
| Input | 224x224 RGB after the shared preprocessing |
| Output | Probability that the image is AI-generated |
| Intended use | Research and education only (dataset licence is non-commercial) |

## Results

Not yet measured. Copy them from the run's `results.md`, with its run folder
name and commit, once a full run has finished.

## Known limitations

- **ImageNet overlap.** The pretrained weights were trained on ImageNet, and
  Tiny GenImage's real images come from ImageNet. The model may recognise those
  photos as familiar, which would make real images easier than in the wild.
- **Generators seen in training.** All test generators also appear in training.
  Phase 4 tests generators held out by family.
- **Remaining file-level differences.** See the shortcut audit, especially the
  per-generator file-size results, and BigGAN, whose 128-pixel images are the
  only ones enlarged during preprocessing.
- **Benchmark conditions only.** Not yet tested on social-media compression,
  resizing or other edits; that is Phase 8.
