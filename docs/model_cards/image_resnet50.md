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

Run `20261227-005440-image_resnet50`, commit `5ff4646`, aligned benchmark, no resizing
(ablation A). Threshold frozen on validation; 95% bootstrap intervals; 6,999 test images.

| Metric | Test |
|---|---|
| AUC | 0.9887 [0.9866, 0.9905] |
| EER | 0.0500 [0.0443, 0.0554] |
| Accuracy | 0.9486 [0.9431, 0.9537] |
| Precision | 0.9588 [0.9520, 0.9646] |
| Recall | 0.9374 [0.9283, 0.9454] |

File-property baseline (no pixels) on the same variant: test AUC 0.6516.

| Generator | A (native size) | B (shorter side 256) | File-size separability |
|---|---|---|---|
| ADM | 0.9778 | 0.9661 | 0.68 |
| BigGAN | 0.9946 | 0.9940 | 0.76 |
| GLIDE | 0.9919 | 0.9930 | 0.82 |
| Midjourney | 0.9801 | 0.9611 | 0.74 |
| SD15 | 0.9945 | 0.9763 | 0.56 |
| VQDM | 0.9908 | 0.9794 | 0.58 |
| Wukong | 0.9911 | 0.9753 | 0.52 |

Resizing (B) lowered AUC most on the generators it shrinks most and did not change
GLIDE or BigGAN, the generators most separable by file size. A is kept. Single seed per
ablation; repeat runs are planned.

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
