# Model card: CLIP ViT-L/14 linear probe

| | |
|---|---|
| Task | Real photograph vs fully AI-generated image |
| Feature extractor | `openai/clip-vit-large-patch14` image encoder, frozen (MIT licence) |
| Classifier | Logistic regression on L2-normalised image embeddings |
| Training data | Tiny GenImage, aligned benchmark, train split |
| Input | 224x224 RGB after the shared evaluation preprocessing (centre crop) |
| Intended use | Research and education only (dataset licence is non-commercial) |

## Why this model

CLIP was trained on image-text pairs from the web, not on telling real from
fake, and not on ImageNet labels. A linear classifier on its features has been
reported to generalise to unseen generators better than fine-tuned CNNs. The
leave-one-family-out table tests that claim on this benchmark.

## Results

Not yet measured. Paste the table from `runs/lofo_clip_vitl14.md` and compare
each held-out family with the ResNet-50 hold-out runs.

## Known limitations

- Features use a fixed centre crop; there is no training-time augmentation.
- Same benchmark limitations as the ResNet-50 card: ImageNet real images, and
  generator families that are few and specific.
