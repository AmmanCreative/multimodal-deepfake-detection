# Dataset card: Tiny GenImage

| | |
|---|---|
| Source | `TheKernel01/Tiny-GenImage` on Hugging Face |
| Revision | See `data/raw/tiny_genimage.revision` and the manifest |
| Upstream | GenImage (Zhu et al., NeurIPS 2023); community subset, not an official release |
| Licence | CC BY-NC-SA 4.0 as stated on the dataset card; non-commercial only |
| Media in this repository | None |
| Task | Real photo vs fully AI-generated image |

## Contents as downloaded

Counted from the Parquet files before ingestion:

| Split | Rows | Real | Fake | Shards |
|---|---|---|---|---|
| train | 28,000 | 14,000 | 14,000 | 14 |
| validation | 7,000 | 3,500 | 3,500 | 4 |

Each fake generator present has 2,000 training and 500 validation images.
Generator **code 5 has no images in either split**. The ingestion report names it.

## Known risks

- **Format shortcut.** Real images are ImageNet JPEGs. Earlier work found that
  GenImage detectors can learn compression and image size instead of generation
  traces. Check `per_label.formats` and `jpeg_quality` in the ingestion report.
- **Related generators.** Stable Diffusion variants share an autoencoder, so they
  do not count as unseen relative to each other. Phase 4 holds out whole families.
- **Content overlap.** Real and fake images share ImageNet classes; some fakes
  may have been prompted from the same class as a given real image.

## Measured at ingestion

Fill in from `data/processed/manifests/tiny_genimage.report.json` after the run:
generator names, formats and JPEG quality per label, the most common sizes,
decode failures and rejected rows.
