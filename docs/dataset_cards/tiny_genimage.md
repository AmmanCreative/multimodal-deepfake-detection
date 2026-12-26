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

## Measured at ingestion (revision 89c4fe9)

35,000 records, 0 rejected, 0 decode failures.

| Property | Real (17,500) | Fake (17,500) |
|---|---|---|
| Format | JPEG 100% | PNG 100% |
| Colour mode | RGB 17,220, L 280 | RGB 15,000, RGBA 2,500 |
| Shape | Non-square ImageNet sizes (500x375, 500x333, 375x500, ...) | Square (128, 256, 512, 1024 px) |
| JPEG quality (estimated) | 17.8 to 99.1, median 96.0 | Not applicable |

File format alone separates the two labels completely, so a detector trained on
these files unchanged could reach a high score without learning generation
traces. See the shortcut audit in `data/processed/audit/`.

## Validation, deduplication and splits

Fill in from the Phase 2 reports in `data/processed/`: the per-generator table
(`validation/tiny_genimage.md`), duplicate counts, split sizes, exclusions and
the shortcut-audit AUCs before and after preprocessing.
