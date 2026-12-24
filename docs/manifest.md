# Manifest schema

Every dataset becomes one Parquet manifest in `data/processed/manifests/`, with one
row per sample. Media is not copied: `storage_path` and `storage_row` point to it.
The schema is defined in `src/mdd/data/schema.py` and checked on every write.

| Column | Meaning |
|---|---|
| `sample_id` | Stable ID: dataset, shard and row |
| `dataset`, `dataset_revision` | Registry ID and the exact downloaded version |
| `source_split` | Split as published (train, validation, test); not our final split |
| `modality` | image, video or audio |
| `original_name` | File name inside the source dataset |
| `storage_path`, `storage_row` | Where the media is, relative to the data folder |
| `label` | real or fake |
| `manipulation` | none, fully_synthetic, face_swap, face_reenactment, lip_sync, text_to_speech, voice_conversion |
| `generator`, `generator_family` | Tool that made a fake, and its family (`none` for real media) |
| `sha256`, `file_size_bytes` | Exact-duplicate checks and size |
| `decode_ok`, `decode_error` | Whether the file fully decodes, and why not |
| `format`, `width`, `height`, `color_mode` | Image and video properties |
| `jpeg_quality` | Estimated libjpeg quality (JPEG only) |
| `fps`, `num_frames` | Video only |
| `duration_s`, `sample_rate`, `channels` | Audio and video |

## Rules enforced on every record

- Real media has no generator and no manipulation; fake media has both.
- A decoded image or video has a width and height.
- `decode_error` is set exactly when `decode_ok` is false.
- Images have no frame, duration or audio fields.
- `sample_id` is unique within a manifest.

Rows that break a rule are **rejected** and listed in the report. Files that fail to
decode are **kept and marked**, so Phase 2 can count and remove them openly.
