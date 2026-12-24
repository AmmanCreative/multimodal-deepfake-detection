"""The manifest: one row of metadata for every media sample, in every dataset.

Media stays where it was downloaded. The manifest records where to find each
sample and everything we know about it, so later stages can filter, split and
audit without opening the files again.
"""

import re
from collections.abc import Iterable
from enum import StrEnum
from pathlib import Path
from typing import Self

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field, model_validator

NO_GENERATOR = "none"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class Modality(StrEnum):
    IMAGE = "image"
    VIDEO = "video"
    AUDIO = "audio"


class Label(StrEnum):
    REAL = "real"
    FAKE = "fake"


class Manipulation(StrEnum):
    NONE = "none"
    FULLY_SYNTHETIC = "fully_synthetic"
    FACE_SWAP = "face_swap"
    FACE_REENACTMENT = "face_reenactment"
    LIP_SYNC = "lip_sync"
    TEXT_TO_SPEECH = "text_to_speech"
    VOICE_CONVERSION = "voice_conversion"


class MediaRecord(BaseModel):
    """Metadata for one sample. Fields that do not apply to a modality stay empty."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Identity and provenance
    sample_id: str = Field(min_length=1)
    dataset: str = Field(min_length=1)
    dataset_revision: str = Field(min_length=1)
    source_split: str = Field(min_length=1)
    modality: Modality
    original_name: str | None = None
    storage_path: str = Field(min_length=1)
    storage_row: int | None = Field(default=None, ge=0)

    # Labels
    label: Label
    manipulation: Manipulation
    generator: str = Field(min_length=1)
    generator_family: str = Field(min_length=1)

    # File properties
    sha256: str
    file_size_bytes: int = Field(ge=0)
    decode_ok: bool
    decode_error: str | None = None
    format: str | None = None

    # Images and video
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)
    color_mode: str | None = None
    jpeg_quality: float | None = Field(default=None, ge=0, le=100)
    fps: float | None = Field(default=None, gt=0)
    num_frames: int | None = Field(default=None, gt=0)

    # Audio and video
    duration_s: float | None = Field(default=None, gt=0)
    sample_rate: int | None = Field(default=None, gt=0)
    channels: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if not _SHA256.match(self.sha256):
            raise ValueError("sha256 must be 64 lowercase hex characters")

        is_real = self.label is Label.REAL
        if is_real != (self.generator == NO_GENERATOR):
            raise ValueError(f"label {self.label} conflicts with generator {self.generator!r}")
        if is_real != (self.manipulation is Manipulation.NONE):
            raise ValueError(f"label {self.label} conflicts with manipulation {self.manipulation}")

        if self.decode_ok == (self.decode_error is not None):
            raise ValueError("decode_error must be set exactly when decode_ok is false")
        if self.decode_ok and self.modality is not Modality.AUDIO and self.width is None:
            raise ValueError("a decoded image or video needs width and height")
        if self.jpeg_quality is not None and self.format != "JPEG":
            raise ValueError("jpeg_quality only applies to JPEG files")

        if self.modality is Modality.IMAGE:
            moving = (self.fps, self.num_frames, self.duration_s, self.sample_rate, self.channels)
            if any(value is not None for value in moving):
                raise ValueError("images cannot have frame, duration or audio fields")
        return self


_ARROW_TYPES: dict[str, pa.DataType] = {
    "storage_row": pa.int64(),
    "file_size_bytes": pa.int64(),
    "decode_ok": pa.bool_(),
    "width": pa.int32(),
    "height": pa.int32(),
    "jpeg_quality": pa.float32(),
    "fps": pa.float32(),
    "num_frames": pa.int32(),
    "duration_s": pa.float32(),
    "sample_rate": pa.int32(),
    "channels": pa.int16(),
}

# Fixed column types, so a manifest written today reads the same way next year.
MANIFEST_SCHEMA = pa.schema(
    [
        pa.field(name, _ARROW_TYPES.get(name, pa.string()), nullable=not info.is_required())
        for name, info in MediaRecord.model_fields.items()
    ]
)


def write_manifest(records: Iterable[MediaRecord], path: Path) -> int:
    """Write records to Parquet in one step, so a crash never leaves half a file."""
    rows = [record.model_dump(mode="json") for record in records]
    ids = [row["sample_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("sample_id values must be unique within a manifest")

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    pq.write_table(pa.Table.from_pylist(rows, schema=MANIFEST_SCHEMA), temporary)
    temporary.replace(path)
    return len(rows)


def read_manifest(path: Path) -> pa.Table:
    """Read a manifest, failing if its columns differ from the current schema."""
    table = pq.read_table(path)
    if not table.schema.equals(MANIFEST_SCHEMA, check_metadata=False):
        raise ValueError(f"{path} does not match the current manifest schema")
    return table
