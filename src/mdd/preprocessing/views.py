"""Several views of one image, so a detector sees more than the centre.

Every image, whatever its label, goes through the same steps:

1. Fix rotation, convert the colour profile to sRGB, flatten transparency.
2. Files that are not JPEG get one light JPEG pass. The rule depends only on the
   file format, so it can be applied to new files whose label is unknown.
3. Shrink so the shorter side is at most 512 pixels. Smaller images keep their size.
4. Re-encode as JPEG at a random quality fixed by the file's content.
5. Take five 224x224 crops (corners and centre) and one view of the whole image.
"""

import io

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageCms

from mdd.preprocessing.image import jpeg_roundtrip, resize_shorter, sample_rng, to_rgb

VIEW_SIZE = 224
MAX_SHORTER_SIDE = 512
CROPS = 5
VIEWS = CROPS + 1  # the last view is the whole image
_FIRST_JPEG_QUALITY = 95
_QUALITY_RANGE = (70, 95)

Views = NDArray[np.uint8]


def to_srgb(image: Image.Image) -> Image.Image:
    """RGB in the sRGB colour space. A broken profile is ignored, not fatal."""
    profile = image.info.get("icc_profile")
    rgb = to_rgb(image)
    if profile and image.mode in {"RGB", "RGBA"}:
        try:
            converted = ImageCms.profileToProfile(
                rgb, ImageCms.ImageCmsProfile(io.BytesIO(profile)), ImageCms.createProfile("sRGB")
            )
        except (ImageCms.PyCMSError, OSError, ValueError):
            return rgb
        if converted is not None:
            return converted
    return rgb


def standardise(data: bytes, seed: int, content_id: str) -> Image.Image:
    """Steps 1 to 4: one comparable version of any input file."""
    with Image.open(io.BytesIO(data)) as source:
        is_jpeg = source.format == "JPEG"
        image = to_srgb(source).copy()
    if not is_jpeg:
        image, _ = jpeg_roundtrip(image, _FIRST_JPEG_QUALITY)
    if min(image.size) > MAX_SHORTER_SIDE:
        image = resize_shorter(image, MAX_SHORTER_SIDE)
    low, high = _QUALITY_RANGE
    quality = int(sample_rng(seed, f"views:{content_id}").integers(low, high + 1))
    return jpeg_roundtrip(image, quality)[0]


def make_views(image: Image.Image) -> Views:
    """Step 5: an array of shape (6, 224, 224, 3)."""
    base = image if min(image.size) >= VIEW_SIZE else resize_shorter(image, VIEW_SIZE)
    width, height = base.size
    right, bottom = width - VIEW_SIZE, height - VIEW_SIZE
    corners = [(0, 0), (right, 0), (0, bottom), (right, bottom), (right // 2, bottom // 2)]
    views = [base.crop((x, y, x + VIEW_SIZE, y + VIEW_SIZE)) for x, y in corners]

    whole = resize_shorter(image, VIEW_SIZE)
    left, top = (whole.width - VIEW_SIZE) // 2, (whole.height - VIEW_SIZE) // 2
    views.append(whole.crop((left, top, left + VIEW_SIZE, top + VIEW_SIZE)))
    return np.stack([np.asarray(v, dtype=np.uint8) for v in views])


def sharpness(image: Image.Image) -> float:
    """Variance of the Laplacian: low values mean few edges, so probably blurry."""
    grey = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(grey, cv2.CV_64F).var())
