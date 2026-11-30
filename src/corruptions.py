"""MRI corruptions and image-quality features.

All functions take a grayscale float32 image in [0, 1] of size
IMG_SIZE x IMG_SIZE. Corruptions are deterministic (the seed depends on the
image index), so results are reproducible.
"""
import io
import zlib

import numpy as np
from PIL import Image
from scipy import ndimage

# Parameters for severity levels 1, 2, 3
NOISE_SIGMA = {1: 0.04, 2: 0.08, 3: 0.14}
BLUR_SIGMA = {1: 1.0, 2: 2.0, 3: 3.5}
JPEG_QUALITY = {1: 25, 2: 12, 3: 6}
CONTRAST_FACTOR = {1: 0.55, 2: 0.35, 3: 0.2}
BIAS_STRENGTH = {1: 0.35, 2: 0.6, 3: 0.85}


def gaussian_noise(img, sev, rng):
    return np.clip(img + rng.normal(0.0, NOISE_SIGMA[sev], img.shape), 0, 1)


def gaussian_blur(img, sev, rng):
    return ndimage.gaussian_filter(img, BLUR_SIGMA[sev])


def jpeg(img, sev, rng):
    buf = io.BytesIO()
    Image.fromarray((img * 255).astype(np.uint8)).save(buf, format="JPEG", quality=JPEG_QUALITY[sev])
    buf.seek(0)
    return np.asarray(Image.open(buf), dtype=np.float32) / 255.0


def low_contrast(img, sev, rng):
    m = img.mean()
    return np.clip((img - m) * CONTRAST_FACTOR[sev] + m, 0, 1)


def bias_field(img, sev, rng):
    """Intensity inhomogeneity (bias field), a typical MRI artefact:
    brightness changes smoothly across the image."""
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w] / max(h, w)
    cx, cy = rng.uniform(0.2, 0.8, size=2)
    field = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / 0.15)
    field = 1.0 - BIAS_STRENGTH[sev] + BIAS_STRENGTH[sev] * field / field.max()
    return np.clip(img * field, 0, 1)


CORRUPTIONS = {
    "gaussian_noise": gaussian_noise,
    "gaussian_blur": gaussian_blur,
    "jpeg": jpeg,
    "low_contrast": low_contrast,
    "bias_field": bias_field,
}


def apply_condition(img, cond, index, base_seed=0):
    """Applies 'clean' or '<corruption>_<severity>' to an image."""
    if cond == "clean":
        return img.astype(np.float32)
    name, sev = cond.rsplit("_", 1)
    # The seed depends on the image and condition, not on the model:
    # every model sees exactly the same corrupted image.
    rng = np.random.default_rng([base_seed, index, zlib.crc32(name.encode()), int(sev)])
    return CORRUPTIONS[name](img.astype(np.float32), int(sev), rng).astype(np.float32)


# ---------------------------------------------------------------------------
# Quality features (computed from the input image only, no labels)
# ---------------------------------------------------------------------------
_LAPLACIAN = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
_NOISE_KERNEL = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)

QUALITY_FEATURES = ["sharpness", "noise", "contrast"]


def quality_features(img):
    """Returns [sharpness, noise, contrast].

    - sharpness: log variance of the Laplacian (lower = blurrier);
    - noise: sigma estimate by Immerkaer's method (1996);
    - contrast: standard deviation of intensity inside the brain region.
    """
    lap = ndimage.convolve(img, _LAPLACIAN, mode="reflect")
    sharpness = np.log(lap.var() + 1e-8)

    h, w = img.shape
    conv = ndimage.convolve(img, _NOISE_KERNEL, mode="reflect")
    noise = np.sqrt(np.pi / 2) * np.abs(conv[1:-1, 1:-1]).sum() / (6 * (h - 2) * (w - 2))

    mask = img > 0.1
    contrast = img[mask].std() if mask.sum() > 100 else img.std()
    return np.array([sharpness, noise, contrast], dtype=np.float32)
