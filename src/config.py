"""Experiment settings.

Every parameter that affects the results lives here, so the thesis can
refer to a single place.
"""
import sys
from dataclasses import dataclass, field
from pathlib import Path

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
IMG_SIZE = 224

# Three pre-trained models from different families:
#   resnet50      - classic CNN (torchvision, ImageNet-1k)
#   vit_b16       - Vision Transformer (timm, ImageNet-21k -> 1k)
#   convnext_tiny - modern CNN (timm, ImageNet-1k)
MODEL_NAMES = ["resnet50", "vit_b16", "convnext_tiny"]

# Corruptions. "Seen" ones are used on the validation set to fit the fusion
# methods; "unseen" ones appear ONLY in the test set. This checks whether the
# fusion generalises to corruption types it was never tuned on.
SEEN_CORRUPTIONS = ["gaussian_noise", "gaussian_blur"]
UNSEEN_CORRUPTIONS = ["jpeg", "low_contrast", "bias_field"]
SEVERITIES = [1, 2, 3]


@dataclass
class TrainConfig:
    epochs: int = 6
    batch_size: int = 32
    # Worker processes hang inside Jupyter on macOS/Windows (spawn start method);
    # images are cached in RAM anyway, so 0 workers there costs little.
    num_workers: int = 2 if sys.platform.startswith("linux") else 0
    val_fraction: float = 0.15
    # Near-duplicate threshold: RMSE between 32x32 grayscale thumbnails (see data.duplicate_groups).
    dup_threshold: float = 0.03
    lr: dict = field(default_factory=lambda: {
        "resnet50": 1e-4,
        "vit_b16": 3e-5,
        "convnext_tiny": 1e-4,
    })
    weight_decay: float = 0.05
    seeds: tuple = (42,)  # use (42, 43, 44) for the final results


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def results_dir() -> Path:
    d = project_root() / "results"
    d.mkdir(exist_ok=True)
    return d


def condition_names(split: str):
    """Conditions (clean + corrupted) evaluated on a given split."""
    corrs = SEEN_CORRUPTIONS if split == "val" else SEEN_CORRUPTIONS + UNSEEN_CORRUPTIONS
    return ["clean"] + [f"{c}_{s}" for c in corrs for s in SEVERITIES]


def parse_condition(cond: str):
    """'gaussian_noise_2' -> ('gaussian_noise', 2); 'clean' -> ('clean', 0)."""
    if cond == "clean":
        return "clean", 0
    name, sev = cond.rsplit("_", 1)
    return name, int(sev)
