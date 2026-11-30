"""Dataset download, duplicate removal and the train / val / test split."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm

from .config import CLASS_NAMES, IMG_SIZE

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def download_dataset():
    """Downloads the Brain Tumor MRI Dataset (Nickparvar) via kagglehub."""
    import kagglehub

    root = Path(kagglehub.dataset_download("masoudnickparvar/brain-tumor-mri-dataset"))
    return root / "Training", root / "Testing"


def list_images(folder):
    folder = Path(folder)
    rows = []
    for label, cls in enumerate(CLASS_NAMES):
        for p in sorted((folder / cls).iterdir()):
            if p.suffix.lower() in IMG_EXT:
                rows.append({"path": str(p), "label": label})
    return pd.DataFrame(rows)


def load_gray(path, size=IMG_SIZE):
    """Image -> grayscale float32 in [0, 1], size x size."""
    img = Image.open(path).convert("L").resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def _md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def _thumbnail(path, size=32):
    return np.asarray(Image.open(path).convert("L").resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0


def duplicate_groups(paths, threshold=0.03, size=32, chunk=1000):
    """Groups images that are copies of each other.

    Two images are linked when the RMSE between their 32x32 grayscale
    thumbnails is <= threshold (or their files are byte-identical); groups are
    the connected components of this graph.

    The threshold was chosen by inspecting the Nickparvar dataset:
    - RMSE <= 0.03: the same slice re-saved, rescaled or re-processed
      (groups stay small, max ~20 images, and almost never mix labels);
    - RMSE 0.035-0.065: adjacent slices of the same patient. They are NOT
      copies; linking them makes components "chain" into groups of hundreds
      of images of different classes (this was the bug of the 8x8 dHash).
    Returns an array with a group id per image and the thumbnails.
    """
    T = np.stack([_thumbnail(p, size) for p in tqdm(paths, desc="Thumbnails")]).reshape(len(paths), -1).astype(np.float64)
    md5 = np.array([_md5(p) for p in paths])
    sq = (T ** 2).sum(1)
    rows, cols = [], []
    for s in tqdm(range(0, len(T), chunk), desc="Searching duplicates"):
        d = np.sqrt(np.maximum(sq[s:s + chunk, None] + sq[None] - 2 * T[s:s + chunk] @ T.T, 0) / T.shape[1])
        ii, jj = np.nonzero(d <= threshold)
        keep = ii + s < jj
        rows.append(ii[keep] + s); cols.append(jj[keep])
    _, md5_idx = np.unique(md5, return_inverse=True)
    order = np.argsort(md5_idx, kind="stable")
    same = md5_idx[order][1:] == md5_idx[order][:-1]
    rows.append(order[:-1][same]); cols.append(order[1:][same])
    r, c = np.concatenate(rows), np.concatenate(cols)
    graph = coo_matrix((np.ones(len(r)), (r, c)), shape=(len(T), len(T)))
    _, groups = connected_components(graph, directed=False)
    return groups


def deduplicate(train_df, test_df, threshold=0.03):
    """Removes exact and near duplicates.

    1) Groups whose images carry different labels are removed (only a handful).
    2) Within the test set, keep one image per duplicate group.
    3) Remove from train every image that is a copy of a test image
       (otherwise the model has effectively "seen" the test image).
    4) Within train, keep one image per duplicate group.
    Returns cleaned train/test and a report (dict).
    """
    df = pd.concat([train_df.assign(src="train"), test_df.assign(src="test")], ignore_index=True)
    df["group"] = duplicate_groups(df["path"].tolist(), threshold)
    sizes = df["group"].map(df["group"].value_counts())
    report = {"train_before": len(train_df), "test_before": len(test_df),
              "images_with_a_copy": int((sizes > 1).sum()), "largest_group": int(sizes.max())}

    conflict = df.groupby("group")["label"].nunique()
    conflict_groups = set(conflict[conflict > 1].index)
    report["label_conflict_images"] = int(df["group"].isin(conflict_groups).sum())
    df = df[~df["group"].isin(conflict_groups)]

    test = df[df["src"] == "test"].drop_duplicates("group", keep="first")
    report["test_duplicates_removed"] = int((df["src"] == "test").sum() - len(test))
    test_groups = set(test["group"])
    leak = (df["src"] == "train") & df["group"].isin(test_groups)
    report["train_removed_as_test_leak"] = int(leak.sum())
    train = df[(df["src"] == "train") & ~leak]
    n_train = len(train)
    train = train.drop_duplicates("group", keep="first")
    report["train_duplicates_removed"] = int(n_train - len(train))

    report["train_after"] = len(train)
    report["test_after"] = len(test)
    cols = ["path", "label"]
    return train[cols].reset_index(drop=True), test[cols].reset_index(drop=True), report


def make_splits(train_dir, test_dir, val_fraction=0.15, dup_threshold=0.03, seed=42):
    """Full pipeline: file list -> cleaning -> stratified split.

    Returns a DataFrame with columns path, label, split in {train, val, test} and a report.
    """
    train_df, test_df, report = deduplicate(list_images(train_dir), list_images(test_dir), dup_threshold)
    tr, va = train_test_split(train_df, test_size=val_fraction, stratify=train_df["label"], random_state=seed)
    splits = pd.concat([
        tr.assign(split="train"), va.assign(split="val"), test_df.assign(split="test")
    ], ignore_index=True)
    report.update({k: int((splits["split"] == k).sum()) for k in ["train", "val", "test"]})
    return splits, report


def load_gray_cache(paths):
    """Loads all images of a split into memory (~50 KB per image)."""
    return np.stack([load_gray(p) for p in tqdm(paths, desc="Loading images")])
