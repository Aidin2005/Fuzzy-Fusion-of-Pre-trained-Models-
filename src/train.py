"""Fine-tuning of pre-trained models and logit extraction under all conditions."""
import math
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from .config import CLASS_NAMES, IMG_SIZE, condition_names
from .corruptions import apply_condition, quality_features

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

TIMM_IDS = {
    "vit_b16": "vit_base_patch16_224.augreg2_in21k_ft_in1k",
    "convnext_tiny": "convnext_tiny.fb_in1k",
}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Normalized(nn.Module):
    """Wrapper: grayscale input [B,1,H,W] in [0,1] -> 3 channels + model normalisation."""

    def __init__(self, net, mean, std):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        x = x.expand(-1, 3, -1, -1)
        return self.net((x - self.mean) / self.std)


def build_model(name, num_classes=len(CLASS_NAMES), pretrained=True):
    if name == "resnet50":
        from torchvision import models

        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        net = models.resnet50(weights=weights)
        net.fc = nn.Linear(net.fc.in_features, num_classes)
        return Normalized(net, IMAGENET_MEAN, IMAGENET_STD)
    if name in TIMM_IDS:
        import timm

        net = timm.create_model(TIMM_IDS[name], pretrained=pretrained, num_classes=num_classes)
        cfg = timm.data.resolve_model_data_config(net)
        return Normalized(net, cfg["mean"], cfg["std"])
    raise ValueError(f"Unknown model: {name}")


class TrainDataset(Dataset):
    """Training set built from the image cache, with mild augmentation.

    Noise and blur are deliberately NOT used as augmentation: otherwise all
    models would become equally robust and adaptive fusion would have nothing
    to exploit.
    """

    def __init__(self, images, labels, train=True):
        self.images = images
        self.labels = labels
        self.train = train

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        x = torch.from_numpy(self.images[i]).unsqueeze(0)  # [1,H,W]
        if self.train:
            from torchvision.transforms import v2

            x = v2.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0), antialias=True)(x)
            if random.random() < 0.5:
                x = torch.flip(x, dims=[2])
            x = v2.RandomRotation(10)(x)
            x = torch.clamp(x * random.uniform(0.9, 1.1) + random.uniform(-0.05, 0.05), 0, 1)
        return x, int(self.labels[i])


def _autocast(device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    return torch.autocast(device.type, enabled=False)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with _autocast(device):
            logits = model(x)
        loss_sum += F.cross_entropy(logits.float(), y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
        total += len(y)
    return loss_sum / total, correct / total


def train_model(name, train_imgs, train_labels, val_imgs, val_labels, cfg, seed, device,
                pretrained=True, save_path=None):
    """Full fine-tuning. The best epoch is selected by validation loss."""
    seed_everything(seed)
    model = build_model(name, pretrained=pretrained).to(device)
    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(TrainDataset(train_imgs, train_labels, True), batch_size=cfg.batch_size,
                              shuffle=True, num_workers=cfg.num_workers, generator=g, drop_last=True)
    val_loader = DataLoader(TrainDataset(val_imgs, val_labels, False), batch_size=64,
                            shuffle=False, num_workers=cfg.num_workers)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr[name], weight_decay=cfg.weight_decay)
    steps = cfg.epochs * len(train_loader)
    warmup = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, steps - warmup))))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_loss, best_state, history = float("inf"), None, []
    for epoch in range(cfg.epochs):
        model.train()
        t0, run_loss, run_correct, seen = time.time(), 0.0, 0, 0
        for x, y in tqdm(train_loader, desc=f"{name} epoch {epoch + 1}/{cfg.epochs}", leave=False):
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with _autocast(device):
                logits = model(x)
                loss = F.cross_entropy(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.item() * len(y)
            run_correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)
        val_loss, val_acc = evaluate(model, val_loader, device)
        history.append({"model": name, "seed": seed, "epoch": epoch + 1,
                        "train_loss": run_loss / seen, "train_acc": run_correct / seen,
                        "val_loss": val_loss, "val_acc": val_acc, "sec": time.time() - t0})
        print(f"{name} | epoch {epoch + 1}: train acc {run_correct / seen:.4f}, "
              f"val loss {val_loss:.4f}, val acc {val_acc:.4f}")
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    if save_path is not None:
        torch.save(best_state, save_path)
    return model, pd.DataFrame(history)


@torch.no_grad()
def extract_all(models, split_images, split_labels, device, batch_size=64, base_seed=0):
    """Runs every model under every condition (clean + corruptions).

    Each corruption is applied once and the same corrupted images are fed to
    all models. Returns a dict for np.savez:
      '<model>/<split>/<cond>' -> logits [N, K]
      'quality/<split>/<cond>' -> quality features [N, 3]
      'labels/<split>'          -> labels [N]
    """
    for m in models.values():
        m.eval()
    out = {}
    for split, imgs in split_images.items():
        out[f"labels/{split}"] = np.asarray(split_labels[split], dtype=np.int64)
        for cond in condition_names(split):
            logits = {name: [] for name in models}
            quality = []
            for start in tqdm(range(0, len(imgs), batch_size), desc=f"{split}/{cond}", leave=False):
                batch = [apply_condition(imgs[i], cond, i, base_seed) for i in range(start, min(start + batch_size, len(imgs)))]
                quality.extend(quality_features(b) for b in batch)
                x = torch.from_numpy(np.stack(batch)).unsqueeze(1).to(device)
                for name, m in models.items():
                    with _autocast(device):
                        logits[name].append(m(x).float().cpu().numpy())
            for name in models:
                out[f"{name}/{split}/{cond}"] = np.concatenate(logits[name]).astype(np.float32)
            out[f"quality/{split}/{cond}"] = np.stack(quality).astype(np.float32)
            accs = {n: (out[f"{n}/{split}/{cond}"].argmax(1) == out[f"labels/{split}"]).mean() for n in models}
            print(f"{split:5s} {cond:18s} " + "  ".join(f"{n}={a:.3f}" for n, a in accs.items()))
    return out
