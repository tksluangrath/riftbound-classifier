"""Riftbound card classifier: embedding nearest neighbor (default), fine-tuned
head, or OCR fusion.

Usage:
    python3 model.py --mode embed
    python3 model.py --mode finetune
"""
import argparse
import os
import time

import albumentations as A
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from albumentations.pytorch import ToTensorV2
from PIL import Image

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
MANIFEST_PATH = os.path.join(REPO_DIR, "data", "manifest.csv")
CKPT_PATH = os.path.join(REPO_DIR, "model.pt")

IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Fakes a phone photo: warp, glare, blur, smudge.
AUGMENT = A.Compose([
    A.Perspective(scale=(0.03, 0.08), p=0.7),
    A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.7),
    A.GaussianBlur(blur_limit=(3, 5), p=0.4),
    A.CoarseDropout(num_holes_range=(1, 2), hole_height_range=(0.05, 0.15),
                     hole_width_range=(0.05, 0.15), p=0.4),
])

BASE = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ToTensorV2(),
])


def load_image_tensor(path: str, augment: bool) -> torch.Tensor:
    img = np.array(Image.open(path).convert("RGB"))
    if augment:
        img = AUGMENT(image=img)["image"]
    img = BASE(image=img)["image"]
    return img


def load_manifest() -> pd.DataFrame:
    df = pd.read_csv(MANIFEST_PATH)
    df["abs_path"] = df["local_path"].apply(lambda p: os.path.join(REPO_DIR, p))
    return df


# --- Embedding nearest neighbor (no training) ---

_embed_backbone = None


def get_embed_backbone():
    global _embed_backbone
    if _embed_backbone is None:
        m = timm.create_model("resnet18", pretrained=True, num_classes=0)
        m.eval()
        _embed_backbone = m
    return _embed_backbone


@torch.no_grad()
def embed_image(path: str, augment: bool = False) -> np.ndarray:
    x = load_image_tensor(path, augment=augment).unsqueeze(0)
    feat = get_embed_backbone()(x)
    feat = feat.squeeze(0).numpy()
    feat = feat / (np.linalg.norm(feat) + 1e-8)
    return feat


def build_index(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Embed every canonical card once. Returns (N x D embeddings, names)."""
    embeddings = np.stack([embed_image(p) for p in df["abs_path"]])
    return embeddings, df["name"].tolist()


def _topk_from_embedding(query_emb: np.ndarray, index: np.ndarray, names: list[str],
                          k: int) -> list[tuple[str, float]]:
    sims = index @ query_emb  # cosine similarity, vectors are already unit-norm
    order = np.argsort(-sims)[:k]
    return [(names[i], float(sims[i])) for i in order]


# --- Fine-tuned classifier head ---

def build_finetune_model(num_classes: int) -> nn.Module:
    m = timm.create_model("resnet18", pretrained=True, num_classes=num_classes)
    # Only the fc layer trains, so it runs fast on CPU.
    for name, p in m.named_parameters():
        p.requires_grad = name.startswith("fc.")
    return m


def load_finetune_model() -> tuple[nn.Module, list[str]]:
    ckpt = torch.load(CKPT_PATH, map_location="cpu")
    names = ckpt["class_names"]
    m = build_finetune_model(len(names))
    m.load_state_dict(ckpt["state_dict"])
    m.eval()
    return m, names


@torch.no_grad()
def finetune_topk(image_path: str, m: nn.Module, names: list[str], k: int) -> list[tuple[str, float]]:
    x = load_image_tensor(image_path, augment=False).unsqueeze(0)
    probs = torch.softmax(m(x), dim=1).squeeze(0).numpy()
    order = np.argsort(-probs)[:k]
    return [(names[i], float(probs[i])) for i in order]


def get_val_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    """Validate on real photos; if there are none, on augmented canonical images."""
    photos = df[df["capture_type"] == "photo"]
    if len(photos) > 0:
        train = df[df["capture_type"] != "photo"]
        return train, photos, True
    return df, df, False  # stand-in: validate on augmented copies of the same rows


# --- OCR fusion (optional). It hurt accuracy on cards with a real photo; see docs/writeup.pdf. ---

# Measured: the card name sits at about 0.56-0.63 of image height.
TITLE_CROP_Y_FRAC = (0.50, 0.66)
# Below this OCR confidence, use the visual score alone.
OCR_MIN_CONFIDENCE = 0.30
OCR_FUSION_WEIGHT = 0.35

_ocr_reader = None


def get_ocr_reader():
    global _ocr_reader
    if _ocr_reader is None:
        import easyocr
        _ocr_reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _ocr_reader


def ocr_read_title(image_path: str) -> tuple[str, float]:
    """OCR the title band. Returns ("", 0.0) if nothing usable was found."""
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    y0, y1 = int(TITLE_CROP_Y_FRAC[0] * h), int(TITLE_CROP_Y_FRAC[1] * h)
    crop = np.array(img)[y0:y1, :]
    # Tuned on augmented images: usable OCR went from 33.8% to 36.9%.
    results = get_ocr_reader().readtext(crop, mag_ratio=3.0, low_text=0.25, text_threshold=0.4)
    kept = [(bbox, text, conf) for bbox, text, conf in results if conf >= OCR_MIN_CONFIDENCE]
    if not kept:
        return "", 0.0
    kept.sort(key=lambda r: min(pt[0] for pt in r[0]))  # left-to-right reading order
    text = " ".join(t for _, t, _ in kept)
    conf = float(np.mean([c for _, _, c in kept]))
    return text, conf


def ocr_name_scores(ocr_text: str, names: list[str]) -> dict[str, float]:
    """Fuzzy match OCR text against every name. Returns a 0-1 score per name."""
    from rapidfuzz import fuzz
    if not ocr_text:
        return {n: 0.0 for n in names}
    return {n: fuzz.token_sort_ratio(ocr_text, n) / 100.0 for n in names}


def _visual_scores(image_path: str, df: pd.DataFrame) -> dict[str, float]:
    """Embedding similarity for every name, scaled to [0, 1]. Uses the embedding
    model because the fine-tuned head scored near random."""
    index, names = build_index(df)
    query_emb = embed_image(image_path, augment=False)
    sims = index @ query_emb  # cosine sim in [-1, 1]
    lo, hi = float(sims.min()), float(sims.max())
    norm = (sims - lo) / (hi - lo + 1e-8)
    return {names[i]: float(norm[i]) for i in range(len(names))}


def predict_topk_ocr_fusion(image_path: str, k: int, df: pd.DataFrame) -> list[tuple[str, float]]:
    visual_scores = _visual_scores(image_path, df)
    names = list(visual_scores.keys())

    ocr_text, ocr_conf = ocr_read_title(image_path)
    if ocr_conf < OCR_MIN_CONFIDENCE or not ocr_text:
        order = sorted(names, key=lambda n: -visual_scores[n])[:k]
        return [(n, visual_scores[n]) for n in order]

    ocr_scores = ocr_name_scores(ocr_text, names)
    fused = {
        n: (1 - OCR_FUSION_WEIGHT) * visual_scores[n] + OCR_FUSION_WEIGHT * ocr_scores[n]
        for n in names
    }
    order = sorted(names, key=lambda n: -fused[n])[:k]
    return [(n, fused[n]) for n in order]


# --- Public interface ---

def predict_topk(image_path: str, k: int = 5, mode: str = "embed") -> list[tuple[str, float]]:
    df = load_manifest()

    if mode == "ocr_fusion":
        return predict_topk_ocr_fusion(image_path, k, df)

    if mode == "finetune" and os.path.exists(CKPT_PATH):
        return finetune_topk(image_path, *load_finetune_model(), k)

    # embed mode, also used when there is no finetune checkpoint
    index, names = build_index(df)
    query_emb = embed_image(image_path, augment=False)
    return _topk_from_embedding(query_emb, index, names, k)


# --- Smoke tests ---

def run_embed_smoke_test(k: int = 5, seed: int | None = None) -> float:
    if seed is not None:
        import random
        random.seed(seed)
        np.random.seed(seed)
        # Albumentations 2.x has its own RNG.
        AUGMENT.set_random_seed(seed)

    df = load_manifest()
    print(f"[embed] building nearest-neighbor index from {len(df)} canonical images...")
    index, names = build_index(df)

    correct = 0
    for _, row in df.iterrows():
        aug_emb = embed_image(row["abs_path"], augment=True)
        preds = _topk_from_embedding(aug_emb, index, names, k)
        pred_names = [n for n, _ in preds]
        if row["name"] in pred_names:
            correct += 1
    acc = correct / len(df)

    print("SMOKE TEST ONLY: augmented copies of the canonical images. "
          "This is not a real-photo accuracy number.")
    print(f"[embed] top-{k} smoke-test accuracy: {acc:.3f} ({correct}/{len(df)})")
    return acc


def run_finetune_smoke_test(max_epochs: int = 2, time_budget_sec: int = 15 * 60):
    df = load_manifest()
    train_df, val_df, used_real_photos = get_val_split(df)
    names = sorted(df["name"].unique().tolist())
    name_to_idx = {n: i for i, n in enumerate(names)}

    if not used_real_photos:
        print("NOTE: no photo rows, so validating on augmented canonical images.")

    model = build_finetune_model(len(names))
    model.train()
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    start = time.time()
    for epoch in range(max_epochs):
        if time.time() - start > time_budget_sec:
            print(f"[finetune] time budget ({time_budget_sec}s) hit, stopping early.")
            break
        epoch_loss = 0.0
        for _, row in train_df.iterrows():
            if time.time() - start > time_budget_sec:
                break
            x = load_image_tensor(row["abs_path"], augment=True).unsqueeze(0)
            y = torch.tensor([name_to_idx[row["name"]]])
            optimizer.zero_grad()
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        print(f"[finetune] epoch {epoch + 1}/{max_epochs} loss: {epoch_loss / len(train_df):.4f} "
              f"({time.time() - start:.0f}s elapsed)")

    model.eval()
    correct = 0
    with torch.no_grad():
        for _, row in val_df.iterrows():
            x = load_image_tensor(row["abs_path"], augment=True).unsqueeze(0)
            pred_idx = torch.argmax(model(x), dim=1).item()
            if names[pred_idx] == row["name"]:
                correct += 1
    acc = correct / len(val_df)

    torch.save({"state_dict": model.state_dict(), "class_names": names}, CKPT_PATH)
    print(f"[finetune] checkpoint saved to {CKPT_PATH}")
    print("WARNING: validation images are augmented, so treat this number as rough.")
    print(f"[finetune] val accuracy: {acc:.3f} ({correct}/{len(val_df)})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Riftbound card classifier smoke tests.")
    parser.add_argument("--mode", choices=["embed", "finetune"], default="embed")
    parser.add_argument("--time-budget-sec", type=int, default=15 * 60)
    args = parser.parse_args()

    if args.mode == "embed":
        run_embed_smoke_test()
    else:
        run_finetune_smoke_test(time_budget_sec=args.time_budget_sec)
