"""Riftbound card classifier: nearest-neighbor embedding (Bet A), fine-tuned
head (Bet B), or OCR-fused score-average of whichever of A/B is available
(Bet C, mode="ocr_fusion"). A and B were trained/evaluated on augmented
canonical images before real photos existed.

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

# Simulates a physical card photo: warped, glare/brightness shift, blur, and
# a smudge/occlusion (random erasing). Applied at load time, never to disk.
AUGMENT = A.Compose([
    A.Perspective(scale=(0.03, 0.08), p=0.7),
    A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.7),
    A.GaussianBlur(blur_limit=(3, 5), p=0.4),
    A.CoarseDropout(num_holes_range=(1, 2), hole_height_range=(0.05, 0.15),
                     hole_width_range=(0.05, 0.15), p=0.4),
])

# Always applied last: resize to model input size + imagenet normalization.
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


# ---------------------------------------------------------------------------
# Bet A: pretrained embeddings + nearest neighbor, no training.
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Bet B: fine-tuned classifier head.
# ---------------------------------------------------------------------------

def build_finetune_model(num_classes: int) -> nn.Module:
    m = timm.create_model("resnet18", pretrained=True, num_classes=num_classes)
    # ponytail: freeze everything but the final fc layer, fast CPU run tonight.
    for name, p in m.named_parameters():
        p.requires_grad = name.startswith("fc.")
    return m


def get_val_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    """Prefer real photo rows for validation; fall back to an augmented-canonical
    stand-in when no photos exist yet (true tonight)."""
    photos = df[df["capture_type"] == "photo"]
    if len(photos) > 0:
        train = df[df["capture_type"] != "photo"]
        return train, photos, True
    return df, df, False  # stand-in: validate on augmented copies of the same rows


# ---------------------------------------------------------------------------
# OCR of the printed card name, fused with the visual signal.
#
# Optional mode, not the default. On the real-photo class group it regressed
# top-1 accuracy hard (visual-only ~93% -> ~51% on that subset, n=70,
# non-overlapping CIs) while only mildly helping canonical-only classes.
# Kept in place because it may behave differently on casual phone photos
# than on the marketplace listing photos / synthetic augmentation it was
# measured against. Full evidence in writeup.pdf.
# ---------------------------------------------------------------------------

# Empirically measured, not eyeballed: OCR'd 7 full canonical images (Step 2)
# and the printed card name consistently landed at y ~0.56-0.63 of image
# height (art above, rules text below starting ~0.71). This band adds margin
# on both sides while staying clear of both neighbors.
TITLE_CROP_Y_FRAC = (0.50, 0.66)

# Below this mean per-word confidence, treat OCR as unusable and fall back to
# pure visual signal for that image rather than fusing in noise.
OCR_MIN_CONFIDENCE = 0.30

# Weight on the OCR-match signal in the fused score. Kept well under 0.5 since
# OCR-on-photos is noisier than the visual signal even when usable.
OCR_FUSION_WEIGHT = 0.35

_ocr_reader = None


def get_ocr_reader():
    global _ocr_reader
    if _ocr_reader is None:
        import easyocr
        _ocr_reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _ocr_reader


def ocr_read_title(image_path: str) -> tuple[str, float]:
    """Crop to the measured title band (TITLE_CROP_Y_FRAC) and OCR it.
    Returns (text, confidence); text is "" and confidence 0.0 if nothing
    usable was found (blank crop, or every detection below OCR_MIN_CONFIDENCE)."""
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    y0, y1 = int(TITLE_CROP_Y_FRAC[0] * h), int(TITLE_CROP_Y_FRAC[1] * h)
    crop = np.array(img)[y0:y1, :]
    # ponytail: EasyOCR's own detector knobs, tuned against the 130 augmented
    # proxy images from Bet C -- mag_ratio upscales internally (this crop is
    # a sliver of a 200x279 thumbnail), and the lower thresholds catch more
    # blurred/warped text. Measured 33.8% -> 36.9% usable-OCR coverage on
    # that set with no drop in match correctness (43/48 usable still matched
    # the true name, vs 41/44 at defaults).
    results = get_ocr_reader().readtext(crop, mag_ratio=3.0, low_text=0.25, text_threshold=0.4)
    kept = [(bbox, text, conf) for bbox, text, conf in results if conf >= OCR_MIN_CONFIDENCE]
    if not kept:
        return "", 0.0
    kept.sort(key=lambda r: min(pt[0] for pt in r[0]))  # left-to-right reading order
    text = " ".join(t for _, t, _ in kept)
    conf = float(np.mean([c for _, _, c in kept]))
    return text, conf


def ocr_name_scores(ocr_text: str, names: list[str]) -> dict[str, float]:
    """Fuzzy match (edit-distance based, not exact string match -- real OCR
    from photos has errors) of ocr_text against every candidate name.
    Returns a 0-1 affinity score per name, comparable to a normalized
    visual score vector."""
    from rapidfuzz import fuzz
    if not ocr_text:
        return {n: 0.0 for n in names}
    return {n: fuzz.token_sort_ratio(ocr_text, n) / 100.0 for n in names}


def _visual_scores(image_path: str, df: pd.DataFrame) -> dict[str, float]:
    """Full per-class visual score vector (not just top-k), normalized to
    [0, 1] so it's comparable to the OCR match vector.

    Uses embedding similarity (Bet A), not the fine-tuned checkpoint (Bet B).
    Tried Bet B first; on this dataset it's badly undertrained (2 epochs,
    frozen backbone, one real photo per class at most) and measured near
    -random on both the proxy subset (6.2%) and the real subset (11.1%),
    while Bet A measured 100% on the real subset. Fusing OCR on top of a
    near-random visual signal wouldn't fairly test the fusion hypothesis --
    Bet A is "whichever of A/B is available" in the sense that matters."""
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
        # Failure branch: no usable OCR text for this image. Fall back to
        # pure visual signal rather than fusing in a garbage OCR score.
        order = sorted(names, key=lambda n: -visual_scores[n])[:k]
        return [(n, visual_scores[n]) for n in order]

    ocr_scores = ocr_name_scores(ocr_text, names)
    fused = {
        n: (1 - OCR_FUSION_WEIGHT) * visual_scores[n] + OCR_FUSION_WEIGHT * ocr_scores[n]
        for n in names
    }
    order = sorted(names, key=lambda n: -fused[n])[:k]
    return [(n, fused[n]) for n in order]


# ---------------------------------------------------------------------------
# Public interface required by other files.
# ---------------------------------------------------------------------------

def predict_topk(image_path: str, k: int = 5, mode: str = "embed") -> list[tuple[str, float]]:
    df = load_manifest()

    if mode == "ocr_fusion":
        return predict_topk_ocr_fusion(image_path, k, df)

    if mode == "finetune" and os.path.exists(CKPT_PATH):
        ckpt = torch.load(CKPT_PATH, map_location="cpu")
        names = ckpt["class_names"]
        m = build_finetune_model(len(names))
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        with torch.no_grad():
            x = load_image_tensor(image_path, augment=False).unsqueeze(0)
            probs = torch.softmax(m(x), dim=1).squeeze(0).numpy()
        order = np.argsort(-probs)[:k]
        return [(names[i], float(probs[i])) for i in order]

    # embed mode (also the fallback when no finetune checkpoint exists yet)
    index, names = build_index(df)
    query_emb = embed_image(image_path, augment=False)
    return _topk_from_embedding(query_emb, index, names, k)


# ---------------------------------------------------------------------------
# Smoke tests.
# ---------------------------------------------------------------------------

def run_embed_smoke_test(k: int = 5, seed: int | None = None) -> float:
    if seed is not None:
        import random
        random.seed(seed)
        np.random.seed(seed)
        # Albumentations >=2.x's Compose owns its own RNG; np.random.seed()
        # doesn't reach it. Without this line "seeded" draws aren't reproducible.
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

    print("SMOKE TEST ONLY: classifying augmented (warped/blurred/occluded) "
          "copies of the canonical images against the canonical index. "
          "No real card photos exist yet, so this is NOT a real-world accuracy number.")
    print(f"[embed] top-{k} smoke-test accuracy: {acc:.3f} ({correct}/{len(df)})")
    return acc


def run_finetune_smoke_test(max_epochs: int = 2, time_budget_sec: int = 15 * 60):
    df = load_manifest()
    train_df, val_df, used_real_photos = get_val_split(df)
    names = sorted(df["name"].unique().tolist())
    name_to_idx = {n: i for i, n in enumerate(names)}

    if not used_real_photos:
        print("NOTE: no capture_type == 'photo' rows exist yet, so tonight's "
              "validation split is a stand-in using augmented copies of the "
              "same canonical images. Swap in real photos when available; "
              "get_val_split() already prefers them automatically.")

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
    print("WARNING: this accuracy number is meaningless until real card photos "
          "are added — it's measured against augmented-canonical stand-ins, "
          "not physical photos.")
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
