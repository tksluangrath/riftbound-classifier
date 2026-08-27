"""Small evaluation toolkit for a ~30-50 class, ~5-8 photos/class classifier.

Plain functions on numpy arrays / lists of labels - no classes, no config.
"""
import os
import tempfile

import numpy as np
import torch
from PIL import Image
from scipy.stats import norm
from sklearn.metrics import confusion_matrix, f1_score

import model as model_mod


def wilson_ci(successes, n, confidence=0.95):
    """Per-class accuracy CI when n is tiny (~5-8 photos/class) - normal
    approximation (p +/- z*stderr) is unreliable that small, Wilson isn't."""
    if n == 0:
        return (0.0, 0.0)
    z = norm.ppf(1 - (1 - confidence) / 2)
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def bootstrap_accuracy_ci(y_true, y_pred, n_boot=2000, confidence=0.95, seed=0):
    """Overall accuracy CI when you only have a point estimate (~200 preds)
    and want to know how much that number could shift on a different sample."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    correct = (y_true == y_pred).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_accs = correct[idx].mean(axis=1)
    lo = (1 - confidence) / 2 * 100
    hi = (1 + confidence) / 2 * 100
    return (np.percentile(boot_accs, lo), np.percentile(boot_accs, hi))


def mcnemar_test(y_true, y_pred_a, y_pred_b):
    """Compare two model checkpoints on the SAME test set (paired predictions,
    not independent samples) - use this instead of a two-proportion z-test."""
    from scipy.stats import binomtest
    y_true = np.asarray(y_true)
    correct_a = np.asarray(y_pred_a) == y_true
    correct_b = np.asarray(y_pred_b) == y_true
    # b: a right, b wrong; c: a wrong, b right
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    n = b + c
    if n == 0:
        return 1.0
    return binomtest(min(b, c), n, 0.5).pvalue


def confusion_and_macro_f1(y_true, y_pred, labels=None):
    """Uneven per-class photo counts make plain accuracy misleading - use
    this to see per-class errors and a class-frequency-agnostic score."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    macro_f1 = f1_score(y_true, y_pred, labels=labels, average="macro")
    return cm, macro_f1


# ---------------------------------------------------------------------------
# Phase-1 report: proxy (canonical-only classes, augmented) vs. real
# (classes with a capture_type="photo" row) split, for the embed and
# finetune modes, on identical augmented images per draw so embed-vs-finetune
# McNemar comparisons stay validly paired. Index/checkpoint are built once
# and reused -- predict_topk() rebuilds them per call, too slow for the
# hundreds of queries here.
# ---------------------------------------------------------------------------

def _embed_predict5(query_path, index, names, k=5):
    query_emb = model_mod.embed_image(query_path, augment=False)
    return model_mod._topk_from_embedding(query_emb, index, names, k)


def _load_finetune_model():
    ckpt = torch.load(model_mod.CKPT_PATH, map_location="cpu")
    names = ckpt["class_names"]
    m = model_mod.build_finetune_model(len(names))
    m.load_state_dict(ckpt["state_dict"])
    m.eval()
    return m, names


def _finetune_predict5(query_path, ft_model, class_names, k=5):
    x = model_mod.load_image_tensor(query_path, augment=False).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(ft_model(x), dim=1).squeeze(0).numpy()
    order = np.argsort(-probs)[:k]
    return [(class_names[i], float(probs[i])) for i in order]


def run_phase1_predictions(n_draws=5, seed0=0):
    """Returns predictions for both modes, split into proxy (augmented
    canonical, n_draws seeded draws, pooled) and real (actual photo rows,
    unaugmented) subsets. Real-subset embed predictions exclude the queried
    row from its own reference index (leave-one-out) -- otherwise a real
    photo sitting in the index would trivially match itself."""
    df = model_mod.load_manifest()
    canonical_df = df[df["capture_type"] == "canonical"].reset_index(drop=True)
    photo_df = df[df["capture_type"] == "photo"].reset_index(drop=True)
    real_names = set(photo_df["name"])
    has_ckpt = os.path.exists(model_mod.CKPT_PATH)
    modes = ["embed", "finetune"] if has_ckpt else ["embed"]

    index, names = model_mod.build_index(df)
    ft_model, ft_names = _load_finetune_model() if has_ckpt else (None, None)

    result = {m: {"proxy": {"card_ids": [], "true": [], "pred": [], "is_real_class": []},
                  "real": {"card_ids": [], "true": [], "pred": []}}
              for m in modes}
    proxy_top5_draws = {m: [] for m in modes}

    with tempfile.TemporaryDirectory() as tmpdir:
        for seed in range(seed0, seed0 + n_draws):
            np.random.seed(seed)
            model_mod.AUGMENT.set_random_seed(seed)  # see model.py note: Compose has its own RNG
            correct5 = {m: 0 for m in modes}
            for _, row in canonical_df.iterrows():
                img = np.array(Image.open(row["abs_path"]).convert("RGB"))
                aug = model_mod.AUGMENT(image=img)["image"]
                tmp_path = f"{tmpdir}/{row['card_id']}_s{seed}.jpg"
                Image.fromarray(aug).save(tmp_path)
                for m in modes:
                    preds5 = (_embed_predict5(tmp_path, index, names)
                              if m == "embed" else
                              _finetune_predict5(tmp_path, ft_model, ft_names))
                    pred_names5 = [n for n, _ in preds5]
                    if row["name"] in pred_names5:
                        correct5[m] += 1
                    result[m]["proxy"]["card_ids"].append(row["card_id"])
                    result[m]["proxy"]["true"].append(row["name"])
                    result[m]["proxy"]["pred"].append(pred_names5[0])
                    result[m]["proxy"]["is_real_class"].append(row["name"] in real_names)
            for m in modes:
                proxy_top5_draws[m].append(correct5[m] / len(canonical_df))

        correct5_real = {m: 0 for m in modes}
        for _, row in photo_df.iterrows():
            manifest_idx = df.index[df["card_id"] == row["card_id"]][0]
            for m in modes:
                if m == "embed":
                    sub = df.drop(index=manifest_idx)
                    loo_index, loo_names = model_mod.build_index(sub)
                    preds5 = _embed_predict5(row["abs_path"], loo_index, loo_names)
                else:
                    preds5 = _finetune_predict5(row["abs_path"], ft_model, ft_names)
                pred_names5 = [n for n, _ in preds5]
                if row["name"] in pred_names5:
                    correct5_real[m] += 1
                result[m]["real"]["card_ids"].append(row["card_id"])
                result[m]["real"]["true"].append(row["name"])
                result[m]["real"]["pred"].append(pred_names5[0])

    result["_meta"] = {
        "has_ckpt": has_ckpt,
        "proxy_top5_draws": proxy_top5_draws,
        "real_top5_acc": {m: (correct5_real[m] / len(photo_df) if len(photo_df) else 0.0) for m in modes},
        "n_canonical": len(canonical_df), "n_photo": len(photo_df),
    }
    return result


def phase1_report(result):
    """Prints the Wilson/bootstrap/McNemar/confusion breakdown, split proxy
    vs. real, for every mode present in `result`."""
    modes = [m for m in ("embed", "finetune") if m in result]
    meta = result["_meta"]

    for m in modes:
        draws = meta["proxy_top5_draws"][m]
        print(f"\n=== [{m}] proxy top-5 accuracy, {len(draws)} draws: "
              f"mean={np.mean(draws):.3f}, range=({min(draws):.3f}, {max(draws):.3f}) ===")
        real_acc = meta["real_top5_acc"].get(m)
        n_photo = meta["n_photo"]
        if real_acc is not None:
            print(f"[{m}] real subset (n={n_photo}) top-5 accuracy: {real_acc:.3f}")

    for m in modes:
        for subset in ("proxy", "real"):
            true = result[m][subset]["true"]
            pred = result[m][subset]["pred"]
            if not true:
                continue
            classes = sorted(set(true))
            print(f"\n=== [{m}/{subset}] per-class Wilson CIs (n={len(true)} predictions) ===")
            for cls in classes:
                idx = [i for i, t in enumerate(true) if t == cls]
                n = len(idx)
                successes = sum(1 for i in idx if pred[i] == cls)
                lo, hi = wilson_ci(successes, n)
                print(f"  {cls}: {successes}/{n}  95% CI = ({lo:.3f}, {hi:.3f})")

            acc = sum(1 for t, p in zip(true, pred) if t == p) / len(true)
            lo, hi = bootstrap_accuracy_ci(true, pred, seed=0)
            print(f"[{m}/{subset}] top-1 accuracy = {acc:.3f}, bootstrap 95% CI = ({lo:.3f}, {hi:.3f})")
            if subset == "real":
                print(f"[{m}/{subset}] CAUTION: n={len(true)} is small; treat this CI as wide/rough, not precise.")

            cm, macro_f1 = confusion_and_macro_f1(true, pred, labels=classes)
            print(f"[{m}/{subset}] macro F1 = {macro_f1:.3f}")

    if "embed" in result and "finetune" in result:
        for subset in ("proxy", "real"):
            true_a = result["embed"][subset]["true"]
            pred_a = result["embed"][subset]["pred"]
            pred_b = result["finetune"][subset]["pred"]
            if not true_a:
                continue
            p = mcnemar_test(true_a, pred_a, pred_b)
            note = " (n small -- UNDERPOWERED, do not use alone to conclude a winner)" if subset == "real" else ""
            print(f"\n=== McNemar's (embed vs finetune, {subset} subset, n={len(true_a)}): p = {p:.6g}{note} ===")


if __name__ == "__main__":
    # synthetic data - independent of model.py / scrape.py
    classes = ["ashe", "jinx", "vi", "ekko"]
    rng = np.random.default_rng(42)
    y_true = rng.choice(classes, size=40)

    # model A: ~80% accurate
    y_pred_a = np.where(rng.random(40) < 0.8, y_true, rng.choice(classes, size=40))
    # model B: ~65% accurate, correlated with A (same test set)
    y_pred_b = np.where(rng.random(40) < 0.65, y_true, rng.choice(classes, size=40))

    print("=== Wilson CI (per-class) ===")
    for cls in classes[:2]:
        mask = y_true == cls
        n = mask.sum()
        successes = int((y_pred_a[mask] == cls).sum())
        lo, hi = wilson_ci(successes, n)
        print(f"{cls}: {successes}/{n} correct, 95% CI = ({lo:.3f}, {hi:.3f})")

    print("\n=== Bootstrap CI (overall accuracy, model A) ===")
    lo, hi = bootstrap_accuracy_ci(y_true, y_pred_a)
    acc = (y_true == y_pred_a).mean()
    print(f"accuracy = {acc:.3f}, 95% CI = ({lo:.3f}, {hi:.3f})")

    print("\n=== McNemar's test (model A vs model B) ===")
    p = mcnemar_test(y_true, y_pred_a, y_pred_b)
    print(f"p-value = {p:.4f}")

    print("\n=== Confusion matrix + macro F1 (model A) ===")
    cm, macro_f1 = confusion_and_macro_f1(y_true, y_pred_a, labels=classes)
    print("labels:", classes)
    print(cm)
    print(f"macro F1 = {macro_f1:.3f}")
