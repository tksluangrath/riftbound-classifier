import os
import pandas as pd
import pytest

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(REPO_ROOT, "data", "manifest.csv")


def load_manifest():
    return pd.read_csv(MANIFEST)


def check_no_leakage(train_ids, test_ids):
    """Assert two id sets share no members. Raises AssertionError on overlap."""
    overlap = set(train_ids) & set(test_ids)
    assert not overlap, f"train/test leakage detected: {overlap}"


def test_no_duplicate_card_ids():
    df = load_manifest()
    dupes = df["card_id"][df["card_id"].duplicated()].tolist()
    assert not dupes, f"duplicate card_id values: {dupes}"


def test_no_null_name_or_local_path():
    df = load_manifest()
    assert df["name"].notna().all() and (df["name"].str.strip() != "").all()
    assert df["local_path"].notna().all() and (df["local_path"].str.strip() != "").all()


def test_local_paths_exist_on_disk():
    df = load_manifest()
    missing = [p for p in df["local_path"] if not os.path.exists(os.path.join(REPO_ROOT, p))]
    assert not missing, f"missing image files: {missing}"


def test_no_leakage_helper_catches_real_overlap():
    # prove the leak-detection logic actually fires, not just trivially passes
    with pytest.raises(AssertionError):
        check_no_leakage(train_ids=["card_000", "card_001"], test_ids=["card_001", "card_002"])
    # and confirm it's silent when there's genuinely no overlap
    check_no_leakage(train_ids=["card_000"], test_ids=["card_001"])


def test_no_leakage_between_canonical_and_photo_splits():
    """Canonical rows are today's train-candidates, photo rows (once they
    exist) are the real-photo test set. No card_id or local_path may appear
    in both groups, or reported accuracy would be fraudulent."""
    df = load_manifest()
    train_df = df[df["capture_type"] == "canonical"]
    test_df = df[df["capture_type"] == "photo"]

    check_no_leakage(train_df["card_id"], test_df["card_id"])
    check_no_leakage(train_df["local_path"], test_df["local_path"])
