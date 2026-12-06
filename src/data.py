from pathlib import Path
import pandas as pd
from src.preprocessing import clean_text

# The raw Kaggle CSVs have no header row, so we assign clean column names
COLUMNS = ["id", "entity", "label", "tweet"]


def load_dataset(
    data_dir: str = "data",
    binary_only: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Load training and holdout validation CSVs, eliminate train-validation ID leakage,
    and return clean DataFrames plus a leakage audit summary.
    """
    base_path = Path(data_dir)
    train_path = base_path / "twitter_training.csv"
    val_path = base_path / "twitter_validation.csv"

    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            f"Could not find 'twitter_training.csv' and 'twitter_validation.csv' "
            f"inside '{base_path.resolve()}'."
        )

    train_df = pd.read_csv(
        train_path, header=None, names=COLUMNS, encoding="utf-8", low_memory=False
    )
    val_df = pd.read_csv(
        val_path, header=None, names=COLUMNS, encoding="utf-8", low_memory=False
    )

    # 1. Drop missing tweets/labels BEFORE converting to string (avoids literal "nan")
    train_df = train_df.dropna(subset=["tweet", "label"]).copy()
    val_df = val_df.dropna(subset=["tweet", "label"]).copy()

    for df in (train_df, val_df):
        df["tweet"] = df["tweet"].astype(str).str.strip()
        df["label"] = df["label"].astype(str).str.strip()

    # 2. DATA LEAKAGE FIX: Remove any tweet ID from training that exists in validation
    val_ids = set(val_df["id"])
    leaked_ids = set(train_df["id"]).intersection(val_ids)
    rows_before_purge = len(train_df)
    train_df = train_df[~train_df["id"].isin(val_ids)].copy()
    rows_removed_for_leakage = rows_before_purge - len(train_df)

    audit_info = {
        "total_validation_ids": len(val_ids),
        "overlapping_ids_purged_from_train": len(leaked_ids),
        "train_rows_purged_for_leakage": int(rows_removed_for_leakage),
    }

    # 3. Keep clear Positive & Negative classes for crisp binary training
    #    (Borderline/Neutral tweets are handled at inference via the 65% confidence gate)
    if binary_only:
        valid_labels = {"Positive", "Negative"}
        train_df = train_df[train_df["label"].isin(valid_labels)].copy()
        val_df = val_df[val_df["label"].isin(valid_labels)].copy()

    # 4. Drop exact duplicate (id, tweet) rows and tweets that become empty after cleaning
    train_df = train_df.drop_duplicates(subset=["id", "tweet"]).copy()
    train_df = train_df[train_df["tweet"].map(clean_text).str.len() > 0].reset_index(drop=True)
    val_df = val_df[val_df["tweet"].str.len() > 0].reset_index(drop=True)

    return train_df, val_df, audit_info


if __name__ == "__main__":
    train_df, val_df, audit = load_dataset()
    overlap_after = set(train_df["id"]).intersection(set(val_df["id"]))

    print("--- Leakage-Free Dataset Audit ---")
    print(f"Leaked validation IDs purged from train : {audit['overlapping_ids_purged_from_train']} / {audit['total_validation_ids']}")
    print(f"Training rows removed due to leakage    : {audit['train_rows_purged_for_leakage']:,}")
    print(f"Overlap remaining between train & val   : {len(overlap_after)} (MUST be 0!)")
    print(f"\nClean Train rows      : {len(train_df):,} ({train_df['id'].nunique():,} unique IDs)")
    print(f"Clean Holdout Val rows: {len(val_df):,} ({val_df['id'].nunique():,} unique IDs)")
    print("\nTrain class counts:\n", train_df["label"].value_counts().to_string())
    print("\nValidation class counts:\n", val_df["label"].value_counts().to_string())