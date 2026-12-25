from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from phishguard.url_model.feature_extraction import (
    FEATURE_NAMES,
    extract_features_batch,
)
from phishguard.url_model.generalization_prepare import url_keys

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "data/processed/urls/v3"

SOURCES = [
    (1, "PhiUSIIL",
     "data/raw/urls/PhiUSIIL_Phishing_URL_Dataset.csv",
     "URL", "label", True),

    (2, "LegitPhish",
     "data/raw/urls/legitphish_v2_url_features_extracted1.csv",
     "URL", "ClassLabel", True),

    (4, "URL-Phish",
     "data/raw/urls/holdout/Dataset.csv",
     "url", "label", False),
]


def load_data():
    frames = []

    for bit, name, path, url_col, label_col, invert in SOURCES:
        df = pd.read_csv(
            ROOT / path,
            usecols=[url_col, label_col],
        )

        df.columns = ["url", "label"]

        df["label"] = pd.to_numeric(
            df["label"], errors="coerce"
        )

        df = df[df["label"].isin([0, 1])].copy()

        if invert:
            df["label"] = 1 - df["label"]

        df["label"] = df["label"].astype(int)
        df["source_mask"] = bit

        frames.append(df)
        print(f"{name}: {len(df)} lignes")

    return pd.concat(frames, ignore_index=True)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    df = load_data()
    initial_count = len(df)

    # Canonicalisation et groupes de domaines
    keys = [url_keys(url) for url in df["url"]]

    df[["canonical_url", "group"]] = pd.DataFrame(
        keys, index=df.index
    )

    df = df.dropna(
        subset=["canonical_url", "group"]
    ).copy()

    # Exclusion des labels contradictoires
    conflicts = (
        df.groupby("canonical_url")["label"]
        .transform("nunique") > 1
    )

    df = df.loc[~conflicts].copy()

    # Conservation de la provenance des doublons
    masks = (
        df[["canonical_url", "source_mask"]]
        .drop_duplicates()
        .groupby("canonical_url")["source_mask"]
        .sum()
    )

    df = df.drop_duplicates("canonical_url").copy()
    df["source_mask"] = df["canonical_url"].map(masks)
    df = df.reset_index(drop=True)

    print(f"Avant nettoyage : {initial_count}")
    print(f"Apres nettoyage : {len(df)}")

    # Extraction des features
    print("Extraction des 30 features...")

    X = extract_features_batch(df["url"])
    y = df["label"].to_numpy()
    groups = df["group"].to_numpy()
    sources = df["source_mask"].to_numpy()

    assert np.isfinite(X).all()

    # Division par groupes de domaines : environ 70/15/15
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.30,
        random_state=42,
    )

    train_idx, temp_idx = next(
        splitter.split(X, y, groups)
    )

    splitter2 = GroupShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=42,
    )

    val, test = next(
        splitter2.split(
            X[temp_idx],
            y[temp_idx],
            groups[temp_idx],
        )
    )

    splits = {
        "train": train_idx,
        "val": temp_idx[val],
        "test": temp_idx[test],
    }

    train_groups = set(groups[splits["train"]])
    val_groups = set(groups[splits["val"]])
    test_groups = set(groups[splits["test"]])

    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)

    for name, idx in splits.items():
        print(f"\n{name}: {len(idx)} URL")
        print(pd.Series(y[idx]).value_counts())

        for bit, source_name, *_ in SOURCES:
            mask = (sources[idx] & bit) != 0
            counts = np.bincount(y[idx][mask], minlength=2)
            print(source_name, counts.tolist())

            if counts.min() == 0:
                raise ValueError(
                    f"Classe absente : {name}/{source_name}"
                )

    # Sauvegarde des partitions non standardisees
    for name, idx in splits.items():
        np.savez_compressed(
            OUTPUT / f"{name}.npz",
            X=X[idx],
            y=y[idx],
            groups=groups[idx].astype(str),
            source_mask=sources[idx],
            feature_names=np.asarray(FEATURE_NAMES),
        )

    print("\nPreparation V3 terminee.")


if __name__ == "__main__":
    main()