from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split


# ============================================================
# EcoSense-AI v2
# Common-13 Split Creation - CREATE COMMON 13-CLASS DATASET SPLITS
# ============================================================


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(
    __import__("os").environ.get("ECOSENSE_ROOT", ".")
)

METADATA_DIR = PROJECT_ROOT / "datasets" / "metadata"

SPLIT_DIR = PROJECT_ROOT / "datasets" / "splits"

SPLIT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


FSC22_FILE = METADATA_DIR / "FSC22_inventory.csv"
ESC50_FILE = METADATA_DIR / "ESC50_inventory.csv"


# ============================================================
# 2. RANDOM SEED
# ============================================================

RANDOM_SEED = 42


# ============================================================
# 3. THE 13 COMMON CLASSES
# ============================================================

COMMON_CLASSES = {

    "Chainsaw": "chainsaw",

    "Clapping": "clapping",

    "Footsteps": "footsteps",

    "Frog": "frog",

    "Handsaw": "hand_saw",

    "Helicopter": "helicopter",

    "Rain": "rain",

    "Thunderstorm": "thunderstorm",

    "WaterDrops": "water_drops",

    "Wind": "wind",

    "BirdChirping": "chirping_birds",

    "Firework": "fireworks",

    "Insect": "insects"
}


# ============================================================
# 4. LOAD INVENTORIES
# ============================================================

def load_data():

    print("\n" + "=" * 70)
    print("LOADING INVENTORIES")
    print("=" * 70)

    print("\nFSC22:")
    print(FSC22_FILE)

    print("\nESC-50:")
    print(ESC50_FILE)

    if not FSC22_FILE.exists():

        raise FileNotFoundError(
            f"FSC22 inventory not found:\n{FSC22_FILE}"
        )

    if not ESC50_FILE.exists():

        raise FileNotFoundError(
            f"ESC-50 inventory not found:\n{ESC50_FILE}"
        )

    fsc22 = pd.read_csv(FSC22_FILE)

    esc50 = pd.read_csv(ESC50_FILE)

    print("\nFSC22 rows:", len(fsc22))
    print("ESC-50 rows:", len(esc50))

    return fsc22, esc50


# ============================================================
# 5. FILTER FSC22
# ============================================================

def prepare_fsc22(fsc22):

    print("\n" + "=" * 70)
    print("PREPARING FSC22")
    print("=" * 70)

    selected_classes = list(
        COMMON_CLASSES.keys()
    )

    data = fsc22[
        fsc22["original_class"].isin(
            selected_classes
        )
    ].copy()

    # Convert FSC22 class names to unified class names.

    data["unified_class"] = (
        data["original_class"]
        .map(COMMON_CLASSES)
    )

    data["dataset"] = "FSC22"

    print("\nSelected classes:", len(
        data["original_class"].unique()
    ))

    print(
        "\nRecordings selected:",
        len(data)
    )

    print("\nClass distribution:")

    print(
        data["unified_class"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    return data


# ============================================================
# 6. SPLIT FSC22
# ============================================================

def split_fsc22(data):

    print("\n" + "=" * 70)
    print("CREATING FSC22 SPLIT")
    print("=" * 70)

    train_parts = []
    val_parts = []
    test_parts = []

    for class_name, group in data.groupby(
        "unified_class"
    ):

        # First:
        # 70% train
        # 30% temporary

        train, temporary = train_test_split(
            group,
            test_size=0.30,
            random_state=RANDOM_SEED,
            shuffle=True
        )

        # Split temporary:
        # 15% validation
        # 15% test

        val, test = train_test_split(
            temporary,
            test_size=0.50,
            random_state=RANDOM_SEED,
            shuffle=True
        )

        train = train.copy()
        val = val.copy()
        test = test.copy()

        train["split"] = "train"
        val["split"] = "validation"
        test["split"] = "test"

        train_parts.append(train)
        val_parts.append(val)
        test_parts.append(test)

    train_df = pd.concat(
        train_parts,
        ignore_index=True
    )

    val_df = pd.concat(
        val_parts,
        ignore_index=True
    )

    test_df = pd.concat(
        test_parts,
        ignore_index=True
    )

    return train_df, val_df, test_df


# ============================================================
# 7. PREPARE ESC-50
# ============================================================

def prepare_esc50(esc50):

    print("\n" + "=" * 70)
    print("PREPARING ESC-50")
    print("=" * 70)

    selected_classes = list(
        COMMON_CLASSES.values()
    )

    data = esc50[
        esc50["original_class"].isin(
            selected_classes
        )
    ].copy()

    # Keep ESC-50's official folds.

    data["unified_class"] = (
        data["original_class"]
    )

    data["dataset"] = "ESC-50"

    print("\nSelected classes:", len(
        data["original_class"].unique()
    ))

    print(
        "\nRecordings selected:",
        len(data)
    )

    print("\nClass distribution:")

    print(
        data["unified_class"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nESC-50 fold distribution:")

    print(
        data["fold"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    return data


# ============================================================
# 8. SPLIT ESC-50
# ============================================================

def split_esc50(data):

    print("\n" + "=" * 70)
    print("CREATING ESC-50 SPLIT")
    print("=" * 70)

    # --------------------------------------------------------
    # Fold 1 = TEST
    # Fold 2 = VALIDATION
    # Folds 3,4,5 = TRAIN
    # --------------------------------------------------------

    train = data[
        data["fold"].isin([3, 4, 5])
    ].copy()

    val = data[
        data["fold"] == 2
    ].copy()

    test = data[
        data["fold"] == 1
    ].copy()

    train["split"] = "train"
    val["split"] = "validation"
    test["split"] = "test"

    print("\nTrain recordings:", len(train))
    print("Validation recordings:", len(val))
    print("Test recordings:", len(test))

    return train, val, test


# ============================================================
# 9. SAVE SPLITS
# ============================================================

def save_splits(
    fsc_train,
    fsc_val,
    fsc_test,
    esc_train,
    esc_val,
    esc_test
):

    print("\n" + "=" * 70)
    print("SAVING SPLIT FILES")
    print("=" * 70)

    fsc_train.to_csv(
        SPLIT_DIR / "FSC22_train.csv",
        index=False
    )

    fsc_val.to_csv(
        SPLIT_DIR / "FSC22_val.csv",
        index=False
    )

    fsc_test.to_csv(
        SPLIT_DIR / "FSC22_test.csv",
        index=False
    )

    esc_train.to_csv(
        SPLIT_DIR / "ESC50_train.csv",
        index=False
    )

    esc_val.to_csv(
        SPLIT_DIR / "ESC50_val.csv",
        index=False
    )

    esc_test.to_csv(
        SPLIT_DIR / "ESC50_test.csv",
        index=False
    )

    # Combined common-13 manifest.

    all_data = pd.concat(
        [
            fsc_train,
            fsc_val,
            fsc_test,
            esc_train,
            esc_val,
            esc_test
        ],
        ignore_index=True
    )

    all_data.to_csv(
        SPLIT_DIR / "common13_manifest.csv",
        index=False
    )

    print("\nFiles created:")

    print(
        SPLIT_DIR / "FSC22_train.csv"
    )

    print(
        SPLIT_DIR / "FSC22_val.csv"
    )

    print(
        SPLIT_DIR / "FSC22_test.csv"
    )

    print(
        SPLIT_DIR / "ESC50_train.csv"
    )

    print(
        SPLIT_DIR / "ESC50_val.csv"
    )

    print(
        SPLIT_DIR / "ESC50_test.csv"
    )

    print(
        SPLIT_DIR / "common13_manifest.csv"
    )


# ============================================================
# 10. SUMMARY
# ============================================================

def print_summary(
    fsc_train,
    fsc_val,
    fsc_test,
    esc_train,
    esc_val,
    esc_test
):

    print("\n" + "=" * 70)
    print("FINAL SPLIT SUMMARY")
    print("=" * 70)

    print("\nFSC22")

    print(
        "Train:",
        len(fsc_train)
    )

    print(
        "Validation:",
        len(fsc_val)
    )

    print(
        "Test:",
        len(fsc_test)
    )

    print(
        "Total:",
        len(fsc_train)
        + len(fsc_val)
        + len(fsc_test)
    )

    print("\nESC-50")

    print(
        "Train:",
        len(esc_train)
    )

    print(
        "Validation:",
        len(esc_val)
    )

    print(
        "Test:",
        len(esc_test)
    )

    print(
        "Total:",
        len(esc_train)
        + len(esc_val)
        + len(esc_test)
    )

    print("\nFSC22 class counts by split:")

    print(
        pd.crosstab(
            fsc_train["unified_class"],
            fsc_train["split"]
        ).to_string()
    )

    print("\nESC-50 class counts by split:")

    print(
        pd.crosstab(
            esc_train["unified_class"],
            esc_train["split"]
        ).to_string()
    )


# ============================================================
# 11. MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 70)
    print("EcoSense-AI v2 - Common-13 Split Creation")
    print("COMMON 13-CLASS SPLIT CREATION")
    print("=" * 70)

    print("\nProject root:")
    print(PROJECT_ROOT)

    print("\nSplit directory:")
    print(SPLIT_DIR)

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    fsc22, esc50 = load_data()

    # --------------------------------------------------------
    # FSC22
    # --------------------------------------------------------

    fsc22_common = prepare_fsc22(
        fsc22
    )

    (
        fsc_train,
        fsc_val,
        fsc_test
    ) = split_fsc22(
        fsc22_common
    )

    # --------------------------------------------------------
    # ESC-50
    # --------------------------------------------------------

    esc50_common = prepare_esc50(
        esc50
    )

    (
        esc_train,
        esc_val,
        esc_test
    ) = split_esc50(
        esc50_common
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    save_splits(
        fsc_train,
        fsc_val,
        fsc_test,
        esc_train,
        esc_val,
        esc_test
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print_summary(
        fsc_train,
        fsc_val,
        fsc_test,
        esc_train,
        esc_val,
        esc_test
    )

    print("\n" + "=" * 70)
    print("Common-13 Split Creation COMPLETE")
    print("=" * 70)

    print("\nOriginal audio files were NOT modified.")

    print("\nOriginal inventory files were NOT modified.")

    print("\nOnly CSV split manifests were created.")


if __name__ == "__main__":
    main()