from pathlib import Path
import pandas as pd


# ============================================================
# EcoSense-AI v2
# Audio Duplicate Check - AUDIO DUPLICATE / DATA LEAKAGE CHECK
# ============================================================


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(
    __import__("os").environ.get("ECOSENSE_ROOT", ".")
)

METADATA_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "metadata"
)

SPLIT_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "splits"
)


FSC22_INVENTORY = (
    METADATA_DIR
    / "FSC22_inventory.csv"
)

ESC50_INVENTORY = (
    METADATA_DIR
    / "ESC50_inventory.csv"
)


# ============================================================
# 2. LOAD INVENTORIES
# ============================================================

def load_inventory(path, name):

    print(f"\nReading {name}:")
    print(path)

    if not path.exists():

        raise FileNotFoundError(
            f"File not found:\n{path}"
        )

    df = pd.read_csv(path)

    print(
        f"{name} rows:",
        len(df)
    )

    return df


# ============================================================
# 3. CHECK REQUIRED COLUMNS
# ============================================================

def check_required_columns(
    df,
    name
):

    required = [
        "filepath",
        "original_class",
        "md5"
    ]

    print(
        f"\nChecking columns for {name}..."
    )

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:

        print(
            "ERROR: Missing columns:",
            missing
        )

        return False

    print(
        "PASS: Required columns present."
    )

    return True


# ============================================================
# 4. REMOVE EMPTY HASHES
# ============================================================

def prepare_hash_data(
    df,
    name
):

    print(
        f"\nPreparing MD5 hashes for {name}..."
    )

    df = df.copy()

    df["md5"] = (
        df["md5"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    valid = df[
        df["md5"] != ""
    ].copy()

    invalid_count = (
        len(df) - len(valid)
    )

    print(
        "Total records:",
        len(df)
    )

    print(
        "Records with MD5:",
        len(valid)
    )

    print(
        "Records without MD5:",
        invalid_count
    )

    return valid


# ============================================================
# 5. FIND DUPLICATES WITHIN DATASET
# ============================================================

def find_internal_duplicates(
    df,
    dataset_name
):

    print("\n")
    print("=" * 70)
    print(
        f"{dataset_name} - INTERNAL DUPLICATE CHECK"
    )
    print("=" * 70)

    duplicate_mask = (
        df["md5"].duplicated(
            keep=False
        )
    )

    duplicates = df[
        duplicate_mask
    ].copy()

    if duplicates.empty:

        print(
            "\nPASS: No identical audio files found."
        )

        return duplicates

    print(
        "\nWARNING:"
    )

    print(
        "Identical MD5 hashes found:",
        duplicates["md5"].nunique()
    )

    print(
        "Affected records:",
        len(duplicates)
    )

    print(
        "\nDuplicate groups:"
    )

    grouped = duplicates.groupby(
        "md5"
    )

    for md5, group in grouped:

        print("\nMD5:", md5)

        for _, row in group.iterrows():

            print(
                "  Class:",
                row["original_class"]
            )

            print(
                "  File:",
                row["filepath"]
            )

    return duplicates


# ============================================================
# 6. CHECK CROSS-DATASET DUPLICATES
# ============================================================

def find_cross_dataset_duplicates(
    fsc22,
    esc50
):

    print("\n")
    print("=" * 70)
    print("FSC22 ↔ ESC-50 CROSS-DATASET DUPLICATE CHECK")
    print("=" * 70)

    fsc_hashes = set(
        fsc22["md5"]
    )

    esc_hashes = set(
        esc50["md5"]
    )

    common_hashes = (
        fsc_hashes
        &
        esc_hashes
    )

    if not common_hashes:

        print(
            "\nPASS: No identical audio files found across FSC22 and ESC-50."
        )

        return

    print(
        "\nWARNING:"
    )

    print(
        "Common MD5 hashes:",
        len(common_hashes)
    )

    for md5 in sorted(
        common_hashes
    ):

        print("\nMD5:", md5)

        fsc_group = fsc22[
            fsc22["md5"] == md5
        ]

        esc_group = esc50[
            esc50["md5"] == md5
        ]

        print("\nFSC22:")

        for _, row in fsc_group.iterrows():

            print(
                "  Class:",
                row["original_class"]
            )

            print(
                "  File:",
                row["filepath"]
            )

        print("\nESC-50:")

        for _, row in esc_group.iterrows():

            print(
                "  Class:",
                row["original_class"]
            )

            print(
                "  File:",
                row["filepath"]
            )


# ============================================================
# 7. CHECK DUPLICATE HASH + DIFFERENT CLASS
# ============================================================

def check_duplicate_labels(
    df,
    dataset_name
):

    print("\n")
    print("=" * 70)
    print(
        f"{dataset_name} - DUPLICATE LABEL CHECK"
    )
    print("=" * 70)

    grouped = (
        df.groupby("md5")[
            "original_class"
        ]
        .nunique()
    )

    conflicting_hashes = (
        grouped[grouped > 1]
    )

    if conflicting_hashes.empty:

        print(
            "\nPASS: No duplicate audio has conflicting labels."
        )

        return

    print(
        "\nWARNING:"
    )

    print(
        "Duplicate audio groups with different labels:",
        len(conflicting_hashes)
    )

    for md5 in conflicting_hashes.index:

        group = df[
            df["md5"] == md5
        ]

        print("\nMD5:", md5)

        print(
            group[
                [
                    "original_class",
                    "filepath"
                ]
            ].to_string(
                index=False
            )
        )


# ============================================================
# 8. CHECK SPLIT LEAKAGE USING MD5
# ============================================================

def check_split_hash_leakage(
    dataset_name
):

    print("\n")
    print("=" * 70)
    print(
        f"{dataset_name} - SPLIT MD5 LEAKAGE CHECK"
    )
    print("=" * 70)

    split_files = {

        "train":
            SPLIT_DIR
            / f"{dataset_name}_train.csv",

        "validation":
            SPLIT_DIR
            / f"{dataset_name}_val.csv",

        "test":
            SPLIT_DIR
            / f"{dataset_name}_test.csv"
    }

    data = {}

    for split, path in split_files.items():

        if not path.exists():

            print(
                "ERROR: Missing:",
                path
            )

            return

        df = pd.read_csv(path)

        df["md5"] = (
            df["md5"]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.lower()
        )

        data[split] = set(
            df.loc[
                df["md5"] != "",
                "md5"
            ]
        )

        print(
            f"{split.capitalize()} hashes:",
            len(data[split])
        )

    train_val = (
        data["train"]
        &
        data["validation"]
    )

    train_test = (
        data["train"]
        &
        data["test"]
    )

    val_test = (
        data["validation"]
        &
        data["test"]
    )

    print(
        "\nTrain ∩ Validation:",
        len(train_val)
    )

    print(
        "Train ∩ Test:",
        len(train_test)
    )

    print(
        "Validation ∩ Test:",
        len(val_test)
    )

    if (
        len(train_val) == 0
        and len(train_test) == 0
        and len(val_test) == 0
    ):

        print(
            "\nPASS: No MD5-based split leakage detected."
        )

    else:

        print(
            "\nFAIL: Identical audio exists across splits."
        )


# ============================================================
# 9. MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 70)
    print("EcoSense-AI v2 - Audio Duplicate Check")
    print("AUDIO DUPLICATE / DATA LEAKAGE CHECK")
    print("=" * 70)

    print("\nProject root:")
    print(PROJECT_ROOT)

    # --------------------------------------------------------
    # Load inventories
    # --------------------------------------------------------

    fsc22 = load_inventory(
        FSC22_INVENTORY,
        "FSC22"
    )

    esc50 = load_inventory(
        ESC50_INVENTORY,
        "ESC-50"
    )

    # --------------------------------------------------------
    # Check columns
    # --------------------------------------------------------

    fsc_ok = check_required_columns(
        fsc22,
        "FSC22"
    )

    esc_ok = check_required_columns(
        esc50,
        "ESC-50"
    )

    if not fsc_ok or not esc_ok:

        print(
            "\nERROR: Required columns missing."
        )

        print(
            "STOP."
        )

        return

    # --------------------------------------------------------
    # Prepare hashes
    # --------------------------------------------------------

    fsc22_hash = prepare_hash_data(
        fsc22,
        "FSC22"
    )

    esc50_hash = prepare_hash_data(
        esc50,
        "ESC-50"
    )

    # --------------------------------------------------------
    # Internal duplicate checks
    # --------------------------------------------------------

    fsc_duplicates = (
        find_internal_duplicates(
            fsc22_hash,
            "FSC22"
        )
    )

    esc_duplicates = (
        find_internal_duplicates(
            esc50_hash,
            "ESC-50"
        )
    )

    # --------------------------------------------------------
    # Duplicate label checks
    # --------------------------------------------------------

    check_duplicate_labels(
        fsc22_hash,
        "FSC22"
    )

    check_duplicate_labels(
        esc50_hash,
        "ESC-50"
    )

    # --------------------------------------------------------
    # Cross dataset duplicate check
    # --------------------------------------------------------

    find_cross_dataset_duplicates(
        fsc22_hash,
        esc50_hash
    )

    # --------------------------------------------------------
    # Split leakage
    # --------------------------------------------------------

    check_split_hash_leakage(
        "FSC22"
    )

    check_split_hash_leakage(
        "ESC50"
    )

    # --------------------------------------------------------
    # Final message
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("Audio Duplicate Check COMPLETE")
    print("=" * 70)

    print(
        "\nNo files were modified."
    )

    print(
        "No audio files were deleted."
    )

    print(
        "No CSV split files were modified."
    )

    print(
        "\nReview the results above before proceeding."
    )


if __name__ == "__main__":

    main()