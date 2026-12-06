from pathlib import Path
import pandas as pd


# ============================================================
# EcoSense-AI v2
# Common-13 Split Verification - VERIFY COMMON 13-CLASS DATASET SPLITS
# ============================================================


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(
    __import__("os").environ.get("ECOSENSE_ROOT", ".")
)

SPLIT_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "splits"
)


# ============================================================
# 2. EXPECTED FILES
# ============================================================

FILES = {

    "FSC22_train":
        SPLIT_DIR / "FSC22_train.csv",

    "FSC22_val":
        SPLIT_DIR / "FSC22_val.csv",

    "FSC22_test":
        SPLIT_DIR / "FSC22_test.csv",

    "ESC50_train":
        SPLIT_DIR / "ESC50_train.csv",

    "ESC50_val":
        SPLIT_DIR / "ESC50_val.csv",

    "ESC50_test":
        SPLIT_DIR / "ESC50_test.csv"
}


# ============================================================
# 3. EXPECTED CLASSES
# ============================================================

EXPECTED_CLASSES = [

    "chainsaw",
    "chirping_birds",
    "clapping",
    "fireworks",
    "footsteps",
    "frog",
    "hand_saw",
    "helicopter",
    "insects",
    "rain",
    "thunderstorm",
    "water_drops",
    "wind"
]


# ============================================================
# 4. LOAD CSV
# ============================================================

def load_csv(name, path):

    print(f"\nReading {name}:")
    print(path)

    if not path.exists():

        raise FileNotFoundError(
            f"File not found:\n{path}"
        )

    df = pd.read_csv(path)

    print("Rows:", len(df))

    return df


# ============================================================
# 5. CHECK REQUIRED COLUMNS
# ============================================================

def check_columns(df, name):

    required = [
        "filepath",
        "unified_class",
        "split"
    ]

    print(
        f"\nChecking required columns for {name}..."
    )

    for column in required:

        if column not in df.columns:

            print(
                f"ERROR: Missing column: {column}"
            )

            return False

    print("All required columns present.")

    return True


# ============================================================
# 6. CHECK FILE EXISTENCE
# ============================================================

def check_file_paths(df, name):

    print(
        f"\nChecking audio file paths for {name}..."
    )

    missing = []

    for path in df["filepath"]:

        if not isinstance(path, str) or not path.strip():

            missing.append(path)

            continue

        if not Path(path).exists():

            missing.append(path)

    if len(missing) == 0:

        print(
            "PASS: All audio files exist."
        )

        return True

    print(
        "FAIL: Missing audio files:",
        len(missing)
    )

    for path in missing[:10]:

        print("  ", path)

    return False


# ============================================================
# 7. CHECK CLASSES
# ============================================================

def check_classes(df, name):

    print(
        f"\nChecking classes for {name}..."
    )

    classes = sorted(
        df["unified_class"]
        .dropna()
        .unique()
    )

    print(
        "Number of classes:",
        len(classes)
    )

    print(
        "Classes:",
        classes
    )

    missing = set(EXPECTED_CLASSES) - set(classes)

    extra = set(classes) - set(EXPECTED_CLASSES)

    passed = True

    if missing:

        print(
            "FAIL: Missing classes:",
            sorted(missing)
        )

        passed = False

    if extra:

        print(
            "FAIL: Unexpected classes:",
            sorted(extra)
        )

        passed = False

    if passed:

        print(
            "PASS: Exactly the expected 13 classes."
        )

    return passed


# ============================================================
# 8. CHECK PER-CLASS COUNTS
# ============================================================

def check_class_counts(
    fsc_train,
    fsc_val,
    fsc_test,
    esc_train,
    esc_val,
    esc_test
):

    print("\n")
    print("=" * 70)
    print("PER-CLASS SPLIT COUNTS")
    print("=" * 70)

    print("\nFSC22:")

    fsc_counts = pd.DataFrame({

        "train":
            fsc_train["unified_class"]
            .value_counts(),

        "validation":
            fsc_val["unified_class"]
            .value_counts(),

        "test":
            fsc_test["unified_class"]
            .value_counts()
    }).fillna(0).astype(int)

    fsc_counts["total"] = (
        fsc_counts["train"]
        + fsc_counts["validation"]
        + fsc_counts["test"]
    )

    print(
        fsc_counts
        .sort_index()
        .to_string()
    )

    print("\nESC-50:")

    esc_counts = pd.DataFrame({

        "train":
            esc_train["unified_class"]
            .value_counts(),

        "validation":
            esc_val["unified_class"]
            .value_counts(),

        "test":
            esc_test["unified_class"]
            .value_counts()
    }).fillna(0).astype(int)

    esc_counts["total"] = (
        esc_counts["train"]
        + esc_counts["validation"]
        + esc_counts["test"]
    )

    print(
        esc_counts
        .sort_index()
        .to_string()
    )


# ============================================================
# 9. CHECK DUPLICATES WITHIN EACH SPLIT
# ============================================================

def check_internal_duplicates(df, name):

    print(
        f"\nChecking duplicate file paths within {name}..."
    )

    duplicates = df["filepath"].duplicated().sum()

    if duplicates == 0:

        print("PASS: No duplicate file paths.")

        return True

    print(
        "FAIL: Duplicate file paths:",
        duplicates
    )

    return False


# ============================================================
# 10. CHECK CROSS-SPLIT OVERLAP
# ============================================================

def check_split_overlap(
    train,
    val,
    test,
    dataset_name
):

    print("\n")
    print("-" * 70)
    print(
        f"CHECKING CROSS-SPLIT OVERLAP: {dataset_name}"
    )
    print("-" * 70)

    train_files = set(train["filepath"])
    val_files = set(val["filepath"])
    test_files = set(test["filepath"])

    train_val = train_files & val_files
    train_test = train_files & test_files
    val_test = val_files & test_files

    print(
        "Train ∩ Validation:",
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
            "PASS: No cross-split file overlap."
        )

        return True

    print(
        "FAIL: File overlap detected."
    )

    return False


# ============================================================
# 11. CHECK ESC-50 FOLDS
# ============================================================

def check_esc50_folds(
    train,
    val,
    test
):

    print("\n")
    print("=" * 70)
    print("ESC-50 FOLD VERIFICATION")
    print("=" * 70)

    train_folds = sorted(
        train["fold"]
        .dropna()
        .unique()
    )

    val_folds = sorted(
        val["fold"]
        .dropna()
        .unique()
    )

    test_folds = sorted(
        test["fold"]
        .dropna()
        .unique()
    )

    print(
        "\nTraining folds:",
        train_folds
    )

    print(
        "Validation folds:",
        val_folds
    )

    print(
        "Test folds:",
        test_folds
    )

    passed = True

    if train_folds != [3, 4, 5]:

        print(
            "FAIL: Training folds are incorrect."
        )

        passed = False

    if val_folds != [2]:

        print(
            "FAIL: Validation fold is incorrect."
        )

        passed = False

    if test_folds != [1]:

        print(
            "FAIL: Test fold is incorrect."
        )

        passed = False

    if passed:

        print(
            "PASS: ESC-50 folds are correctly assigned."
        )

    return passed


# ============================================================
# 12. CHECK SPLIT LABELS
# ============================================================

def check_split_labels(
    train,
    val,
    test,
    dataset_name
):

    print(
        f"\nChecking split labels for {dataset_name}..."
    )

    train_ok = (
        train["split"] == "train"
    ).all()

    val_ok = (
        val["split"] == "validation"
    ).all()

    test_ok = (
        test["split"] == "test"
    ).all()

    if train_ok and val_ok and test_ok:

        print(
            "PASS: Split labels are correct."
        )

        return True

    print(
        "FAIL: Incorrect split labels detected."
    )

    return False


# ============================================================
# 13. CHECK TOTALS
# ============================================================

def check_totals(
    fsc_train,
    fsc_val,
    fsc_test,
    esc_train,
    esc_val,
    esc_test
):

    print("\n")
    print("=" * 70)
    print("TOTAL COUNT VERIFICATION")
    print("=" * 70)

    fsc_total = (
        len(fsc_train)
        + len(fsc_val)
        + len(fsc_test)
    )

    esc_total = (
        len(esc_train)
        + len(esc_val)
        + len(esc_test)
    )

    print(
        "\nFSC22 split total:",
        fsc_total
    )

    print(
        "Expected FSC22:",
        975
    )

    print(
        "\nESC-50 split total:",
        esc_total
    )

    print(
        "Expected ESC-50:",
        520
    )

    passed = True

    if fsc_total != 975:

        print(
            "FAIL: FSC22 total is incorrect."
        )

        passed = False

    if esc_total != 520:

        print(
            "FAIL: ESC-50 total is incorrect."
        )

        passed = False

    if passed:

        print(
            "\nPASS: Total counts are correct."
        )

    return passed


# ============================================================
# 14. MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 70)
    print("EcoSense-AI v2 - Common-13 Split Verification")
    print("DATASET SPLIT VERIFICATION")
    print("=" * 70)

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    fsc_train = load_csv(
        "FSC22_train",
        FILES["FSC22_train"]
    )

    fsc_val = load_csv(
        "FSC22_val",
        FILES["FSC22_val"]
    )

    fsc_test = load_csv(
        "FSC22_test",
        FILES["FSC22_test"]
    )

    esc_train = load_csv(
        "ESC50_train",
        FILES["ESC50_train"]
    )

    esc_val = load_csv(
        "ESC50_val",
        FILES["ESC50_val"]
    )

    esc_test = load_csv(
        "ESC50_test",
        FILES["ESC50_test"]
    )

    all_passed = True

    # --------------------------------------------------------
    # Column checks
    # --------------------------------------------------------

    for name, df in [

        ("FSC22_train", fsc_train),
        ("FSC22_val", fsc_val),
        ("FSC22_test", fsc_test),
        ("ESC50_train", esc_train),
        ("ESC50_val", esc_val),
        ("ESC50_test", esc_test)

    ]:

        if not check_columns(df, name):

            all_passed = False

    # --------------------------------------------------------
    # File existence
    # --------------------------------------------------------

    for name, df in [

        ("FSC22_train", fsc_train),
        ("FSC22_val", fsc_val),
        ("FSC22_test", fsc_test),
        ("ESC50_train", esc_train),
        ("ESC50_val", esc_val),
        ("ESC50_test", esc_test)

    ]:

        if not check_file_paths(df, name):

            all_passed = False

    # --------------------------------------------------------
    # Class checks
    # --------------------------------------------------------

    for name, df in [

        ("FSC22_train", fsc_train),
        ("FSC22_val", fsc_val),
        ("FSC22_test", fsc_test),
        ("ESC50_train", esc_train),
        ("ESC50_val", esc_val),
        ("ESC50_test", esc_test)

    ]:

        if not check_classes(df, name):

            all_passed = False

    # --------------------------------------------------------
    # Per-class counts
    # --------------------------------------------------------

    check_class_counts(
        fsc_train,
        fsc_val,
        fsc_test,
        esc_train,
        esc_val,
        esc_test
    )

    # --------------------------------------------------------
    # Internal duplicates
    # --------------------------------------------------------

    for name, df in [

        ("FSC22_train", fsc_train),
        ("FSC22_val", fsc_val),
        ("FSC22_test", fsc_test),
        ("ESC50_train", esc_train),
        ("ESC50_val", esc_val),
        ("ESC50_test", esc_test)

    ]:

        if not check_internal_duplicates(
            df,
            name
        ):

            all_passed = False

    # --------------------------------------------------------
    # Cross split overlap
    # --------------------------------------------------------

    if not check_split_overlap(
        fsc_train,
        fsc_val,
        fsc_test,
        "FSC22"
    ):

        all_passed = False

    if not check_split_overlap(
        esc_train,
        esc_val,
        esc_test,
        "ESC-50"
    ):

        all_passed = False

    # --------------------------------------------------------
    # ESC-50 folds
    # --------------------------------------------------------

    if not check_esc50_folds(
        esc_train,
        esc_val,
        esc_test
    ):

        all_passed = False

    # --------------------------------------------------------
    # Split labels
    # --------------------------------------------------------

    if not check_split_labels(
        fsc_train,
        fsc_val,
        fsc_test,
        "FSC22"
    ):

        all_passed = False

    if not check_split_labels(
        esc_train,
        esc_val,
        esc_test,
        "ESC-50"
    ):

        all_passed = False

    # --------------------------------------------------------
    # Totals
    # --------------------------------------------------------

    if not check_totals(
        fsc_train,
        fsc_val,
        fsc_test,
        esc_train,
        esc_val,
        esc_test
    ):

        all_passed = False

    # --------------------------------------------------------
    # FINAL RESULT
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("Common-13 Split Verification FINAL RESULT")
    print("=" * 70)

    if all_passed:

        print(
            "\nALL CHECKS PASSED."
        )

        print(
            "\nThe 13-class dataset splits are valid."
        )

        print(
            "\nNo audio files were modified."
        )

        print(
            "\nNo inventory files were modified."
        )

    else:

        print(
            "\nSOME CHECKS FAILED."
        )

        print(
            "\nDO NOT START MODEL TRAINING."
        )

        print(
            "\nReview the errors above."
        )


if __name__ == "__main__":
    main()