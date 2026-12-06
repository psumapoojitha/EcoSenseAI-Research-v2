from pathlib import Path
import pandas as pd


# ============================================================
# EcoSense-AI v2
# FSC22 Duplicate Repair - REPAIR FSC22 DUPLICATE SPLIT LEAKAGE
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
# DUPLICATE INFORMATION FOUND IN FSC22 Duplicate Location
# ============================================================

DUPLICATE_MD5 = (
    "27918a8a068474c186077a887b79dded"
)

DUPLICATE_VALIDATION_FILE = "8_10810.wav"
DUPLICATE_TEST_FILE = "8_10811.wav"


# ============================================================
# INPUT FILES
# ============================================================

TRAIN_FILE = SPLIT_DIR / "FSC22_train.csv"
VAL_FILE = SPLIT_DIR / "FSC22_val.csv"
TEST_FILE = SPLIT_DIR / "FSC22_test.csv"


# ============================================================
# LOAD SPLITS
# ============================================================

print("\n")
print("=" * 70)
print("EcoSense-AI v2 - FSC22 Duplicate Repair")
print("REPAIR FSC22 DUPLICATE SPLIT LEAKAGE")
print("=" * 70)


print("\nLoading split files...")

train = pd.read_csv(TRAIN_FILE)
val = pd.read_csv(VAL_FILE)
test = pd.read_csv(TEST_FILE)


print("\nOriginal row counts:")

print("Train:", len(train))
print("Validation:", len(val))
print("Test:", len(test))


# ============================================================
# 1. FIND DUPLICATE IN VALIDATION
# ============================================================

duplicate_val = val[
    val["md5"]
    .astype(str)
    .str.lower()
    .str.strip()
    == DUPLICATE_MD5
].copy()


if len(duplicate_val) != 1:

    raise RuntimeError(
        "Expected exactly one duplicate record in validation."
    )


# ============================================================
# 2. FIND DUPLICATE IN TEST
# ============================================================

duplicate_test = test[
    test["md5"]
    .astype(str)
    .str.lower()
    .str.strip()
    == DUPLICATE_MD5
].copy()


if len(duplicate_test) != 1:

    raise RuntimeError(
        "Expected exactly one duplicate record in test."
    )


# ============================================================
# 3. VERIFY THE EXPECTED FILES
# ============================================================

val_filename = Path(
    duplicate_val.iloc[0]["filepath"]
).name

test_filename = Path(
    duplicate_test.iloc[0]["filepath"]
).name


if val_filename != DUPLICATE_VALIDATION_FILE:

    raise RuntimeError(
        f"Unexpected validation duplicate: {val_filename}"
    )


if test_filename != DUPLICATE_TEST_FILE:

    raise RuntimeError(
        f"Unexpected test duplicate: {test_filename}"
    )


print("\nDuplicate records confirmed:")

print(
    "\nValidation:",
    duplicate_val.iloc[0]["filepath"]
)

print(
    "Test:",
    duplicate_test.iloc[0]["filepath"]
)


# ============================================================
# 4. FIND A DIFFERENT HELICOPTER RECORDING IN TEST
# ============================================================
#
# We need to exchange the validation duplicate with a
# non-duplicate helicopter recording from the test set.
#
# This preserves:
#
#   Validation total = 143
#   Test total       = 156
#
# and also preserves:
#
#   Helicopter validation = 11
#   Helicopter test       = 12
#
# ============================================================

helicopter_test_candidates = test[
    (
        test["unified_class"]
        .astype(str)
        .str.lower()
        == "helicopter"
    )
    &
    (
        test["md5"]
        .astype(str)
        .str.lower()
        .str.strip()
        != DUPLICATE_MD5
    )
].copy()


if len(helicopter_test_candidates) == 0:

    raise RuntimeError(
        "No suitable non-duplicate helicopter test recording found."
    )


# Choose the first suitable helicopter recording.
replacement_row = (
    helicopter_test_candidates.iloc[0]
)


replacement_filepath = replacement_row["filepath"]

replacement_md5 = replacement_row["md5"]


print("\nReplacement helicopter selected:")

print(
    replacement_filepath
)

print(
    "MD5:",
    replacement_md5
)


# ============================================================
# 5. PERFORM THE SWAP
# ============================================================
#
# Validation:
#   remove duplicate 8_10810.wav
#   add replacement helicopter from test
#
# Test:
#   remove replacement helicopter
#   add duplicate 8_10810.wav
#
# The original 8_10811.wav remains in test.
#
# Therefore both identical recordings are in TEST.
#
# ============================================================

duplicate_val_index = duplicate_val.index[0]

replacement_test_index = replacement_row.name


# Remove duplicate from validation
val_row = val.loc[
    duplicate_val_index
].copy()

val = val.drop(
    index=duplicate_val_index
)


# Remove replacement from test
test_row = test.loc[
    replacement_test_index
].copy()

test = test.drop(
    index=replacement_test_index
)


# Add duplicate validation row to test
val_row["split"] = "test"

test = pd.concat(
    [
        test,
        pd.DataFrame([val_row])
    ],
    ignore_index=True
)


# Add replacement test row to validation
test_row["split"] = "validation"

val = pd.concat(
    [
        val,
        pd.DataFrame([test_row])
    ],
    ignore_index=True
)


# ============================================================
# 6. SORT FILES FOR CONSISTENCY
# ============================================================

if "filepath" in val.columns:

    val = val.sort_values(
        by="filepath"
    ).reset_index(drop=True)


if "filepath" in test.columns:

    test = test.sort_values(
        by="filepath"
    ).reset_index(drop=True)


# ============================================================
# 7. SAVE REPAIRED SPLITS
# ============================================================

val.to_csv(
    VAL_FILE,
    index=False,
    encoding="utf-8-sig"
)

test.to_csv(
    TEST_FILE,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 8. VERIFY COUNTS
# ============================================================

print("\n")
print("=" * 70)
print("AFTER REPAIR")
print("=" * 70)

print("\nTrain:", len(train))
print("Validation:", len(val))
print("Test:", len(test))


# ============================================================
# 9. VERIFY CLASS COUNTS
# ============================================================

print("\n")
print("=" * 70)
print("HELICOPTER COUNTS")
print("=" * 70)


print(
    "\nTrain:",
    (
        train["unified_class"]
        .eq("helicopter")
        .sum()
    )
)

print(
    "Validation:",
    (
        val["unified_class"]
        .eq("helicopter")
        .sum()
    )
)

print(
    "Test:",
    (
        test["unified_class"]
        .eq("helicopter")
        .sum()
    )
)


# ============================================================
# 10. CHECK MD5 OVERLAP
# ============================================================

train_hashes = set(
    train["md5"]
    .astype(str)
    .str.lower()
    .str.strip()
)

val_hashes = set(
    val["md5"]
    .astype(str)
    .str.lower()
    .str.strip()
)

test_hashes = set(
    test["md5"]
    .astype(str)
    .str.lower()
    .str.strip()
)


train_val = (
    train_hashes
    &
    val_hashes
)

train_test = (
    train_hashes
    &
    test_hashes
)

val_test = (
    val_hashes
    &
    test_hashes
)


print("\n")
print("=" * 70)
print("MD5 CROSS-SPLIT CHECK")
print("=" * 70)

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


# ============================================================
# 11. VERIFY DUPLICATE LOCATION
# ============================================================

print("\n")
print("=" * 70)
print("DUPLICATE LOCATION AFTER REPAIR")
print("=" * 70)


duplicate_val_after = val[
    val["md5"]
    .astype(str)
    .str.lower()
    .str.strip()
    == DUPLICATE_MD5
]

duplicate_test_after = test[
    test["md5"]
    .astype(str)
    .str.lower()
    .str.strip()
    == DUPLICATE_MD5
]


print(
    "\nDuplicate copies in validation:",
    len(duplicate_val_after)
)

print(
    "Duplicate copies in test:",
    len(duplicate_test_after)
)


if (
    len(train_val) == 0
    and
    len(train_test) == 0
    and
    len(val_test) == 0
):

    print(
        "\nPASS: No MD5 leakage remains between splits."
    )

else:

    print(
        "\nFAIL: MD5 leakage still exists."
    )

    raise RuntimeError(
        "Split repair failed."
    )


# ============================================================
# FINAL
# ============================================================

print("\n")
print("=" * 70)
print("FSC22 Duplicate Repair COMPLETE")
print("=" * 70)

print(
    "\nFSC22 validation and test splits were repaired."
)

print(
    "\nNo audio files were modified."
)

print(
    "No audio files were deleted."
)

print(
    "\nThe duplicate recordings are now in the SAME split."
)

print(
    "\nNext step: re-run Common-13 Split Verification and Audio Duplicate Check."
)