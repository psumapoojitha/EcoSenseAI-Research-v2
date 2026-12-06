
# ================================================================
# EcoSense-AI v2 - YAMNet Embedding Baseline
# YAMNET EMBEDDING BASELINE CLASSIFIER
#
# Purpose:
#   Evaluate pretrained YAMNet 1024-dimensional embeddings using
#   classical baseline classifiers.
#
# Dataset:
#   1495 recordings
#   13 classes
#
# Fixed split:
#   Train      : 988
#   Validation : 247
#   Test       : 260
#
# IMPORTANT:
#   - Test set is NOT used for model selection.
#   - Test set is evaluated only after selecting the best model
#     using validation performance.
#   - Embeddings are loaded from disk using disk-backed NumPy
#     memory-mapped arrays to reduce RAM pressure.
#   - Original files are never modified.
#
# UPDATE IN THIS VERSION:
#   1. Disk-backed memmap instead of np.empty() RAM allocation.
#   2. Source filename can contain missing values because it is
#      metadata only and is NOT used for identity/model training.
#   3. Recording identity uses recording_id with embedding-path
#      fallback when recording_id is missing.
#   4. Creates:
#         yamnet_embedding_baseline_test_classwise_performance.csv
#      for direct compatibility with Baseline Feature Comparison.
#   5. Also retains:
#         test_class_accuracy.csv
#   6. Temporary memmap files are cleaned after completion.
# ================================================================

import os
import gc
import json
import time
import warnings
import traceback

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)

warnings.filterwarnings("ignore")


# ================================================================
# CONFIGURATION
# ================================================================

PROJECT_ROOT = __import__("os").environ.get("ECOSENSE_ROOT", ".")

YAMNET_EMBEDDINGS_DIR = os.path.join(
    PROJECT_ROOT,
    "datasets",
    "analysis",
    "yamnet_embeddings"
)

EMBEDDING_MANIFEST = os.path.join(
    YAMNET_EMBEDDINGS_DIR,
    "yamnet_embedding_manifest.csv"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "datasets",
    "analysis",
    "yamnet_embedding_baseline"
)

RESULTS_DIR = os.path.join(
    OUTPUT_DIR,
    "results"
)

CONFIG_DIR = os.path.join(
    OUTPUT_DIR,
    "config"
)

# Temporary disk-backed feature directory.
# These files are removed at the end unless cleanup fails.
MEMMAP_DIR = os.path.join(
    OUTPUT_DIR,
    "temporary_memmap"
)


# ================================================================
# OUTPUT FILES
# ================================================================

SUMMARY_FILE = os.path.join(
    RESULTS_DIR,
    "yamnet_baseline_summary.csv"
)

VALIDATION_RESULTS_FILE = os.path.join(
    RESULTS_DIR,
    "yamnet_embedding_baseline_validation_results.csv"
)

TEST_RESULTS_FILE = os.path.join(
    RESULTS_DIR,
    "yamnet_embedding_baseline_test_results.csv"
)

CONFUSION_MATRIX_FILE = os.path.join(
    RESULTS_DIR,
    "test_confusion_matrix.csv"
)

CLASSIFICATION_REPORT_FILE = os.path.join(
    RESULTS_DIR,
    "test_classification_report.csv"
)

# IMPORTANT:
# Baseline Feature Comparison expects this exact filename.
CLASSWISE_PERFORMANCE_FILE = os.path.join(
    RESULTS_DIR,
    "yamnet_embedding_baseline_test_classwise_performance.csv"
)

# Retained for backward compatibility.
CLASS_ACCURACY_FILE = os.path.join(
    RESULTS_DIR,
    "test_class_accuracy.csv"
)

CONFIG_FILE = os.path.join(
    CONFIG_DIR,
    "yamnet_baseline_config.json"
)


# ================================================================
# FIXED EXPERIMENT CONFIGURATION
# ================================================================

EXPECTED_TOTAL = 1495

EXPECTED_SPLITS = {
    "train": 988,
    "validation": 247,
    "test": 260,
}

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
    "wind",
]

EXPECTED_EMBEDDING_DIM = 1024

RANDOM_STATE = 42

EMBEDDING_DTYPE = np.float32

# Kept for experiment documentation.
BATCH_SIZE = 32


# ================================================================
# UTILITY FUNCTIONS
# ================================================================

def section(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def fail(message):
    print("FAIL: " + message)
    raise RuntimeError(message)


def passed(message):
    print("PASS: " + message)


def safe_float(value):
    try:
        value = float(value)

        if np.isfinite(value):
            return value

        return np.nan

    except Exception:
        return np.nan


def normalize_split(value):

    if pd.isna(value):
        return ""

    value = str(value).strip().lower()

    replacements = {
        "val": "validation",
        "valid": "validation",
        "validation": "validation",
        "train": "train",
        "training": "train",
        "test": "test",
        "testing": "test",
    }

    return replacements.get(value, value)


def clean_text(value):

    if pd.isna(value):
        return ""

    value = str(value).strip()

    if value.lower() in {
        "nan",
        "none",
        "null",
        "<na>",
    }:
        return ""

    return value


def resolve_embedding_path(path_value):

    """
    Resolve an embedding path from the YAMNet Embeddings manifest.

    Handles:
      - absolute Windows paths
      - relative paths
      - forward slashes
      - paths relative to project root
      - paths relative to YAMNet Embeddings directory
    """

    if pd.isna(path_value):
        return None

    path_value = str(path_value).strip().strip('"')

    if not path_value:
        return None

    path_value = path_value.replace(
        "/",
        os.sep
    )

    path_value = os.path.normpath(
        path_value
    )

    if os.path.isabs(path_value):

        if os.path.isfile(path_value):
            return path_value

        return path_value

    candidates = [
        path_value,

        os.path.join(
            PROJECT_ROOT,
            path_value
        ),

        os.path.join(
            YAMNET_EMBEDDINGS_DIR,
            path_value
        ),
    ]

    for candidate in candidates:

        candidate = os.path.normpath(
            candidate
        )

        if os.path.isfile(candidate):
            return candidate

    return os.path.normpath(
        os.path.join(
            PROJECT_ROOT,
            path_value
        )
    )


def safe_remove(path):

    """
    Safely remove a temporary file.
    """

    try:

        if os.path.isfile(path):
            os.remove(path)
            print(
                "Removed temporary file:",
                path
            )

    except Exception as exc:

        print(
            "WARNING: Could not remove temporary file:",
            path
        )

        print(
            "Reason:",
            exc
        )


# ================================================================
# DIRECTORY VERIFICATION
# ================================================================

section("DIRECTORY VERIFICATION")

if not os.path.isdir(PROJECT_ROOT):

    fail(
        f"Project root does not exist: {PROJECT_ROOT}"
    )

passed("Project root exists.")


if not os.path.isdir(YAMNET_EMBEDDINGS_DIR):

    fail(
        f"YAMNet Embeddings output directory does not exist: "
        f"{YAMNET_EMBEDDINGS_DIR}"
    )

passed("YAMNet Embeddings output directory exists.")


if not os.path.isfile(EMBEDDING_MANIFEST):

    fail(
        f"YAMNet Embeddings embedding manifest does not exist: "
        f"{EMBEDDING_MANIFEST}"
    )

passed("YAMNet Embeddings embedding manifest exists.")


os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

os.makedirs(
    RESULTS_DIR,
    exist_ok=True
)

os.makedirs(
    CONFIG_DIR,
    exist_ok=True
)

os.makedirs(
    MEMMAP_DIR,
    exist_ok=True
)

passed(
    "YAMNet Embedding Baseline output directories are ready."
)


# ================================================================
# DEPENDENCY VERIFICATION
# ================================================================

section("DEPENDENCY VERIFICATION")

print(
    "NumPy version:",
    np.__version__
)

print(
    "Pandas version:",
    pd.__version__
)

try:

    import sklearn

    print(
        "Scikit-learn version:",
        sklearn.__version__
    )

except Exception:

    fail(
        "Scikit-learn is unavailable."
    )

passed(
    "Required baseline-classification dependencies are available."
)


# ================================================================
# READ MANIFEST HEADER
# ================================================================

section("READING YAMNet Embeddings MANIFEST HEADER")

try:

    header_df = pd.read_csv(
        EMBEDDING_MANIFEST,
        nrows=0,
        engine="python"
    )

    manifest_columns = list(
        header_df.columns
    )

except Exception as exc:

    fail(
        f"Unable to read YAMNet Embeddings manifest header: {exc}"
    )

print(
    "Manifest columns detected:",
    len(manifest_columns)
)

print(
    "Columns:",
    manifest_columns
)

passed(
    "Manifest header loaded."
)


# ================================================================
# IDENTIFY REQUIRED COLUMNS
# ================================================================

section(
    "IDENTIFYING REQUIRED MANIFEST COLUMNS"
)


def find_column(
    columns,
    candidates
):

    lower_map = {
        str(c).strip().lower(): c
        for c in columns
    }

    for candidate in candidates:

        if candidate.lower() in lower_map:

            return lower_map[
                candidate.lower()
            ]

    return None


SOURCE_COL = find_column(
    manifest_columns,
    [
        "source_filename",
        "filename",
        "source_file",
    ]
)


CLASS_COL = find_column(
    manifest_columns,
    [
        "unified_class",
        "class",
        "label",
    ]
)


SPLIT_COL = find_column(
    manifest_columns,
    [
        "split",
        "dataset_split",
    ]
)


EMBEDDING_COL = find_column(
    manifest_columns,
    [
        "embedding_path",
        "yamnet_embedding_path",
        "embedding_file",
        "feature_path",
    ]
)


RECORDING_ID_COL = find_column(
    manifest_columns,
    [
        "recording_id",
        "unique_recording_id",
        "audio_cache_id",
    ]
)


if SOURCE_COL is None:

    fail(
        "Could not identify source filename column."
    )


if CLASS_COL is None:

    fail(
        "Could not identify class column."
    )


if SPLIT_COL is None:

    fail(
        "Could not identify split column."
    )


if EMBEDDING_COL is None:

    fail(
        "Could not identify embedding path column."
    )


print(
    "Source filename column:",
    SOURCE_COL
)

print(
    "Class column:",
    CLASS_COL
)

print(
    "Split column:",
    SPLIT_COL
)

print(
    "Embedding path column:",
    EMBEDDING_COL
)


if RECORDING_ID_COL is not None:

    print(
        "Recording ID column:",
        RECORDING_ID_COL
    )

else:

    print(
        "Recording ID column: not present; "
        "fallback identity will be created."
    )


passed(
    "Required manifest columns identified."
)


# ================================================================
# LOAD REQUIRED MANIFEST COLUMNS
# ================================================================

section(
    "LOADING REQUIRED MANIFEST COLUMNS"
)

required_columns = [
    SOURCE_COL,
    CLASS_COL,
    SPLIT_COL,
    EMBEDDING_COL,
]

if RECORDING_ID_COL is not None:

    required_columns.append(
        RECORDING_ID_COL
    )

required_columns = list(
    dict.fromkeys(
        required_columns
    )
)

print(
    "Columns loaded:",
    required_columns
)


try:

    manifest = pd.read_csv(
        EMBEDDING_MANIFEST,
        usecols=required_columns,
        low_memory=True,
        engine="c"
    )

except Exception as c_error:

    print(
        "WARNING: C parser could not safely parse the manifest."
    )

    print(
        "Retrying using the Python parser..."
    )

    try:

        manifest = pd.read_csv(
            EMBEDDING_MANIFEST,
            usecols=required_columns,
            low_memory=True,
            engine="python"
        )

    except Exception as py_error:

        fail(
            "Unable to load embedding manifest.\n"
            f"C parser error: {c_error}\n"
            f"Python parser error: {py_error}"
        )


print(
    "Manifest rows:",
    len(manifest)
)


if len(manifest) != EXPECTED_TOTAL:

    fail(
        f"Expected {EXPECTED_TOTAL} manifest rows, "
        f"found {len(manifest)}."
    )


passed(
    f"Manifest contains exactly "
    f"{EXPECTED_TOTAL} recordings."
)


if EMBEDDING_COL not in manifest.columns:

    fail(
        f"Embedding path column missing after loading: "
        f"{EMBEDDING_COL}"
    )


passed(
    f"Embedding path column verified: "
    f"{EMBEDDING_COL}"
)


# ================================================================
# CHECK MANIFEST MISSING VALUES
# ================================================================

section(
    "CHECKING MANIFEST MISSING VALUES"
)


# Source filename is metadata only.
# It is NOT required for:
#   - recording isolation
#   - model training
#   - model selection
#   - testing
#
# Therefore missing source filenames are warnings,
# not experiment failures.

source_missing_count = int(
    manifest[SOURCE_COL].isna().sum()
)

if source_missing_count > 0:

    print(
        f"WARNING: {source_missing_count} "
        f"missing value(s) detected in "
        f"'{SOURCE_COL}'."
    )

    print(
        "Source filename is metadata only and is "
        "NOT used for recording isolation or model training."
    )

else:

    passed(
        "No missing source filename values detected."
    )


# ================================================================
# CLEAN MANIFEST VALUES
# ================================================================

manifest[SOURCE_COL] = (
    manifest[SOURCE_COL]
    .apply(clean_text)
)

manifest[CLASS_COL] = (
    manifest[CLASS_COL]
    .apply(clean_text)
)

manifest[SPLIT_COL] = (
    manifest[SPLIT_COL]
    .apply(normalize_split)
)

manifest[EMBEDDING_COL] = (
    manifest[EMBEDDING_COL]
    .apply(clean_text)
)


if RECORDING_ID_COL is not None:

    manifest[
        RECORDING_ID_COL
    ] = (
        manifest[
            RECORDING_ID_COL
        ]
        .apply(clean_text)
    )


# ================================================================
# MANIFEST VERIFICATION
# ================================================================

section(
    "MANIFEST VERIFICATION"
)


required_value_columns = [
    CLASS_COL,
    SPLIT_COL,
    EMBEDDING_COL,
]


for column in required_value_columns:

    missing_count = int(
        (
            manifest[column]
            .astype(str)
            .str.strip()
            .eq("")
        )
        .sum()
    )

    if missing_count > 0:

        fail(
            f"Missing or empty values detected "
            f"in required manifest column: "
            f"{column}. Count={missing_count}"
        )


source_empty_count = int(
    manifest[SOURCE_COL]
    .eq("")
    .sum()
)

if source_empty_count > 0:

    print(
        f"WARNING: {source_empty_count} "
        f"source filename value(s) are empty."
    )

    print(
        "This does not affect the baseline experiment."
    )


passed(
    "Required manifest values are valid."
)


# ================================================================
# CLASS VERIFICATION
# ================================================================

section(
    "CLASS VERIFICATION"
)

actual_classes = sorted(
    manifest[
        CLASS_COL
    ].dropna().unique().tolist()
)

print(
    "Number of classes:",
    len(actual_classes)
)

print(
    "Classes:",
    actual_classes
)


if actual_classes != sorted(
    EXPECTED_CLASSES
):

    missing_classes = sorted(
        set(EXPECTED_CLASSES)
        - set(actual_classes)
    )

    unexpected_classes = sorted(
        set(actual_classes)
        - set(EXPECTED_CLASSES)
    )

    fail(
        f"Class mismatch. "
        f"Missing={missing_classes}, "
        f"Unexpected={unexpected_classes}"
    )


passed(
    "Exactly the expected 13 classes."
)


# ================================================================
# SPLIT VERIFICATION
# ================================================================

section(
    "SPLIT VERIFICATION"
)

split_counts = (
    manifest[
        SPLIT_COL
    ]
    .value_counts()
)

print(
    split_counts
)


for split_name, expected_count in (
    EXPECTED_SPLITS.items()
):

    actual_count = int(
        split_counts.get(
            split_name,
            0
        )
    )

    print(
        f"{split_name}: "
        f"actual={actual_count}, "
        f"expected={expected_count}"
    )

    if actual_count != expected_count:

        fail(
            f"Incorrect {split_name} split size."
        )


passed(
    "Fixed experimental split verified."
)


# ================================================================
# RECORDING IDENTITY
# ================================================================

section(
    "RECORDING IDENTITY VERIFICATION"
)


if RECORDING_ID_COL is not None:

    # Use recording_id whenever available.
    # Missing IDs fall back to embedding path.

    resolved_paths_for_identity = (
        manifest[
            EMBEDDING_COL
        ]
        .apply(
            resolve_embedding_path
        )
        .fillna("")
        .astype(str)
        .str.lower()
        .str.strip()
    )

    recording_ids = (
        manifest[
            RECORDING_ID_COL
        ]
        .astype(str)
        .str.strip()
    )

    fallback_mask = (
        recording_ids.eq("")
        |
        recording_ids.str.lower().isin(
            [
                "nan",
                "none",
                "null",
            ]
        )
    )

    manifest[
        "_recording_identity"
    ] = recording_ids

    manifest.loc[
        fallback_mask,
        "_recording_identity"
    ] = (
        "embedding_path::"
        + resolved_paths_for_identity[
            fallback_mask
        ]
    )

    print(
        "Recording identity source:",
        "manifest column 'recording_id' "
        "with fallback to embedding path when necessary"
    )

else:

    manifest[
        "_recording_identity"
    ] = (
        manifest[
            EMBEDDING_COL
        ]
        .apply(
            resolve_embedding_path
        )
        .fillna("")
        .astype(str)
        .str.lower()
        .str.strip()
    )

    print(
        "Recording identity source:",
        "resolved embedding path"
    )


unique_ids = (
    manifest[
        "_recording_identity"
    ]
    .nunique()
)


print(
    "Unique recording identities:",
    unique_ids
)


if unique_ids != EXPECTED_TOTAL:

    fail(
        f"Expected {EXPECTED_TOTAL} "
        f"unique recording identities, "
        f"found {unique_ids}."
    )


passed(
    f"All {EXPECTED_TOTAL} "
    f"recording identities are unique."
)


# ================================================================
# RECORDING ISOLATION
# ================================================================

section(
    "RECORDING ISOLATION VERIFICATION"
)

split_sets = {}


for split_name in EXPECTED_SPLITS:

    split_sets[
        split_name
    ] = set(
        manifest.loc[
            manifest[SPLIT_COL]
            == split_name,
            "_recording_identity"
        ]
    )


train_val = (
    split_sets["train"]
    &
    split_sets["validation"]
)

train_test = (
    split_sets["train"]
    &
    split_sets["test"]
)

val_test = (
    split_sets["validation"]
    &
    split_sets["test"]
)


if train_val:

    fail(
        "Recording overlap detected "
        "between train and validation: "
        f"{len(train_val)}"
    )


if train_test:

    fail(
        "Recording overlap detected "
        "between train and test: "
        f"{len(train_test)}"
    )


if val_test:

    fail(
        "Recording overlap detected "
        "between validation and test: "
        f"{len(val_test)}"
    )


passed(
    "No recording overlap between "
    "train, validation and test."
)

passed(
    "Recording isolation verified."
)


# ================================================================
# RESOLVE EMBEDDING PATHS
# ================================================================

section(
    "RESOLVING EMBEDDING PATHS"
)

manifest[
    "_resolved_embedding_path"
] = (
    manifest[
        EMBEDDING_COL
    ]
    .apply(
        resolve_embedding_path
    )
)


missing_paths = []


for idx, path in enumerate(
    manifest[
        "_resolved_embedding_path"
    ],
    start=1
):

    if not path or not os.path.isfile(path):

        missing_paths.append(
            (
                idx,
                manifest.iloc[
                    idx - 1
                ][SOURCE_COL],
                path
            )
        )

    if (
        idx % 250 == 0
        or idx == EXPECTED_TOTAL
    ):

        print(
            f"Path verification progress: "
            f"{idx}/{EXPECTED_TOTAL}"
        )


if missing_paths:

    print()

    print(
        "Missing embedding files:",
        len(missing_paths)
    )

    for item in missing_paths[:10]:

        print(
            item
        )

    fail(
        f"{len(missing_paths)} "
        f"embedding files could not be found."
    )


passed(
    f"All {EXPECTED_TOTAL} "
    f"embedding files exist."
)


# ================================================================
# EMBEDDING DIMENSION SPOT CHECK
# ================================================================

section(
    "EMBEDDING DIMENSION SPOT CHECK"
)

spot_indices = [
    0,
    len(manifest) // 2,
    len(manifest) - 1,
]


for idx in spot_indices:

    path = (
        manifest.iloc[
            idx
        ][
            "_resolved_embedding_path"
        ]
    )

    try:

        emb = np.load(
            path,
            mmap_mode="r"
        )

    except Exception as exc:

        fail(
            f"Could not load spot-check "
            f"embedding {idx + 1}: {exc}"
        )


    print(
        f"Recording {idx + 1}: "
        f"shape={emb.shape}, "
        f"dtype={emb.dtype}"
    )


    if emb.shape != (
        EXPECTED_EMBEDDING_DIM,
    ):

        fail(
            f"Invalid embedding shape at "
            f"recording {idx + 1}: "
            f"{emb.shape}"
        )


    if not np.all(
        np.isfinite(
            np.asarray(emb)
        )
    ):

        fail(
            f"Non-finite values found "
            f"in recording {idx + 1}."
        )


    del emb


passed(
    "Spot-checked embeddings "
    "have 1024 dimensions."
)


# ================================================================
# ENCODE CLASS LABELS
# ================================================================

section(
    "ENCODING CLASS LABELS"
)

class_to_index = {
    class_name: idx
    for idx, class_name
    in enumerate(
        EXPECTED_CLASSES
    )
}


index_to_class = {
    idx: class_name
    for class_name, idx
    in class_to_index.items()
}


for idx, class_name in (
    index_to_class.items()
):

    print(
        f"{idx}: {class_name}"
    )


manifest["_label"] = (
    manifest[
        CLASS_COL
    ]
    .map(
        class_to_index
    )
)


if manifest[
    "_label"
].isna().any():

    fail(
        "Some class labels could not be encoded."
    )


manifest["_label"] = (
    manifest[
        "_label"
    ]
    .astype(
        np.int64
    )
)


passed(
    "Class labels encoded."
)


# ================================================================
# CREATE SPLIT DATAFRAMES
# ================================================================

section(
    "CREATING TRAIN / VALIDATION / TEST SETS"
)

train_df = manifest[
    manifest[SPLIT_COL]
    == "train"
].copy()


validation_df = manifest[
    manifest[SPLIT_COL]
    == "validation"
].copy()


test_df = manifest[
    manifest[SPLIT_COL]
    == "test"
].copy()


print(
    "Training recordings:",
    len(train_df)
)

print(
    "Validation recordings:",
    len(validation_df)
)

print(
    "Test recordings:",
    len(test_df)
)


passed(
    "Split datasets verified."
)


# ================================================================
# DISK-BACKED EMBEDDING LOADER
# ================================================================

def load_embeddings_memmap(
    df,
    description,
    memmap_filename
):

    """
    Load embeddings into a disk-backed NumPy memmap.

    This avoids allocating the complete feature matrix
    in normal RAM with np.empty().

    The returned object behaves like a NumPy ndarray but
    is backed by a temporary file on disk.
    """

    n = len(df)

    print()
    print(
        description
    )

    print(
        "Number of recordings:",
        n
    )

    print(
        "Embedding dimension:",
        EXPECTED_EMBEDDING_DIM
    )

    memmap_path = os.path.join(
        MEMMAP_DIR,
        memmap_filename
    )

    # Remove an old incomplete file if present.
    safe_remove(
        memmap_path
    )

    estimated_mb = (
        n
        * EXPECTED_EMBEDDING_DIM
        * np.dtype(
            EMBEDDING_DTYPE
        ).itemsize
        /
        (1024 ** 2)
    )

    print(
        f"Disk-backed feature matrix size: "
        f"{estimated_mb:.2f} MB"
    )

    print(
        "Storage:",
        memmap_path
    )

    # IMPORTANT:
    # This does NOT require the full matrix to be allocated
    # as a normal RAM array.
    X = np.memmap(
        memmap_path,
        dtype=EMBEDDING_DTYPE,
        mode="w+",
        shape=(
            n,
            EXPECTED_EMBEDDING_DIM
        )
    )


    for i, path in enumerate(
        df[
            "_resolved_embedding_path"
        ].tolist()
    ):

        try:

            emb = np.load(
                path,
                mmap_mode="r"
            )

            if emb.shape != (
                EXPECTED_EMBEDDING_DIM,
            ):

                raise ValueError(
                    f"Expected "
                    f"({EXPECTED_EMBEDDING_DIM},), "
                    f"got {emb.shape}"
                )


            # Copy only one embedding at a time.
            X[i, :] = np.asarray(
                emb,
                dtype=EMBEDDING_DTYPE
            )


            if not np.all(
                np.isfinite(
                    np.asarray(emb)
                )
            ):

                raise ValueError(
                    "Non-finite embedding values detected."
                )


            del emb


        except Exception as exc:

            try:

                del X

            except Exception:
                pass

            gc.collect()

            safe_remove(
                memmap_path
            )

            fail(
                f"Failed loading embedding "
                f"{i + 1}/{n}: {path}\n"
                f"Error: {exc}"
            )


        if (
            (i + 1) % 100 == 0
            or i + 1 == n
        ):

            print(
                f"Embedding loading progress: "
                f"{i + 1}/{n}"
            )


    X.flush()

    print(
        "Loaded matrix shape:",
        X.shape
    )

    print(
        "Loaded matrix dtype:",
        X.dtype
    )

    return X, memmap_path


# ================================================================
# LOAD TRAINING EMBEDDINGS
# ================================================================

section(
    "LOADING TRAINING EMBEDDINGS"
)

X_train, train_memmap_path = (
    load_embeddings_memmap(
        train_df,
        "Loading training embeddings...",
        "train_embeddings.dat"
    )
)


y_train = train_df[
    "_label"
].to_numpy(
    dtype=np.int64,
    copy=True
)


passed(
    "Training embeddings loaded successfully."
)


# ================================================================
# LOAD VALIDATION EMBEDDINGS
# ================================================================

section(
    "LOADING VALIDATION EMBEDDINGS"
)

X_validation, validation_memmap_path = (
    load_embeddings_memmap(
        validation_df,
        "Loading validation embeddings...",
        "validation_embeddings.dat"
    )
)


y_validation = validation_df[
    "_label"
].to_numpy(
    dtype=np.int64,
    copy=True
)


passed(
    "Validation embeddings loaded successfully."
)


# ================================================================
# DATASET NUMERICAL VERIFICATION
# ================================================================

section(
    "DATASET NUMERICAL VERIFICATION"
)

print(
    "Training minimum:",
    f"{float(np.min(X_train)):.6f}"
)

print(
    "Training maximum:",
    f"{float(np.max(X_train)):.6f}"
)

print(
    "Validation minimum:",
    f"{float(np.min(X_validation)):.6f}"
)

print(
    "Validation maximum:",
    f"{float(np.max(X_validation)):.6f}"
)


if not np.all(
    np.isfinite(X_train)
):

    fail(
        "Training embeddings contain "
        "non-finite values."
    )


if not np.all(
    np.isfinite(X_validation)
):

    fail(
        "Validation embeddings contain "
        "non-finite values."
    )


passed(
    "Training and validation embeddings "
    "are numerically valid."
)


# ================================================================
# STANDARDIZATION
# ================================================================

section(
    "FEATURE STANDARDIZATION"
)

print(
    "Fitting StandardScaler using "
    "TRAINING data only..."
)


scaler = StandardScaler(
    copy=False
)


# IMPORTANT:
# copy=False allows the scaler to transform
# the disk-backed matrix in place where possible.
X_train_scaled = (
    scaler.fit_transform(
        X_train
    )
)


print(
    "Transforming validation data..."
)


X_validation_scaled = (
    scaler.transform(
        X_validation
    )
)


passed(
    "Feature standardization completed "
    "using training data only."
)


# ================================================================
# BASELINE CLASSIFIERS
# ================================================================

section(
    "TRAINING BASELINE CLASSIFIERS"
)

models = {}


# ------------------------------------------------
# MODEL 1: LOGISTIC REGRESSION
# ------------------------------------------------

print()
print(
    "-" * 70
)

print(
    "MODEL 1: LOGISTIC REGRESSION"
)

print(
    "-" * 70
)

start_time = time.time()


logistic_model = LogisticRegression(
    max_iter=2000,
    solver="lbfgs",
    multi_class="auto",
    random_state=RANDOM_STATE
)


logistic_model.fit(
    X_train_scaled,
    y_train
)


elapsed = (
    time.time()
    - start_time
)


models[
    "logistic_regression"
] = logistic_model


print(
    f"Training time: "
    f"{elapsed:.2f} seconds"
)


passed(
    "Logistic Regression trained."
)


# ------------------------------------------------
# MODEL 2: LINEAR SVM
# ------------------------------------------------

print()
print(
    "-" * 70
)

print(
    "MODEL 2: LINEAR SVM"
)

print(
    "-" * 70
)


start_time = time.time()


linear_svm_model = SVC(
    kernel="linear",
    C=1.0,
    random_state=RANDOM_STATE
)


linear_svm_model.fit(
    X_train_scaled,
    y_train
)


elapsed = (
    time.time()
    - start_time
)


models[
    "linear_svm"
] = linear_svm_model


print(
    f"Training time: "
    f"{elapsed:.2f} seconds"
)


passed(
    "Linear SVM trained."
)


# ------------------------------------------------
# MODEL 3: RBF SVM
# ------------------------------------------------

print()
print(
    "-" * 70
)

print(
    "MODEL 3: RBF SVM"
)

print(
    "-" * 70
)


start_time = time.time()


rbf_svm_model = SVC(
    kernel="rbf",
    C=10.0,
    gamma="scale",
    random_state=RANDOM_STATE
)


rbf_svm_model.fit(
    X_train_scaled,
    y_train
)


elapsed = (
    time.time()
    - start_time
)


models[
    "rbf_svm"
] = rbf_svm_model


print(
    f"Training time: "
    f"{elapsed:.2f} seconds"
)


passed(
    "RBF SVM trained."
)


# ------------------------------------------------
# MODEL 4: KNN
# ------------------------------------------------

print()
print(
    "-" * 70
)

print(
    "MODEL 4: K-NEAREST NEIGHBORS"
)

print(
    "-" * 70
)


start_time = time.time()


knn_model = KNeighborsClassifier(
    n_neighbors=5,
    weights="distance",
    metric="euclidean",
    n_jobs=1
)


knn_model.fit(
    X_train_scaled,
    y_train
)


elapsed = (
    time.time()
    - start_time
)


models[
    "knn"
] = knn_model


print(
    f"Training time: "
    f"{elapsed:.2f} seconds"
)


passed(
    "KNN trained."
)


# ================================================================
# VALIDATION EVALUATION
# ================================================================

section(
    "VALIDATION SET EVALUATION"
)

validation_results = []


for model_name, model in (
    models.items()
):

    print()

    print(
        "-" * 70
    )

    print(
        "Evaluating:",
        model_name
    )


    start_time = time.time()


    y_pred = model.predict(
        X_validation_scaled
    )


    elapsed = (
        time.time()
        - start_time
    )


    accuracy = accuracy_score(
        y_validation,
        y_pred
    )


    balanced_accuracy = (
        balanced_accuracy_score(
            y_validation,
            y_pred
        )
    )


    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_validation,
            y_pred,
            average="macro",
            zero_division=0
        )
    )


    (
        weighted_precision,
        weighted_recall,
        weighted_f1,
        _
    ) = (
        precision_recall_fscore_support(
            y_validation,
            y_pred,
            average="weighted",
            zero_division=0
        )
    )


    print(
        f"Accuracy           : "
        f"{accuracy:.6f}"
    )

    print(
        f"Balanced Accuracy  : "
        f"{balanced_accuracy:.6f}"
    )

    print(
        f"Macro Precision    : "
        f"{precision:.6f}"
    )

    print(
        f"Macro Recall       : "
        f"{recall:.6f}"
    )

    print(
        f"Macro F1           : "
        f"{f1:.6f}"
    )

    print(
        f"Weighted F1        : "
        f"{weighted_f1:.6f}"
    )

    print(
        f"Inference time     : "
        f"{elapsed:.4f} seconds"
    )


    validation_results.append({

        "model": model_name,

        "split": "validation",

        "accuracy": accuracy,

        "balanced_accuracy":
            balanced_accuracy,

        "macro_precision":
            precision,

        "macro_recall":
            recall,

        "macro_f1":
            f1,

        "weighted_precision":
            weighted_precision,

        "weighted_recall":
            weighted_recall,

        "weighted_f1":
            weighted_f1,

        "n_samples":
            len(y_validation),

        "inference_seconds":
            elapsed,
    })


validation_results_df = pd.DataFrame(
    validation_results
)


validation_results_df = (
    validation_results_df
    .sort_values(
        by=[
            "macro_f1",
            "accuracy",
            "balanced_accuracy"
        ],
        ascending=False
    )
    .reset_index(drop=True)
)


print()

print(
    validation_results_df.to_string(
        index=False
    )
)


validation_results_df.to_csv(
    VALIDATION_RESULTS_FILE,
    index=False
)


passed(
    "Validation results saved."
)


# ================================================================
# MODEL SELECTION
# ================================================================

section(
    "MODEL SELECTION"
)


# IMPORTANT:
# Selection uses ONLY validation data.
best_model_name = (
    validation_results_df
    .iloc[0]["model"]
)


best_validation_row = (
    validation_results_df.iloc[0]
)


print(
    "Selected model:",
    best_model_name
)


print(
    "Selection criterion:",
    "highest validation macro F1"
)


print(
    "Validation macro F1:",
    f"{best_validation_row['macro_f1']:.6f}"
)


print(
    "Validation accuracy:",
    f"{best_validation_row['accuracy']:.6f}"
)


passed(
    "Best baseline model selected "
    "using validation data only."
)


# ================================================================
# LOAD TEST EMBEDDINGS
# ================================================================

section(
    "LOADING TEST EMBEDDINGS"
)

print(
    "IMPORTANT: Test embeddings are being "
    "loaded only after model selection."
)


X_test, test_memmap_path = (
    load_embeddings_memmap(
        test_df,
        "Loading test embeddings...",
        "test_embeddings.dat"
    )
)


y_test = test_df[
    "_label"
].to_numpy(
    dtype=np.int64,
    copy=True
)


passed(
    "Test embeddings loaded after "
    "validation-based model selection."
)


# ================================================================
# STANDARDIZE TEST SET
# ================================================================

section(
    "STANDARDIZING TEST EMBEDDINGS"
)


X_test_scaled = (
    scaler.transform(
        X_test
    )
)


passed(
    "Test embeddings transformed using "
    "training-fitted scaler."
)


# ================================================================
# FINAL TEST EVALUATION
# ================================================================

section(
    "FINAL TEST SET EVALUATION"
)

best_model = models[
    best_model_name
]


print(
    "Final selected model:",
    best_model_name
)


print(
    "Test recordings:",
    len(y_test)
)


print(
    "Test evaluation is being performed "
    "exactly once for the selected baseline."
)


start_time = time.time()


y_test_pred = best_model.predict(
    X_test_scaled
)


test_elapsed = (
    time.time()
    - start_time
)


# ================================================================
# TEST METRICS
# ================================================================

test_accuracy = accuracy_score(
    y_test,
    y_test_pred
)


test_balanced_accuracy = (
    balanced_accuracy_score(
        y_test,
        y_test_pred
    )
)


(
    test_precision,
    test_recall,
    test_f1,
    _
) = (
    precision_recall_fscore_support(
        y_test,
        y_test_pred,
        average="macro",
        zero_division=0
    )
)


(
    test_weighted_precision,
    test_weighted_recall,
    test_weighted_f1,
    _
) = (
    precision_recall_fscore_support(
        y_test,
        y_test_pred,
        average="weighted",
        zero_division=0
    )
)


print()

print(
    "Test Accuracy:",
    f"{test_accuracy:.6f}"
)


print(
    "Test Balanced Accuracy:",
    f"{test_balanced_accuracy:.6f}"
)


print(
    "Test Macro Precision:",
    f"{test_precision:.6f}"
)


print(
    "Test Macro Recall:",
    f"{test_recall:.6f}"
)


print(
    "Test Macro F1:",
    f"{test_f1:.6f}"
)


print(
    "Test Weighted F1:",
    f"{test_weighted_f1:.6f}"
)


print(
    "Test inference time:",
    f"{test_elapsed:.4f} seconds"
)


# ================================================================
# TEST RESULT TABLE
# ================================================================

test_result = pd.DataFrame([
    {

        "model":
            best_model_name,

        "split":
            "test",

        "accuracy":
            test_accuracy,

        "balanced_accuracy":
            test_balanced_accuracy,

        "macro_precision":
            test_precision,

        "macro_recall":
            test_recall,

        "macro_f1":
            test_f1,

        "weighted_precision":
            test_weighted_precision,

        "weighted_recall":
            test_weighted_recall,

        "weighted_f1":
            test_weighted_f1,

        "n_samples":
            len(y_test),

        "inference_seconds":
            test_elapsed,
    }
])


test_result.to_csv(
    TEST_RESULTS_FILE,
    index=False
)


passed(
    "Test result saved."
)


# ================================================================
# CONFUSION MATRIX
# ================================================================

section(
    "CREATING TEST CONFUSION MATRIX"
)


cm = confusion_matrix(
    y_test,
    y_test_pred,
    labels=list(
        range(
            len(EXPECTED_CLASSES)
        )
    )
)


cm_df = pd.DataFrame(
    cm,
    index=EXPECTED_CLASSES,
    columns=EXPECTED_CLASSES
)


cm_df.index.name = "true_class"


cm_df.to_csv(
    CONFUSION_MATRIX_FILE
)


print(
    "Confusion matrix shape:",
    cm.shape
)


passed(
    "Test confusion matrix saved."
)


# ================================================================
# CLASSIFICATION REPORT
# ================================================================

section(
    "CREATING TEST CLASSIFICATION REPORT"
)


report_dict = classification_report(
    y_test,
    y_test_pred,
    labels=list(
        range(
            len(EXPECTED_CLASSES)
        )
    ),
    target_names=EXPECTED_CLASSES,
    output_dict=True,
    zero_division=0
)


report_df = pd.DataFrame(
    report_dict
).transpose()


report_df.to_csv(
    CLASSIFICATION_REPORT_FILE
)


passed(
    "Test classification report saved."
)


# ================================================================
# CLASS-WISE TEST PERFORMANCE
# ================================================================

section(
    "CLASS-WISE TEST PERFORMANCE"
)


class_correct = np.zeros(
    len(EXPECTED_CLASSES),
    dtype=np.int64
)


class_total = np.zeros(
    len(EXPECTED_CLASSES),
    dtype=np.int64
)


for true_label, predicted_label in zip(
    y_test,
    y_test_pred
):

    class_total[
        true_label
    ] += 1


    if true_label == predicted_label:

        class_correct[
            true_label
        ] += 1


class_accuracy_rows = []


for idx, class_name in enumerate(
    EXPECTED_CLASSES
):

    if class_total[idx] > 0:

        acc = (
            class_correct[idx]
            /
            class_total[idx]
        )

    else:

        acc = np.nan


    class_accuracy_rows.append({

        "class_index":
            idx,

        "class":
            class_name,

        "correct":
            int(
                class_correct[idx]
            ),

        "total":
            int(
                class_total[idx]
            ),

        "class_accuracy":
            acc,

    })


class_accuracy_df = pd.DataFrame(
    class_accuracy_rows
)


# ================================================================
# IMPORTANT Baseline Feature Comparison COMPATIBILITY FILE
# ================================================================

class_accuracy_df.to_csv(
    CLASSWISE_PERFORMANCE_FILE,
    index=False
)


# ================================================================
# BACKWARD-COMPATIBILITY FILE
# ================================================================

class_accuracy_df.to_csv(
    CLASS_ACCURACY_FILE,
    index=False
)


print(
    class_accuracy_df.to_string(
        index=False
    )
)


passed(
    "Class-wise test performance saved."
)


print(
    "Baseline Feature Comparison compatibility file:",
    CLASSWISE_PERFORMANCE_FILE
)


# ================================================================
# FINAL SUMMARY
# ================================================================

section(
    "CALCULATING YAMNet Embedding Baseline SUMMARY"
)


summary_row = {

    "total_recordings":
        EXPECTED_TOTAL,

    "train_recordings":
        EXPECTED_SPLITS[
            "train"
        ],

    "validation_recordings":
        EXPECTED_SPLITS[
            "validation"
        ],

    "test_recordings":
        EXPECTED_SPLITS[
            "test"
        ],

    "number_of_classes":
        len(
            EXPECTED_CLASSES
        ),

    "embedding_dimension":
        EXPECTED_EMBEDDING_DIM,

    "best_model":
        best_model_name,

    "validation_accuracy":
        safe_float(
            best_validation_row[
                "accuracy"
            ]
        ),

    "validation_balanced_accuracy":
        safe_float(
            best_validation_row[
                "balanced_accuracy"
            ]
        ),

    "validation_macro_precision":
        safe_float(
            best_validation_row[
                "macro_precision"
            ]
        ),

    "validation_macro_recall":
        safe_float(
            best_validation_row[
                "macro_recall"
            ]
        ),

    "validation_macro_f1":
        safe_float(
            best_validation_row[
                "macro_f1"
            ]
        ),

    "validation_weighted_f1":
        safe_float(
            best_validation_row[
                "weighted_f1"
            ]
        ),

    "test_accuracy":
        safe_float(
            test_accuracy
        ),

    "test_balanced_accuracy":
        safe_float(
            test_balanced_accuracy
        ),

    "test_macro_precision":
        safe_float(
            test_precision
        ),

    "test_macro_recall":
        safe_float(
            test_recall
        ),

    "test_macro_f1":
        safe_float(
            test_f1
        ),

    "test_weighted_f1":
        safe_float(
            test_weighted_f1
        ),

    "test_inference_seconds":
        safe_float(
            test_elapsed
        ),

    "random_state":
        RANDOM_STATE,

    "test_used_for_model_selection":
        False,

    "test_used_for_training":
        False,

    "standardization_fitted_on_training_only":
        True,

    "embedding_source":
        "YAMNet Embeddings YAMNet mean-pooled embeddings",

    "embedding_dimension_expected":
        EXPECTED_EMBEDDING_DIM,

    "feature_storage":
        "disk-backed NumPy memmap",

    "feature_dtype":
        "float32",

    "source_filename_missing_values_allowed":
        True,

    "source_filename_used_for_training":
        False,

    "source_filename_used_for_recording_isolation":
        False,

}


summary_df = pd.DataFrame([
    summary_row
])


summary_df.to_csv(
    SUMMARY_FILE,
    index=False
)


print()

print(
    summary_df.to_string(
        index=False
    )
)


passed(
    "YAMNet Embedding Baseline summary saved successfully."
)


# ================================================================
# CONFIGURATION FILE
# ================================================================

section(
    "SAVING YAMNet Embedding Baseline CONFIGURATION"
)


config = {

    "project":
        "EcoSense-AI v2",

    "step":
        23,

    "title":
        "YAMNet Embedding Baseline Classifier",

    "project_root":
        PROJECT_ROOT,

    "input": {

        "yamnet_embeddings_directory":
            YAMNET_EMBEDDINGS_DIR,

        "embedding_manifest":
            EMBEDDING_MANIFEST,

        "embedding_source":
            "YAMNet pretrained model, "
            "YAMNet Embeddings mean-pooled embeddings",

        "embedding_dimension":
            EXPECTED_EMBEDDING_DIM,
    },


    "dataset": {

        "total_recordings":
            EXPECTED_TOTAL,

        "classes":
            EXPECTED_CLASSES,

        "number_of_classes":
            len(
                EXPECTED_CLASSES
            ),

        "split_counts":
            EXPECTED_SPLITS,
    },


    "recording_identity": {

        "identity_column":
            (
                RECORDING_ID_COL
                if RECORDING_ID_COL is not None
                else
                "resolved_embedding_path"
            ),

        "fallback":
            "resolved embedding path",

        "source_filename_not_used_for_isolation":
            True,
    },


    "preprocessing": {

        "standardization":
            "StandardScaler",

        "scaler_fit_on":
            "training_data_only",

        "feature_dtype":
            "float32",

        "feature_storage":
            "disk-backed NumPy memmap",
    },


    "models": {

        "logistic_regression": {

            "max_iter":
                2000,

            "solver":
                "lbfgs",
        },


        "linear_svm": {

            "kernel":
                "linear",

            "C":
                1.0,
        },


        "rbf_svm": {

            "kernel":
                "rbf",

            "C":
                10.0,

            "gamma":
                "scale",
        },


        "knn": {

            "n_neighbors":
                5,

            "weights":
                "distance",

            "metric":
                "euclidean",
        },
    },


    "model_selection": {

        "criterion":
            "highest validation macro F1",

        "test_used_for_selection":
            False,

        "test_used_for_training":
            False,

        "random_state":
            RANDOM_STATE,
    },


    "outputs": {

        "summary":
            SUMMARY_FILE,

        "validation_results":
            VALIDATION_RESULTS_FILE,

        "test_results":
            TEST_RESULTS_FILE,

        "confusion_matrix":
            CONFUSION_MATRIX_FILE,

        "classification_report":
            CLASSIFICATION_REPORT_FILE,

        "classwise_performance":
            CLASSWISE_PERFORMANCE_FILE,

        "class_accuracy":
            CLASS_ACCURACY_FILE,
    },


    "memory_strategy": {

        "embedding_dtype":
            "float32",

        "embedding_loading":
            "disk-backed memmap",

        "numpy_memmap_loading":
            True,

        "batch_size":
            BATCH_SIZE,

        "temporary_memmap_directory":
            MEMMAP_DIR,

        "temporary_files_removed_after_run":
            True,
    },


    "data_integrity": {

        "original_audio_modified":
            False,

        "original_dataset_split_modified":
            False,

        "original_audio_cache_modified":
            False,

        "original_yamnet_embedding_files_modified":
            False,
    },

}


with open(
    CONFIG_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        config,
        f,
        indent=4
    )


passed(
    "YAMNet Embedding Baseline configuration saved."
)


# ================================================================
# FLUSH MEMMAPS
# ================================================================

section(
    "FLUSHING TEMPORARY FEATURE STORAGE"
)


try:

    X_train.flush()

except Exception:
    pass


try:

    X_validation.flush()

except Exception:
    pass


try:

    X_test_scaled.flush()

except Exception:
    pass


passed(
    "Temporary disk-backed feature matrices flushed."
)


# ================================================================
# RELEASE LARGE OBJECTS
# ================================================================

del X_train
del X_validation
del X_test_scaled

gc.collect()


# ================================================================
# FINAL OUTPUT VERIFICATION
# ================================================================

section(
    "FINAL OUTPUT VERIFICATION"
)


output_files = [

    SUMMARY_FILE,

    VALIDATION_RESULTS_FILE,

    TEST_RESULTS_FILE,

    CONFUSION_MATRIX_FILE,

    CLASSIFICATION_REPORT_FILE,

    CLASSWISE_PERFORMANCE_FILE,

    CLASS_ACCURACY_FILE,

    CONFIG_FILE,

]


for file_path in output_files:

    if not os.path.isfile(
        file_path
    ):

        fail(
            f"Expected output file missing: "
            f"{file_path}"
        )


passed(
    "All YAMNet Embedding Baseline output files exist."
)


if len(summary_df) != 1:

    fail(
        "YAMNet Embedding Baseline summary must contain "
        "exactly one row."
    )


passed(
    "YAMNet Embedding Baseline summary contains "
    "one scalar summary row."
)


numeric_columns = [

    "validation_accuracy",

    "validation_balanced_accuracy",

    "validation_macro_precision",

    "validation_macro_recall",

    "validation_macro_f1",

    "test_accuracy",

    "test_balanced_accuracy",

    "test_macro_precision",

    "test_macro_recall",

    "test_macro_f1",

]


for column in numeric_columns:

    value = (
        summary_df.iloc[0][
            column
        ]
    )

    if not np.isfinite(
        float(value)
    ):

        fail(
            f"Non-finite summary value "
            f"detected: {column}"
        )


passed(
    "All numerical summary values are finite."
)


# ================================================================
# VERIFY CLASSWISE FILE
# ================================================================

if not os.path.isfile(
    CLASSWISE_PERFORMANCE_FILE
):

    fail(
        "Baseline Feature Comparison compatibility file "
        "was not created."
    )


classwise_check = pd.read_csv(
    CLASSWISE_PERFORMANCE_FILE
)


if len(classwise_check) != len(
    EXPECTED_CLASSES
):

    fail(
        "Class-wise performance file does not "
        "contain exactly 13 classes."
    )


passed(
    "Baseline Feature Comparison class-wise performance file verified."
)


# ================================================================
# CLEAN TEMPORARY MEMMAP FILES
# ================================================================

section(
    "CLEANING TEMPORARY MEMMAP FILES"
)


# At this point the large arrays have been
# deleted and garbage collected.

for temporary_file in [

    train_memmap_path,

    validation_memmap_path,

    test_memmap_path,

]:

    safe_remove(
        temporary_file
    )


# Try removing the directory if empty.
try:

    if os.path.isdir(
        MEMMAP_DIR
    ) and not os.listdir(
        MEMMAP_DIR
    ):

        os.rmdir(
            MEMMAP_DIR
        )

        passed(
            "Temporary memmap directory removed."
        )

except Exception as exc:

    print(
        "WARNING: Temporary memmap directory "
        "could not be removed:"
    )

    print(
        exc
    )


# ================================================================
# FINAL RESULT
# ================================================================

section(
    "YAMNet Embedding Baseline FINAL RESULT"
)


print(
    "PASS: YAMNet Embeddings embedding manifest loaded."
)


print(
    f"PASS: Exactly "
    f"{EXPECTED_TOTAL} recordings verified."
)


print(
    "PASS: Fixed split verified: "
    "988 train / 247 validation / 260 test."
)


print(
    "PASS: Recording identity verified."
)


print(
    "PASS: No recording overlap between train, "
    "validation and test."
)


print(
    "PASS: All 1495 embedding files exist."
)


print(
    "PASS: YAMNet embedding dimension verified: 1024."
)


print(
    "PASS: Training embeddings loaded successfully "
    "using disk-backed storage."
)


print(
    "PASS: Validation embeddings loaded successfully "
    "using disk-backed storage."
)


print(
    "PASS: Standardization fitted using "
    "training data only."
)


print(
    "PASS: Baseline classifiers trained."
)


print(
    "PASS: Model selection performed using "
    "validation data only."
)


print(
    f"PASS: Selected model: "
    f"{best_model_name}"
)


print(
    f"PASS: Validation Macro F1: "
    f"{best_validation_row['macro_f1']:.6f}"
)


print(
    f"PASS: Final Test Accuracy: "
    f"{test_accuracy:.6f}"
)


print(
    f"PASS: Final Test Macro F1: "
    f"{test_f1:.6f}"
)


print(
    "PASS: Test recordings were not used "
    "for model selection."
)


print(
    "PASS: Test recordings were not used "
    "for training."
)


print(
    "PASS: Test set evaluated only after "
    "model selection."
)


print(
    "PASS: Baseline Feature Comparison-compatible class-wise "
    "performance file created."
)


print()
print(
    "Output directory:"
)

print(
    OUTPUT_DIR
)


print()
print(
    "Summary:"
)

print(
    SUMMARY_FILE
)


print()
print(
    "Validation results:"
)

print(
    VALIDATION_RESULTS_FILE
)


print()
print(
    "Test results:"
)

print(
    TEST_RESULTS_FILE
)


print()
print(
    "Confusion matrix:"
)

print(
    CONFUSION_MATRIX_FILE
)


print()
print(
    "Classification report:"
)

print(
    CLASSIFICATION_REPORT_FILE
)


print()
print(
    "Class-wise performance:"
)

print(
    CLASSWISE_PERFORMANCE_FILE
)


print()
print(
    "Class accuracy:"
)

print(
    CLASS_ACCURACY_FILE
)


print()
print(
    "Configuration:"
)

print(
    CONFIG_FILE
)


print()
print(
    "Original audio files were NOT modified."
)


print(
    "Original dataset split files were NOT modified."
)


print(
    "Original audio cache files were NOT modified."
)


print(
    "Original YAMNet embedding files were NOT modified."
)


print()
print(
    "YAMNet Embedding Baseline is complete."
)


print(
    "=" * 70
)

