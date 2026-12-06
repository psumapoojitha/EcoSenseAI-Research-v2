"""
EcoSense-AI v2 - Log-Mel Baseline
LOG-MEL FEATURE BASELINE CLASSIFIER

Purpose:
Establish a controlled handcrafted Log-Mel baseline using the
same fixed experimental split and classifier-selection protocol
used in YAMNet Embedding Baseline.

Experimental split:
    Train      : 988
    Validation : 247
    Test       : 260

Classes:
    13 unified environmental sound classes

Protocol:
    1. Load existing Log-Mel feature manifest.
    2. Verify recording identity and split isolation.
    3. Load Log-Mel features.
    4. Convert each recording into a fixed-length feature vector.
    5. Fit standardization on TRAINING data only.
    6. Train four baseline classifiers.
    7. Select best model using VALIDATION Macro F1 only.
    8. Load TEST data only after model selection.
    9. Evaluate the selected model exactly once on TEST.
   10. Save validation/test results, confusion matrix,
       classification report, class-wise results, summary,
       and configuration.

No original audio files, split files, or feature caches are modified.
"""

import os
import sys
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

warnings.filterwarnings("ignore")


# ======================================================================
# CONFIGURATION
# ======================================================================

PROJECT_ROOT = Path(
    __import__("os").environ.get("ECOSENSE_ROOT", ".")
)

ANALYSIS_DIR = PROJECT_ROOT / "datasets" / "analysis"

# Existing CNN Baseline Test/Log-Mel manifest.
FEATURE_MANIFEST = (
    ANALYSIS_DIR /
    "logmel_feature_manifest.csv"
)

# Log-Mel Baseline output.
OUTPUT_DIR = (
    ANALYSIS_DIR /
    "logmel_baseline"
)

RESULTS_DIR = OUTPUT_DIR / "results"
CONFIG_DIR = OUTPUT_DIR / "config"

VALIDATION_RESULTS_FILE = (
    RESULTS_DIR /
    "logmel_baseline_validation_results.csv"
)

TEST_RESULTS_FILE = (
    RESULTS_DIR /
    "logmel_baseline_test_results.csv"
)

CONFUSION_MATRIX_FILE = (
    RESULTS_DIR /
    "test_confusion_matrix.csv"
)

CLASSIFICATION_REPORT_FILE = (
    RESULTS_DIR /
    "test_classification_report.csv"
)

CLASSWISE_FILE = (
    RESULTS_DIR /
    "logmel_baseline_test_classwise_performance.csv"
)

SUMMARY_FILE = (
    RESULTS_DIR /
    "logmel_baseline_summary.csv"
)

CONFIG_FILE = (
    CONFIG_DIR /
    "logmel_baseline_config.json"
)


# Fixed experimental protocol.
EXPECTED_TOTAL = 1495
EXPECTED_TRAIN = 988
EXPECTED_VALIDATION = 247
EXPECTED_TEST = 260

RANDOM_STATE = 42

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

EXPECTED_NUM_CLASSES = 13


# ======================================================================
# UTILITY FUNCTIONS
# ======================================================================

def banner(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def fail(message):
    raise RuntimeError(message)


def pass_msg(message):
    print(f"PASS: {message}")


def warn_msg(message):
    print(f"WARNING: {message}")


def normalize_split(value):
    """
    Normalize split labels to:
        train
        validation
        test
    """
    if pd.isna(value):
        return ""

    s = str(value).strip().lower()

    replacements = {
        "val": "validation",
        "valid": "validation",
        "validation": "validation",
        "train": "train",
        "training": "train",
        "test": "test",
        "testing": "test",
    }

    return replacements.get(s, s)


def detect_column(columns, candidates, required=True):
    """
    Detect a column using exact names first and then
    case-insensitive matching.
    """
    columns = list(columns)

    # Exact match.
    for candidate in candidates:
        if candidate in columns:
            return candidate

    # Case-insensitive match.
    lower_map = {
        str(c).strip().lower(): c
        for c in columns
    }

    for candidate in candidates:
        key = candidate.strip().lower()
        if key in lower_map:
            return lower_map[key]

    if required:
        fail(
            "Could not identify required column. "
            f"Candidates: {candidates}"
        )

    return None


def read_manifest_header(path):
    """
    Read only the CSV header.
    """
    try:
        return pd.read_csv(
            path,
            nrows=0,
            engine="c",
        )
    except Exception:
        return pd.read_csv(
            path,
            nrows=0,
            engine="python",
        )


def read_required_columns(path, columns):
    """
    Load only required scalar columns.

    The feature vectors themselves are stored externally and are
    loaded one recording at a time to avoid unnecessary memory usage.
    """
    try:
        return pd.read_csv(
            path,
            usecols=columns,
            engine="c",
        )
    except Exception as e:
        warn_msg(
            "C parser could not safely parse the manifest. "
            "Retrying using the Python parser..."
        )

        return pd.read_csv(
            path,
            usecols=columns,
            engine="python",
        )


def resolve_feature_path(value):
    """
    Resolve a feature-cache path.

    Supports:
      - absolute paths
      - paths relative to project root
      - paths relative to analysis directory
    """
    if pd.isna(value):
        return None

    p = Path(str(value).strip())

    if p.is_absolute():
        return p

    candidates = [
        PROJECT_ROOT / p,
        ANALYSIS_DIR / p,
        FEATURE_MANIFEST.parent / p,
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    # Return project-root interpretation for diagnostic purposes.
    return PROJECT_ROOT / p


def load_feature_vector(path):
    """
    Load a Log-Mel feature cache.

    Expected formats:
        .npy
        .npz

    The loaded feature is converted to float32.
    """
    path = Path(path)

    if not path.exists():
        fail(f"Feature file does not exist: {path}")

    suffix = path.suffix.lower()

    if suffix == ".npy":
        feature = np.load(
            path,
            allow_pickle=False,
        )

    elif suffix == ".npz":
        data = np.load(
            path,
            allow_pickle=False,
        )

        keys = list(data.keys())

        if not keys:
            fail(f"Empty NPZ feature file: {path}")

        # Prefer a conventional feature key.
        preferred = [
            "feature",
            "features",
            "logmel",
            "logmel_feature",
            "array",
        ]

        selected_key = None

        for key in preferred:
            if key in data:
                selected_key = key
                break

        if selected_key is None:
            selected_key = keys[0]

        feature = data[selected_key]

    else:
        fail(
            f"Unsupported feature file format: {path.suffix} "
            f"for {path}"
        )

    feature = np.asarray(feature)

    if feature.size == 0:
        fail(f"Feature file is empty: {path}")

    feature = feature.astype(
        np.float32,
        copy=False,
    )

    if not np.all(np.isfinite(feature)):
        fail(
            f"Non-finite values detected in feature file: {path}"
        )

    return feature


def convert_to_fixed_vector(feature):
    """
    Convert a Log-Mel feature tensor into a fixed-length vector.

    This function supports common representations:

        (mel_bins, time_frames)
        (time_frames, mel_bins)

    For 2-D Log-Mel features, temporal mean pooling is used.

    If the feature is already 1-D, it is retained.

    The goal is to create ONE fixed-size recording representation
    for conventional baseline classifiers.
    """
    feature = np.asarray(feature, dtype=np.float32)

    if feature.ndim == 1:
        vector = feature

    elif feature.ndim == 2:
        # For standard Log-Mel matrices, identify the smaller
        # dimension as the mel-frequency dimension.
        rows, cols = feature.shape

        if rows <= cols:
            # (mel_bins, time)
            vector = np.mean(
                feature,
                axis=1,
            )
        else:
            # (time, mel_bins)
            vector = np.mean(
                feature,
                axis=0,
            )

    elif feature.ndim == 3:
        # Remove singleton dimensions where possible.
        squeezed = np.squeeze(feature)

        if squeezed.ndim == 2:
            return convert_to_fixed_vector(squeezed)

        # Generic fallback:
        # flatten all dimensions except the first temporal-like
        # dimension, then mean over the first dimension.
        vector = np.mean(
            squeezed.reshape(
                squeezed.shape[0],
                -1,
            ),
            axis=0,
        )

    else:
        # Generic safe fallback.
        vector = feature.reshape(-1)

    vector = np.asarray(
        vector,
        dtype=np.float32,
    ).reshape(-1)

    if vector.size == 0:
        fail("Converted feature vector is empty.")

    if not np.all(np.isfinite(vector)):
        fail("Converted feature vector contains non-finite values.")

    return vector


def inspect_feature_dimensions(df, feature_col, n_samples=10):
    """
    Inspect a small number of feature files before constructing
    the complete matrix.
    """
    dimensions = []
    original_shapes = []

    sample_count = min(
        n_samples,
        len(df),
    )

    for i in range(sample_count):
        path = resolve_feature_path(
            df.iloc[i][feature_col]
        )

        feature = load_feature_vector(path)
        vector = convert_to_fixed_vector(feature)

        original_shapes.append(tuple(feature.shape))
        dimensions.append(vector.shape[0])

    if len(set(dimensions)) != 1:
        fail(
            "Log-Mel features do not produce a consistent fixed "
            f"dimension in the spot check. Dimensions: {dimensions}"
        )

    return original_shapes, dimensions[0]


def build_feature_matrix(df, feature_col, expected_dimension, split_name):
    """
    Load feature files one at a time into a float32 matrix.
    """
    n = len(df)

    print()
    print(f"Loading {split_name} Log-Mel features...")
    print(f"Number of recordings: {n}")
    print(f"Feature dimension: {expected_dimension}")

    # Memory estimate.
    required_bytes = (
        n *
        expected_dimension *
        np.dtype(np.float32).itemsize
    )

    required_mb = required_bytes / (
        1024 ** 2
    )

    print(
        f"Estimated matrix memory: "
        f"{required_mb:.2f} MB"
    )

    X = np.empty(
        (n, expected_dimension),
        dtype=np.float32,
    )

    for i, (_, row) in enumerate(
        df.iterrows(),
        start=0,
    ):
        path = resolve_feature_path(
            row[feature_col]
        )

        feature = load_feature_vector(path)

        vector = convert_to_fixed_vector(
            feature
        )

        if vector.shape[0] != expected_dimension:
            fail(
                f"Feature dimension mismatch in "
                f"{split_name} at row {i + 1}: "
                f"expected {expected_dimension}, "
                f"got {vector.shape[0]}. "
                f"File: {path}"
            )

        X[i] = vector

        if (
            (i + 1) % 100 == 0
            or (i + 1) == n
        ):
            print(
                f"Feature loading progress: "
                f"{i + 1}/{n}"
            )

    print(
        f"Loaded matrix shape: {X.shape}"
    )
    print(
        f"Loaded matrix dtype: {X.dtype}"
    )

    return X


def evaluate_model(
    model,
    X,
    y,
    split_name,
):
    """
    Evaluate a classifier.
    """
    start = time.perf_counter()

    predictions = model.predict(X)

    inference_time = (
        time.perf_counter() - start
    )

    accuracy = accuracy_score(
        y,
        predictions,
    )

    balanced_accuracy = balanced_accuracy_score(
        y,
        predictions,
    )

    macro_precision = precision_score(
        y,
        predictions,
        average="macro",
        zero_division=0,
    )

    macro_recall = recall_score(
        y,
        predictions,
        average="macro",
        zero_division=0,
    )

    macro_f1 = f1_score(
        y,
        predictions,
        average="macro",
        zero_division=0,
    )

    weighted_precision = precision_score(
        y,
        predictions,
        average="weighted",
        zero_division=0,
    )

    weighted_recall = recall_score(
        y,
        predictions,
        average="weighted",
        zero_division=0,
    )

    weighted_f1 = f1_score(
        y,
        predictions,
        average="weighted",
        zero_division=0,
    )

    print()
    print("-" * 70)
    print(f"Evaluating: {split_name}")
    print(f"Accuracy           : {accuracy:.6f}")
    print(
        f"Balanced Accuracy  : "
        f"{balanced_accuracy:.6f}"
    )
    print(
        f"Macro Precision    : "
        f"{macro_precision:.6f}"
    )
    print(
        f"Macro Recall       : "
        f"{macro_recall:.6f}"
    )
    print(
        f"Macro F1           : "
        f"{macro_f1:.6f}"
    )
    print(
        f"Weighted F1        : "
        f"{weighted_f1:.6f}"
    )
    print(
        f"Inference time     : "
        f"{inference_time:.4f} seconds"
    )

    result = {
        "model": split_name,
        "split": split_name,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_f1": weighted_f1,
        "n_samples": len(y),
        "inference_seconds": inference_time,
    }

    return result, predictions


# ======================================================================
# MAIN
# ======================================================================

if __name__ == "__main__":

    # ==================================================================
    # DIRECTORY VERIFICATION
    # ==================================================================

    banner("DIRECTORY VERIFICATION")

    if not PROJECT_ROOT.exists():
        fail(
            f"Project root does not exist: "
            f"{PROJECT_ROOT}"
        )

    pass_msg("Project root exists.")

    if not FEATURE_MANIFEST.exists():
        fail(
            f"Log-Mel feature manifest does not exist: "
            f"{FEATURE_MANIFEST}"
        )

    pass_msg("Log-Mel feature manifest exists.")

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    CONFIG_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    pass_msg(
        "Log-Mel Baseline output directories are ready."
    )

    # ==================================================================
    # DEPENDENCY VERIFICATION
    # ==================================================================

    banner("DEPENDENCY VERIFICATION")

    print(
        f"NumPy version: {np.__version__}"
    )
    print(
        f"Pandas version: {pd.__version__}"
    )

    try:
        import sklearn
        print(
            f"Scikit-learn version: "
            f"{sklearn.__version__}"
        )
    except Exception as e:
        fail(
            f"Scikit-learn dependency unavailable: {e}"
        )

    pass_msg(
        "Required Log-Mel baseline-classification "
        "dependencies are available."
    )

    # ==================================================================
    # READING MANIFEST HEADER
    # ==================================================================

    banner("READING LOG-MEL FEATURE MANIFEST HEADER")

    header_df = read_manifest_header(
        FEATURE_MANIFEST
    )

    manifest_columns = list(
        header_df.columns
    )

    print(
        f"Manifest columns detected: "
        f"{len(manifest_columns)}"
    )

    print(
        f"Columns: {manifest_columns}"
    )

    pass_msg("Manifest header loaded.")

    # ==================================================================
    # IDENTIFY REQUIRED COLUMNS
    # ==================================================================

    banner(
        "IDENTIFYING REQUIRED MANIFEST COLUMNS"
    )

    source_col = detect_column(
        manifest_columns,
        [
            "source_filename",
            "filename",
            "source_file",
        ],
    )

    class_col = detect_column(
        manifest_columns,
        [
            "unified_class",
            "class",
            "label",
        ],
    )

    split_col = detect_column(
        manifest_columns,
        [
            "split",
            "dataset_split",
        ],
    )

    feature_col = detect_column(
        manifest_columns,
        [
            "feature_path",
            "logmel_feature_path",
            "logmel_path",
            "feature_cache_path",
            "cache_path",
            "feature_file",
        ],
    )

    recording_id_col = detect_column(
        manifest_columns,
        [
            "recording_id",
            "unique_recording_id",
            "audio_id",
        ],
        required=False,
    )

    print(
        f"Source filename column: {source_col}"
    )
    print(
        f"Class column: {class_col}"
    )
    print(
        f"Split column: {split_col}"
    )
    print(
        f"Log-Mel feature path column: "
        f"{feature_col}"
    )

    if recording_id_col:
        print(
            f"Recording ID column: "
            f"{recording_id_col}"
        )
    else:
        warn_msg(
            "No explicit recording_id column "
            "detected. A deterministic identity will "
            "be generated from the feature path."
        )

    pass_msg(
        "Required manifest columns identified."
    )

    # ==================================================================
    # LOAD REQUIRED MANIFEST COLUMNS
    # ==================================================================

    banner(
        "LOADING REQUIRED MANIFEST COLUMNS"
    )

    required_columns = [
        source_col,
        class_col,
        split_col,
        feature_col,
    ]

    if recording_id_col:
        required_columns.append(
            recording_id_col
        )

    manifest = read_required_columns(
        FEATURE_MANIFEST,
        required_columns,
    )

    print(
        f"Manifest rows: {len(manifest)}"
    )

    if len(manifest) != EXPECTED_TOTAL:
        fail(
            f"Expected {EXPECTED_TOTAL} recordings "
            f"but found {len(manifest)}."
        )

    pass_msg(
        f"Manifest contains exactly "
        f"{EXPECTED_TOTAL} recordings."
    )

    # ==================================================================
    # MANIFEST VERIFICATION
    # ==================================================================

    banner("MANIFEST VERIFICATION")

    if manifest[feature_col].isna().any():
        fail(
            "Missing Log-Mel feature paths detected."
        )

    if manifest[class_col].isna().any():
        fail(
            "Missing class labels detected."
        )

    if manifest[split_col].isna().any():
        fail(
            "Missing split labels detected."
        )

    pass_msg(
        "Required manifest values are present."
    )

    # ==================================================================
    # CLASS VERIFICATION
    # ==================================================================

    banner("CLASS VERIFICATION")

    classes = sorted(
        manifest[class_col]
        .astype(str)
        .str.strip()
        .unique()
        .tolist()
    )

    print(
        f"Number of classes: {len(classes)}"
    )
    print(
        f"Classes: {classes}"
    )

    if len(classes) != EXPECTED_NUM_CLASSES:
        fail(
            f"Expected {EXPECTED_NUM_CLASSES} classes "
            f"but found {len(classes)}."
        )

    if classes != sorted(EXPECTED_CLASSES):
        fail(
            "Class set does not match the expected "
            "13-class experimental setup."
        )

    pass_msg(
        "Exactly the expected 13 classes."
    )

    # ==================================================================
    # SPLIT VERIFICATION
    # ==================================================================

    banner("SPLIT VERIFICATION")

    manifest["_normalized_split"] = (
        manifest[split_col]
        .apply(normalize_split)
    )

    split_counts = (
        manifest["_normalized_split"]
        .value_counts()
    )

    print(split_counts)

    expected_split_counts = {
        "train": EXPECTED_TRAIN,
        "validation": EXPECTED_VALIDATION,
        "test": EXPECTED_TEST,
    }

    for split_name, expected_count in (
        expected_split_counts.items()
    ):
        actual_count = int(
            split_counts.get(
                split_name,
                0,
            )
        )

        print(
            f"{split_name}: "
            f"actual={actual_count}, "
            f"expected={expected_count}"
        )

        if actual_count != expected_count:
            fail(
                f"Split count mismatch for "
                f"{split_name}."
            )

    pass_msg(
        "Fixed experimental split verified."
    )

    # ==================================================================
    # RECORDING IDENTITY VERIFICATION
    # ==================================================================

    banner(
        "RECORDING IDENTITY VERIFICATION"
    )

    if recording_id_col:
        recording_ids = (
            manifest[recording_id_col]
            .astype(str)
            .str.strip()
        )

        recording_identity_source = (
            f"manifest column '{recording_id_col}'"
        )

    else:
        recording_ids = (
            manifest[feature_col]
            .astype(str)
            .map(
                lambda x: os.path.normcase(
                    os.path.normpath(x)
                )
            )
        )

        recording_identity_source = (
            "normalized Log-Mel feature path"
        )

    manifest["_recording_identity"] = (
        recording_ids
    )

    unique_ids = (
        manifest["_recording_identity"]
        .nunique()
    )

    print(
        f"Recording identity source: "
        f"{recording_identity_source}"
    )
    print(
        f"Unique recording identities: "
        f"{unique_ids}"
    )

    if unique_ids != EXPECTED_TOTAL:
        fail(
            "Recording identities are not unique."
        )

    pass_msg(
        f"All {EXPECTED_TOTAL} recording identities "
        f"are unique."
    )

    # ==================================================================
    # RECORDING ISOLATION VERIFICATION
    # ==================================================================

    banner(
        "RECORDING ISOLATION VERIFICATION"
    )

    split_identity_sets = {}

    for split_name in [
        "train",
        "validation",
        "test",
    ]:
        split_identity_sets[split_name] = set(
            manifest.loc[
                manifest["_normalized_split"]
                == split_name,
                "_recording_identity",
            ]
        )

    train_ids = split_identity_sets["train"]
    validation_ids = split_identity_sets["validation"]
    test_ids = split_identity_sets["test"]

    train_val_overlap = (
        train_ids & validation_ids
    )
    train_test_overlap = (
        train_ids & test_ids
    )
    validation_test_overlap = (
        validation_ids & test_ids
    )

    if train_val_overlap:
        fail(
            "Recording overlap detected between "
            "train and validation."
        )

    if train_test_overlap:
        fail(
            "Recording overlap detected between "
            "train and test."
        )

    if validation_test_overlap:
        fail(
            "Recording overlap detected between "
            "validation and test."
        )

    pass_msg(
        "No recording overlap between train, "
        "validation and test."
    )

    pass_msg(
        "Recording isolation verified."
    )

    # ==================================================================
    # RESOLVE FEATURE PATHS
    # ==================================================================

    banner("RESOLVING LOG-MEL FEATURE PATHS")

    resolved_paths = []

    for i, value in enumerate(
        manifest[feature_col],
        start=1,
    ):
        path = resolve_feature_path(value)

        if path is None or not path.exists():
            fail(
                f"Missing Log-Mel feature file at "
                f"recording {i}: {path}"
            )

        resolved_paths.append(
            str(path)
        )

        if (
            i % 250 == 0
            or i == len(manifest)
        ):
            print(
                f"Path verification progress: "
                f"{i}/{len(manifest)}"
            )

    manifest["_resolved_feature_path"] = (
        resolved_paths
    )

    pass_msg(
        f"All {EXPECTED_TOTAL} Log-Mel feature "
        f"files exist."
    )

    # ==================================================================
    # FEATURE DIMENSION SPOT CHECK
    # ==================================================================

    banner(
        "LOG-MEL FEATURE DIMENSION SPOT CHECK"
    )

    spot_indices = sorted(
        set(
            [
                0,
                len(manifest) // 2,
                len(manifest) - 1,
            ]
        )
    )

    spot_dimensions = []

    for index in spot_indices:
        row = manifest.iloc[index]

        path = row[
            "_resolved_feature_path"
        ]

        feature = load_feature_vector(path)

        vector = convert_to_fixed_vector(
            feature
        )

        print(
            f"Recording {index + 1}: "
            f"original_shape={feature.shape}, "
            f"vector_shape={vector.shape}, "
            f"dtype={feature.dtype}"
        )

        spot_dimensions.append(
            vector.shape[0]
        )

    if len(set(spot_dimensions)) != 1:
        fail(
            "Spot-checked Log-Mel feature vectors "
            "do not have a consistent dimension."
        )

    LOGMEL_DIMENSION = spot_dimensions[0]

    print(
        f"Verified Log-Mel recording dimension: "
        f"{LOGMEL_DIMENSION}"
    )

    pass_msg(
        "Spot-checked Log-Mel features have a "
        "consistent fixed dimension."
    )

    # ==================================================================
    # CREATE TRAIN / VALIDATION / TEST DATAFRAMES
    # ==================================================================

    banner(
        "CREATING TRAIN / VALIDATION / TEST SETS"
    )

    train_df = manifest[
        manifest["_normalized_split"]
        == "train"
    ].reset_index(drop=True)

    validation_df = manifest[
        manifest["_normalized_split"]
        == "validation"
    ].reset_index(drop=True)

    test_df = manifest[
        manifest["_normalized_split"]
        == "test"
    ].reset_index(drop=True)

    print(
        f"Training recordings: "
        f"{len(train_df)}"
    )
    print(
        f"Validation recordings: "
        f"{len(validation_df)}"
    )
    print(
        f"Test recordings: "
        f"{len(test_df)}"
    )

    pass_msg(
        "Split datasets verified."
    )

    # ==================================================================
    # ENCODE CLASS LABELS
    # ==================================================================

    banner("ENCODING CLASS LABELS")

    class_to_index = {
        class_name: index
        for index, class_name in enumerate(
            EXPECTED_CLASSES
        )
    }

    print("Class encoding:")

    for class_name, index in (
        class_to_index.items()
    ):
        print(
            f"{index}: {class_name}"
        )

    def encode_labels(df):
        labels = []

        for value in df[class_col]:
            value = str(value).strip()

            if value not in class_to_index:
                fail(
                    f"Unknown class label: {value}"
                )

            labels.append(
                class_to_index[value]
            )

        return np.asarray(
            labels,
            dtype=np.int64,
        )

    y_train = encode_labels(
        train_df
    )

    y_validation = encode_labels(
        validation_df
    )

    y_test = encode_labels(
        test_df
    )

    pass_msg(
        "Class labels encoded."
    )

    # ==================================================================
    # LOAD TRAINING FEATURES
    # ==================================================================

    banner(
        "LOADING TRAINING LOG-MEL FEATURES"
    )

    X_train = build_feature_matrix(
        train_df,
        "_resolved_feature_path",
        LOGMEL_DIMENSION,
        "training",
    )

    pass_msg(
        "Training Log-Mel features loaded successfully."
    )

    # ==================================================================
    # LOAD VALIDATION FEATURES
    # ==================================================================

    banner(
        "LOADING VALIDATION LOG-MEL FEATURES"
    )

    X_validation = build_feature_matrix(
        validation_df,
        "_resolved_feature_path",
        LOGMEL_DIMENSION,
        "validation",
    )

    pass_msg(
        "Validation Log-Mel features loaded successfully."
    )

    # ==================================================================
    # DATASET NUMERICAL VERIFICATION
    # ==================================================================

    banner(
        "DATASET NUMERICAL VERIFICATION"
    )

    train_min = float(
        np.min(X_train)
    )
    train_max = float(
        np.max(X_train)
    )

    validation_min = float(
        np.min(X_validation)
    )
    validation_max = float(
        np.max(X_validation)
    )

    print(
        f"Training minimum: "
        f"{train_min:.6f}"
    )
    print(
        f"Training maximum: "
        f"{train_max:.6f}"
    )
    print(
        f"Validation minimum: "
        f"{validation_min:.6f}"
    )
    print(
        f"Validation maximum: "
        f"{validation_max:.6f}"
    )

    if not np.all(
        np.isfinite(X_train)
    ):
        fail(
            "Training Log-Mel features contain "
            "non-finite values."
        )

    if not np.all(
        np.isfinite(X_validation)
    ):
        fail(
            "Validation Log-Mel features contain "
            "non-finite values."
        )

    pass_msg(
        "Training and validation Log-Mel features "
        "are numerically valid."
    )

    # ==================================================================
    # FEATURE STANDARDIZATION
    # ==================================================================

    banner("FEATURE STANDARDIZATION")

    print(
        "Fitting StandardScaler using TRAINING "
        "data only..."
    )

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(
        X_train
    ).astype(
        np.float32,
        copy=False,
    )

    print(
        "Transforming validation data..."
    )

    X_validation_scaled = scaler.transform(
        X_validation
    ).astype(
        np.float32,
        copy=False,
    )

    pass_msg(
        "Feature standardization completed using "
        "training data only."
    )

    # ==================================================================
    # TRAIN BASELINE CLASSIFIERS
    # ==================================================================

    banner(
        "TRAINING BASELINE CLASSIFIERS"
    )

    models = {}

    # --------------------------------------------------------------
    # MODEL 1: LOGISTIC REGRESSION
    # --------------------------------------------------------------

    print()
    print("-" * 70)
    print(
        "MODEL 1: LOGISTIC REGRESSION"
    )
    print("-" * 70)

    start = time.perf_counter()

    logistic_model = LogisticRegression(
        max_iter=2000,
        random_state=RANDOM_STATE,
        solver="lbfgs",
        multi_class="auto",
    )

    logistic_model.fit(
        X_train_scaled,
        y_train,
    )

    logistic_training_time = (
        time.perf_counter() - start
    )

    models[
        "logistic_regression"
    ] = logistic_model

    print(
        f"Training time: "
        f"{logistic_training_time:.2f} seconds"
    )

    pass_msg(
        "Logistic Regression trained."
    )

    # --------------------------------------------------------------
    # MODEL 2: LINEAR SVM
    # --------------------------------------------------------------

    print()
    print("-" * 70)
    print(
        "MODEL 2: LINEAR SVM"
    )
    print("-" * 70)

    start = time.perf_counter()

    linear_svm_model = LinearSVC(
        C=1.0,
        random_state=RANDOM_STATE,
        max_iter=5000,
    )

    linear_svm_model.fit(
        X_train_scaled,
        y_train,
    )

    linear_svm_training_time = (
        time.perf_counter() - start
    )

    models[
        "linear_svm"
    ] = linear_svm_model

    print(
        f"Training time: "
        f"{linear_svm_training_time:.2f} seconds"
    )

    pass_msg(
        "Linear SVM trained."
    )

    # --------------------------------------------------------------
    # MODEL 3: RBF SVM
    # --------------------------------------------------------------

    print()
    print("-" * 70)
    print(
        "MODEL 3: RBF SVM"
    )
    print("-" * 70)

    start = time.perf_counter()

    rbf_svm_model = SVC(
        C=1.0,
        kernel="rbf",
        random_state=RANDOM_STATE,
    )

    rbf_svm_model.fit(
        X_train_scaled,
        y_train,
    )

    rbf_svm_training_time = (
        time.perf_counter() - start
    )

    models[
        "rbf_svm"
    ] = rbf_svm_model

    print(
        f"Training time: "
        f"{rbf_svm_training_time:.2f} seconds"
    )

    pass_msg(
        "RBF SVM trained."
    )

    # --------------------------------------------------------------
    # MODEL 4: KNN
    # --------------------------------------------------------------

    print()
    print("-" * 70)
    print(
        "MODEL 4: K-NEAREST NEIGHBORS"
    )
    print("-" * 70)

    start = time.perf_counter()

    knn_model = KNeighborsClassifier(
        n_neighbors=5,
        weights="uniform",
        metric="euclidean",
    )

    knn_model.fit(
        X_train_scaled,
        y_train,
    )

    knn_training_time = (
        time.perf_counter() - start
    )

    models["knn"] = knn_model

    print(
        f"Training time: "
        f"{knn_training_time:.2f} seconds"
    )

    pass_msg(
        "KNN trained."
    )

    # ==================================================================
    # VALIDATION EVALUATION
    # ==================================================================

    banner(
        "VALIDATION SET EVALUATION"
    )

    validation_results = []

    validation_predictions = {}

    for model_name, model in models.items():

        result, predictions = evaluate_model(
            model,
            X_validation_scaled,
            y_validation,
            model_name,
        )

        validation_results.append(
            result
        )

        validation_predictions[
            model_name
        ] = predictions

    validation_results_df = pd.DataFrame(
        validation_results
    )

    print()
    print(
        validation_results_df.to_string(
            index=False
        )
    )

    validation_results_df.to_csv(
        VALIDATION_RESULTS_FILE,
        index=False,
    )

    pass_msg(
        "Validation results saved."
    )

    # ==================================================================
    # MODEL SELECTION
    # ==================================================================

    banner("MODEL SELECTION")

    # Highest validation Macro F1.
    best_row = (
        validation_results_df
        .sort_values(
            by=[
                "macro_f1",
                "accuracy",
            ],
            ascending=False,
        )
        .iloc[0]
    )

    best_model_name = (
        best_row["model"]
    )

    best_validation_macro_f1 = float(
        best_row["macro_f1"]
    )

    best_validation_accuracy = float(
        best_row["accuracy"]
    )

    print(
        f"Selected model: "
        f"{best_model_name}"
    )

    print(
        "Selection criterion: "
        "highest validation macro F1"
    )

    print(
        f"Validation macro F1: "
        f"{best_validation_macro_f1:.6f}"
    )

    print(
        f"Validation accuracy: "
        f"{best_validation_accuracy:.6f}"
    )

    pass_msg(
        "Best baseline model selected using "
        "validation data only."
    )

    selected_model = models[
        best_model_name
    ]

    # ==================================================================
    # LOAD TEST FEATURES
    # ==================================================================

    banner(
        "LOADING TEST LOG-MEL FEATURES"
    )

    print(
        "IMPORTANT: Test features are being loaded "
        "only after model selection."
    )

    X_test = build_feature_matrix(
        test_df,
        "_resolved_feature_path",
        LOGMEL_DIMENSION,
        "test",
    )

    if not np.all(
        np.isfinite(X_test)
    ):
        fail(
            "Test Log-Mel features contain "
            "non-finite values."
        )

    pass_msg(
        "Test Log-Mel features loaded after "
        "validation-based model selection."
    )

    # ==================================================================
    # STANDARDIZE TEST FEATURES
    # ==================================================================

    banner(
        "STANDARDIZING TEST LOG-MEL FEATURES"
    )

    X_test_scaled = scaler.transform(
        X_test
    ).astype(
        np.float32,
        copy=False,
    )

    pass_msg(
        "Test Log-Mel features transformed using "
        "training-fitted scaler."
    )

    # ==================================================================
    # FINAL TEST EVALUATION
    # ==================================================================

    banner(
        "FINAL TEST SET EVALUATION"
    )

    print(
        f"Final selected model: "
        f"{best_model_name}"
    )

    print(
        f"Test recordings: "
        f"{len(y_test)}"
    )

    print(
        "Test evaluation is being performed "
        "exactly once for the selected baseline."
    )

    test_start = time.perf_counter()

    y_test_pred = selected_model.predict(
        X_test_scaled
    )

    test_inference_time = (
        time.perf_counter()
        - test_start
    )

    test_accuracy = accuracy_score(
        y_test,
        y_test_pred,
    )

    test_balanced_accuracy = (
        balanced_accuracy_score(
            y_test,
            y_test_pred,
        )
    )

    test_macro_precision = (
        precision_score(
            y_test,
            y_test_pred,
            average="macro",
            zero_division=0,
        )
    )

    test_macro_recall = (
        recall_score(
            y_test,
            y_test_pred,
            average="macro",
            zero_division=0,
        )
    )

    test_macro_f1 = (
        f1_score(
            y_test,
            y_test_pred,
            average="macro",
            zero_division=0,
        )
    )

    test_weighted_precision = (
        precision_score(
            y_test,
            y_test_pred,
            average="weighted",
            zero_division=0,
        )
    )

    test_weighted_recall = (
        recall_score(
            y_test,
            y_test_pred,
            average="weighted",
            zero_division=0,
        )
    )

    test_weighted_f1 = (
        f1_score(
            y_test,
            y_test_pred,
            average="weighted",
            zero_division=0,
        )
    )

    print()
    print(
        f"Test Accuracy: "
        f"{test_accuracy:.6f}"
    )

    print(
        f"Test Balanced Accuracy: "
        f"{test_balanced_accuracy:.6f}"
    )

    print(
        f"Test Macro Precision: "
        f"{test_macro_precision:.6f}"
    )

    print(
        f"Test Macro Recall: "
        f"{test_macro_recall:.6f}"
    )

    print(
        f"Test Macro F1: "
        f"{test_macro_f1:.6f}"
    )

    print(
        f"Test Weighted F1: "
        f"{test_weighted_f1:.6f}"
    )

    print(
        f"Test inference time: "
        f"{test_inference_time:.4f} seconds"
    )

    test_results_df = pd.DataFrame(
        [
            {
                "model": best_model_name,
                "split": "test",
                "accuracy": test_accuracy,
                "balanced_accuracy":
                    test_balanced_accuracy,
                "macro_precision":
                    test_macro_precision,
                "macro_recall":
                    test_macro_recall,
                "macro_f1":
                    test_macro_f1,
                "weighted_precision":
                    test_weighted_precision,
                "weighted_recall":
                    test_weighted_recall,
                "weighted_f1":
                    test_weighted_f1,
                "n_samples": len(y_test),
                "inference_seconds":
                    test_inference_time,
            }
        ]
    )

    test_results_df.to_csv(
        TEST_RESULTS_FILE,
        index=False,
    )

    pass_msg(
        "Test result saved."
    )

    # ==================================================================
    # CONFUSION MATRIX
    # ==================================================================

    banner(
        "CREATING TEST CONFUSION MATRIX"
    )

    cm = confusion_matrix(
        y_test,
        y_test_pred,
        labels=list(
            range(EXPECTED_NUM_CLASSES)
        ),
    )

    print(
        f"Confusion matrix shape: "
        f"{cm.shape}"
    )

    cm_df = pd.DataFrame(
        cm,
        index=EXPECTED_CLASSES,
        columns=EXPECTED_CLASSES,
    )

    cm_df.to_csv(
        CONFUSION_MATRIX_FILE
    )

    pass_msg(
        "Test confusion matrix saved."
    )

    # ==================================================================
    # CLASSIFICATION REPORT
    # ==================================================================

    banner(
        "CREATING TEST CLASSIFICATION REPORT"
    )

    report = classification_report(
        y_test,
        y_test_pred,
        labels=list(
            range(EXPECTED_NUM_CLASSES)
        ),
        target_names=EXPECTED_CLASSES,
        output_dict=True,
        zero_division=0,
    )

    report_df = (
        pd.DataFrame(report)
        .transpose()
    )

    report_df.to_csv(
        CLASSIFICATION_REPORT_FILE
    )

    pass_msg(
        "Test classification report saved."
    )

    # ==================================================================
    # CLASS-WISE TEST PERFORMANCE
    # ==================================================================

    banner(
        "CLASS-WISE TEST PERFORMANCE"
    )

    classwise_rows = []

    for class_index, class_name in enumerate(
        EXPECTED_CLASSES
    ):

        mask = (
            y_test == class_index
        )

        total = int(
            np.sum(mask)
        )

        correct = int(
            np.sum(
                y_test_pred[mask]
                == class_index
            )
        )

        class_accuracy = (
            correct / total
            if total > 0
            else 0.0
        )

        classwise_rows.append(
            {
                "class_index": class_index,
                "class": class_name,
                "correct": correct,
                "total": total,
                "class_accuracy":
                    class_accuracy,
            }
        )

    classwise_df = pd.DataFrame(
        classwise_rows
    )

    print(
        classwise_df.to_string(
            index=False
        )
    )

    classwise_df.to_csv(
        CLASSWISE_FILE,
        index=False,
    )

    pass_msg(
        "Class-wise test performance saved."
    )

    # ==================================================================
    # Log-Mel Baseline SUMMARY
    # ==================================================================

    banner(
        "CALCULATING Log-Mel Baseline SUMMARY"
    )

    summary = {
        "total_recordings":
            EXPECTED_TOTAL,

        "train_recordings":
            EXPECTED_TRAIN,

        "validation_recordings":
            EXPECTED_VALIDATION,

        "test_recordings":
            EXPECTED_TEST,

        "number_of_classes":
            EXPECTED_NUM_CLASSES,

        "logmel_feature_dimension":
            LOGMEL_DIMENSION,

        "best_model":
            best_model_name,

        "validation_accuracy":
            best_validation_accuracy,

        "validation_balanced_accuracy":
            float(
                best_row[
                    "balanced_accuracy"
                ]
            ),

        "validation_macro_precision":
            float(
                best_row[
                    "macro_precision"
                ]
            ),

        "validation_macro_recall":
            float(
                best_row[
                    "macro_recall"
                ]
            ),

        "validation_macro_f1":
            best_validation_macro_f1,

        "validation_weighted_f1":
            float(
                best_row[
                    "weighted_f1"
                ]
            ),

        "test_accuracy":
            float(test_accuracy),

        "test_balanced_accuracy":
            float(
                test_balanced_accuracy
            ),

        "test_macro_precision":
            float(
                test_macro_precision
            ),

        "test_macro_recall":
            float(
                test_macro_recall
            ),

        "test_macro_f1":
            float(test_macro_f1),

        "test_weighted_f1":
            float(test_weighted_f1),

        "test_inference_seconds":
            float(test_inference_time),

        "random_state":
            RANDOM_STATE,

        "test_used_for_model_selection":
            False,

        "test_used_for_training":
            False,

        "standardization_fitted_on_training_only":
            True,

        "feature_source":
            "Existing Log-Mel feature cache",

        "feature_pooling":
            "Temporal mean pooling for 2-D Log-Mel features",

        "feature_dimension_expected":
            int(LOGMEL_DIMENSION),

        "test_evaluated_only_after_model_selection":
            True,
    }

    summary_df = pd.DataFrame(
        [summary]
    )

    print(
        summary_df.to_string(
            index=False
        )
    )

    summary_df.to_csv(
        SUMMARY_FILE,
        index=False,
    )

    pass_msg(
        "Log-Mel Baseline summary saved successfully."
    )

    # ==================================================================
    # SAVE CONFIGURATION
    # ==================================================================

    banner(
        "SAVING Log-Mel Baseline CONFIGURATION"
    )

    configuration = {
        "step": 24,
        "project": "EcoSense-AI v2",
        "experiment":
            "Log-Mel Feature Baseline Classifier",

        "project_root":
            str(PROJECT_ROOT),

        "feature_manifest":
            str(FEATURE_MANIFEST),

        "output_directory":
            str(OUTPUT_DIR),

        "fixed_split": {
            "train": EXPECTED_TRAIN,
            "validation": EXPECTED_VALIDATION,
            "test": EXPECTED_TEST,
            "total": EXPECTED_TOTAL,
        },

        "classes":
            EXPECTED_CLASSES,

        "number_of_classes":
            EXPECTED_NUM_CLASSES,

        "feature_dimension":
            int(LOGMEL_DIMENSION),

        "feature_representation":
            "Log-Mel features with temporal mean pooling "
            "to obtain one fixed-length recording vector",

        "standardization":
            "StandardScaler fitted on training data only",

        "classifiers": {
            "logistic_regression": {
                "max_iter": 2000,
                "solver": "lbfgs",
                "random_state":
                    RANDOM_STATE,
            },

            "linear_svm": {
                "C": 1.0,
                "max_iter": 5000,
                "random_state":
                    RANDOM_STATE,
            },

            "rbf_svm": {
                "C": 1.0,
                "kernel": "rbf",
                "random_state":
                    RANDOM_STATE,
            },

            "knn": {
                "n_neighbors": 5,
                "weights": "uniform",
                "metric": "euclidean",
            },
        },

        "model_selection":
            "Highest validation Macro F1",

        "selected_model":
            best_model_name,

        "validation_macro_f1":
            best_validation_macro_f1,

        "test_evaluation":
            "Exactly once after model selection",

        "test_used_for_training":
            False,

        "test_used_for_model_selection":
            False,

        "random_state":
            RANDOM_STATE,
    }

    with open(
        CONFIG_FILE,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            configuration,
            f,
            indent=4,
        )

    pass_msg(
        "Log-Mel Baseline configuration saved."
    )

    # ==================================================================
    # FINAL OUTPUT VERIFICATION
    # ==================================================================

    banner(
        "FINAL OUTPUT VERIFICATION"
    )

    required_outputs = [
        VALIDATION_RESULTS_FILE,
        TEST_RESULTS_FILE,
        CONFUSION_MATRIX_FILE,
        CLASSIFICATION_REPORT_FILE,
        CLASSWISE_FILE,
        SUMMARY_FILE,
        CONFIG_FILE,
    ]

    for output_file in required_outputs:

        if not output_file.exists():
            fail(
                f"Expected output file missing: "
                f"{output_file}"
            )

    pass_msg(
        "All Log-Mel Baseline output files exist."
    )

    if len(summary_df) != 1:
        fail(
            "Log-Mel Baseline summary does not contain "
            "exactly one scalar summary row."
        )

    pass_msg(
        "Log-Mel Baseline summary contains one scalar "
        "summary row."
    )

    numeric_columns = (
        summary_df.select_dtypes(
            include=[np.number]
        )
        .columns
    )

    if not np.all(
        np.isfinite(
            summary_df[
                numeric_columns
            ].to_numpy()
        )
    ):
        fail(
            "Log-Mel Baseline summary contains "
            "non-finite numerical values."
        )

    pass_msg(
        "All numerical summary values are finite."
    )

    # ==================================================================
    # FINAL RESULT
    # ==================================================================

    banner(
        "Log-Mel Baseline FINAL RESULT"
    )

    pass_msg(
        "Log-Mel feature manifest loaded."
    )

    pass_msg(
        f"Exactly {EXPECTED_TOTAL} recordings verified."
    )

    pass_msg(
        "Fixed split verified: "
        f"{EXPECTED_TRAIN} train / "
        f"{EXPECTED_VALIDATION} validation / "
        f"{EXPECTED_TEST} test."
    )

    pass_msg(
        "Recording identity verified."
    )

    pass_msg(
        "No recording overlap between train, "
        "validation and test."
    )

    pass_msg(
        f"All {EXPECTED_TOTAL} Log-Mel feature files exist."
    )

    pass_msg(
        f"Log-Mel feature dimension verified: "
        f"{LOGMEL_DIMENSION}"
    )

    pass_msg(
        "Training Log-Mel features loaded successfully."
    )

    pass_msg(
        "Validation Log-Mel features loaded successfully."
    )

    pass_msg(
        "Standardization fitted using training data only."
    )

    pass_msg(
        "Baseline classifiers trained."
    )

    pass_msg(
        "Model selection performed using validation data only."
    )

    pass_msg(
        f"Selected model: {best_model_name}"
    )

    pass_msg(
        f"Validation Macro F1: "
        f"{best_validation_macro_f1:.6f}"
    )

    pass_msg(
        f"Final Test Accuracy: "
        f"{test_accuracy:.6f}"
    )

    pass_msg(
        f"Final Test Macro F1: "
        f"{test_macro_f1:.6f}"
    )

    pass_msg(
        "Test recordings were not used for "
        "model selection."
    )

    pass_msg(
        "Test recordings were not used for training."
    )

    pass_msg(
        "Test set evaluated only after model selection."
    )

    print()
    print(
        "Output directory:"
    )
    print(OUTPUT_DIR)

    print()
    print(
        "Summary:"
    )
    print(SUMMARY_FILE)

    print()
    print(
        "Validation results:"
    )
    print(VALIDATION_RESULTS_FILE)

    print()
    print(
        "Test results:"
    )
    print(TEST_RESULTS_FILE)

    print()
    print(
        "Confusion matrix:"
    )
    print(CONFUSION_MATRIX_FILE)

    print()
    print(
        "Classification report:"
    )
    print(CLASSIFICATION_REPORT_FILE)

    print()
    print(
        "Class-wise performance:"
    )
    print(CLASSWISE_FILE)

    print()
    print(
        "Configuration:"
    )
    print(CONFIG_FILE)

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
    print(
        "Original Log-Mel feature cache files were NOT modified."
    )

    print()
    print(
        "Log-Mel Baseline is complete."
    )

    print("=" * 70)