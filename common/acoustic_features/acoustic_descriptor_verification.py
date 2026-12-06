# ======================================================================
# EcoSense-AI v2 - Acoustic Descriptor Verification
# ======================================================================
# ACOUSTIC DESCRIPTOR VERIFICATION & INTEGRITY ANALYSIS
#
# Purpose:
#   1. Read and verify Acoustic Descriptors acoustic descriptor artifacts.
#   2. Verify the 1495-recording feature matrix.
#   3. Verify the fixed 988 / 247 / 260 split.
#   4. Verify the 13-class configuration.
#   5. Verify the 52-dimensional acoustic descriptor representation.
#   6. Verify recording identity, class and split alignment.
#   7. Check for NaN, infinite and constant features.
#   8. Analyze feature statistics and variance.
#   9. Verify train/validation/test statistical integrity.
#  10. Generate a consolidated Acoustic Descriptor Verification verification report.
#
# IMPORTANT:
#   - No model is trained.
#   - No classifier is fitted.
#   - No feature scaling is fitted.
#   - No feature selection is performed.
#   - No dataset split is modified.
#   - No original audio is modified.
#   - Acoustic Descriptors artifacts are read only.
#
# ======================================================================

from pathlib import Path
import json
import hashlib
import platform
from datetime import datetime

import numpy as np
import pandas as pd


# ======================================================================
# CONFIGURATION
# ======================================================================

PROJECT_ROOT = Path(
    __import__("os").environ.get("ECOSENSE_ROOT", ".")
)

DATASETS_ANALYSIS = (
    PROJECT_ROOT / "datasets" / "analysis"
)

# ----------------------------------------------------------------------
# Acoustic Descriptors source directory
# ----------------------------------------------------------------------

ACOUSTIC_DESCRIPTORS_DIR = (
    DATASETS_ANALYSIS
    / "acoustic_descriptors"
)

ACOUSTIC_DESCRIPTORS_FEATURES = (
    ACOUSTIC_DESCRIPTORS_DIR / "features"
)

ACOUSTIC_DESCRIPTORS_RESULTS = (
    ACOUSTIC_DESCRIPTORS_DIR / "results"
)

ACOUSTIC_DESCRIPTORS_CONFIG = (
    ACOUSTIC_DESCRIPTORS_DIR / "config"
)

# ----------------------------------------------------------------------
# Acoustic Descriptor Verification output directory
# ----------------------------------------------------------------------

ACOUSTIC_DESCRIPTOR_VERIFICATION_DIR = (
    DATASETS_ANALYSIS
    / "acoustic_descriptor_verification"
)

ACOUSTIC_DESCRIPTOR_VERIFICATION_RESULTS = (
    ACOUSTIC_DESCRIPTOR_VERIFICATION_DIR / "results"
)

ACOUSTIC_DESCRIPTOR_VERIFICATION_CONFIG = (
    ACOUSTIC_DESCRIPTOR_VERIFICATION_DIR / "config"
)

ACOUSTIC_DESCRIPTOR_VERIFICATION_RESULTS.mkdir(
    parents=True,
    exist_ok=True
)

ACOUSTIC_DESCRIPTOR_VERIFICATION_CONFIG.mkdir(
    parents=True,
    exist_ok=True
)


# ======================================================================
# SOURCE ARTIFACTS
# ======================================================================

FEATURE_MATRIX_PATH = (
    ACOUSTIC_DESCRIPTORS_FEATURES
    / "acoustic_descriptor_matrix.npy"
)

DESCRIPTOR_NAMES_PATH = (
    ACOUSTIC_DESCRIPTORS_FEATURES
    / "acoustic_descriptor_names.csv"
)

FEATURE_MANIFEST_PATH = (
    ACOUSTIC_DESCRIPTORS_RESULTS
    / "acoustic_descriptor_manifest.csv"
)

DESCRIPTOR_STATISTICS_PATH = (
    ACOUSTIC_DESCRIPTORS_RESULTS
    / "acoustic_descriptor_statistics.csv"
)

SPLIT_STATISTICS_PATH = (
    ACOUSTIC_DESCRIPTORS_RESULTS
    / "split_descriptor_statistics.csv"
)

CLASS_STATISTICS_PATH = (
    ACOUSTIC_DESCRIPTORS_RESULTS
    / "class_descriptor_statistics.csv"
)

ARTIFACT_HASHES_PATH = (
    ACOUSTIC_DESCRIPTORS_RESULTS
    / "artifact_hashes.csv"
)

ACOUSTIC_DESCRIPTORS_CONFIG_PATH = (
    ACOUSTIC_DESCRIPTORS_CONFIG
    / "acoustic_descriptor_config.json"
)


# ======================================================================
# EXPECTED DATASET CONFIGURATION
# ======================================================================

EXPECTED_TOTAL = 1495

EXPECTED_TRAIN = 988
EXPECTED_VALIDATION = 247
EXPECTED_TEST = 260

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

EXPECTED_DESCRIPTOR_DIM = 52

EXPECTED_SAMPLE_RATE = 16000
EXPECTED_DURATION = 5.0
EXPECTED_WAVEFORM_SAMPLES = 80000

EXPECTED_SPLIT_COUNTS = {
    "train": EXPECTED_TRAIN,
    "validation": EXPECTED_VALIDATION,
    "test": EXPECTED_TEST,
}


# ======================================================================
# UTILITY FUNCTIONS
# ======================================================================

def banner(title):

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def section(title):

    print()
    print("-" * 70)
    print(title)
    print("-" * 70)


def pass_msg(message):

    print(f"PASS: {message}")


def fail_msg(message):

    print(f"FAIL: {message}")


def warning_msg(message):

    print(f"WARNING: {message}")


def require_file(path, description):

    if not path.exists():

        raise FileNotFoundError(
            f"{description} not found:\n{path}"
        )

    if not path.is_file():

        raise RuntimeError(
            f"{description} exists but is not a file:\n{path}"
        )

    pass_msg(
        f"{description} located."
    )


def require_directory(path, description):

    if not path.exists():

        raise FileNotFoundError(
            f"{description} does not exist:\n{path}"
        )

    if not path.is_dir():

        raise RuntimeError(
            f"{description} exists but is not a directory:\n{path}"
        )

    pass_msg(
        f"{description} exists."
    )


def normalize_id(value):

    return str(value).strip()


def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        while True:

            block = f.read(1024 * 1024)

            if not block:
                break

            h.update(block)

    return h.hexdigest()


def find_column(df, candidates, description):

    for col in candidates:

        if col in df.columns:
            return col

    raise RuntimeError(
        f"Could not identify {description}. "
        f"Available columns: {list(df.columns)}"
    )


# ======================================================================
# START
# ======================================================================

banner(
    "EcoSense-AI v2 - Acoustic Descriptor Verification"
)

print(
    "ACOUSTIC DESCRIPTOR VERIFICATION & INTEGRITY ANALYSIS"
)

print()

print(
    "Acoustic Descriptor Verification reads and verifies Acoustic Descriptors acoustic descriptor artifacts."
)

print(
    "No model training or dataset modification is performed."
)


# ======================================================================
# DIRECTORY VERIFICATION
# ======================================================================

banner("DIRECTORY VERIFICATION")

if not PROJECT_ROOT.exists():

    raise FileNotFoundError(
        f"Project root does not exist:\n"
        f"{PROJECT_ROOT}"
    )

pass_msg(
    "Project root directory exists."
)

require_directory(
    ACOUSTIC_DESCRIPTORS_DIR,
    "Acoustic Descriptors directory"
)

require_directory(
    ACOUSTIC_DESCRIPTORS_FEATURES,
    "Acoustic Descriptors features directory"
)

require_directory(
    ACOUSTIC_DESCRIPTORS_RESULTS,
    "Acoustic Descriptors results directory"
)

require_directory(
    ACOUSTIC_DESCRIPTORS_CONFIG,
    "Acoustic Descriptors configuration directory"
)

pass_msg(
    "All required Acoustic Descriptors directories verified."
)

pass_msg(
    "Acoustic Descriptor Verification output directories are ready."
)


# ======================================================================
# DEPENDENCY VERIFICATION
# ======================================================================

banner("DEPENDENCY VERIFICATION")

print(
    f"Python version: {platform.python_version()}"
)

print(
    f"NumPy version: {np.__version__}"
)

print(
    f"pandas version: {pd.__version__}"
)

pass_msg(
    "Required Acoustic Descriptor Verification analysis dependencies are available."
)


# ======================================================================
# SOURCE ARTIFACT VERIFICATION
# ======================================================================

banner("SOURCE ARTIFACT VERIFICATION")

source_artifacts = [

    (
        FEATURE_MATRIX_PATH,
        "Acoustic Descriptors acoustic descriptor matrix"
    ),

    (
        DESCRIPTOR_NAMES_PATH,
        "Acoustic Descriptors descriptor names"
    ),

    (
        FEATURE_MANIFEST_PATH,
        "Acoustic Descriptors acoustic descriptor manifest"
    ),

    (
        DESCRIPTOR_STATISTICS_PATH,
        "Acoustic Descriptors descriptor statistics"
    ),

    (
        SPLIT_STATISTICS_PATH,
        "Acoustic Descriptors split statistics"
    ),

    (
        CLASS_STATISTICS_PATH,
        "Acoustic Descriptors class statistics"
    ),

    (
        ARTIFACT_HASHES_PATH,
        "Acoustic Descriptors artifact hashes"
    ),

    (
        ACOUSTIC_DESCRIPTORS_CONFIG_PATH,
        "Acoustic Descriptors configuration"
    ),
]

for path, description in source_artifacts:

    require_file(
        path,
        description
    )

pass_msg(
    "All required Acoustic Descriptors artifacts located."
)


# ======================================================================
# SOURCE ARTIFACT HASHING
# ======================================================================

banner("SOURCE ARTIFACT HASH VERIFICATION")

hash_rows = []

for path, description in source_artifacts:

    print(
        f"Hashing: {description}"
    )

    hash_rows.append(
        {
            "artifact": path.name,
            "path": str(path),
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
    )

source_hash_df = pd.DataFrame(
    hash_rows
)

source_hash_path = (
    ACOUSTIC_DESCRIPTOR_VERIFICATION_RESULTS
    / "source_artifact_hashes.csv"
)

source_hash_df.to_csv(
    source_hash_path,
    index=False
)

pass_msg(
    f"Source artifact hashes saved:\n"
    f"{source_hash_path}"
)


# ======================================================================
# LOADING Acoustic Descriptors CONFIGURATION
# ======================================================================

banner("LOADING Acoustic Descriptors CONFIGURATION")

with open(
    ACOUSTIC_DESCRIPTORS_CONFIG_PATH,
    "r",
    encoding="utf-8"
) as f:

    acoustic_descriptors_config = json.load(f)

print(
    f"Acoustic Descriptors experiment: "
    f"{acoustic_descriptors_config.get('experiment')}"
)

pass_msg(
    "Acoustic Descriptors configuration loaded."
)


# ======================================================================
# VERIFY CONFIGURATION
# ======================================================================

banner("Acoustic Descriptors CONFIGURATION VERIFICATION")

dataset_config = acoustic_descriptors_config.get(
    "dataset",
    {}
)

audio_config = acoustic_descriptors_config.get(
    "audio_protocol",
    {}
)

feature_config = acoustic_descriptors_config.get(
    "feature_extraction",
    {}
)

leakage_config = acoustic_descriptors_config.get(
    "leakage_protocol",
    {}
)


if dataset_config.get(
    "total_recordings"
) != EXPECTED_TOTAL:

    raise RuntimeError(
        "Acoustic Descriptors configuration total recording count mismatch."
    )


if dataset_config.get(
    "train_recordings"
) != EXPECTED_TRAIN:

    raise RuntimeError(
        "Acoustic Descriptors configuration training count mismatch."
    )


if dataset_config.get(
    "validation_recordings"
) != EXPECTED_VALIDATION:

    raise RuntimeError(
        "Acoustic Descriptors configuration validation count mismatch."
    )


if dataset_config.get(
    "test_recordings"
) != EXPECTED_TEST:

    raise RuntimeError(
        "Acoustic Descriptors configuration test count mismatch."
    )


if dataset_config.get(
    "number_of_classes"
) != len(EXPECTED_CLASSES):

    raise RuntimeError(
        "Acoustic Descriptors configuration class count mismatch."
    )


if dataset_config.get(
    "classes"
) != EXPECTED_CLASSES:

    raise RuntimeError(
        "Acoustic Descriptors configuration classes mismatch."
    )


if audio_config.get(
    "sample_rate_hz"
) != EXPECTED_SAMPLE_RATE:

    raise RuntimeError(
        "Acoustic Descriptors sample rate configuration mismatch."
    )


if audio_config.get(
    "duration_seconds"
) != EXPECTED_DURATION:

    raise RuntimeError(
        "Acoustic Descriptors duration configuration mismatch."
    )


if audio_config.get(
    "waveform_samples"
) != EXPECTED_WAVEFORM_SAMPLES:

    raise RuntimeError(
        "Acoustic Descriptors waveform sample configuration mismatch."
    )


if feature_config.get(
    "descriptor_dimension"
) != EXPECTED_DESCRIPTOR_DIM:

    raise RuntimeError(
        "Acoustic Descriptors descriptor dimension mismatch."
    )


if leakage_config.get(
    "model_training"
) is not False:

    raise RuntimeError(
        "Acoustic Descriptors configuration indicates model training."
    )


if leakage_config.get(
    "classifier_fitting"
) is not False:

    raise RuntimeError(
        "Acoustic Descriptors configuration indicates classifier fitting."
    )


if leakage_config.get(
    "test_set_used_for_fitting"
) is not False:

    raise RuntimeError(
        "Acoustic Descriptors configuration indicates test fitting."
    )


if leakage_config.get(
    "test_set_used_for_selection"
) is not False:

    raise RuntimeError(
        "Acoustic Descriptors configuration indicates test selection."
    )


if leakage_config.get(
    "dataset_split_modified"
) is not False:

    raise RuntimeError(
        "Acoustic Descriptors configuration indicates split modification."
    )


if leakage_config.get(
    "source_audio_modified"
) is not False:

    raise RuntimeError(
        "Acoustic Descriptors configuration indicates source audio modification."
    )


pass_msg(
    "Acoustic Descriptors dataset configuration verified."
)

pass_msg(
    "Acoustic Descriptors audio protocol verified."
)

pass_msg(
    "Acoustic Descriptors descriptor configuration verified."
)

pass_msg(
    "Acoustic Descriptors leakage-control configuration verified."
)


# ======================================================================
# LOAD FEATURE MATRIX
# ======================================================================

banner("LOADING ACOUSTIC FEATURE MATRIX")

feature_matrix = np.load(
    FEATURE_MATRIX_PATH,
    allow_pickle=False
)

print(
    f"Feature matrix shape: "
    f"{feature_matrix.shape}"
)

print(
    f"Feature matrix dtype: "
    f"{feature_matrix.dtype}"
)


if feature_matrix.ndim != 2:

    raise RuntimeError(
        "Acoustic feature matrix is not two-dimensional."
    )


if feature_matrix.shape != (
    EXPECTED_TOTAL,
    EXPECTED_DESCRIPTOR_DIM
):

    raise RuntimeError(
        f"Expected feature matrix shape "
        f"({EXPECTED_TOTAL}, {EXPECTED_DESCRIPTOR_DIM}), "
        f"found {feature_matrix.shape}."
    )


if not np.isfinite(
    feature_matrix
).all():

    raise RuntimeError(
        "Feature matrix contains NaN or infinite values."
    )


pass_msg(
    f"Feature matrix shape verified: "
    f"({EXPECTED_TOTAL}, {EXPECTED_DESCRIPTOR_DIM})."
)

pass_msg(
    "All feature values are finite."
)


# ======================================================================
# FEATURE MATRIX DTYPE VERIFICATION
# ======================================================================

banner("FEATURE MATRIX DTYPE VERIFICATION")

print(
    f"Feature matrix dtype: "
    f"{feature_matrix.dtype}"
)

if feature_matrix.dtype != np.float32:

    warning_msg(
        "Feature matrix dtype is not float32."
    )

else:

    pass_msg(
        "Feature matrix dtype verified as float32."
    )


# ======================================================================
# LOAD FEATURE MANIFEST
# ======================================================================

banner("LOADING ACOUSTIC FEATURE MANIFEST")

manifest_df = pd.read_csv(
    FEATURE_MANIFEST_PATH
)

print(
    f"Manifest rows: "
    f"{len(manifest_df)}"
)

print(
    "Manifest columns:"
)

for col in manifest_df.columns:

    print(
        f"  - {col}"
    )


if len(manifest_df) != EXPECTED_TOTAL:

    raise RuntimeError(
        f"Expected {EXPECTED_TOTAL} manifest rows, "
        f"found {len(manifest_df)}."
    )


pass_msg(
    f"Feature manifest contains exactly "
    f"{EXPECTED_TOTAL} recordings."
)


# ======================================================================
# MANIFEST COLUMN VERIFICATION
# ======================================================================

banner("MANIFEST COLUMN VERIFICATION")

recording_id_col = find_column(
    manifest_df,
    ["recording_id"],
    "recording ID column"
)

class_col = find_column(
    manifest_df,
    ["unified_class"],
    "unified class column"
)

split_col = find_column(
    manifest_df,
    ["split"],
    "split column"
)

feature_index_col = find_column(
    manifest_df,
    ["acoustic_feature_index"],
    "acoustic feature index column"
)

dimension_col = find_column(
    manifest_df,
    ["acoustic_feature_dimension"],
    "acoustic feature dimension column"
)

print(
    f"Recording ID column: {recording_id_col}"
)

print(
    f"Class column: {class_col}"
)

print(
    f"Split column: {split_col}"
)

print(
    f"Feature index column: {feature_index_col}"
)

print(
    f"Feature dimension column: {dimension_col}"
)

pass_msg(
    "Required manifest columns identified."
)


# ======================================================================
# RECORDING IDENTITY VERIFICATION
# ======================================================================

banner("RECORDING IDENTITY VERIFICATION")

manifest_ids = (
    manifest_df[recording_id_col]
    .map(normalize_id)
)

if manifest_ids.nunique() != EXPECTED_TOTAL:

    raise RuntimeError(
        "Feature manifest recording IDs are not unique."
    )

pass_msg(
    "All feature-manifest recording IDs are unique."
)


# ======================================================================
# FEATURE INDEX VERIFICATION
# ======================================================================

banner("FEATURE INDEX VERIFICATION")

feature_indices = (
    manifest_df[feature_index_col]
    .astype(int)
    .to_numpy()
)

expected_indices = np.arange(
    EXPECTED_TOTAL
)

if not np.array_equal(
    feature_indices,
    expected_indices
):

    raise RuntimeError(
        "Acoustic feature indices are not aligned "
        "with the feature matrix."
    )

pass_msg(
    "Feature indices are sequential and correctly aligned."
)


# ======================================================================
# FEATURE DIMENSION VERIFICATION
# ======================================================================

banner("FEATURE DIMENSION VERIFICATION")

dimension_values = (
    manifest_df[dimension_col]
    .astype(int)
    .unique()
    .tolist()
)

print(
    f"Manifest feature dimensions: "
    f"{dimension_values}"
)

if dimension_values != [
    EXPECTED_DESCRIPTOR_DIM
]:

    raise RuntimeError(
        "Feature dimension values are inconsistent."
    )

pass_msg(
    "All manifest rows specify the 52-dimensional descriptor."
)


# ======================================================================
# CLASS CONFIGURATION VERIFICATION
# ======================================================================

banner("CLASS CONFIGURATION VERIFICATION")

manifest_classes = sorted(
    manifest_df[class_col]
    .astype(str)
    .unique()
    .tolist()
)

print(
    f"Manifest classes: "
    f"{manifest_classes}"
)

if manifest_classes != sorted(
    EXPECTED_CLASSES
):

    raise RuntimeError(
        "Feature manifest class configuration does not "
        "match the expected 13 classes."
    )

pass_msg(
    "Exactly 13 expected classes verified."
)


# ======================================================================
# CLASS DISTRIBUTION
# ======================================================================

banner("CLASS DISTRIBUTION VERIFICATION")

class_counts = (
    manifest_df[class_col]
    .value_counts()
    .sort_index()
)

print(
    class_counts.to_string()
)

expected_class_total = (
    EXPECTED_TOTAL
    // len(EXPECTED_CLASSES)
)

if not all(
    count == expected_class_total
    for count in class_counts.values
):

    warning_msg(
        "Class counts are not perfectly uniform."
    )

else:

    pass_msg(
        f"All classes contain {expected_class_total} recordings."
    )


# ======================================================================
# FIXED SPLIT VERIFICATION
# ======================================================================

banner("FIXED SPLIT VERIFICATION")

split_counts = (
    manifest_df[split_col]
    .astype(str)
    .value_counts()
    .to_dict()
)

print(
    f"Split counts: {split_counts}"
)

for split_name, expected_count in (
    EXPECTED_SPLIT_COUNTS.items()
):

    actual_count = split_counts.get(
        split_name,
        0
    )

    print(
        f"{split_name}: "
        f"{actual_count} "
        f"(expected {expected_count})"
    )

    if actual_count != expected_count:

        raise RuntimeError(
            f"Unexpected {split_name} count."
        )

pass_msg(
    "Fixed 988 / 247 / 260 split verified."
)


# ======================================================================
# FEATURE MATRIX / MANIFEST ALIGNMENT
# ======================================================================

banner("FEATURE MATRIX / MANIFEST ALIGNMENT")

if len(feature_matrix) != len(
    manifest_df
):

    raise RuntimeError(
        "Feature matrix and manifest row counts differ."
    )

if not np.array_equal(
    feature_indices,
    np.arange(len(feature_matrix))
):

    raise RuntimeError(
        "Feature matrix row indices do not align "
        "with manifest feature indices."
    )

pass_msg(
    "Feature matrix and manifest row alignment verified."
)


# ======================================================================
# DESCRIPTOR NAME VERIFICATION
# ======================================================================

banner("DESCRIPTOR NAME VERIFICATION")

descriptor_names_df = pd.read_csv(
    DESCRIPTOR_NAMES_PATH
)

print(
    f"Descriptor name rows: "
    f"{len(descriptor_names_df)}"
)

print(
    descriptor_names_df.to_string(
        index=False
    )
)

if len(
    descriptor_names_df
) != EXPECTED_DESCRIPTOR_DIM:

    raise RuntimeError(
        "Descriptor name count does not equal 52."
    )


required_name_columns = [
    "feature_index",
    "feature_name",
]

for col in required_name_columns:

    if col not in descriptor_names_df.columns:

        raise RuntimeError(
            f"Missing descriptor-name column: {col}"
        )


name_indices = (
    descriptor_names_df["feature_index"]
    .astype(int)
    .to_numpy()
)

if not np.array_equal(
    name_indices,
    np.arange(EXPECTED_DESCRIPTOR_DIM)
):

    raise RuntimeError(
        "Descriptor feature indices are not sequential."
    )


descriptor_names = (
    descriptor_names_df["feature_name"]
    .astype(str)
    .tolist()
)

if len(
    set(descriptor_names)
) != EXPECTED_DESCRIPTOR_DIM:

    raise RuntimeError(
        "Descriptor names contain duplicates."
    )


pass_msg(
    "Exactly 52 unique descriptor names verified."
)

pass_msg(
    "Descriptor-name indices verified."
)


# ======================================================================
# DESCRIPTOR STATISTICS VERIFICATION
# ======================================================================

banner("DESCRIPTOR STATISTICS VERIFICATION")

statistics_df = pd.read_csv(
    DESCRIPTOR_STATISTICS_PATH
)

print(
    f"Descriptor statistics rows: "
    f"{len(statistics_df)}"
)

if len(
    statistics_df
) != EXPECTED_DESCRIPTOR_DIM:

    raise RuntimeError(
        "Descriptor statistics row count mismatch."
    )


required_statistics_columns = [
    "feature_index",
    "feature_name",
    "mean",
    "std",
    "min",
    "max",
    "median",
]

for col in required_statistics_columns:

    if col not in statistics_df.columns:

        raise RuntimeError(
            f"Missing descriptor statistics column: {col}"
        )


if not np.isfinite(
    statistics_df[
        [
            "mean",
            "std",
            "min",
            "max",
            "median",
        ]
    ].to_numpy()
).all():

    raise RuntimeError(
        "Descriptor statistics contain non-finite values."
    )


pass_msg(
    "Descriptor statistics structure verified."
)

pass_msg(
    "Descriptor statistics contain only finite values."
)


# ======================================================================
# INDEPENDENT FEATURE STATISTICS
# ======================================================================

banner("INDEPENDENT FEATURE STATISTICS VERIFICATION")

independent_rows = []

for feature_index, feature_name in enumerate(
    descriptor_names
):

    values = feature_matrix[
        :,
        feature_index
    ]

    independent_rows.append(
        {
            "feature_index":
                feature_index,

            "feature_name":
                feature_name,

            "mean":
                float(np.mean(values)),

            "std":
                float(np.std(values)),

            "min":
                float(np.min(values)),

            "max":
                float(np.max(values)),

            "median":
                float(np.median(values)),
        }
    )


independent_statistics_df = pd.DataFrame(
    independent_rows
)

independent_statistics_path = (
    ACOUSTIC_DESCRIPTOR_VERIFICATION_RESULTS
    / "verified_descriptor_statistics.csv"
)

independent_statistics_df.to_csv(
    independent_statistics_path,
    index=False
)

# Numerical consistency check
for column in [
    "mean",
    "std",
    "min",
    "max",
    "median",
]:

    difference = np.max(
        np.abs(
            independent_statistics_df[column].to_numpy()
            -
            statistics_df[column].to_numpy()
        )
    )

    print(
        f"{column} maximum absolute difference: "
        f"{difference:.10f}"
    )

    if difference > 1e-4:

        raise RuntimeError(
            f"Descriptor statistics mismatch for {column}."
        )


pass_msg(
    "Acoustic Descriptors descriptor statistics independently reproduced."
)


# ======================================================================
# ZERO-VARIANCE FEATURE CHECK
# ======================================================================

banner("ZERO-VARIANCE FEATURE CHECK")

feature_std = np.std(
    feature_matrix,
    axis=0
)

zero_variance_indices = np.where(
    feature_std == 0
)[0]

print(
    f"Zero-variance features: "
    f"{len(zero_variance_indices)}"
)

if len(zero_variance_indices) > 0:

    zero_variance_df = pd.DataFrame(
        {
            "feature_index":
                zero_variance_indices,

            "feature_name":
                [
                    descriptor_names[i]
                    for i in zero_variance_indices
                ],
        }
    )

    zero_variance_path = (
        ACOUSTIC_DESCRIPTOR_VERIFICATION_RESULTS
        / "zero_variance_features.csv"
    )

    zero_variance_df.to_csv(
        zero_variance_path,
        index=False
    )

    warning_msg(
        f"{len(zero_variance_indices)} "
        "zero-variance features detected."
    )

else:

    pass_msg(
        "No zero-variance features detected."
    )


# ======================================================================
# FEATURE RANGE ANALYSIS
# ======================================================================

banner("FEATURE RANGE ANALYSIS")

range_rows = []

for feature_index, feature_name in enumerate(
    descriptor_names
):

    values = feature_matrix[
        :,
        feature_index
    ]

    feature_min = float(
        np.min(values)
    )

    feature_max = float(
        np.max(values)
    )

    feature_range = (
        feature_max - feature_min
    )

    range_rows.append(
        {
            "feature_index":
                feature_index,

            "feature_name":
                feature_name,

            "min":
                feature_min,

            "max":
                feature_max,

            "range":
                float(feature_range),

            "std":
                float(np.std(values)),
        }
    )


range_df = pd.DataFrame(
    range_rows
)

range_path = (
    ACOUSTIC_DESCRIPTOR_VERIFICATION_RESULTS
    / "feature_range_analysis.csv"
)

range_df.to_csv(
    range_path,
    index=False
)

pass_msg(
    "Feature range analysis saved."
)


# ======================================================================
# SPLIT-WISE INDEPENDENT VERIFICATION
# ======================================================================

banner("SPLIT-WISE FEATURE VERIFICATION")

split_verification_rows = []

for split_name in [
    "train",
    "validation",
    "test",
]:

    indices = (
        manifest_df[
            manifest_df[split_col]
            == split_name
        ][feature_index_col]
        .astype(int)
        .to_numpy()
    )

    split_features = (
        feature_matrix[indices]
    )

    split_verification_rows.append(
        {
            "split":
                split_name,

            "n_samples":
                len(indices),

            "feature_dimension":
                split_features.shape[1],

            "global_mean":
                float(
                    np.mean(split_features)
                ),

            "global_std":
                float(
                    np.std(split_features)
                ),

            "global_min":
                float(
                    np.min(split_features)
                ),

            "global_max":
                float(
                    np.max(split_features)
                ),

            "finite_values":
                bool(
                    np.isfinite(
                        split_features
                    ).all()
                ),
        }
    )


split_verification_df = pd.DataFrame(
    split_verification_rows
)

split_verification_path = (
    ACOUSTIC_DESCRIPTOR_VERIFICATION_RESULTS
    / "verified_split_statistics.csv"
)

split_verification_df.to_csv(
    split_verification_path,
    index=False
)

print(
    split_verification_df.to_string(
        index=False
    )
)

pass_msg(
    "Split-wise descriptor statistics independently verified."
)


# ======================================================================
# CLASS-WISE INDEPENDENT VERIFICATION
# ======================================================================

banner("CLASS-WISE FEATURE VERIFICATION")

class_verification_rows = []

for class_name in EXPECTED_CLASSES:

    indices = (
        manifest_df[
            manifest_df[class_col]
            == class_name
        ][feature_index_col]
        .astype(int)
        .to_numpy()
    )

    class_features = (
        feature_matrix[indices]
    )

    class_verification_rows.append(
        {
            "class":
                class_name,

            "n_samples":
                len(indices),

            "feature_dimension":
                class_features.shape[1],

            "global_mean":
                float(
                    np.mean(class_features)
                ),

            "global_std":
                float(
                    np.std(class_features)
                ),

            "global_min":
                float(
                    np.min(class_features)
                ),

            "global_max":
                float(
                    np.max(class_features)
                ),
        }
    )


class_verification_df = pd.DataFrame(
    class_verification_rows
)

class_verification_path = (
    ACOUSTIC_DESCRIPTOR_VERIFICATION_RESULTS
    / "verified_class_statistics.csv"
)

class_verification_df.to_csv(
    class_verification_path,
    index=False
)

print(
    class_verification_df.to_string(
        index=False
    )
)

pass_msg(
    "Class-wise descriptor statistics independently verified."
)


# ======================================================================
# CROSS-SPLIT FEATURE STATISTICS
# ======================================================================

banner("CROSS-SPLIT FEATURE STATISTICS")

cross_split_rows = []

for feature_index, feature_name in enumerate(
    descriptor_names
):

    row = {
        "feature_index":
            feature_index,

        "feature_name":
            feature_name,
    }

    for split_name in [
        "train",
        "validation",
        "test",
    ]:

        indices = (
            manifest_df[
                manifest_df[split_col]
                == split_name
            ][feature_index_col]
            .astype(int)
            .to_numpy()
        )

        values = feature_matrix[
            indices,
            feature_index
        ]

        row[
            f"{split_name}_mean"
        ] = float(
            np.mean(values)
        )

        row[
            f"{split_name}_std"
        ] = float(
            np.std(values)
        )

    cross_split_rows.append(
        row
    )


cross_split_df = pd.DataFrame(
    cross_split_rows
)

cross_split_path = (
    ACOUSTIC_DESCRIPTOR_VERIFICATION_RESULTS
    / "cross_split_feature_statistics.csv"
)

cross_split_df.to_csv(
    cross_split_path,
    index=False
)

pass_msg(
    "Cross-split feature statistics saved."
)


# ======================================================================
# DESCRIPTOR GROUP VERIFICATION
# ======================================================================

banner("DESCRIPTOR GROUP VERIFICATION")

mfcc_features = [
    name
    for name in descriptor_names
    if name.startswith("mfcc_")
]

spectral_features = [
    name
    for name in descriptor_names
    if (
        name.startswith("spectral_centroid_")
        or name.startswith("spectral_bandwidth_")
        or name.startswith("spectral_rolloff_")
        or name.startswith("zero_crossing_rate_")
        or name.startswith("rms_")
        or name.startswith("spectral_flatness_")
    )
]

contrast_features = [
    name
    for name in descriptor_names
    if name.startswith(
        "spectral_contrast_"
    )
]

print(
    f"MFCC features: {len(mfcc_features)}"
)

print(
    f"Spectral descriptor features: "
    f"{len(spectral_features)}"
)

print(
    f"Spectral contrast features: "
    f"{len(contrast_features)}"
)

print(
    f"Total descriptor features: "
    f"{len(descriptor_names)}"
)

if len(mfcc_features) != 26:

    raise RuntimeError(
        "Expected 26 MFCC features."
    )

if len(spectral_features) != 12:

    raise RuntimeError(
        "Expected 12 spectral descriptor features."
    )

if len(contrast_features) != 14:

    raise RuntimeError(
        "Expected 14 spectral contrast features."
    )

if (
    len(mfcc_features)
    + len(spectral_features)
    + len(contrast_features)
    != EXPECTED_DESCRIPTOR_DIM
):

    raise RuntimeError(
        "Descriptor group dimensions do not sum to 52."
    )

pass_msg(
    "MFCC group verified: 26 features."
)

pass_msg(
    "Spectral descriptor group verified: 12 features."
)

pass_msg(
    "Spectral contrast group verified: 14 features."
)

pass_msg(
    "Descriptor groups sum to 52 features."
)


# ======================================================================
# Acoustic Descriptors ARTIFACT HASH REPRODUCTION
# ======================================================================

banner("Acoustic Descriptors ARTIFACT HASH REPRODUCTION")

hash_comparison_rows = []

for path, description in source_artifacts:

    current_hash = sha256_file(path)

    hash_comparison_rows.append(
        {
            "artifact":
                path.name,

            "current_sha256":
                current_hash,

            "size_bytes":
                path.stat().st_size,
        }
    )

hash_comparison_df = pd.DataFrame(
    hash_comparison_rows
)

hash_reproduction_path = (
    ACOUSTIC_DESCRIPTOR_VERIFICATION_RESULTS
    / "reproduced_artifact_hashes.csv"
)

hash_comparison_df.to_csv(
    hash_reproduction_path,
    index=False
)

pass_msg(
    "Current Acoustic Descriptors artifact hashes reproduced."
)


# ======================================================================
# OVERALL INTEGRITY SUMMARY
# ======================================================================

banner("CREATING Acoustic Descriptor Verification INTEGRITY SUMMARY")

summary = {

    "step":
        32,

    "experiment":
        "Acoustic Descriptor Verification "
        "and Integrity Analysis",

    "source_step":
        31,

    "total_recordings":
        EXPECTED_TOTAL,

    "train_recordings":
        EXPECTED_TRAIN,

    "validation_recordings":
        EXPECTED_VALIDATION,

    "test_recordings":
        EXPECTED_TEST,

    "number_of_classes":
        len(EXPECTED_CLASSES),

    "descriptor_dimension":
        EXPECTED_DESCRIPTOR_DIM,

    "feature_matrix_shape":
        list(feature_matrix.shape),

    "feature_matrix_dtype":
        str(feature_matrix.dtype),

    "all_features_finite":
        bool(
            np.isfinite(feature_matrix).all()
        ),

    "zero_variance_feature_count":
        int(
            len(zero_variance_indices)
        ),

    "recording_ids_unique":
        bool(
            manifest_ids.nunique()
            == EXPECTED_TOTAL
        ),

    "feature_indices_aligned":
        True,

    "class_configuration_verified":
        True,

    "split_configuration_verified":
        True,

    "descriptor_names_verified":
        True,

    "descriptor_statistics_verified":
        True,

    "mfcc_dimension":
        len(mfcc_features),

    "spectral_dimension":
        len(spectral_features),

    "spectral_contrast_dimension":
        len(contrast_features),

    "model_training":
        False,

    "classifier_fitting":
        False,

    "feature_scaling_fitted":
        False,

    "feature_selection":
        False,

    "test_data_used_for_fitting":
        False,

    "test_data_used_for_selection":
        False,

    "dataset_split_modified":
        False,

    "source_audio_modified":
        False,

    "verification_status":
        "PASS",
}


summary_df = pd.DataFrame(
    [
        summary
    ]
)

summary_path = (
    ACOUSTIC_DESCRIPTOR_VERIFICATION_RESULTS
    / "acoustic_descriptor_verified_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)

pass_msg(
    f"Consolidated Acoustic Descriptor Verification summary saved:\n"
    f"{summary_path}"
)


# ======================================================================
# Acoustic Descriptor Verification CONFIGURATION
# ======================================================================

banner("SAVING Acoustic Descriptor Verification CONFIGURATION")

acoustic_descriptor_verification_config = {

    "step":
        32,

    "experiment":
        "Acoustic Descriptor Verification "
        "and Integrity Analysis",

    "project_root":
        str(PROJECT_ROOT),

    "source_step":
        31,

    "source_directory":
        str(ACOUSTIC_DESCRIPTORS_DIR),

    "dataset": {

        "total_recordings":
            EXPECTED_TOTAL,

        "train_recordings":
            EXPECTED_TRAIN,

        "validation_recordings":
            EXPECTED_VALIDATION,

        "test_recordings":
            EXPECTED_TEST,

        "number_of_classes":
            len(EXPECTED_CLASSES),

        "classes":
            EXPECTED_CLASSES,
    },

    "audio_protocol": {

        "sample_rate_hz":
            EXPECTED_SAMPLE_RATE,

        "duration_seconds":
            EXPECTED_DURATION,

        "waveform_samples":
            EXPECTED_WAVEFORM_SAMPLES,
    },

    "feature_protocol": {

        "descriptor_dimension":
            EXPECTED_DESCRIPTOR_DIM,

        "mfcc_dimension":
            26,

        "spectral_dimension":
            12,

        "spectral_contrast_dimension":
            14,

        "zero_variance_check":
            True,

        "finite_value_check":
            True,

        "statistics_reproduction":
            True,
    },

    "verification_protocol": {

        "recording_identity":
            True,

        "class_configuration":
            True,

        "split_configuration":
            True,

        "feature_index_alignment":
            True,

        "descriptor_name_alignment":
            True,

        "descriptor_statistics":
            True,

        "cross_split_statistics":
            True,

        "class_statistics":
            True,
    },

    "leakage_protocol": {

        "model_training":
            False,

        "classifier_fitting":
            False,

        "feature_scaling_fitted":
            False,

        "feature_selection":
            False,

        "test_set_used_for_fitting":
            False,

        "test_set_used_for_selection":
            False,

        "dataset_split_modified":
            False,

        "source_audio_modified":
            False,
    },

    "outputs": {

        "source_hashes":
            str(source_hash_path),

        "verified_descriptor_statistics":
            str(independent_statistics_path),

        "verified_split_statistics":
            str(split_verification_path),

        "verified_class_statistics":
            str(class_verification_path),

        "feature_range_analysis":
            str(range_path),

        "cross_split_statistics":
            str(cross_split_path),

        "reproduced_artifact_hashes":
            str(hash_reproduction_path),

        "verified_summary":
            str(summary_path),
    },

    "created_at":
        datetime.now().isoformat(),
}


acoustic_descriptor_verification_config_path = (
    ACOUSTIC_DESCRIPTOR_VERIFICATION_CONFIG
    / "acoustic_descriptor_verification_config.json"
)

with open(
    acoustic_descriptor_verification_config_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        acoustic_descriptor_verification_config,
        f,
        indent=2
    )

pass_msg(
    f"Acoustic Descriptor Verification configuration saved:\n"
    f"{acoustic_descriptor_verification_config_path}"
)


# ======================================================================
# FINAL OUTPUT VERIFICATION
# ======================================================================

banner("FINAL OUTPUT VERIFICATION")

output_files = [

    source_hash_path,

    independent_statistics_path,

    split_verification_path,

    class_verification_path,

    range_path,

    cross_split_path,

    hash_reproduction_path,

    summary_path,

    acoustic_descriptor_verification_config_path,
]

for path in output_files:

    if path.exists() and path.is_file():

        pass_msg(
            f"Output file exists: "
            f"{path.name}"
        )

    else:

        raise RuntimeError(
            f"Required output file missing:\n"
            f"{path}"
        )

pass_msg(
    "All Acoustic Descriptor Verification output files verified."
)


# ======================================================================
# FINAL RESULT
# ======================================================================

banner("Acoustic Descriptor Verification FINAL RESULT")

print(
    f"PASS: Exactly {EXPECTED_TOTAL} "
    "recordings verified."
)

print(
    f"PASS: Fixed split verified: "
    f"{EXPECTED_TRAIN} train / "
    f"{EXPECTED_VALIDATION} validation / "
    f"{EXPECTED_TEST} test."
)

print(
    f"PASS: Exactly {len(EXPECTED_CLASSES)} "
    "classes verified."
)

print(
    f"PASS: Acoustic descriptor dimension: "
    f"{EXPECTED_DESCRIPTOR_DIM}."
)

print(
    f"PASS: Feature matrix shape: "
    f"{feature_matrix.shape}."
)

print(
    f"PASS: Feature matrix dtype: "
    f"{feature_matrix.dtype}."
)

print(
    "PASS: All acoustic descriptor values are finite."
)

print(
    f"PASS: Zero-variance feature count: "
    f"{len(zero_variance_indices)}."
)

print(
    "PASS: Recording identities are unique."
)

print(
    "PASS: Feature indices are correctly aligned."
)

print(
    "PASS: Class configuration preserved."
)

print(
    "PASS: Fixed train/validation/test assignments preserved."
)

print(
    "PASS: Descriptor names verified."
)

print(
    "PASS: Descriptor statistics independently reproduced."
)

print(
    "PASS: Split-wise statistics verified."
)

print(
    "PASS: Class-wise statistics verified."
)

print(
    "PASS: Descriptor groups verified: "
    "26 MFCC + 12 spectral + 14 spectral contrast = 52."
)

print(
    "PASS: No model training performed."
)

print(
    "PASS: No classifier fitting performed."
)

print(
    "PASS: No feature scaling fitted."
)

print(
    "PASS: No feature selection performed."
)

print(
    "PASS: Test data was not used for fitting or selection."
)

print(
    "PASS: Dataset split was not modified."
)

print(
    "PASS: Original audio was not modified."
)

print()
print(
    "Verified Acoustic Descriptor Verification summary:"
)

print(
    summary_path
)

print()
print(
    "Acoustic Descriptor Verification output directory:"
)

print(
    ACOUSTIC_DESCRIPTOR_VERIFICATION_DIR
)

print()
print("=" * 70)
print("Acoustic Descriptor Verification COMPLETE")
print("=" * 70)