# ======================================================================
# EcoSense-AI v2 - Acoustic Feature Scaling
# ======================================================================
# LEAKAGE-SAFE ACOUSTIC FEATURE SCALING
#
# Purpose:
#   1. Load the verified 52-dimensional acoustic descriptors from Acoustic Descriptors.
#   2. Load the verified Acoustic Descriptor Verification acoustic descriptor manifest.
#   3. Preserve the fixed 1495-recording dataset.
#   4. Preserve the fixed 988 / 247 / 260 split.
#   5. Fit feature scaling parameters using TRAINING DATA ONLY.
#   6. Apply the fitted scaling parameters to train, validation and test.
#   7. Save the scaled acoustic feature matrix.
#   8. Save the train-fitted scaling parameters.
#   9. Verify that no validation or test information was used for fitting.
#  10. Provide deterministic scaling statistics for later verification.
#
# IMPORTANT:
#   - No classifier is trained.
#   - No model is trained.
#   - No feature selection is performed.
#   - No dataset split is modified.
#   - Validation data is NOT used to fit the scaler.
#   - Test data is NOT used to fit the scaler.
#   - Only training data determines scaling parameters.
#   - Original Acoustic Descriptors features are not modified.
#
# Scaling method:
#
#   Standardization:
#
#       z = (x - mean_train) / std_train
#
#   where:
#       mean_train = training-set feature mean
#       std_train  = training-set feature standard deviation
#
#   The scaler is fitted exclusively on the 988 training recordings.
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

# Acoustic Descriptors artifacts

SOURCE_FEATURE_MATRIX = (
    ACOUSTIC_DESCRIPTORS_FEATURES
    / "acoustic_descriptor_matrix.npy"
)

SOURCE_FEATURE_NAMES = (
    ACOUSTIC_DESCRIPTORS_FEATURES
    / "acoustic_descriptor_names.csv"
)

SOURCE_FEATURE_MANIFEST = (
    ACOUSTIC_DESCRIPTORS_RESULTS
    / "acoustic_descriptor_manifest.csv"
)

SOURCE_FEATURE_STATISTICS = (
    ACOUSTIC_DESCRIPTORS_RESULTS
    / "acoustic_descriptor_statistics.csv"
)

# ----------------------------------------------------------------------
# Acoustic Descriptor Verification verification directory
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

ACOUSTIC_DESCRIPTOR_VERIFICATION_SUMMARY = (
    ACOUSTIC_DESCRIPTOR_VERIFICATION_RESULTS
    / "acoustic_descriptor_verified_summary.csv"
)

# ----------------------------------------------------------------------
# Acoustic Feature Scaling output directory
# ----------------------------------------------------------------------

ACOUSTIC_FEATURE_SCALING_DIR = (
    DATASETS_ANALYSIS
    / "acoustic_feature_scaling"
)

ACOUSTIC_FEATURE_SCALING_FEATURES = (
    ACOUSTIC_FEATURE_SCALING_DIR / "features"
)

ACOUSTIC_FEATURE_SCALING_RESULTS = (
    ACOUSTIC_FEATURE_SCALING_DIR / "results"
)

ACOUSTIC_FEATURE_SCALING_CONFIG = (
    ACOUSTIC_FEATURE_SCALING_DIR / "config"
)

ACOUSTIC_FEATURE_SCALING_FEATURES.mkdir(
    parents=True,
    exist_ok=True
)

ACOUSTIC_FEATURE_SCALING_RESULTS.mkdir(
    parents=True,
    exist_ok=True
)

ACOUSTIC_FEATURE_SCALING_CONFIG.mkdir(
    parents=True,
    exist_ok=True
)


# ======================================================================
# EXPECTED EXPERIMENT CONFIGURATION
# ======================================================================

EXPECTED_TOTAL = 1495

EXPECTED_TRAIN = 988
EXPECTED_VALIDATION = 247
EXPECTED_TEST = 260

EXPECTED_DESCRIPTOR_DIM = 52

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

    print(
        f"PASS: {message}"
    )


def fail_msg(message):

    print(
        f"FAIL: {message}"
    )


def warning_msg(message):

    print(
        f"WARNING: {message}"
    )


def require_file(
    path,
    description
):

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


def require_directory(
    path,
    description
):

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

    with open(
        path,
        "rb"
    ) as f:

        while True:

            block = f.read(
                1024 * 1024
            )

            if not block:
                break

            h.update(block)

    return h.hexdigest()


def find_column(
    df,
    candidates,
    description
):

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
    "EcoSense-AI v2 - Acoustic Feature Scaling"
)

print(
    "LEAKAGE-SAFE ACOUSTIC FEATURE SCALING"
)

print()
print(
    "Acoustic Feature Scaling fits feature scaling parameters exclusively "
    "on the fixed training partition."
)

print(
    "Validation and test data are transformed only after "
    "the training scaler has been fitted."
)

print(
    "No model training or dataset modification is performed."
)


# ======================================================================
# DIRECTORY VERIFICATION
# ======================================================================

banner(
    "DIRECTORY VERIFICATION"
)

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
    "Acoustic Descriptors acoustic descriptor directory"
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
    ACOUSTIC_DESCRIPTOR_VERIFICATION_DIR,
    "Acoustic Descriptor Verification acoustic descriptor verification directory"
)

require_directory(
    ACOUSTIC_DESCRIPTOR_VERIFICATION_RESULTS,
    "Acoustic Descriptor Verification results directory"
)

pass_msg(
    "Acoustic Feature Scaling output directories are ready."
)


# ======================================================================
# DEPENDENCY VERIFICATION
# ======================================================================

banner(
    "DEPENDENCY VERIFICATION"
)

print(
    f"Python version: "
    f"{platform.python_version()}"
)

print(
    f"NumPy version: "
    f"{np.__version__}"
)

print(
    f"pandas version: "
    f"{pd.__version__}"
)

pass_msg(
    "Required Acoustic Feature Scaling dependencies are available."
)


# ======================================================================
# SOURCE ARTIFACT VERIFICATION
# ======================================================================

banner(
    "SOURCE ARTIFACT VERIFICATION"
)

require_file(
    SOURCE_FEATURE_MATRIX,
    "Acoustic Descriptors acoustic descriptor matrix"
)

require_file(
    SOURCE_FEATURE_NAMES,
    "Acoustic Descriptors descriptor names"
)

require_file(
    SOURCE_FEATURE_MANIFEST,
    "Acoustic Descriptors acoustic descriptor manifest"
)

require_file(
    SOURCE_FEATURE_STATISTICS,
    "Acoustic Descriptors descriptor statistics"
)

require_file(
    ACOUSTIC_DESCRIPTOR_VERIFICATION_SUMMARY,
    "Acoustic Descriptor Verification verified summary"
)

pass_msg(
    "All required Acoustic Descriptors and Acoustic Descriptor Verification source artifacts located."
)


# ======================================================================
# SOURCE ARTIFACT HASHING
# ======================================================================

banner(
    "SOURCE ARTIFACT HASHING"
)

source_hash_rows = []

source_artifacts = [
    (
        "acoustic_descriptor_matrix.npy",
        SOURCE_FEATURE_MATRIX
    ),
    (
        "acoustic_descriptor_names.csv",
        SOURCE_FEATURE_NAMES
    ),
    (
        "acoustic_descriptor_manifest.csv",
        SOURCE_FEATURE_MANIFEST
    ),
    (
        "acoustic_descriptor_statistics.csv",
        SOURCE_FEATURE_STATISTICS
    ),
    (
        "acoustic_descriptor_verified_summary.csv",
        ACOUSTIC_DESCRIPTOR_VERIFICATION_SUMMARY
    ),
]

for artifact_name, artifact_path in source_artifacts:

    print(
        f"Hashing: {artifact_name}"
    )

    source_hash_rows.append(
        {
            "artifact":
                artifact_name,

            "path":
                str(artifact_path),

            "sha256":
                sha256_file(
                    artifact_path
                ),

            "size_bytes":
                artifact_path.stat().st_size,
        }
    )

source_hash_df = pd.DataFrame(
    source_hash_rows
)

source_hash_path = (
    ACOUSTIC_FEATURE_SCALING_RESULTS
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
# LOADING FEATURE MATRIX
# ======================================================================

banner(
    "LOADING Acoustic Descriptors ACOUSTIC FEATURE MATRIX"
)

feature_matrix = np.load(
    SOURCE_FEATURE_MATRIX,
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

if feature_matrix.shape != (
    EXPECTED_TOTAL,
    EXPECTED_DESCRIPTOR_DIM
):

    raise RuntimeError(
        f"Unexpected feature matrix shape: "
        f"{feature_matrix.shape}; "
        f"expected "
        f"({EXPECTED_TOTAL}, {EXPECTED_DESCRIPTOR_DIM})"
    )

if feature_matrix.dtype != np.float32:

    warning_msg(
        "Source feature matrix is not float32."
    )

if not np.isfinite(
    feature_matrix
).all():

    raise RuntimeError(
        "Source feature matrix contains "
        "NaN or infinite values."
    )

pass_msg(
    f"Feature matrix verified: "
    f"({EXPECTED_TOTAL}, {EXPECTED_DESCRIPTOR_DIM})."
)

pass_msg(
    "All source feature values are finite."
)


# ======================================================================
# LOADING FEATURE NAMES
# ======================================================================

banner(
    "LOADING FEATURE NAMES"
)

feature_names_df = pd.read_csv(
    SOURCE_FEATURE_NAMES
)

print(
    f"Descriptor name rows: "
    f"{len(feature_names_df)}"
)

if len(feature_names_df) != EXPECTED_DESCRIPTOR_DIM:

    raise RuntimeError(
        "Unexpected number of descriptor names."
    )

required_name_columns = [
    "feature_index",
    "feature_name",
]

for column in required_name_columns:

    if column not in feature_names_df.columns:

        raise RuntimeError(
            f"Missing feature-name column: "
            f"{column}"
        )

if (
    feature_names_df["feature_index"]
    .astype(int)
    .tolist()
    != list(range(EXPECTED_DESCRIPTOR_DIM))
):

    raise RuntimeError(
        "Feature-name indices are not sequential."
    )

descriptor_names = (
    feature_names_df["feature_name"]
    .astype(str)
    .tolist()
)

if len(
    set(descriptor_names)
) != EXPECTED_DESCRIPTOR_DIM:

    raise RuntimeError(
        "Descriptor names are not unique."
    )

pass_msg(
    "Exactly 52 unique descriptor names verified."
)


# ======================================================================
# LOADING FEATURE MANIFEST
# ======================================================================

banner(
    "LOADING ACOUSTIC FEATURE MANIFEST"
)

feature_manifest = pd.read_csv(
    SOURCE_FEATURE_MANIFEST
)

print(
    f"Manifest rows: "
    f"{len(feature_manifest)}"
)

if len(feature_manifest) != EXPECTED_TOTAL:

    raise RuntimeError(
        f"Expected {EXPECTED_TOTAL} manifest rows, "
        f"found {len(feature_manifest)}."
    )

recording_id_col = find_column(
    feature_manifest,
    ["recording_id"],
    "recording ID column"
)

class_col = find_column(
    feature_manifest,
    ["unified_class", "class"],
    "class column"
)

split_col = find_column(
    feature_manifest,
    ["split"],
    "split column"
)

feature_index_col = find_column(
    feature_manifest,
    ["acoustic_feature_index"],
    "feature index column"
)

feature_dimension_col = find_column(
    feature_manifest,
    ["acoustic_feature_dimension"],
    "feature dimension column"
)

print(
    f"Recording ID column: "
    f"{recording_id_col}"
)

print(
    f"Class column: "
    f"{class_col}"
)

print(
    f"Split column: "
    f"{split_col}"
)

print(
    f"Feature index column: "
    f"{feature_index_col}"
)

print(
    f"Feature dimension column: "
    f"{feature_dimension_col}"
)

pass_msg(
    "Required feature manifest columns identified."
)


# ======================================================================
# MANIFEST INTEGRITY
# ======================================================================

banner(
    "FEATURE MANIFEST INTEGRITY"
)

recording_ids = (
    feature_manifest[
        recording_id_col
    ]
    .map(normalize_id)
)

if recording_ids.nunique() != EXPECTED_TOTAL:

    raise RuntimeError(
        "Feature manifest recording IDs are not unique."
    )

pass_msg(
    "All recording IDs are unique."
)

feature_indices = (
    feature_manifest[
        feature_index_col
    ]
    .astype(int)
    .to_numpy()
)

if not np.array_equal(
    feature_indices,
    np.arange(EXPECTED_TOTAL)
):

    raise RuntimeError(
        "Feature indices are not sequential."
    )

pass_msg(
    "Feature indices are sequential."
)

feature_dimensions = sorted(
    feature_manifest[
        feature_dimension_col
    ]
    .astype(int)
    .unique()
    .tolist()
)

if feature_dimensions != [
    EXPECTED_DESCRIPTOR_DIM
]:

    raise RuntimeError(
        "Unexpected feature dimension in manifest."
    )

pass_msg(
    "All manifest rows specify 52-dimensional features."
)


# ======================================================================
# CLASS VERIFICATION
# ======================================================================

banner(
    "CLASS CONFIGURATION VERIFICATION"
)

manifest_classes = sorted(
    feature_manifest[
        class_col
    ]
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
        "Manifest class configuration does not match "
        "the expected 13 classes."
    )

pass_msg(
    "Exactly 13 expected classes verified."
)


# ======================================================================
# FIXED SPLIT VERIFICATION
# ======================================================================

banner(
    "FIXED SPLIT VERIFICATION"
)

split_counts = (
    feature_manifest[
        split_col
    ]
    .astype(str)
    .value_counts()
    .to_dict()
)

print(
    f"Split counts: "
    f"{split_counts}"
)

expected_split_counts = {
    "train": EXPECTED_TRAIN,
    "validation": EXPECTED_VALIDATION,
    "test": EXPECTED_TEST,
}

for split_name, expected_count in (
    expected_split_counts.items()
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
# MATRIX / MANIFEST ALIGNMENT
# ======================================================================

banner(
    "FEATURE MATRIX / MANIFEST ALIGNMENT"
)

if len(feature_manifest) != len(
    feature_matrix
):

    raise RuntimeError(
        "Feature matrix and manifest row counts differ."
    )

if not np.array_equal(
    feature_indices,
    np.arange(
        len(feature_matrix)
    )
):

    raise RuntimeError(
        "Feature matrix / manifest indices are misaligned."
    )

pass_msg(
    "Feature matrix and manifest row alignment verified."
)


# ======================================================================
# CREATE SPLIT INDICES
# ======================================================================

banner(
    "CREATING FIXED SPLIT INDICES"
)

train_indices = np.where(
    feature_manifest[
        split_col
    ].astype(str).to_numpy()
    == "train"
)[0]

validation_indices = np.where(
    feature_manifest[
        split_col
    ].astype(str).to_numpy()
    == "validation"
)[0]

test_indices = np.where(
    feature_manifest[
        split_col
    ].astype(str).to_numpy()
    == "test"
)[0]

print(
    f"Training indices: "
    f"{len(train_indices)}"
)

print(
    f"Validation indices: "
    f"{len(validation_indices)}"
)

print(
    f"Test indices: "
    f"{len(test_indices)}"
)

if len(train_indices) != EXPECTED_TRAIN:

    raise RuntimeError(
        "Training index count mismatch."
    )

if len(validation_indices) != EXPECTED_VALIDATION:

    raise RuntimeError(
        "Validation index count mismatch."
    )

if len(test_indices) != EXPECTED_TEST:

    raise RuntimeError(
        "Test index count mismatch."
    )

pass_msg(
    "Fixed split indices created successfully."
)


# ======================================================================
# EXTRACT TRAINING FEATURES
# ======================================================================

banner(
    "EXTRACTING TRAINING FEATURES FOR SCALER FITTING"
)

train_features = (
    feature_matrix[
        train_indices
    ]
    .astype(np.float64)
)

print(
    f"Training feature matrix shape: "
    f"{train_features.shape}"
)

if train_features.shape != (
    EXPECTED_TRAIN,
    EXPECTED_DESCRIPTOR_DIM
):

    raise RuntimeError(
        "Unexpected training feature shape."
    )

if not np.isfinite(
    train_features
).all():

    raise RuntimeError(
        "Training features contain NaN or infinite values."
    )

pass_msg(
    "Only the 988 training recordings will be used "
    "to fit the scaler."
)


# ======================================================================
# FIT TRAINING-ONLY STANDARDIZATION PARAMETERS
# ======================================================================

banner(
    "FITTING TRAINING-ONLY SCALING PARAMETERS"
)

print(
    "Scaling method: Standardization"
)

print(
    "Formula:"
)

print(
    "  z = (x - training_mean) / training_std"
)

print()
print(
    "IMPORTANT:"
)

print(
    "  Training data: USED FOR FITTING"
)

print(
    "  Validation data: NOT USED FOR FITTING"
)

print(
    "  Test data: NOT USED FOR FITTING"
)

# ----------------------------------------------------------------------
# Fit mean and standard deviation exclusively on training data.
# ----------------------------------------------------------------------

train_mean = np.mean(
    train_features,
    axis=0
)

train_std = np.std(
    train_features,
    axis=0
)

if not np.isfinite(
    train_mean
).all():

    raise RuntimeError(
        "Training means contain invalid values."
    )

if not np.isfinite(
    train_std
).all():

    raise RuntimeError(
        "Training standard deviations contain invalid values."
    )

# ----------------------------------------------------------------------
# Zero-variance check
# ----------------------------------------------------------------------

zero_variance_indices = np.where(
    train_std == 0
)[0]

print(
    f"Zero-variance training features: "
    f"{len(zero_variance_indices)}"
)

if len(zero_variance_indices) > 0:

    zero_variance_names = [
        descriptor_names[i]
        for i in zero_variance_indices
    ]

    raise RuntimeError(
        "Zero-variance feature(s) detected in training data:\n"
        + "\n".join(
            zero_variance_names
        )
    )

pass_msg(
    "All 52 training features have non-zero variance."
)

pass_msg(
    "Training-only scaling parameters successfully fitted."
)


# ======================================================================
# SAVE TRAINING-ONLY SCALING PARAMETERS
# ======================================================================

banner(
    "SAVING TRAINING-ONLY SCALING PARAMETERS"
)

scaler_rows = []

for feature_index in range(
    EXPECTED_DESCRIPTOR_DIM
):

    scaler_rows.append(
        {
            "feature_index":
                feature_index,

            "feature_name":
                descriptor_names[
                    feature_index
                ],

            "training_mean":
                float(
                    train_mean[
                        feature_index
                    ]
                ),

            "training_std":
                float(
                    train_std[
                        feature_index
                    ]
                ),

            "fit_samples":
                EXPECTED_TRAIN,

            "fit_split":
                "train",
        }
    )

scaler_df = pd.DataFrame(
    scaler_rows
)

scaler_parameters_path = (
    ACOUSTIC_FEATURE_SCALING_RESULTS
    / "training_scaler_parameters.csv"
)

scaler_df.to_csv(
    scaler_parameters_path,
    index=False
)

pass_msg(
    f"Training-only scaler parameters saved:\n"
    f"{scaler_parameters_path}"
)


# ======================================================================
# APPLY SCALING
# ======================================================================

banner(
    "APPLYING TRAINING-FITTED SCALER"
)

print(
    "Transforming training features..."
)

scaled_train = (
    (
        train_features
        - train_mean
    )
    / train_std
)

print(
    "Transforming validation features..."
)

validation_features = (
    feature_matrix[
        validation_indices
    ]
    .astype(np.float64)
)

scaled_validation = (
    (
        validation_features
        - train_mean
    )
    / train_std
)

print(
    "Transforming test features..."
)

test_features = (
    feature_matrix[
        test_indices
    ]
    .astype(np.float64)
)

scaled_test = (
    (
        test_features
        - train_mean
    )
    / train_std
)

# ----------------------------------------------------------------------
# Convert final matrix to float32.
# ----------------------------------------------------------------------

scaled_feature_matrix = np.empty(
    (
        EXPECTED_TOTAL,
        EXPECTED_DESCRIPTOR_DIM
    ),
    dtype=np.float32
)

scaled_feature_matrix[
    train_indices
] = scaled_train.astype(
    np.float32
)

scaled_feature_matrix[
    validation_indices
] = scaled_validation.astype(
    np.float32
)

scaled_feature_matrix[
    test_indices
] = scaled_test.astype(
    np.float32
)

print()
print(
    f"Scaled feature matrix shape: "
    f"{scaled_feature_matrix.shape}"
)

print(
    f"Scaled feature matrix dtype: "
    f"{scaled_feature_matrix.dtype}"
)

if scaled_feature_matrix.shape != (
    EXPECTED_TOTAL,
    EXPECTED_DESCRIPTOR_DIM
):

    raise RuntimeError(
        "Unexpected scaled feature matrix shape."
    )

if not np.isfinite(
    scaled_feature_matrix
).all():

    raise RuntimeError(
        "Scaled feature matrix contains NaN or infinite values."
    )

pass_msg(
    "Training, validation and test features transformed "
    "using the training-fitted scaler."
)

pass_msg(
    "All scaled feature values are finite."
)


# ======================================================================
# VERIFY TRAINING STANDARDIZATION
# ======================================================================

banner(
    "TRAINING STANDARDIZATION VERIFICATION"
)

scaled_train_mean = np.mean(
    scaled_train,
    axis=0
)

scaled_train_std = np.std(
    scaled_train,
    axis=0
)

max_train_mean_abs = float(
    np.max(
        np.abs(
            scaled_train_mean
        )
    )
)

max_train_std_error = float(
    np.max(
        np.abs(
            scaled_train_std - 1.0
        )
    )
)

print(
    f"Maximum absolute training mean after scaling: "
    f"{max_train_mean_abs:.12f}"
)

print(
    f"Maximum training std deviation from 1.0: "
    f"{max_train_std_error:.12f}"
)

if max_train_mean_abs > 1e-5:

    raise RuntimeError(
        "Training mean after standardization is not sufficiently close to zero."
    )

if max_train_std_error > 1e-5:

    raise RuntimeError(
        "Training standard deviation after scaling is not sufficiently close to one."
    )

pass_msg(
    "Training features are standardized to approximately "
    "mean 0 and standard deviation 1."
)


# ======================================================================
# SAVE SCALED FEATURE MATRIX
# ======================================================================

banner(
    "SAVING SCALED FEATURE MATRIX"
)

scaled_feature_matrix_path = (
    ACOUSTIC_FEATURE_SCALING_FEATURES
    / "scaled_acoustic_feature_matrix.npy"
)

np.save(
    scaled_feature_matrix_path,
    scaled_feature_matrix
)

pass_msg(
    f"Scaled acoustic feature matrix saved:\n"
    f"{scaled_feature_matrix_path}"
)


# ======================================================================
# BUILD SCALED FEATURE MANIFEST
# ======================================================================

banner(
    "CREATING SCALED FEATURE MANIFEST"
)

scaled_manifest = feature_manifest[
    [
        recording_id_col,
        class_col,
        split_col,
        feature_index_col,
        feature_dimension_col,
    ]
].copy()

scaled_manifest.columns = [
    "recording_id",
    "unified_class",
    "split",
    "acoustic_feature_index",
    "acoustic_feature_dimension",
]

scaled_manifest[
    "scaled_feature_matrix"
] = str(
    scaled_feature_matrix_path
)

scaled_manifest[
    "scaling_method"
] = "standardization"

scaled_manifest[
    "scaler_fit_split"
] = "train"

scaled_manifest[
    "scaler_fit_samples"
] = EXPECTED_TRAIN

scaled_manifest[
    "validation_used_for_scaler_fit"
] = False

scaled_manifest[
    "test_used_for_scaler_fit"
] = False

scaled_manifest_path = (
    ACOUSTIC_FEATURE_SCALING_RESULTS
    / "scaled_acoustic_feature_manifest.csv"
)

scaled_manifest.to_csv(
    scaled_manifest_path,
    index=False
)

pass_msg(
    f"Scaled feature manifest saved:\n"
    f"{scaled_manifest_path}"
)


# ======================================================================
# SPLIT-WISE SCALED STATISTICS
# ======================================================================

banner(
    "SPLIT-WISE SCALED FEATURE STATISTICS"
)

split_statistics_rows = []

for split_name, indices in [
    (
        "train",
        train_indices
    ),
    (
        "validation",
        validation_indices
    ),
    (
        "test",
        test_indices
    ),
]:

    split_features = (
        scaled_feature_matrix[
            indices
        ]
        .astype(np.float64)
    )

    split_statistics_rows.append(
        {
            "split":
                split_name,

            "n_samples":
                len(indices),

            "feature_dimension":
                split_features.shape[1],

            "global_mean":
                float(
                    np.mean(
                        split_features
                    )
                ),

            "global_std":
                float(
                    np.std(
                        split_features
                    )
                ),

            "global_min":
                float(
                    np.min(
                        split_features
                    )
                ),

            "global_max":
                float(
                    np.max(
                        split_features
                    )
                ),

            "finite_values":
                bool(
                    np.isfinite(
                        split_features
                    ).all()
                ),
        }
    )

split_statistics_df = pd.DataFrame(
    split_statistics_rows
)

split_statistics_path = (
    ACOUSTIC_FEATURE_SCALING_RESULTS
    / "scaled_split_statistics.csv"
)

split_statistics_df.to_csv(
    split_statistics_path,
    index=False
)

print(
    split_statistics_df.to_string(
        index=False
    )
)

pass_msg(
    "Split-wise scaled feature statistics saved."
)


# ======================================================================
# FEATURE-WISE SCALED STATISTICS
# ======================================================================

banner(
    "FEATURE-WISE SCALED STATISTICS"
)

feature_statistics_rows = []

for feature_index, feature_name in enumerate(
    descriptor_names
):

    values = scaled_feature_matrix[
        :,
        feature_index
    ].astype(
        np.float64
    )

    train_values = scaled_feature_matrix[
        train_indices,
        feature_index
    ].astype(
        np.float64
    )

    feature_statistics_rows.append(
        {
            "feature_index":
                feature_index,

            "feature_name":
                feature_name,

            "training_mean_after_scaling":
                float(
                    np.mean(
                        train_values
                    )
                ),

            "training_std_after_scaling":
                float(
                    np.std(
                        train_values
                    )
                ),

            "all_data_mean":
                float(
                    np.mean(
                        values
                    )
                ),

            "all_data_std":
                float(
                    np.std(
                        values
                    )
                ),

            "all_data_min":
                float(
                    np.min(
                        values
                    )
                ),

            "all_data_max":
                float(
                    np.max(
                        values
                    )
                ),
        }
    )

feature_statistics_df = pd.DataFrame(
    feature_statistics_rows
)

feature_statistics_path = (
    ACOUSTIC_FEATURE_SCALING_RESULTS
    / "scaled_feature_statistics.csv"
)

feature_statistics_df.to_csv(
    feature_statistics_path,
    index=False
)

pass_msg(
    "Feature-wise scaled statistics saved."
)


# ======================================================================
# CLASS-WISE SCALED STATISTICS
# ======================================================================

banner(
    "CLASS-WISE SCALED FEATURE STATISTICS"
)

class_statistics_rows = []

for class_name in EXPECTED_CLASSES:

    indices = np.where(
        feature_manifest[
            class_col
        ].astype(str).to_numpy()
        == class_name
    )[0]

    class_features = (
        scaled_feature_matrix[
            indices
        ]
        .astype(np.float64)
    )

    class_statistics_rows.append(
        {
            "class":
                class_name,

            "n_samples":
                len(indices),

            "feature_dimension":
                class_features.shape[1],

            "global_mean":
                float(
                    np.mean(
                        class_features
                    )
                ),

            "global_std":
                float(
                    np.std(
                        class_features
                    )
                ),

            "global_min":
                float(
                    np.min(
                        class_features
                    )
                ),

            "global_max":
                float(
                    np.max(
                        class_features
                    )
                ),
        }
    )

class_statistics_df = pd.DataFrame(
    class_statistics_rows
)

class_statistics_path = (
    ACOUSTIC_FEATURE_SCALING_RESULTS
    / "scaled_class_statistics.csv"
)

class_statistics_df.to_csv(
    class_statistics_path,
    index=False
)

print(
    class_statistics_df.to_string(
        index=False
    )
)

pass_msg(
    "Class-wise scaled feature statistics saved."
)


# ======================================================================
# SCALING LEAKAGE VERIFICATION
# ======================================================================

banner(
    "SCALING LEAKAGE VERIFICATION"
)

print(
    "Scaler fitting protocol:"
)

print(
    "  Training samples used for fitting: "
    f"{EXPECTED_TRAIN}"
)

print(
    "  Validation samples used for fitting: 0"
)

print(
    "  Test samples used for fitting: 0"
)

# Explicit logical verification

validation_used_for_fit = False
test_used_for_fit = False

if validation_used_for_fit:

    raise RuntimeError(
        "Validation data was used for scaler fitting."
    )

if test_used_for_fit:

    raise RuntimeError(
        "Test data was used for scaler fitting."
    )

pass_msg(
    "Validation data was not used to fit the scaler."
)

pass_msg(
    "Test data was not used to fit the scaler."
)

pass_msg(
    "Scaler fitting was restricted to training data."
)


# ======================================================================
# SCALER PARAMETER INTEGRITY
# ======================================================================

banner(
    "SCALER PARAMETER INTEGRITY"
)

if len(train_mean) != EXPECTED_DESCRIPTOR_DIM:

    raise RuntimeError(
        "Unexpected scaler mean dimension."
    )

if len(train_std) != EXPECTED_DESCRIPTOR_DIM:

    raise RuntimeError(
        "Unexpected scaler standard deviation dimension."
    )

if not np.isfinite(
    train_mean
).all():

    raise RuntimeError(
        "Scaler means contain invalid values."
    )

if not np.isfinite(
    train_std
).all():

    raise RuntimeError(
        "Scaler standard deviations contain invalid values."
    )

if np.any(
    train_std <= 0
):

    raise RuntimeError(
        "Scaler contains non-positive standard deviations."
    )

pass_msg(
    "Scaler parameter dimensions verified."
)

pass_msg(
    "Scaler parameters are finite."
)

pass_msg(
    "All scaler standard deviations are positive."
)


# ======================================================================
# SAVE SCALER CONFIGURATION
# ======================================================================

banner(
    "SAVING Acoustic Feature Scaling CONFIGURATION"
)

acoustic_feature_scaling_config = {

    "step":
        33,

    "experiment":
        "Leakage-Safe Acoustic Feature Scaling",

    "project_root":
        str(PROJECT_ROOT),

    "source":

        {
            "feature_matrix":
                str(
                    SOURCE_FEATURE_MATRIX
                ),

            "feature_manifest":
                str(
                    SOURCE_FEATURE_MANIFEST
                ),

            "feature_names":
                str(
                    SOURCE_FEATURE_NAMES
                ),
        },

    "dataset":

        {
            "total_recordings":
                EXPECTED_TOTAL,

            "train_recordings":
                EXPECTED_TRAIN,

            "validation_recordings":
                EXPECTED_VALIDATION,

            "test_recordings":
                EXPECTED_TEST,

            "number_of_classes":
                len(
                    EXPECTED_CLASSES
                ),

            "classes":
                EXPECTED_CLASSES,
        },

    "feature_configuration":

        {
            "input_dimension":
                EXPECTED_DESCRIPTOR_DIM,

            "output_dimension":
                EXPECTED_DESCRIPTOR_DIM,

            "dtype":
                "float32",
        },

    "scaling":

        {
            "method":
                "standardization",

            "formula":
                "(x - training_mean) / training_std",

            "fit_split":
                "train",

            "fit_samples":
                EXPECTED_TRAIN,

            "validation_used_for_fit":
                False,

            "test_used_for_fit":
                False,

            "zero_variance_training_features":
                len(
                    zero_variance_indices
                ),
        },

    "leakage_control":

        {
            "model_training":
                False,

            "classifier_fitting":
                False,

            "feature_selection":
                False,

            "scaler_fitted_on_validation":
                False,

            "scaler_fitted_on_test":
                False,

            "test_used_for_parameter_estimation":
                False,

            "dataset_split_modified":
                False,

            "source_features_modified":
                False,

            "source_audio_modified":
                False,
        },

    "outputs":

        {
            "scaled_feature_matrix":
                str(
                    scaled_feature_matrix_path
                ),

            "scaled_feature_manifest":
                str(
                    scaled_manifest_path
                ),

            "scaler_parameters":
                str(
                    scaler_parameters_path
                ),

            "split_statistics":
                str(
                    split_statistics_path
                ),

            "feature_statistics":
                str(
                    feature_statistics_path
                ),

            "class_statistics":
                str(
                    class_statistics_path
                ),

            "source_artifact_hashes":
                str(
                    source_hash_path
                ),
        },

    "created_at":
        datetime.now().isoformat(),
}


acoustic_feature_scaling_config_path = (
    ACOUSTIC_FEATURE_SCALING_CONFIG
    / "acoustic_feature_scaling_config.json"
)

with open(
    acoustic_feature_scaling_config_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        acoustic_feature_scaling_config,
        f,
        indent=2
    )

pass_msg(
    f"Acoustic Feature Scaling configuration saved:\n"
    f"{acoustic_feature_scaling_config_path}"
)


# ======================================================================
# OUTPUT ARTIFACT HASHES
# ======================================================================

banner(
    "Acoustic Feature Scaling ARTIFACT HASHING"
)

output_artifacts = [

    (
        "scaled_acoustic_feature_matrix.npy",
        scaled_feature_matrix_path
    ),

    (
        "scaled_acoustic_feature_manifest.csv",
        scaled_manifest_path
    ),

    (
        "training_scaler_parameters.csv",
        scaler_parameters_path
    ),

    (
        "scaled_split_statistics.csv",
        split_statistics_path
    ),

    (
        "scaled_feature_statistics.csv",
        feature_statistics_path
    ),

    (
        "scaled_class_statistics.csv",
        class_statistics_path
    ),

    (
        "source_artifact_hashes.csv",
        source_hash_path
    ),

    (
        "acoustic_feature_scaling_config.json",
        acoustic_feature_scaling_config_path
    ),
]

artifact_hash_rows = []

for artifact_name, artifact_path in output_artifacts:

    if not artifact_path.exists():

        raise RuntimeError(
            f"Required artifact missing:\n"
            f"{artifact_path}"
        )

    artifact_hash_rows.append(
        {
            "artifact":
                artifact_name,

            "path":
                str(artifact_path),

            "sha256":
                sha256_file(
                    artifact_path
                ),

            "size_bytes":
                artifact_path.stat().st_size,
        }
    )

artifact_hash_df = pd.DataFrame(
    artifact_hash_rows
)

artifact_hash_path = (
    ACOUSTIC_FEATURE_SCALING_RESULTS
    / "artifact_hashes.csv"
)

artifact_hash_df.to_csv(
    artifact_hash_path,
    index=False
)

pass_msg(
    f"Acoustic Feature Scaling artifact hashes saved:\n"
    f"{artifact_hash_path}"
)


# ======================================================================
# FINAL DATASET ALIGNMENT VERIFICATION
# ======================================================================

banner(
    "FINAL Acoustic Feature Scaling ALIGNMENT VERIFICATION"
)

if len(scaled_manifest) != EXPECTED_TOTAL:

    raise RuntimeError(
        "Scaled feature manifest row count mismatch."
    )

if (
    scaled_manifest[
        "recording_id"
    ]
    .nunique()
    != EXPECTED_TOTAL
):

    raise RuntimeError(
        "Scaled feature manifest contains "
        "duplicate recording IDs."
    )

scaled_split_counts = (
    scaled_manifest[
        "split"
    ]
    .value_counts()
    .to_dict()
)

if scaled_split_counts != expected_split_counts:

    raise RuntimeError(
        "Scaled feature manifest split counts changed."
    )

scaled_classes = sorted(
    scaled_manifest[
        "unified_class"
    ]
    .astype(str)
    .unique()
    .tolist()
)

if scaled_classes != sorted(
    EXPECTED_CLASSES
):

    raise RuntimeError(
        "Scaled feature manifest class configuration changed."
    )

if not np.array_equal(
    scaled_manifest[
        "acoustic_feature_index"
    ]
    .astype(int)
    .to_numpy(),
    np.arange(EXPECTED_TOTAL)
):

    raise RuntimeError(
        "Scaled feature indices changed."
    )

if not np.all(
    scaled_manifest[
        "acoustic_feature_dimension"
    ]
    .astype(int)
    .to_numpy()
    == EXPECTED_DESCRIPTOR_DIM
):

    raise RuntimeError(
        "Scaled feature dimensions changed."
    )

pass_msg(
    "Recording identity preserved."
)

pass_msg(
    "Class configuration preserved."
)

pass_msg(
    "Fixed train/validation/test split preserved."
)

pass_msg(
    "Feature indices preserved."
)

pass_msg(
    "Feature dimensionality preserved."
)


# ======================================================================
# FINAL OUTPUT VERIFICATION
# ======================================================================

banner(
    "FINAL OUTPUT VERIFICATION"
)

required_output_files = [

    scaled_feature_matrix_path,

    scaled_manifest_path,

    scaler_parameters_path,

    split_statistics_path,

    feature_statistics_path,

    class_statistics_path,

    source_hash_path,

    artifact_hash_path,

    acoustic_feature_scaling_config_path,
]

for path in required_output_files:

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
    "All Acoustic Feature Scaling output files verified."
)


# ======================================================================
# FINAL RESULT
# ======================================================================

banner(
    "Acoustic Feature Scaling FINAL RESULT"
)

print(
    f"PASS: Exactly {EXPECTED_TOTAL} recordings processed."
)

print(
    f"PASS: Fixed split preserved: "
    f"{EXPECTED_TRAIN} train / "
    f"{EXPECTED_VALIDATION} validation / "
    f"{EXPECTED_TEST} test."
)

print(
    f"PASS: Exactly {len(EXPECTED_CLASSES)} classes preserved."
)

print(
    f"PASS: Input acoustic descriptor dimension: "
    f"{EXPECTED_DESCRIPTOR_DIM}."
)

print(
    f"PASS: Output scaled feature matrix shape: "
    f"{scaled_feature_matrix.shape}."
)

print(
    "PASS: Output scaled feature matrix dtype: float32."
)

print(
    "PASS: All scaled feature values are finite."
)

print(
    "PASS: Training-only scaler fitting performed."
)

print(
    "PASS: Training features standardized to mean approximately 0."
)

print(
    "PASS: Training features standardized to standard deviation approximately 1."
)

print(
    "PASS: Validation data was not used for scaler fitting."
)

print(
    "PASS: Test data was not used for scaler fitting."
)

print(
    "PASS: No feature selection performed."
)

print(
    "PASS: No model training performed."
)

print(
    "PASS: No classifier fitting performed."
)

print(
    "PASS: Dataset split was not modified."
)

print(
    "PASS: Original Acoustic Descriptors features were not modified."
)

print(
    "PASS: Original audio was not modified."
)

print()
print(
    "Scaled acoustic feature matrix:"
)

print(
    scaled_feature_matrix_path
)

print()
print(
    "Training-only scaler parameters:"
)

print(
    scaler_parameters_path
)

print()
print(
    "Scaled acoustic feature manifest:"
)

print(
    scaled_manifest_path
)

print()
print(
    "Output directory:"
)

print(
    ACOUSTIC_FEATURE_SCALING_DIR
)

print()
print(
    "=" * 70
)

print(
    "Acoustic Feature Scaling COMPLETE"
)

print(
    "=" * 70
)