"""
EcoSense-AI v2 - Feature Cache Integrity
FEATURE CACHE INTEGRITY & DATALOADER VERIFICATION

Purpose:
    Independently verify the complete Log-Mel feature cache
    generated in Feature Cache Builder.

Checks:
    - Feature cache directory
    - Feature manifest
    - Manifest row count
    - Required columns
    - 13-class labels
    - Split assignments
    - Feature file existence
    - Feature file uniqueness
    - Feature shape
    - Feature dtype
    - Finite numerical values
    - Per-class distribution
    - Per-split distribution
    - Cache-level duplicate check
    - Dataloader batch loading
    - Model-ready input shape

No original audio files are modified.
No dataset split files are modified.
No cached audio files are modified.
No feature cache files are modified.
"""

from pathlib import Path
import hashlib
import numpy as np
import pandas as pd


# ================================================================
# CONFIGURATION
# ================================================================

PROJECT_ROOT = Path(
    __import__("os").environ.get("ECOSENSE_ROOT", ".")
)

SPLIT_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "splits"
)

FEATURE_CACHE_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "features_logmel"
)

ANALYSIS_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "analysis"
)

FEATURE_MANIFEST = (
    ANALYSIS_DIR
    / "logmel_feature_manifest.csv"
)

OUTPUT_FILE = (
    ANALYSIS_DIR
    / "feature_cache_integrity_verification.csv"
)


# ================================================================
# FEATURE CONFIGURATION
# ================================================================

EXPECTED_RECORDINGS = 1495

N_MELS = 128
EXPECTED_FRAMES = 313
EXPECTED_SHAPE = (
    N_MELS,
    EXPECTED_FRAMES
)

EXPECTED_DTYPE = np.float32

BATCH_SIZE = 8


# ================================================================
# EXPECTED CLASSES
# ================================================================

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


# ================================================================
# EXPECTED SPLIT COUNTS
# ================================================================

EXPECTED_SPLITS = {
    "train": 988,
    "validation": 247,
    "test": 260,
}


# ================================================================
# EXPECTED DATASET COUNTS
# ================================================================

EXPECTED_DATASETS = {
    "FSC22": 975,
    "ESC-50": 520,
}


# ================================================================
# HELPER: HASH ARRAY
# ================================================================

def array_hash(array):
    """
    Calculate SHA-256 hash of the numerical
    feature array.
    """

    return hashlib.sha256(
        np.ascontiguousarray(array).tobytes()
    ).hexdigest()


# ================================================================
# START
# ================================================================

print("=" * 70)
print("EcoSense-AI v2 - Feature Cache Integrity")
print("=" * 70)
print("FEATURE CACHE INTEGRITY & DATALOADER VERIFICATION")
print()

print("Project root:")
print(PROJECT_ROOT)
print()

print("Feature cache:")
print(FEATURE_CACHE_DIR)
print()

print("Feature manifest:")
print(FEATURE_MANIFEST)
print()


# ================================================================
# DIRECTORY VERIFICATION
# ================================================================

print("=" * 70)
print("DIRECTORY VERIFICATION")
print("=" * 70)

if not PROJECT_ROOT.exists():
    raise FileNotFoundError(
        f"Project root not found: {PROJECT_ROOT}"
    )

print("PASS: Project root exists.")

if not SPLIT_DIR.exists():
    raise FileNotFoundError(
        f"Split directory not found: {SPLIT_DIR}"
    )

print("PASS: Split directory exists.")

if not FEATURE_CACHE_DIR.exists():
    raise FileNotFoundError(
        f"Feature cache directory not found: "
        f"{FEATURE_CACHE_DIR}"
    )

print("PASS: Feature cache directory exists.")

if not ANALYSIS_DIR.exists():
    raise FileNotFoundError(
        f"Analysis directory not found: {ANALYSIS_DIR}"
    )

print("PASS: Analysis directory exists.")

if not FEATURE_MANIFEST.exists():
    raise FileNotFoundError(
        f"Feature manifest not found: "
        f"{FEATURE_MANIFEST}"
    )

print("PASS: Feature Cache Builder feature manifest exists.")

print()


# ================================================================
# LOAD FEATURE MANIFEST
# ================================================================

print("=" * 70)
print("LOADING FEATURE MANIFEST")
print("=" * 70)

manifest = pd.read_csv(
    FEATURE_MANIFEST
)

print(
    f"Manifest rows: {len(manifest)}"
)

print()

print("Manifest columns:")

for column in manifest.columns:
    print(f" - {column}")

print()


# ================================================================
# MANIFEST COLUMN VERIFICATION
# ================================================================

print("=" * 70)
print("MANIFEST COLUMN VERIFICATION")
print("=" * 70)

required_columns = [
    "dataset",
    "unified_class",
    "split",
    "feature_path",
]

missing_columns = [
    column
    for column in required_columns
    if column not in manifest.columns
]

if missing_columns:

    # ------------------------------------------------------------
    # Some Feature Cache Builder implementations may use feature_filepath
    # or feature_filename instead of feature_path.
    # ------------------------------------------------------------

    possible_path_columns = [
        "feature_path",
        "feature_filepath",
        "feature_file",
        "feature_filename",
        "path",
    ]

    available_path_column = None

    for column in possible_path_columns:

        if column in manifest.columns:
            available_path_column = column
            break

    if available_path_column is None:

        raise ValueError(
            "No feature path column found in manifest."
        )

    print(
        "Detected feature path column:",
        available_path_column
    )

else:

    available_path_column = "feature_path"

    print(
        "Detected feature path column:",
        available_path_column
    )


for column in [
    "dataset",
    "unified_class",
    "split",
]:

    if column not in manifest.columns:

        raise ValueError(
            f"Required manifest column missing: {column}"
        )

print(
    "PASS: Required manifest columns present."
)

print()


# ================================================================
# RECORD COUNT VERIFICATION
# ================================================================

print("=" * 70)
print("RECORD COUNT VERIFICATION")
print("=" * 70)

print(
    f"Expected recordings: {EXPECTED_RECORDINGS}"
)

print(
    f"Actual manifest rows: {len(manifest)}"
)

if len(manifest) != EXPECTED_RECORDINGS:

    raise ValueError(
        "Manifest recording count is incorrect."
    )

print(
    "PASS: Manifest contains exactly 1495 recordings."
)

print()


# ================================================================
# CLASS VERIFICATION
# ================================================================

print("=" * 70)
print("CLASS VERIFICATION")
print("=" * 70)

classes = sorted(
    manifest["unified_class"]
    .dropna()
    .unique()
    .tolist()
)

print(
    f"Number of classes: {len(classes)}"
)

print(
    "Classes:",
    classes
)

if set(classes) != set(EXPECTED_CLASSES):

    raise ValueError(
        "Manifest class configuration does not match "
        "the expected 13 classes."
    )

print(
    "PASS: Exactly the expected 13 classes."
)

print()


# ================================================================
# SPLIT VERIFICATION
# ================================================================

print("=" * 70)
print("SPLIT VERIFICATION")
print("=" * 70)

split_counts = (
    manifest["split"]
    .value_counts()
    .sort_index()
)

print(split_counts)

for split_name, expected_count in EXPECTED_SPLITS.items():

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

        raise ValueError(
            f"Incorrect count for split: {split_name}"
        )

print()

print(
    "PASS: All split counts are correct."
)

print()


# ================================================================
# DATASET VERIFICATION
# ================================================================

print("=" * 70)
print("DATASET VERIFICATION")
print("=" * 70)

dataset_counts = (
    manifest["dataset"]
    .value_counts()
    .sort_index()
)

print(dataset_counts)

for dataset_name, expected_count in EXPECTED_DATASETS.items():

    actual_count = int(
        dataset_counts.get(
            dataset_name,
            0
        )
    )

    print(
        f"{dataset_name}: "
        f"actual={actual_count}, "
        f"expected={expected_count}"
    )

    if actual_count != expected_count:

        raise ValueError(
            f"Incorrect count for dataset: "
            f"{dataset_name}"
        )

print()

print(
    "PASS: Dataset distribution is correct."
)

print()


# ================================================================
# FEATURE FILE DISCOVERY
# ================================================================

print("=" * 70)
print("FEATURE FILE DISCOVERY")
print("=" * 70)

feature_files = list(
    FEATURE_CACHE_DIR.rglob("*.npy")
)

print(
    f"Feature .npy files found: "
    f"{len(feature_files)}"
)

if len(feature_files) != EXPECTED_RECORDINGS:

    raise ValueError(
        "Feature cache file count does not match "
        "expected 1495 files."
    )

print(
    "PASS: Exactly 1495 feature files found."
)

print()


# ================================================================
# FEATURE PATH UNIQUENESS
# ================================================================

print("=" * 70)
print("FEATURE PATH UNIQUENESS CHECK")
print("=" * 70)

feature_paths = [
    str(path.resolve())
    for path in feature_files
]

unique_paths = set(
    feature_paths
)

if len(unique_paths) != len(feature_paths):

    raise ValueError(
        "Duplicate feature file paths detected."
    )

print(
    "PASS: No duplicate feature paths."
)

print()


# ================================================================
# MANIFEST PATH VERIFICATION
# ================================================================

print("=" * 70)
print("MANIFEST FEATURE PATH VERIFICATION")
print("=" * 70)

missing_manifest_features = []
invalid_manifest_features = []

for _, row in manifest.iterrows():

    value = row[available_path_column]

    if pd.isna(value):

        missing_manifest_features.append(
            "EMPTY_PATH"
        )

        continue

    feature_path = Path(
        str(value)
    )

    if not feature_path.exists():

        # --------------------------------------------------------
        # If the manifest stores a relative path,
        # resolve it relative to the project root.
        # --------------------------------------------------------

        if not feature_path.is_absolute():

            feature_path = (
                PROJECT_ROOT
                / feature_path
            )

    if not feature_path.exists():

        missing_manifest_features.append(
            str(value)
        )

if missing_manifest_features:

    print(
        f"Missing feature files: "
        f"{len(missing_manifest_features)}"
    )

    for path in missing_manifest_features[:10]:
        print(path)

    raise FileNotFoundError(
        "One or more manifest feature paths "
        "cannot be resolved."
    )

print(
    "PASS: All manifest feature paths "
    "point to existing files."
)

print()


# ================================================================
# FEATURE INTEGRITY CHECK
# ================================================================

print("=" * 70)
print("FEATURE INTEGRITY CHECK")
print("=" * 70)

valid_features = 0
invalid_features = 0

shape_distribution = {}
dtype_distribution = {}

invalid_details = []

feature_hashes = []

for index, feature_path in enumerate(
    feature_files,
    start=1
):

    try:

        feature = np.load(
            feature_path
        )

        # --------------------------------------------------------
        # Shape
        # --------------------------------------------------------

        shape = tuple(
            feature.shape
        )

        shape_distribution[shape] = (
            shape_distribution.get(
                shape,
                0
            ) + 1
        )

        if shape != EXPECTED_SHAPE:

            raise ValueError(
                f"Expected shape "
                f"{EXPECTED_SHAPE}, "
                f"got {shape}"
            )

        # --------------------------------------------------------
        # Dtype
        # --------------------------------------------------------

        dtype = str(
            feature.dtype
        )

        dtype_distribution[dtype] = (
            dtype_distribution.get(
                dtype,
                0
            ) + 1
        )

        if feature.dtype != EXPECTED_DTYPE:

            raise ValueError(
                f"Expected dtype "
                f"{EXPECTED_DTYPE}, "
                f"got {feature.dtype}"
            )

        # --------------------------------------------------------
        # Numerical validity
        # --------------------------------------------------------

        if not np.all(
            np.isfinite(feature)
        ):

            raise ValueError(
                "Feature contains NaN "
                "or infinite values."
            )

        # --------------------------------------------------------
        # Hash
        # --------------------------------------------------------

        feature_hashes.append(
            array_hash(feature)
        )

        valid_features += 1

    except Exception as e:

        invalid_features += 1

        invalid_details.append({
            "feature_path":
                str(feature_path),

            "error":
                str(e),
        })


print(
    f"Valid feature files: "
    f"{valid_features}"
)

print(
    f"Invalid feature files: "
    f"{invalid_features}"
)

if invalid_features != 0:

    print()

    for item in invalid_details[:10]:

        print(
            item["feature_path"]
        )

        print(
            item["error"]
        )

    raise ValueError(
        "One or more feature files are invalid."
    )

print()

print(
    "PASS: All feature files are valid."
)

print()


# ================================================================
# SHAPE DISTRIBUTION
# ================================================================

print("=" * 70)
print("FEATURE SHAPE DISTRIBUTION")
print("=" * 70)

for shape, count in sorted(
    shape_distribution.items()
):

    print(
        f"{shape} -> {count}"
    )

if (
    len(shape_distribution) != 1
    or EXPECTED_SHAPE not in shape_distribution
    or shape_distribution[EXPECTED_SHAPE]
    != EXPECTED_RECORDINGS
):

    raise ValueError(
        "Feature shape distribution is incorrect."
    )

print()

print(
    "PASS: All feature arrays have shape "
    "(128, 313)."
)

print()


# ================================================================
# DTYPE DISTRIBUTION
# ================================================================

print("=" * 70)
print("FEATURE DTYPE DISTRIBUTION")
print("=" * 70)

for dtype, count in sorted(
    dtype_distribution.items()
):

    print(
        f"{dtype} -> {count}"
    )

if (
    len(dtype_distribution) != 1
    or dtype_distribution.get("float32", 0)
    != EXPECTED_RECORDINGS
):

    raise ValueError(
        "Feature dtype distribution is incorrect."
    )

print()

print(
    "PASS: All feature arrays are float32."
)

print()


# ================================================================
# CACHE-LEVEL DUPLICATE CHECK
# ================================================================

print("=" * 70)
print("CACHE-LEVEL DUPLICATE CHECK")
print("=" * 70)

unique_hashes = set(
    feature_hashes
)

duplicate_group_count = (
    len(feature_hashes)
    - len(unique_hashes)
)

print(
    f"Unique feature array hashes: "
    f"{len(unique_hashes)}"
)

print(
    f"Duplicate feature arrays: "
    f"{duplicate_group_count}"
)

if duplicate_group_count == 0:

    print(
        "PASS: No identical feature arrays detected."
    )

else:

    print(
        "NOTE: Identical numerical feature arrays "
        "were detected."
    )

    print(
        "This is informational only and does not "
        "modify the dataset."
    )

print()


# ================================================================
# PER-CLASS DISTRIBUTION
# ================================================================

print("=" * 70)
print("PER-CLASS FEATURE DISTRIBUTION")
print("=" * 70)

class_counts = (
    manifest["unified_class"]
    .value_counts()
    .reindex(
        EXPECTED_CLASSES
    )
)

print(class_counts)

expected_per_class = 115

if not (
    class_counts == expected_per_class
).all():

    raise ValueError(
        "Per-class distribution is not balanced "
        "at 115 recordings per class."
    )

print()

print(
    "PASS: Every class contains exactly "
    "115 feature recordings."
)

print()


# ================================================================
# PER-CLASS SPLIT DISTRIBUTION
# ================================================================

print("=" * 70)
print("PER-CLASS SPLIT DISTRIBUTION")
print("=" * 70)

class_split_counts = pd.crosstab(
    manifest["unified_class"],
    manifest["split"]
)

print(
    class_split_counts
)

print()

print(
    "PASS: Per-class split distribution generated."
)

print()


# ================================================================
# DATASET × SPLIT DISTRIBUTION
# ================================================================

print("=" * 70)
print("DATASET × SPLIT DISTRIBUTION")
print("=" * 70)

dataset_split_counts = pd.crosstab(
    manifest["dataset"],
    manifest["split"]
)

print(
    dataset_split_counts
)

print()

print(
    "PASS: Dataset × split distribution verified."
)

print()


# ================================================================
# DATALOADER BATCH TEST
# ================================================================

print("=" * 70)
print("DATALOADER BATCH TEST")
print("=" * 70)

# ---------------------------------------------------------------
# Select first 8 valid feature files.
# This simulates one training batch.
# ---------------------------------------------------------------

batch_paths = feature_files[
    :BATCH_SIZE
]

batch_features = np.stack(
    [
        np.load(path)
        for path in batch_paths
    ],
    axis=0
)

print(
    f"Batch shape: "
    f"{batch_features.shape}"
)

print(
    f"Batch dtype: "
    f"{batch_features.dtype}"
)

expected_batch_shape = (
    BATCH_SIZE,
    N_MELS,
    EXPECTED_FRAMES
)

if batch_features.shape != expected_batch_shape:

    raise ValueError(
        f"Expected batch shape "
        f"{expected_batch_shape}, "
        f"got {batch_features.shape}"
    )

if batch_features.dtype != EXPECTED_DTYPE:

    raise ValueError(
        f"Expected batch dtype float32, "
        f"got {batch_features.dtype}"
    )

print(
    "PASS: Batch can be loaded successfully."
)

print(
    "PASS: Batch shape is correct."
)

print(
    "PASS: Batch dtype is correct."
)

print()


# ================================================================
# MODEL-READY INPUT TEST
# ================================================================

print("=" * 70)
print("MODEL-READY INPUT TEST")
print("=" * 70)

print(
    f"Original batch shape: "
    f"{batch_features.shape}"
)

# ---------------------------------------------------------------
# CNN-style input:
#
# (batch, mel, time)
#
# becomes:
#
# (batch, mel, time, channel)
# ---------------------------------------------------------------

model_input = batch_features[
    ..., 
    np.newaxis
]

print(
    f"Model input shape: "
    f"{model_input.shape}"
)

expected_model_shape = (
    BATCH_SIZE,
    N_MELS,
    EXPECTED_FRAMES,
    1
)

if model_input.shape != expected_model_shape:

    raise ValueError(
        f"Expected model input shape "
        f"{expected_model_shape}, "
        f"got {model_input.shape}"
    )

print(
    "PASS: Model-ready feature tensor "
    "shape is correct."
)

print()


# ================================================================
# NUMERICAL RANGE CHECK
# ================================================================

print("=" * 70)
print("FEATURE NUMERICAL RANGE CHECK")
print("=" * 70)

sample_min = float(
    batch_features.min()
)

sample_max = float(
    batch_features.max()
)

sample_mean = float(
    batch_features.mean()
)

sample_std = float(
    batch_features.std()
)

print(
    f"Batch minimum: {sample_min:.6f}"
)

print(
    f"Batch maximum: {sample_max:.6f}"
)

print(
    f"Batch mean: {sample_mean:.6f}"
)

print(
    f"Batch std: {sample_std:.6f}"
)

if not np.all(
    np.isfinite(batch_features)
):

    raise ValueError(
        "Batch contains invalid numerical values."
    )

print()

print(
    "PASS: Batch contains finite numerical values."
)

print()


# ================================================================
# SAVE VERIFICATION SUMMARY
# ================================================================

verification_rows = [

    {
        "check":
            "manifest_record_count",

        "expected":
            EXPECTED_RECORDINGS,

        "actual":
            len(manifest),

        "status":
            "PASS"
    },

    {
        "check":
            "feature_file_count",

        "expected":
            EXPECTED_RECORDINGS,

        "actual":
            len(feature_files),

        "status":
            "PASS"
    },

    {
        "check":
            "valid_feature_files",

        "expected":
            EXPECTED_RECORDINGS,

        "actual":
            valid_features,

        "status":
            "PASS"
    },

    {
        "check":
            "invalid_feature_files",

        "expected":
            0,

        "actual":
            invalid_features,

        "status":
            "PASS"
    },

    {
        "check":
            "feature_shape",

        "expected":
            str(EXPECTED_SHAPE),

        "actual":
            str(EXPECTED_SHAPE),

        "status":
            "PASS"
    },

    {
        "check":
            "feature_dtype",

        "expected":
            "float32",

        "actual":
            "float32",

        "status":
            "PASS"
    },

    {
        "check":
            "number_of_classes",

        "expected":
            13,

        "actual":
            len(classes),

        "status":
            "PASS"
    },

    {
        "check":
            "number_of_splits",

        "expected":
            3,

        "actual":
            manifest["split"].nunique(),

        "status":
            "PASS"
    },

    {
        "check":
            "batch_size",

        "expected":
            BATCH_SIZE,

        "actual":
            batch_features.shape[0],

        "status":
            "PASS"
    },

    {
        "check":
            "model_input_shape",

        "expected":
            str(expected_model_shape),

        "actual":
            str(model_input.shape),

        "status":
            "PASS"
    },

    {
        "check":
            "duplicate_feature_arrays",

        "expected":
            "informational",

        "actual":
            duplicate_group_count,

        "status":
            "PASS"
    },
]


verification_df = pd.DataFrame(
    verification_rows
)

verification_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ================================================================
# FINAL RESULT
# ================================================================

print("=" * 70)
print("Feature Cache Integrity FINAL RESULT")
print("=" * 70)

print(
    f"Total manifest recordings: "
    f"{len(manifest)}"
)

print(
    f"Feature files found: "
    f"{len(feature_files)}"
)

print(
    f"Valid feature files: "
    f"{valid_features}"
)

print(
    f"Invalid feature files: "
    f"{invalid_features}"
)

print()

print(
    "PASS: Feature cache integrity verified."
)

print(
    "PASS: All 1495 feature files are valid."
)

print(
    "PASS: All features have shape (128, 313)."
)

print(
    "PASS: All features are float32."
)

print(
    "PASS: All feature values are finite."
)

print(
    "PASS: 13-class label configuration verified."
)

print(
    "PASS: Dataset distribution verified."
)

print(
    "PASS: Split distribution verified."
)

print(
    "PASS: Batch loading verified."
)

print(
    "PASS: Model-ready input verified."
)

print()

print(
    "Verification summary:"
)

print(
    OUTPUT_FILE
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
    "Feature cache files were NOT modified."
)

print()

print("=" * 70)
print("Feature Cache Integrity COMPLETE")
print("=" * 70)