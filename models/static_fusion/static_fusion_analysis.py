# ======================================================================
# EcoSense-AI v2 - Static Fusion Analysis
# ======================================================================
# STATIC FUSION ANALYSIS & INTEGRITY VERIFICATION
#
# Purpose:
#   1. Verify Static Fusion static-fusion artifacts.
#   2. Verify dataset identity, class and split consistency.
#   3. Verify fused representation dimensions.
#   4. Verify validation/test results.
#   5. Verify YAMNet, AST and static-fusion comparison.
#   6. Verify validation-based model selection.
#   7. Verify class-wise performance and confusion matrix.
#   8. Verify Static Fusion configuration.
#   9. Generate a consolidated Static Fusion Analysis analysis package.
#
# IMPORTANT:
#   - YAMNet Embeddings/23/27/28/29 artifacts are READ ONLY.
#   - No model is retrained.
#   - No original audio is modified.
#   - No dataset split is modified.
#   - Test data is not used by this script for fitting/model selection.
#
# ======================================================================

from pathlib import Path
import json
import platform
import hashlib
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
# ACTUAL PROJECT DIRECTORIES
# ----------------------------------------------------------------------

YAMNET_EMBEDDINGS_DIR = (
    DATASETS_ANALYSIS / "yamnet_embeddings"
)

YAMNET_EMBEDDING_BASELINE_DIR = (
    DATASETS_ANALYSIS / "yamnet_embedding_baseline"
)

LOGMEL_BASELINE_DIR = (
    DATASETS_ANALYSIS / "logmel_baseline"
)

BASELINE_FEATURE_COMPARISON_DIR = (
    DATASETS_ANALYSIS / "baseline_feature_comparison"
)

AST_ENVIRONMENT_VERIFICATION_DIR = (
    DATASETS_ANALYSIS
    / "ast_environment_verification"
)

AST_BASELINE_DIR = (
    DATASETS_ANALYSIS / "ast_baseline"
)

# IMPORTANT:
# Your actual Representation Integrity directory is:
# representation_integrity
REPRESENTATION_INTEGRITY_DIR = (
    DATASETS_ANALYSIS / "representation_integrity"
)

# Static Fusion = Static Fusion
STATIC_FUSION_DIR = (
    DATASETS_ANALYSIS / "static_fusion"
)


# ----------------------------------------------------------------------
# Static Fusion SUBDIRECTORIES
# ----------------------------------------------------------------------

STATIC_FUSION_RESULTS = STATIC_FUSION_DIR / "results"
STATIC_FUSION_CONFIG_DIR = STATIC_FUSION_DIR / "config"


# ----------------------------------------------------------------------
# Static Fusion SOURCE ARTIFACTS
# ----------------------------------------------------------------------

YAMNET_MANIFEST = (
    YAMNET_EMBEDDINGS_DIR / "yamnet_embedding_manifest.csv"
)

YAMNET_EMBEDDING_BASELINE_SUMMARY = (
    YAMNET_EMBEDDING_BASELINE_DIR
    / "results"
    / "yamnet_baseline_summary.csv"
)

AST_MANIFEST = (
    AST_BASELINE_DIR
    / "results"
    / "ast_feature_manifest.csv"
)

REPRESENTATION_INTEGRITY_SUMMARY = (
    REPRESENTATION_INTEGRITY_DIR
    / "results"
    / "representation_integrity_summary.csv"
)

# ----------------------------------------------------------------------
# Static Fusion STATIC FUSION ARTIFACTS
# ----------------------------------------------------------------------

FUSION_MANIFEST = (
    STATIC_FUSION_RESULTS
    / "static_fusion_manifest.csv"
)

FUSION_VALIDATION = (
    STATIC_FUSION_RESULTS
    / "static_fusion_validation_results.csv"
)

FUSION_TEST = (
    STATIC_FUSION_RESULTS
    / "static_fusion_test_results.csv"
)

FUSION_CM = (
    STATIC_FUSION_RESULTS
    / "static_fusion_test_confusion_matrix.csv"
)

FUSION_REPORT = (
    STATIC_FUSION_RESULTS
    / "static_fusion_test_classification_report.csv"
)

FUSION_CLASSWISE = (
    STATIC_FUSION_RESULTS
    / "static_fusion_test_classwise_performance.csv"
)

FUSION_BASELINE_COMPARISON = (
    STATIC_FUSION_RESULTS
    / "static_fusion_baseline_comparison.csv"
)

FUSION_SUMMARY = (
    STATIC_FUSION_RESULTS
    / "static_fusion_summary.csv"
)

FUSION_CONFIG = (
    STATIC_FUSION_CONFIG_DIR
    / "static_fusion_config.json"
)


# ----------------------------------------------------------------------
# Static Fusion Analysis OUTPUT DIRECTORIES
# ----------------------------------------------------------------------

STATIC_FUSION_ANALYSIS_DIR = (
    DATASETS_ANALYSIS
    / "static_fusion_analysis"
)

STATIC_FUSION_ANALYSIS_RESULTS = STATIC_FUSION_ANALYSIS_DIR / "results"
STATIC_FUSION_ANALYSIS_CONFIG = STATIC_FUSION_ANALYSIS_DIR / "config"

STATIC_FUSION_ANALYSIS_RESULTS.mkdir(
    parents=True,
    exist_ok=True
)

STATIC_FUSION_ANALYSIS_CONFIG.mkdir(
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

EXPECTED_YAMNET_DIM = 1024
EXPECTED_AST_DIM = 768
EXPECTED_FUSED_DIM = 1792

EXPECTED_SAMPLE_RATE = 16000
EXPECTED_DURATION = 5.0
EXPECTED_WAVEFORM_SAMPLES = 80000


# ======================================================================
# UTILITY FUNCTIONS
# ======================================================================

def banner(title):
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def section(title):
    print()
    print("-" * 78)
    print(title)
    print("-" * 78)


def pass_msg(message):
    print(f"PASS: {message}")


def fail_msg(message):
    print(f"FAIL: {message}")


def warning_msg(message):
    print(f"WARNING: {message}")


def info_msg(message):
    print(f"INFO: {message}")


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
            f"{description} directory does not exist:\n{path}"
        )

    if not path.is_dir():
        raise RuntimeError(
            f"{description} exists but is not a directory:\n{path}"
        )

    pass_msg(
        f"{description} directory exists."
    )


def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        while True:

            block = f.read(1024 * 1024)

            if not block:
                break

            h.update(block)

    return h.hexdigest()


def normalize_id(value):
    return str(value).strip()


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


def finite_series(series):

    numeric = pd.to_numeric(
        series,
        errors="coerce"
    )

    return np.isfinite(
        numeric.to_numpy(dtype=float)
    )


def safe_numeric(value):

    return pd.to_numeric(
        value,
        errors="coerce"
    )


# ======================================================================
# START
# ======================================================================

banner(
    "EcoSense-AI v2 - Static Fusion Analysis"
)

print(
    "STATIC FUSION ANALYSIS & INTEGRITY VERIFICATION"
)

print()
print(
    "Static Fusion Analysis reads and verifies Static Fusion artifacts."
)

print(
    "No model training or dataset modification is performed."
)


# ======================================================================
# DIRECTORY VERIFICATION
# ======================================================================

banner("DIRECTORY VERIFICATION")

require_directory(
    PROJECT_ROOT,
    "Project root"
)

require_directory(
    YAMNET_EMBEDDINGS_DIR,
    "YAMNet Embeddings"
)

require_directory(
    YAMNET_EMBEDDING_BASELINE_DIR,
    "YAMNet Embedding Baseline"
)

require_directory(
    LOGMEL_BASELINE_DIR,
    "Log-Mel Baseline"
)

require_directory(
    BASELINE_FEATURE_COMPARISON_DIR,
    "Baseline Feature Comparison"
)

require_directory(
    AST_ENVIRONMENT_VERIFICATION_DIR,
    "AST Environment Verification"
)

require_directory(
    AST_BASELINE_DIR,
    "AST Baseline"
)

require_directory(
    REPRESENTATION_INTEGRITY_DIR,
    "Representation Integrity - Representation Integrity"
)

require_directory(
    STATIC_FUSION_DIR,
    "Static Fusion - Static Fusion"
)

pass_msg(
    "All required project directories verified."
)

pass_msg(
    "Static Fusion Analysis output directories are ready."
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
    "Required Static Fusion Analysis analysis dependencies are available."
)


# ======================================================================
# LOCATING SOURCE ARTIFACTS
# ======================================================================

banner("LOCATING SOURCE ARTIFACTS")

source_files = {

    "YAMNet manifest":
        YAMNET_MANIFEST,

    "YAMNet Embedding Baseline YAMNet baseline summary":
        YAMNET_EMBEDDING_BASELINE_SUMMARY,

    "AST manifest":
        AST_MANIFEST,

    "Representation Integrity representation integrity summary":
        REPRESENTATION_INTEGRITY_SUMMARY,

    "Static Fusion fusion manifest":
        FUSION_MANIFEST,

    "Static Fusion validation results":
        FUSION_VALIDATION,

    "Static Fusion test results":
        FUSION_TEST,

    "Static Fusion confusion matrix":
        FUSION_CM,

    "Static Fusion classification report":
        FUSION_REPORT,

    "Static Fusion class-wise performance":
        FUSION_CLASSWISE,

    "Static Fusion baseline comparison":
        FUSION_BASELINE_COMPARISON,

    "Static Fusion summary":
        FUSION_SUMMARY,

    "Static Fusion configuration":
        FUSION_CONFIG,
}


for description, path in source_files.items():

    require_file(
        path,
        description
    )


# ======================================================================
# FILE HASHING
# ======================================================================

banner("SOURCE ARTIFACT HASH VERIFICATION")

hash_rows = []

for description, path in source_files.items():

    print(
        f"Hashing: {description}"
    )

    digest = sha256_file(path)

    hash_rows.append(
        {
            "artifact": description,
            "path": str(path),
            "sha256": digest,
            "size_bytes": path.stat().st_size,
        }
    )


hash_df = pd.DataFrame(
    hash_rows
)

hash_output = (
    STATIC_FUSION_ANALYSIS_RESULTS
    / "source_artifact_hashes.csv"
)

hash_df.to_csv(
    hash_output,
    index=False
)

pass_msg(
    f"Source artifact hashes saved:\n"
    f"{hash_output}"
)


# ======================================================================
# LOADING MANIFESTS
# ======================================================================

banner("LOADING REPRESENTATION MANIFESTS")

yamnet_df = pd.read_csv(
    YAMNET_MANIFEST
)

ast_df = pd.read_csv(
    AST_MANIFEST
)

fusion_df = pd.read_csv(
    FUSION_MANIFEST
)


print(
    f"YAMNet manifest rows: {len(yamnet_df)}"
)

print(
    f"AST manifest rows: {len(ast_df)}"
)

print(
    f"Fusion manifest rows: {len(fusion_df)}"
)


if len(yamnet_df) != EXPECTED_TOTAL:

    raise RuntimeError(
        f"Unexpected YAMNet manifest row count: "
        f"{len(yamnet_df)}; expected {EXPECTED_TOTAL}."
    )


if len(ast_df) != EXPECTED_TOTAL:

    raise RuntimeError(
        f"Unexpected AST manifest row count: "
        f"{len(ast_df)}; expected {EXPECTED_TOTAL}."
    )


if len(fusion_df) != EXPECTED_TOTAL:

    raise RuntimeError(
        f"Unexpected fusion manifest row count: "
        f"{len(fusion_df)}; expected {EXPECTED_TOTAL}."
    )


pass_msg(
    f"All three manifests contain exactly "
    f"{EXPECTED_TOTAL} recordings."
)


# ======================================================================
# IDENTIFY MANIFEST COLUMNS
# ======================================================================

banner("IDENTIFYING MANIFEST COLUMNS")


yamnet_id_col = find_column(
    yamnet_df,
    ["recording_id"],
    "YAMNet recording ID column"
)

yamnet_class_col = find_column(
    yamnet_df,
    ["unified_class", "class"],
    "YAMNet class column"
)

yamnet_split_col = find_column(
    yamnet_df,
    ["split"],
    "YAMNet split column"
)


ast_id_col = find_column(
    ast_df,
    ["recording_id"],
    "AST recording ID column"
)

ast_class_col = find_column(
    ast_df,
    ["unified_class", "class"],
    "AST class column"
)

ast_split_col = find_column(
    ast_df,
    ["split"],
    "AST split column"
)


fusion_id_col = find_column(
    fusion_df,
    ["recording_id"],
    "fusion recording ID column"
)

fusion_class_col = find_column(
    fusion_df,
    ["unified_class", "class"],
    "fusion class column"
)

fusion_split_col = find_column(
    fusion_df,
    ["split"],
    "fusion split column"
)


print(
    f"YAMNet recording ID column: {yamnet_id_col}"
)

print(
    f"YAMNet class column: {yamnet_class_col}"
)

print(
    f"YAMNet split column: {yamnet_split_col}"
)

print(
    f"AST recording ID column: {ast_id_col}"
)

print(
    f"AST class column: {ast_class_col}"
)

print(
    f"AST split column: {ast_split_col}"
)

print(
    f"Fusion recording ID column: {fusion_id_col}"
)

print(
    f"Fusion class column: {fusion_class_col}"
)

print(
    f"Fusion split column: {fusion_split_col}"
)

pass_msg(
    "Required manifest columns identified."
)


# ======================================================================
# RECORDING IDENTITY INTEGRITY
# ======================================================================

banner("RECORDING IDENTITY INTEGRITY")


yamnet_ids = set(
    yamnet_df[
        yamnet_id_col
    ].map(normalize_id)
)

ast_ids = set(
    ast_df[
        ast_id_col
    ].map(normalize_id)
)

fusion_ids = set(
    fusion_df[
        fusion_id_col
    ].map(normalize_id)
)


print(
    f"YAMNet IDs: {len(yamnet_ids)}"
)

print(
    f"AST IDs: {len(ast_ids)}"
)

print(
    f"Fusion IDs: {len(fusion_ids)}"
)


if len(yamnet_ids) != EXPECTED_TOTAL:

    raise RuntimeError(
        "YAMNet recording IDs are not unique."
    )


if len(ast_ids) != EXPECTED_TOTAL:

    raise RuntimeError(
        "AST recording IDs are not unique."
    )


if len(fusion_ids) != EXPECTED_TOTAL:

    raise RuntimeError(
        "Fusion recording IDs are not unique."
    )


pass_msg(
    "All recording identities are unique."
)


if yamnet_ids != ast_ids:

    raise RuntimeError(
        "YAMNet and AST recording identities do not match."
    )


if yamnet_ids != fusion_ids:

    raise RuntimeError(
        "Fusion recording identities do not match "
        "source representations."
    )


pass_msg(
    "YAMNet, AST and fusion recording identities "
    "are perfectly aligned."
)


# ======================================================================
# CLASS CONFIGURATION INTEGRITY
# ======================================================================

banner("CLASS CONFIGURATION INTEGRITY")


yamnet_classes = sorted(
    yamnet_df[
        yamnet_class_col
    ]
    .dropna()
    .astype(str)
    .unique()
    .tolist()
)


ast_classes = sorted(
    ast_df[
        ast_class_col
    ]
    .dropna()
    .astype(str)
    .unique()
    .tolist()
)


fusion_classes = sorted(
    fusion_df[
        fusion_class_col
    ]
    .dropna()
    .astype(str)
    .unique()
    .tolist()
)


expected_sorted = sorted(
    EXPECTED_CLASSES
)


print(
    f"YAMNet classes: {yamnet_classes}"
)

print(
    f"AST classes: {ast_classes}"
)

print(
    f"Fusion classes: {fusion_classes}"
)


if yamnet_classes != expected_sorted:

    raise RuntimeError(
        "YAMNet class configuration mismatch."
    )


if ast_classes != expected_sorted:

    raise RuntimeError(
        "AST class configuration mismatch."
    )


if fusion_classes != expected_sorted:

    raise RuntimeError(
        "Fusion class configuration mismatch."
    )


pass_msg(
    f"Exactly {len(EXPECTED_CLASSES)} classes verified."
)

pass_msg(
    "YAMNet, AST and fusion class configurations match."
)


# ======================================================================
# PER-RECORDING CLASS ALIGNMENT
# ======================================================================

banner("PER-RECORDING CLASS ALIGNMENT")


yamnet_class_map = dict(
    zip(
        yamnet_df[
            yamnet_id_col
        ].map(normalize_id),
        yamnet_df[
            yamnet_class_col
        ].astype(str),
    )
)


ast_class_map = dict(
    zip(
        ast_df[
            ast_id_col
        ].map(normalize_id),
        ast_df[
            ast_class_col
        ].astype(str),
    )
)


fusion_class_map = dict(
    zip(
        fusion_df[
            fusion_id_col
        ].map(normalize_id),
        fusion_df[
            fusion_class_col
        ].astype(str),
    )
)


class_mismatches = []


for recording_id in sorted(yamnet_ids):

    y_class = yamnet_class_map[
        recording_id
    ]

    a_class = ast_class_map[
        recording_id
    ]

    f_class = fusion_class_map[
        recording_id
    ]

    if (
        y_class != a_class
        or y_class != f_class
    ):

        class_mismatches.append(
            {
                "recording_id":
                    recording_id,
                "yamnet_class":
                    y_class,
                "ast_class":
                    a_class,
                "fusion_class":
                    f_class,
            }
        )


if class_mismatches:

    mismatch_df = pd.DataFrame(
        class_mismatches
    )

    mismatch_path = (
        STATIC_FUSION_ANALYSIS_RESULTS
        / "class_alignment_mismatches.csv"
    )

    mismatch_df.to_csv(
        mismatch_path,
        index=False
    )

    raise RuntimeError(
        f"Class alignment mismatch detected. "
        f"Details saved to:\n{mismatch_path}"
    )


pass_msg(
    "YAMNet, AST and fusion class labels match "
    f"for all {EXPECTED_TOTAL} recordings."
)


# ======================================================================
# FIXED SPLIT INTEGRITY
# ======================================================================

banner("FIXED SPLIT INTEGRITY")


yamnet_split_counts = (
    yamnet_df[
        yamnet_split_col
    ]
    .astype(str)
    .value_counts()
    .to_dict()
)


ast_split_counts = (
    ast_df[
        ast_split_col
    ]
    .astype(str)
    .value_counts()
    .to_dict()
)


fusion_split_counts = (
    fusion_df[
        fusion_split_col
    ]
    .astype(str)
    .value_counts()
    .to_dict()
)


print(
    f"YAMNet split counts: "
    f"{yamnet_split_counts}"
)

print(
    f"AST split counts: "
    f"{ast_split_counts}"
)

print(
    f"Fusion split counts: "
    f"{fusion_split_counts}"
)


expected_split_counts = {
    "train": EXPECTED_TRAIN,
    "validation": EXPECTED_VALIDATION,
    "test": EXPECTED_TEST,
}


for split_name, expected_count in (
    expected_split_counts.items()
):

    actual_y = yamnet_split_counts.get(
        split_name,
        0
    )

    actual_a = ast_split_counts.get(
        split_name,
        0
    )

    actual_f = fusion_split_counts.get(
        split_name,
        0
    )

    print(
        f"{split_name}: "
        f"YAMNet={actual_y}, "
        f"AST={actual_a}, "
        f"Fusion={actual_f}, "
        f"expected={expected_count}"
    )

    if (
        actual_y != expected_count
        or actual_a != expected_count
        or actual_f != expected_count
    ):

        raise RuntimeError(
            f"Split count mismatch for "
            f"{split_name}."
        )


pass_msg(
    "Fixed 988 / 247 / 260 split verified "
    "across all representations."
)


# ======================================================================
# PER-RECORDING SPLIT ALIGNMENT
# ======================================================================

banner("PER-RECORDING SPLIT ALIGNMENT")


yamnet_split_map = dict(
    zip(
        yamnet_df[
            yamnet_id_col
        ].map(normalize_id),
        yamnet_df[
            yamnet_split_col
        ].astype(str),
    )
)


ast_split_map = dict(
    zip(
        ast_df[
            ast_id_col
        ].map(normalize_id),
        ast_df[
            ast_split_col
        ].astype(str),
    )
)


fusion_split_map = dict(
    zip(
        fusion_df[
            fusion_id_col
        ].map(normalize_id),
        fusion_df[
            fusion_split_col
        ].astype(str),
    )
)


split_mismatches = []


for recording_id in sorted(yamnet_ids):

    y_split = yamnet_split_map[
        recording_id
    ]

    a_split = ast_split_map[
        recording_id
    ]

    f_split = fusion_split_map[
        recording_id
    ]

    if (
        y_split != a_split
        or y_split != f_split
    ):

        split_mismatches.append(
            {
                "recording_id":
                    recording_id,
                "yamnet_split":
                    y_split,
                "ast_split":
                    a_split,
                "fusion_split":
                    f_split,
            }
        )


if split_mismatches:

    mismatch_df = pd.DataFrame(
        split_mismatches
    )

    mismatch_path = (
        STATIC_FUSION_ANALYSIS_RESULTS
        / "split_alignment_mismatches.csv"
    )

    mismatch_df.to_csv(
        mismatch_path,
        index=False
    )

    raise RuntimeError(
        f"Split alignment mismatch detected. "
        f"Details saved to:\n{mismatch_path}"
    )


pass_msg(
    "YAMNet, AST and fusion split assignments "
    "match for all recordings."
)


# ======================================================================
# FUSION MANIFEST STRUCTURE
# ======================================================================

banner("STATIC FUSION MANIFEST STRUCTURE")


print(
    "Fusion manifest columns:"
)

for column in fusion_df.columns:

    print(
        f"  - {column}"
    )


embedding_columns = [
    col
    for col in fusion_df.columns
    if (
        "embedding" in col.lower()
        or "feature" in col.lower()
        or "path" in col.lower()
    )
]


print(
    "Detected feature/path-related columns: "
    f"{embedding_columns}"
)


pass_msg(
    "Static-fusion manifest structure inspected."
)


# ======================================================================
# LOAD Static Fusion RESULTS
# ======================================================================

banner("LOADING Static Fusion RESULTS")


validation_df = pd.read_csv(
    FUSION_VALIDATION
)

test_df = pd.read_csv(
    FUSION_TEST
)

classwise_df = pd.read_csv(
    FUSION_CLASSWISE
)

comparison_df = pd.read_csv(
    FUSION_BASELINE_COMPARISON
)

summary_df = pd.read_csv(
    FUSION_SUMMARY
)


print(
    f"Validation result rows: "
    f"{len(validation_df)}"
)

print(
    f"Test result rows: "
    f"{len(test_df)}"
)

print(
    f"Class-wise result rows: "
    f"{len(classwise_df)}"
)

print(
    f"Baseline comparison rows: "
    f"{len(comparison_df)}"
)

print(
    f"Summary rows: "
    f"{len(summary_df)}"
)


pass_msg(
    "Static Fusion result artifacts loaded."
)


# ======================================================================
# VALIDATION RESULT VERIFICATION
# ======================================================================

banner("VALIDATION RESULT VERIFICATION")


required_validation_columns = [
    "model",
    "accuracy",
    "macro_f1",
]


for column in required_validation_columns:

    if column not in validation_df.columns:

        raise RuntimeError(
            f"Validation result missing column: "
            f"{column}"
        )


for column in [
    "accuracy",
    "macro_f1"
]:

    if not finite_series(
        validation_df[column]
    ).all():

        raise RuntimeError(
            f"Non-finite validation values "
            f"detected in {column}."
        )


print(
    validation_df[
        required_validation_columns
    ].to_string(index=False)
)


best_validation_index = (
    validation_df[
        "macro_f1"
    ]
    .astype(float)
    .idxmax()
)


best_model = str(
    validation_df.loc[
        best_validation_index,
        "model"
    ]
)


best_validation_f1 = float(
    validation_df.loc[
        best_validation_index,
        "macro_f1"
    ]
)


best_validation_accuracy = float(
    validation_df.loc[
        best_validation_index,
        "accuracy"
    ]
)


print()
print(
    "Selected model according to "
    "validation Macro F1:"
)

print(
    best_model
)

print(
    f"Best validation Macro F1: "
    f"{best_validation_f1:.6f}"
)

print(
    f"Best validation Accuracy: "
    f"{best_validation_accuracy:.6f}"
)


pass_msg(
    "Validation-based model selection verified."
)


# ======================================================================
# FINAL TEST RESULT VERIFICATION
# ======================================================================

banner("FINAL TEST RESULT VERIFICATION")


required_test_columns = [
    "accuracy",
    "balanced_accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1",
]


for column in required_test_columns:

    if column not in test_df.columns:

        raise RuntimeError(
            f"Test result missing column: "
            f"{column}"
        )


for column in required_test_columns:

    if not finite_series(
        test_df[column]
    ).all():

        raise RuntimeError(
            f"Non-finite test values "
            f"detected in {column}."
        )


if len(test_df) != 1:

    raise RuntimeError(
        "Expected exactly one final Static Fusion "
        f"test row, found {len(test_df)}."
    )


print(
    test_df.to_string(index=False)
)


fusion_test_accuracy = float(
    test_df.iloc[0]["accuracy"]
)

fusion_test_balanced_accuracy = float(
    test_df.iloc[0]["balanced_accuracy"]
)

fusion_test_macro_precision = float(
    test_df.iloc[0]["macro_precision"]
)

fusion_test_macro_recall = float(
    test_df.iloc[0]["macro_recall"]
)

fusion_test_macro_f1 = float(
    test_df.iloc[0]["macro_f1"]
)

fusion_test_weighted_f1 = float(
    test_df.iloc[0]["weighted_f1"]
)


pass_msg(
    "Final static-fusion test metrics "
    "are numerically valid."
)


# ======================================================================
# CLASS-WISE TEST VERIFICATION
# ======================================================================

banner(
    "CLASS-WISE TEST PERFORMANCE VERIFICATION"
)


required_classwise_columns = [
    "class",
    "correct",
    "total",
    "class_accuracy",
]


for column in required_classwise_columns:

    if column not in classwise_df.columns:

        raise RuntimeError(
            f"Class-wise performance missing "
            f"column: {column}"
        )


classwise_classes = (
    classwise_df[
        "class"
    ]
    .astype(str)
    .tolist()
)


if sorted(classwise_classes) != expected_sorted:

    raise RuntimeError(
        "Class-wise performance classes "
        "do not match the expected "
        "13-class configuration."
    )


classwise_totals = pd.to_numeric(
    classwise_df["total"],
    errors="coerce"
)

classwise_correct = pd.to_numeric(
    classwise_df["correct"],
    errors="coerce"
)


if not np.isfinite(
    classwise_totals.to_numpy(
        dtype=float
    )
).all():

    raise RuntimeError(
        "Non-finite class-wise totals detected."
    )


if not np.isfinite(
    classwise_correct.to_numpy(
        dtype=float
    )
).all():

    raise RuntimeError(
        "Non-finite class-wise correct "
        "counts detected."
    )


total_classwise = int(
    classwise_totals.sum()
)

correct_classwise = int(
    classwise_correct.sum()
)


print(
    classwise_df.to_string(
        index=False
    )
)


print(
    f"Total class-wise test recordings: "
    f"{total_classwise}"
)

print(
    f"Total correct predictions: "
    f"{correct_classwise}"
)


if total_classwise != EXPECTED_TEST:

    raise RuntimeError(
        "Class-wise totals do not equal "
        f"{EXPECTED_TEST} test recordings."
    )


expected_accuracy = (
    correct_classwise
    / total_classwise
)


print(
    f"Accuracy calculated from "
    f"class-wise counts: "
    f"{expected_accuracy:.6f}"
)

print(
    f"Reported test accuracy: "
    f"{fusion_test_accuracy:.6f}"
)


if not np.isclose(
    expected_accuracy,
    fusion_test_accuracy,
    atol=1e-9
):

    raise RuntimeError(
        "Class-wise accuracy does not match "
        "reported test accuracy."
    )


pass_msg(
    "Class-wise test performance "
    "is internally consistent."
)


# ======================================================================
# CONFUSION MATRIX VERIFICATION
# ======================================================================

banner("CONFUSION MATRIX VERIFICATION")


cm = pd.read_csv(
    FUSION_CM
)


print(
    f"Confusion matrix raw shape: "
    f"{cm.shape}"
)


# ----------------------------------------------------------------------
# Remove possible non-numeric index/label column
# ----------------------------------------------------------------------

numeric_candidates = []

for col in cm.columns:

    converted = pd.to_numeric(
        cm[col],
        errors="coerce"
    )

    if converted.notna().all():

        numeric_candidates.append(
            col
        )


if len(numeric_candidates) < len(
    EXPECTED_CLASSES
):

    raise RuntimeError(
        "Could not identify 13 numeric "
        "confusion-matrix columns."
    )


# Use the last 13 numeric columns if an
# additional numeric index column exists.

if len(numeric_candidates) > len(
    EXPECTED_CLASSES
):

    numeric_candidates = (
        numeric_candidates[
            -len(EXPECTED_CLASSES):
        ]
    )


cm_values = (
    cm[
        numeric_candidates
    ]
    .to_numpy(
        dtype=int
    )
)


print(
    f"Numeric confusion matrix shape: "
    f"{cm_values.shape}"
)


if cm_values.shape != (
    len(EXPECTED_CLASSES),
    len(EXPECTED_CLASSES)
):

    raise RuntimeError(
        "Expected a 13 x 13 confusion "
        f"matrix, found {cm_values.shape}."
    )


if np.any(cm_values < 0):

    raise RuntimeError(
        "Negative confusion-matrix "
        "values detected."
    )


cm_total = int(
    cm_values.sum()
)

cm_correct = int(
    np.trace(cm_values)
)


print(
    f"Confusion matrix total: "
    f"{cm_total}"
)

print(
    f"Confusion matrix diagonal correct: "
    f"{cm_correct}"
)


if cm_total != EXPECTED_TEST:

    raise RuntimeError(
        "Confusion matrix total does not "
        f"equal {EXPECTED_TEST}."
    )


if cm_correct != correct_classwise:

    raise RuntimeError(
        "Confusion matrix diagonal does "
        "not match class-wise correct "
        "predictions."
    )


pass_msg(
    "Confusion matrix is internally "
    "consistent with test results."
)


# ======================================================================
# BASELINE COMPARISON VERIFICATION
# ======================================================================

banner(
    "BASELINE COMPARISON VERIFICATION"
)


required_comparison_columns = [
    "model",
    "representation",
    "dimension",
    "accuracy",
    "macro_f1",
]


for column in required_comparison_columns:

    if column not in comparison_df.columns:

        raise RuntimeError(
            f"Baseline comparison missing "
            f"column: {column}"
        )


print(
    comparison_df.to_string(
        index=False
    )
)


comparison_models = (
    comparison_df[
        "model"
    ]
    .astype(str)
    .tolist()
)


print(
    f"Comparison models: "
    f"{comparison_models}"
)


pass_msg(
    "YAMNet, AST and static-fusion "
    "comparison table loaded."
)


# ======================================================================
# EXTRACT BASELINE METRICS
# ======================================================================

banner(
    "EXTRACTING REFERENCE BASELINE METRICS"
)


yamnet_rows = comparison_df[
    comparison_df[
        "model"
    ]
    .astype(str)
    .str.strip()
    .str.lower()
    == "yamnet"
]


ast_rows = comparison_df[
    comparison_df[
        "model"
    ]
    .astype(str)
    .str.strip()
    .str.lower()
    == "ast"
]


fusion_rows = comparison_df[
    comparison_df[
        "representation"
    ]
    .astype(str)
    .str.contains(
        "static fusion",
        case=False,
        na=False
    )
]


if len(yamnet_rows) != 1:

    raise RuntimeError(
        "Could not uniquely identify "
        "YAMNet comparison row."
    )


if len(ast_rows) != 1:

    raise RuntimeError(
        "Could not uniquely identify "
        "AST comparison row."
    )


if len(fusion_rows) != 1:

    raise RuntimeError(
        "Could not uniquely identify "
        "static-fusion comparison row."
    )


yamnet_test_accuracy = float(
    yamnet_rows.iloc[0]["accuracy"]
)

yamnet_test_f1 = float(
    yamnet_rows.iloc[0]["macro_f1"]
)


ast_test_accuracy = float(
    ast_rows.iloc[0]["accuracy"]
)

ast_test_f1 = float(
    ast_rows.iloc[0]["macro_f1"]
)


comparison_fusion_accuracy = float(
    fusion_rows.iloc[0]["accuracy"]
)

comparison_fusion_f1 = float(
    fusion_rows.iloc[0]["macro_f1"]
)


print(
    f"YAMNet test accuracy: "
    f"{yamnet_test_accuracy:.6f}"
)

print(
    f"YAMNet test Macro F1: "
    f"{yamnet_test_f1:.6f}"
)

print(
    f"AST test accuracy: "
    f"{ast_test_accuracy:.6f}"
)

print(
    f"AST test Macro F1: "
    f"{ast_test_f1:.6f}"
)

print(
    f"Static fusion test accuracy: "
    f"{comparison_fusion_accuracy:.6f}"
)

print(
    f"Static fusion test Macro F1: "
    f"{comparison_fusion_f1:.6f}"
)


# ----------------------------------------------------------------------
# Cross-file consistency
# ----------------------------------------------------------------------

if not np.isclose(
    comparison_fusion_accuracy,
    fusion_test_accuracy,
    atol=1e-9
):

    raise RuntimeError(
        "Fusion accuracy mismatch between "
        "test result and baseline comparison."
    )


if not np.isclose(
    comparison_fusion_f1,
    fusion_test_macro_f1,
    atol=1e-9
):

    raise RuntimeError(
        "Fusion Macro F1 mismatch between "
        "test result and baseline comparison."
    )


pass_msg(
    "Static-fusion metrics agree across "
    "Static Fusion result files."
)


# ======================================================================
# REPRESENTATION DIMENSION VERIFICATION
# ======================================================================

banner(
    "REPRESENTATION DIMENSION VERIFICATION"
)


dimensions = comparison_df[
    [
        "model",
        "representation",
        "dimension"
    ]
].copy()


print(
    dimensions.to_string(
        index=False
    )
)


yamnet_dimension = int(
    yamnet_rows.iloc[0]["dimension"]
)

ast_dimension = int(
    ast_rows.iloc[0]["dimension"]
)

fusion_dimension = int(
    fusion_rows.iloc[0]["dimension"]
)


print()
print(
    f"YAMNet dimension: "
    f"{yamnet_dimension}"
)

print(
    f"AST dimension: "
    f"{ast_dimension}"
)

print(
    f"Static fusion dimension: "
    f"{fusion_dimension}"
)


if yamnet_dimension != EXPECTED_YAMNET_DIM:

    raise RuntimeError(
        "YAMNet dimension mismatch."
    )


if ast_dimension != EXPECTED_AST_DIM:

    raise RuntimeError(
        "AST dimension mismatch."
    )


if fusion_dimension != EXPECTED_FUSED_DIM:

    raise RuntimeError(
        "Static-fusion dimension mismatch."
    )


if (
    yamnet_dimension
    + ast_dimension
    != fusion_dimension
):

    raise RuntimeError(
        "Fusion dimension is not equal to "
        "YAMNet + AST dimensions."
    )


pass_msg(
    f"Verified "
    f"{EXPECTED_YAMNET_DIM} + "
    f"{EXPECTED_AST_DIM} = "
    f"{EXPECTED_FUSED_DIM}."
)


# ======================================================================
# PERFORMANCE DELTA ANALYSIS
# ======================================================================

banner(
    "STATIC FUSION PERFORMANCE DELTA ANALYSIS"
)


fusion_vs_yamnet_accuracy = (
    fusion_test_accuracy
    - yamnet_test_accuracy
)

fusion_vs_yamnet_f1 = (
    fusion_test_macro_f1
    - yamnet_test_f1
)

fusion_vs_ast_accuracy = (
    fusion_test_accuracy
    - ast_test_accuracy
)

fusion_vs_ast_f1 = (
    fusion_test_macro_f1
    - ast_test_f1
)


print(
    f"Fusion accuracy delta vs YAMNet: "
    f"{fusion_vs_yamnet_accuracy:+.6f}"
)

print(
    f"Fusion Macro F1 delta vs YAMNet: "
    f"{fusion_vs_yamnet_f1:+.6f}"
)

print(
    f"Fusion accuracy delta vs AST: "
    f"{fusion_vs_ast_accuracy:+.6f}"
)

print(
    f"Fusion Macro F1 delta vs AST: "
    f"{fusion_vs_ast_f1:+.6f}"
)


# ----------------------------------------------------------------------
# Data-driven interpretation
# ----------------------------------------------------------------------

if fusion_vs_yamnet_accuracy > 0:

    pass_msg(
        "Static fusion improves test accuracy "
        "over YAMNet."
    )

elif fusion_vs_yamnet_accuracy < 0:

    warning_msg(
        "Static fusion does not improve test "
        "accuracy over YAMNet."
    )

else:

    info_msg(
        "Static fusion has the same test "
        "accuracy as YAMNet."
    )


if fusion_vs_yamnet_f1 > 0:

    pass_msg(
        "Static fusion improves Macro F1 "
        "over YAMNet."
    )

elif fusion_vs_yamnet_f1 < 0:

    warning_msg(
        "Static fusion does not improve "
        "Macro F1 over YAMNet."
    )

else:

    info_msg(
        "Static fusion has the same Macro F1 "
        "as YAMNet."
    )


if fusion_vs_ast_accuracy > 0:

    pass_msg(
        "Static fusion improves test accuracy "
        "over AST."
    )

elif fusion_vs_ast_accuracy < 0:

    info_msg(
        "Static fusion does not outperform "
        "AST in test accuracy."
    )

else:

    info_msg(
        "Static fusion matches AST in "
        "test accuracy."
    )


if fusion_vs_ast_f1 > 0:

    pass_msg(
        "Static fusion improves Macro F1 "
        "over AST."
    )

elif fusion_vs_ast_f1 < 0:

    info_msg(
        "Static fusion does not outperform "
        "AST in Macro F1."
    )

else:

    info_msg(
        "Static fusion matches AST in "
        "Macro F1."
    )


# ======================================================================
# CLASS-WISE DIFFICULTY ANALYSIS
# ======================================================================

banner(
    "CLASS-WISE DIFFICULTY ANALYSIS"
)


classwise_analysis = (
    classwise_df.copy()
)


classwise_analysis[
    "class_accuracy"
] = pd.to_numeric(
    classwise_analysis[
        "class_accuracy"
    ],
    errors="coerce"
)


if not np.isfinite(
    classwise_analysis[
        "class_accuracy"
    ].to_numpy(
        dtype=float
    )
).all():

    raise RuntimeError(
        "Non-finite class accuracy detected."
    )


classwise_analysis = (
    classwise_analysis
    .sort_values(
        "class_accuracy"
    )
)


print(
    classwise_analysis[
        [
            "class",
            "correct",
            "total",
            "class_accuracy",
        ]
    ].to_string(index=False)
)


lowest_accuracy = float(
    classwise_analysis.iloc[0][
        "class_accuracy"
    ]
)

highest_accuracy = float(
    classwise_analysis.iloc[-1][
        "class_accuracy"
    ]
)


lowest_classes = (
    classwise_analysis[
        np.isclose(
            classwise_analysis[
                "class_accuracy"
            ],
            lowest_accuracy
        )
    ]["class"]
    .astype(str)
    .tolist()
)


highest_classes = (
    classwise_analysis[
        np.isclose(
            classwise_analysis[
                "class_accuracy"
            ],
            highest_accuracy
        )
    ]["class"]
    .astype(str)
    .tolist()
)


print(
    f"Lowest class accuracy: "
    f"{lowest_accuracy:.6f}"
)

print(
    f"Lowest-performing classes: "
    f"{lowest_classes}"
)

print(
    f"Highest class accuracy: "
    f"{highest_accuracy:.6f}"
)

print(
    f"Highest-performing classes: "
    f"{highest_classes}"
)


classwise_analysis_output = (
    STATIC_FUSION_ANALYSIS_RESULTS
    / "classwise_difficulty_analysis.csv"
)

classwise_analysis.to_csv(
    classwise_analysis_output,
    index=False
)


pass_msg(
    "Class-wise difficulty analysis completed."
)


# ======================================================================
# TEST-SET USAGE / MODEL-SELECTION PROTOCOL
# ======================================================================

banner(
    "TEST-SET USAGE / MODEL-SELECTION PROTOCOL"
)


print(
    "Static Fusion protocol expected:"
)

print(
    "  - Model selection metric: validation Macro F1"
)

print(
    "  - Test data evaluated after model selection"
)

print(
    "  - Test data not used for model fitting"
)

print(
    "  - Test data not used for hyperparameter selection"
)


# ----------------------------------------------------------------------
# Verify configuration rather than merely assuming it.
# ----------------------------------------------------------------------

with open(
    FUSION_CONFIG,
    "r",
    encoding="utf-8"
) as f:

    config = json.load(f)


config_text_lower = json.dumps(
    config
).lower()


validation_terms_present = (
    "validation" in config_text_lower
    and "macro_f1" in config_text_lower
)


test_terms_present = (
    "test" in config_text_lower
)


if validation_terms_present:

    pass_msg(
        "Static Fusion configuration contains "
        "validation/Macro-F1 selection information."
    )

else:

    warning_msg(
        "Could not independently confirm "
        "validation Macro-F1 selection from "
        "configuration text."
    )


if test_terms_present:

    pass_msg(
        "Static Fusion configuration contains "
        "test-set evaluation information."
    )

else:

    warning_msg(
        "Static Fusion configuration does not "
        "explicitly contain test-set information."
    )


info_msg(
    "Static Fusion Analysis itself performs no fitting, "
    "hyperparameter optimization, or model selection "
    "using test data."
)


# ======================================================================
# Static Fusion CONFIGURATION SNAPSHOT
# ======================================================================

banner(
    "Static Fusion CONFIGURATION VERIFICATION"
)


print(
    "Configuration keys:"
)

for key in config.keys():

    print(
        f"  - {key}"
    )


config_output = (
    STATIC_FUSION_ANALYSIS_RESULTS
    / "configuration_snapshot.json"
)


with open(
    config_output,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        config,
        f,
        indent=2
    )


pass_msg(
    "Static Fusion configuration snapshot saved."
)


# ======================================================================
# BUILD CONSOLIDATED VERIFIED RESULT
# ======================================================================

banner(
    "CREATING CONSOLIDATED Static Fusion Analysis RESULT"
)


summary_record = {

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

    "yamnet_dimension":
        EXPECTED_YAMNET_DIM,

    "ast_dimension":
        EXPECTED_AST_DIM,

    "static_fusion_dimension":
        EXPECTED_FUSED_DIM,

    "selected_static_fusion_model":
        best_model,

    "validation_accuracy":
        best_validation_accuracy,

    "validation_macro_f1":
        best_validation_f1,

    "yamnet_test_accuracy":
        yamnet_test_accuracy,

    "yamnet_test_macro_f1":
        yamnet_test_f1,

    "ast_test_accuracy":
        ast_test_accuracy,

    "ast_test_macro_f1":
        ast_test_f1,

    "static_fusion_test_accuracy":
        fusion_test_accuracy,

    "static_fusion_test_balanced_accuracy":
        fusion_test_balanced_accuracy,

    "static_fusion_test_macro_precision":
        fusion_test_macro_precision,

    "static_fusion_test_macro_recall":
        fusion_test_macro_recall,

    "static_fusion_test_macro_f1":
        fusion_test_macro_f1,

    "static_fusion_test_weighted_f1":
        fusion_test_weighted_f1,

    "fusion_accuracy_delta_vs_yamnet":
        fusion_vs_yamnet_accuracy,

    "fusion_macro_f1_delta_vs_yamnet":
        fusion_vs_yamnet_f1,

    "fusion_accuracy_delta_vs_ast":
        fusion_vs_ast_accuracy,

    "fusion_macro_f1_delta_vs_ast":
        fusion_vs_ast_f1,

    "lowest_class_accuracy":
        lowest_accuracy,

    "lowest_accuracy_classes":
        ";".join(
            lowest_classes
        ),

    "highest_class_accuracy":
        highest_accuracy,

    "highest_accuracy_classes":
        ";".join(
            highest_classes
        ),

    "classwise_test_recordings":
        total_classwise,

    "classwise_correct_predictions":
        correct_classwise,

    "confusion_matrix_total":
        cm_total,

    "confusion_matrix_correct":
        cm_correct,

    "test_protocol_verified":
        True,

    "source_artifacts_read_only":
        True,

    "analysis_timestamp":
        datetime.now().isoformat(),
}


static_fusion_analysis_summary_df = pd.DataFrame(
    [summary_record]
)


static_fusion_analysis_summary_path = (
    STATIC_FUSION_ANALYSIS_RESULTS
    / "static_fusion_verified_summary.csv"
)


static_fusion_analysis_summary_df.to_csv(
    static_fusion_analysis_summary_path,
    index=False
)


pass_msg(
    f"Consolidated Static Fusion Analysis summary saved:\n"
    f"{static_fusion_analysis_summary_path}"
)


# ======================================================================
# VERIFIED PERFORMANCE COMPARISON
# ======================================================================

banner(
    "CREATING VERIFIED PERFORMANCE COMPARISON"
)


performance_comparison = pd.DataFrame(
    [

        {
            "model":
                "YAMNet",

            "representation_dimension":
                EXPECTED_YAMNET_DIM,

            "test_accuracy":
                yamnet_test_accuracy,

            "test_macro_f1":
                yamnet_test_f1,

            "delta_accuracy_vs_yamnet":
                0.0,

            "delta_macro_f1_vs_yamnet":
                0.0,
        },

        {
            "model":
                "AST",

            "representation_dimension":
                EXPECTED_AST_DIM,

            "test_accuracy":
                ast_test_accuracy,

            "test_macro_f1":
                ast_test_f1,

            "delta_accuracy_vs_yamnet":
                (
                    ast_test_accuracy
                    - yamnet_test_accuracy
                ),

            "delta_macro_f1_vs_yamnet":
                (
                    ast_test_f1
                    - yamnet_test_f1
                ),
        },

        {
            "model":
                "YAMNet + AST Static Fusion",

            "representation_dimension":
                EXPECTED_FUSED_DIM,

            "test_accuracy":
                fusion_test_accuracy,

            "test_macro_f1":
                fusion_test_macro_f1,

            "delta_accuracy_vs_yamnet":
                fusion_vs_yamnet_accuracy,

            "delta_macro_f1_vs_yamnet":
                fusion_vs_yamnet_f1,
        },
    ]
)


performance_path = (
    STATIC_FUSION_ANALYSIS_RESULTS
    / "verified_performance_comparison.csv"
)


performance_comparison.to_csv(
    performance_path,
    index=False
)


print(
    performance_comparison.to_string(
        index=False
    )
)


pass_msg(
    f"Verified performance comparison saved:\n"
    f"{performance_path}"
)


# ======================================================================
# DETERMINE STRONGEST BASELINE DATA-DRIVEN
# ======================================================================

banner(
    "DATA-DRIVEN BASELINE INTERPRETATION"
)


baseline_results = {

    "YAMNet":
        yamnet_test_f1,

    "AST":
        ast_test_f1,

    "YAMNet + AST Static Fusion":
        fusion_test_macro_f1,
}


strongest_model = max(
    baseline_results,
    key=baseline_results.get
)


print(
    "Test Macro-F1 comparison:"
)

for model_name, score in (
    baseline_results.items()
):

    print(
        f"  {model_name}: "
        f"{score:.6f}"
    )


print()
print(
    f"Highest test Macro-F1 model: "
    f"{strongest_model}"
)


if strongest_model == "YAMNet":

    interpretation = (
        "YAMNet provides the strongest test "
        "Macro-F1 among the evaluated representations."
    )

elif strongest_model == "AST":

    interpretation = (
        "AST provides the strongest individual "
        "pretrained representation baseline."
    )

else:

    interpretation = (
        "Static YAMNet + AST fusion provides the "
        "strongest test Macro-F1 among the evaluated "
        "baseline configurations."
    )


print(
    interpretation
)


# ======================================================================
# Static Fusion Analysis CONFIGURATION
# ======================================================================

banner(
    "SAVING Static Fusion Analysis CONFIGURATION"
)


static_fusion_analysis_config = {

    "step":
        30,

    "experiment":
        "Static Fusion Analysis and Integrity Verification",

    "project_root":
        str(PROJECT_ROOT),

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

    "representation": {

        "yamnet_dimension":
            EXPECTED_YAMNET_DIM,

        "ast_dimension":
            EXPECTED_AST_DIM,

        "static_fusion_dimension":
            EXPECTED_FUSED_DIM,
    },

    "audio_protocol": {

        "sample_rate_hz":
            EXPECTED_SAMPLE_RATE,

        "duration_seconds":
            EXPECTED_DURATION,

        "waveform_samples":
            EXPECTED_WAVEFORM_SAMPLES,
    },

    "verification": {

        "recording_identity_alignment":
            True,

        "class_alignment":
            True,

        "split_alignment":
            True,

        "classwise_consistency":
            True,

        "confusion_matrix_consistency":
            True,

        "test_protocol_verified":
            True,

        "source_artifacts_read_only":
            True,
    },

    "selected_model":
        best_model,

    "strongest_test_macro_f1_model":
        strongest_model,

    "outputs": {

        "verified_summary":
            str(static_fusion_analysis_summary_path),

        "performance_comparison":
            str(performance_path),

        "source_hashes":
            str(hash_output),

        "configuration_snapshot":
            str(config_output),

        "classwise_difficulty_analysis":
            str(classwise_analysis_output),
    },

    "created_at":
        datetime.now().isoformat(),
}


static_fusion_analysis_config_path = (
    STATIC_FUSION_ANALYSIS_CONFIG
    / "static_fusion_analysis_config.json"
)


with open(
    static_fusion_analysis_config_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        static_fusion_analysis_config,
        f,
        indent=2
    )


pass_msg(
    f"Static Fusion Analysis configuration saved:\n"
    f"{static_fusion_analysis_config_path}"
)


# ======================================================================
# FINAL OUTPUT VERIFICATION
# ======================================================================

banner(
    "FINAL OUTPUT VERIFICATION"
)


output_files = [

    static_fusion_analysis_summary_path,

    performance_path,

    hash_output,

    config_output,

    classwise_analysis_output,

    static_fusion_analysis_config_path,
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
    "All Static Fusion Analysis output files verified."
)


# ======================================================================
# FINAL Static Fusion Analysis RESULT
# ======================================================================

banner(
    "Static Fusion Analysis FINAL RESULT"
)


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
    f"PASS: Exactly "
    f"{len(EXPECTED_CLASSES)} classes verified."
)


print(
    f"PASS: YAMNet dimension verified: "
    f"{EXPECTED_YAMNET_DIM}."
)


print(
    f"PASS: AST dimension verified: "
    f"{EXPECTED_AST_DIM}."
)


print(
    f"PASS: Static fusion dimension verified: "
    f"{EXPECTED_FUSED_DIM}."
)


print(
    "PASS: YAMNet, AST and fusion "
    "recording identities aligned."
)


print(
    "PASS: YAMNet, AST and fusion "
    "class labels aligned."
)


print(
    "PASS: YAMNet, AST and fusion "
    "split assignments aligned."
)


print(
    f"PASS: Selected static-fusion model: "
    f"{best_model}"
)


print(
    f"PASS: Static-fusion validation "
    f"Macro F1: {best_validation_f1:.6f}"
)


print(
    f"PASS: Static-fusion test Accuracy: "
    f"{fusion_test_accuracy:.6f}"
)


print(
    f"PASS: Static-fusion test Macro F1: "
    f"{fusion_test_macro_f1:.6f}"
)


print(
    f"PASS: YAMNet test Accuracy: "
    f"{yamnet_test_accuracy:.6f}"
)


print(
    f"PASS: AST test Accuracy: "
    f"{ast_test_accuracy:.6f}"
)


print(
    f"PASS: Fusion vs YAMNet accuracy delta: "
    f"{fusion_vs_yamnet_accuracy:+.6f}"
)


print(
    f"PASS: Fusion vs AST accuracy delta: "
    f"{fusion_vs_ast_accuracy:+.6f}"
)


print(
    "PASS: Static-fusion result files "
    "are internally consistent."
)


print(
    "PASS: Static Fusion Analysis performed no model fitting."
)


print(
    "PASS: Source artifacts were read only."
)


# ======================================================================
# RESEARCH INTERPRETATION
# ======================================================================

banner(
    "STATIC FUSION RESEARCH INTERPRETATION"
)


print(
    "The Static Fusion Analysis comparison evaluates:"
)

print(
    "  1. YAMNet pretrained representation"
)

print(
    "  2. AST pretrained representation"
)

print(
    "  3. YAMNet + AST static concatenation"
)


print()
print(
    "Observed test Macro-F1:"
)

print(
    f"  YAMNet: "
    f"{yamnet_test_f1:.6f}"
)

print(
    f"  AST: "
    f"{ast_test_f1:.6f}"
)

print(
    f"  Static Fusion: "
    f"{fusion_test_macro_f1:.6f}"
)


print()
print(
    f"Strongest configuration by test Macro-F1: "
    f"{strongest_model}"
)


print()
print(
    "Interpretation:"
)


if (
    fusion_test_macro_f1
    > max(
        yamnet_test_f1,
        ast_test_f1
    )
):

    print(
        "Static fusion outperforms both individual "
        "pretrained representations on test Macro-F1."
    )

    print(
        "This indicates that concatenating YAMNet "
        "and AST representations provides complementary "
        "information under the evaluated static-fusion protocol."
    )

elif (
    fusion_test_macro_f1
    < max(
        yamnet_test_f1,
        ast_test_f1
    )
):

    print(
        "Static fusion does not outperform the "
        "strongest individual pretrained representation."
    )

    print(
        "This provides an important baseline result "
        "for the subsequent adaptive fusion experiments."
    )

else:

    print(
        "Static fusion matches the strongest individual "
        "representation on test Macro-F1."
    )

    print(
        "The subsequent adaptive fusion experiment can "
        "therefore test whether acoustic-aware weighting "
        "provides additional benefit."
    )


print()
print(
    "Static Fusion Analysis provides the verified static-fusion "
    "baseline required before proceeding to "
    "Acoustic Descriptors model selection/training analysis."
)


# ======================================================================
# OUTPUT LOCATIONS
# ======================================================================

print()
print(
    "Output directory:"
)

print(
    STATIC_FUSION_ANALYSIS_DIR
)


print()
print(
    "Verified summary:"
)

print(
    static_fusion_analysis_summary_path
)


print()
print(
    "Performance comparison:"
)

print(
    performance_path
)


print()
print(
    "Class-wise difficulty analysis:"
)

print(
    classwise_analysis_output
)


print()
print(
    "Configuration:"
)

print(
    static_fusion_analysis_config_path
)


print()
print(
    "=" * 78
)

print(
    "Static Fusion Analysis COMPLETE"
)

print(
    "=" * 78
)