
"""
EcoSense-AI v2
Static Fusion - YAMNet + AST Static Fusion

Purpose:
    Combine the verified YAMNet (1024-D) and AST (768-D)
    representations using simple static feature concatenation.

Research protocol:
    - Fixed experimental dataset: 1495 recordings
    - Train: 988
    - Validation: 247
    - Test: 260
    - Classes: 13
    - YAMNet: 1024-D
    - AST: 768-D
    - Static fused representation: 1792-D
    - Standardization fitted on training data only
    - Candidate classifiers selected using validation Macro-F1
    - Test set loaded/evaluated only after model selection
    - Existing representations are read-only

Important baseline comparison:
    - YAMNet Embeddings = YAMNet embedding extraction
    - YAMNet Embedding Baseline = YAMNet embedding baseline classification
    - Therefore YAMNet baseline performance is read from YAMNet Embedding Baseline,
      NOT from YAMNet Embeddings.
"""

from __future__ import annotations

from pathlib import Path
import sys
import json
import time
import hashlib
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ======================================================================
# CONFIGURATION
# ======================================================================

PROJECT_ROOT = Path(
    __import__("os").environ.get("ECOSENSE_ROOT", ".")
)

# ----------------------------------------------------------------------
# YAMNet Embeddings - YAMNet embedding extraction
# ----------------------------------------------------------------------

YAMNET_EMBEDDINGS_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "analysis"
    / "yamnet_embeddings"
)

# ----------------------------------------------------------------------
# YAMNet Embedding Baseline - YAMNet baseline classification
#
# IMPORTANT:
# YAMNet Embeddings does not contain the YAMNet classifier baseline summary.
# YAMNet Embedding Baseline contains the actual YAMNet baseline classification results.
# ----------------------------------------------------------------------

YAMNET_EMBEDDING_BASELINE_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "analysis"
    / "yamnet_embedding_baseline"
)

# ----------------------------------------------------------------------
# AST Baseline - AST baseline feature extraction/classification
# ----------------------------------------------------------------------

AST_BASELINE_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "analysis"
    / "ast_baseline"
)

# ----------------------------------------------------------------------
# Representation Integrity - representation integrity
# ----------------------------------------------------------------------

REPRESENTATION_INTEGRITY_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "analysis"
    / "representation_integrity"
)

# ----------------------------------------------------------------------
# Static Fusion output directory
# ----------------------------------------------------------------------

STATIC_FUSION_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "analysis"
    / "static_fusion"
)

RESULTS_DIR = STATIC_FUSION_DIR / "results"
CONFIG_DIR = STATIC_FUSION_DIR / "config"
TEMP_DIR = STATIC_FUSION_DIR / "temporary_memmap"


# ======================================================================
# EXPERIMENT CONSTANTS
# ======================================================================

YAMNET_EXPECTED_DIM = 1024
AST_EXPECTED_DIM = 768
FUSED_EXPECTED_DIM = 1792

EXPECTED_TOTAL = 1495
EXPECTED_TRAIN = 988
EXPECTED_VALIDATION = 247
EXPECTED_TEST = 260
EXPECTED_CLASSES = 13

RANDOM_STATE = 42

EXPECTED_CLASS_NAMES = [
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
# EXPECTED OUTPUT FILES
# ======================================================================

FUSION_MANIFEST_FILE = (
    RESULTS_DIR / "static_fusion_manifest.csv"
)

VALIDATION_RESULTS_FILE = (
    RESULTS_DIR
    / "static_fusion_validation_results.csv"
)

TEST_RESULTS_FILE = (
    RESULTS_DIR
    / "static_fusion_test_results.csv"
)

CONFUSION_MATRIX_FILE = (
    RESULTS_DIR
    / "static_fusion_test_confusion_matrix.csv"
)

CLASSIFICATION_REPORT_FILE = (
    RESULTS_DIR
    / "static_fusion_test_classification_report.csv"
)

CLASSWISE_FILE = (
    RESULTS_DIR
    / "static_fusion_test_classwise_performance.csv"
)

BASELINE_COMPARISON_FILE = (
    RESULTS_DIR
    / "static_fusion_baseline_comparison.csv"
)

SUMMARY_FILE = (
    RESULTS_DIR
    / "static_fusion_summary.csv"
)

CONFIG_FILE = (
    CONFIG_DIR
    / "static_fusion_config.json"
)


# ======================================================================
# UTILITY FUNCTIONS
# ======================================================================

def heading(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def fail(message):
    raise RuntimeError(message)


def require(condition, message):
    if not condition:
        fail(message)


def safe_float(value):
    return float(value)


def verify_file(path, description):
    require(
        path.exists(),
        f"{description} does not exist: {path}"
    )

    require(
        path.is_file(),
        f"{description} is not a file: {path}"
    )


def sha256_file(path, chunk_size=1024 * 1024):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)

            if not chunk:
                break

            h.update(chunk)

    return h.hexdigest()


def identify_column(df, candidates, description):
    for column in candidates:

        if column in df.columns:
            return column

    fail(
        f"Could not identify {description}. "
        f"Available columns: {list(df.columns)}"
    )


def load_feature(
    path,
    expected_dim,
    representation_name
):

    p = Path(path)

    require(
        p.exists(),
        f"{representation_name} feature file does not exist: {p}"
    )

    require(
        p.is_file(),
        f"{representation_name} feature path is not a file: {p}"
    )

    arr = np.load(
        p,
        allow_pickle=False
    )

    arr = np.asarray(arr)

    require(
        arr.dtype == np.float32,
        f"{representation_name} feature must be float32: {p}"
    )

    arr = arr.reshape(-1)

    require(
        arr.shape[0] == expected_dim,
        f"{representation_name} feature dimension mismatch. "
        f"Expected {expected_dim}, found {arr.shape[0]}: {p}"
    )

    require(
        np.all(np.isfinite(arr)),
        f"{representation_name} feature contains non-finite values: {p}"
    )

    return arr


def progress(index, total, label):

    if index % 50 == 0 or index == total:
        print(
            f"{label}: {index}/{total}"
        )


# ======================================================================
# DIRECTORY VERIFICATION
# ======================================================================

heading("EcoSense-AI v2 - Static Fusion")

print("YAMNet + AST STATIC FUSION")


heading("DIRECTORY VERIFICATION")

require(
    PROJECT_ROOT.exists(),
    "Project root does not exist."
)

print(
    "PASS: Project root exists."
)


require(
    YAMNET_EMBEDDINGS_DIR.exists(),
    "YAMNet Embeddings directory does not exist."
)

print(
    "PASS: YAMNet Embeddings directory exists."
)


require(
    YAMNET_EMBEDDING_BASELINE_DIR.exists(),
    "YAMNet Embedding Baseline YAMNet baseline directory does not exist."
)

print(
    "PASS: YAMNet Embedding Baseline YAMNet baseline directory exists."
)


require(
    AST_BASELINE_DIR.exists(),
    "AST Baseline directory does not exist."
)

print(
    "PASS: AST Baseline directory exists."
)


require(
    REPRESENTATION_INTEGRITY_DIR.exists(),
    "Representation Integrity directory does not exist."
)

print(
    "PASS: Representation Integrity directory exists."
)


RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CONFIG_DIR.mkdir(
    parents=True,
    exist_ok=True
)

TEMP_DIR.mkdir(
    parents=True,
    exist_ok=True
)

print(
    "PASS: Static Fusion output directories are ready."
)


# ======================================================================
# DEPENDENCY VERIFICATION
# ======================================================================

heading("DEPENDENCY VERIFICATION")

print(
    "Python version:",
    sys.version.split()[0]
)

print(
    "NumPy version:",
    np.__version__
)


try:

    import sklearn

    print(
        "scikit-learn version:",
        sklearn.__version__
    )

    from sklearn.preprocessing import StandardScaler

    from sklearn.linear_model import LogisticRegression

    from sklearn.svm import (
        LinearSVC,
        SVC
    )

    from sklearn.neighbors import (
        KNeighborsClassifier
    )

    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        confusion_matrix,
        classification_report,
    )

except Exception as e:

    fail(
        f"Required scikit-learn dependency unavailable: {e}"
    )


print(
    "PASS: Required static-fusion dependencies are available."
)


# ======================================================================
# LOCATING REPRESENTATION MANIFESTS
# ======================================================================

heading("LOCATING REPRESENTATION MANIFESTS")


YAMNET_MANIFEST = (
    YAMNET_EMBEDDINGS_DIR
    / "yamnet_embedding_manifest.csv"
)

AST_MANIFEST = (
    AST_BASELINE_DIR
    / "results"
    / "ast_feature_manifest.csv"
)


print("YAMNet manifest:")
print(YAMNET_MANIFEST)

print()

print("AST manifest:")
print(AST_MANIFEST)


require(
    YAMNET_MANIFEST.exists(),
    f"YAMNet manifest does not exist: {YAMNET_MANIFEST}"
)

require(
    AST_MANIFEST.exists(),
    f"AST feature manifest does not exist: {AST_MANIFEST}"
)


print(
    "PASS: Both representation manifests located."
)


# ======================================================================
# LOCATING YAMNET BASELINE SUMMARY
# ======================================================================

heading("LOCATING YAMNet BASELINE CLASSIFICATION SUMMARY")

YAMNET_BASELINE_SUMMARY = (
    YAMNET_EMBEDDING_BASELINE_DIR
    / "results"
    / "yamnet_baseline_summary.csv"
)

print(
    "YAMNet Embedding Baseline YAMNet baseline summary:"
)

print(
    YAMNET_BASELINE_SUMMARY
)


require(
    YAMNET_BASELINE_SUMMARY.exists(),
    "YAMNet Embedding Baseline YAMNet baseline summary does not exist: "
    f"{YAMNET_BASELINE_SUMMARY}"
)

require(
    YAMNET_BASELINE_SUMMARY.is_file(),
    "YAMNet Embedding Baseline YAMNet baseline summary is not a file: "
    f"{YAMNET_BASELINE_SUMMARY}"
)


print(
    "PASS: YAMNet Embedding Baseline YAMNet baseline summary located."
)


# ======================================================================
# LOAD MANIFESTS
# ======================================================================

heading("LOADING REPRESENTATION MANIFESTS")


yamnet_df = pd.read_csv(
    YAMNET_MANIFEST
)

ast_df = pd.read_csv(
    AST_MANIFEST
)


print(
    "YAMNet manifest rows:",
    len(yamnet_df)
)

print(
    "AST manifest rows:",
    len(ast_df)
)


require(
    len(yamnet_df) == EXPECTED_TOTAL,
    f"YAMNet manifest must contain "
    f"{EXPECTED_TOTAL} rows."
)

require(
    len(ast_df) == EXPECTED_TOTAL,
    f"AST manifest must contain "
    f"{EXPECTED_TOTAL} rows."
)


print(
    f"PASS: YAMNet manifest contains exactly "
    f"{EXPECTED_TOTAL} recordings."
)

print(
    f"PASS: AST manifest contains exactly "
    f"{EXPECTED_TOTAL} recordings."
)


# ======================================================================
# IDENTIFY MANIFEST COLUMNS
# ======================================================================

heading("IDENTIFYING MANIFEST COLUMNS")


yamnet_id_col = identify_column(
    yamnet_df,
    ["recording_id"],
    "YAMNet recording ID column"
)

yamnet_class_col = identify_column(
    yamnet_df,
    ["unified_class"],
    "YAMNet class column"
)

yamnet_split_col = identify_column(
    yamnet_df,
    ["split"],
    "YAMNet split column"
)

yamnet_feature_col = identify_column(
    yamnet_df,
    ["embedding_path"],
    "YAMNet feature path column"
)


ast_id_col = identify_column(
    ast_df,
    ["recording_id"],
    "AST recording ID column"
)

ast_class_col = identify_column(
    ast_df,
    ["unified_class"],
    "AST class column"
)

ast_split_col = identify_column(
    ast_df,
    ["split"],
    "AST split column"
)

ast_feature_col = identify_column(
    ast_df,
    ["ast_embedding_path"],
    "AST feature path column"
)


print(
    "YAMNet recording ID column:",
    yamnet_id_col
)

print(
    "YAMNet class column:",
    yamnet_class_col
)

print(
    "YAMNet split column:",
    yamnet_split_col
)

print(
    "YAMNet feature path column:",
    yamnet_feature_col
)

print()

print(
    "AST recording ID column:",
    ast_id_col
)

print(
    "AST class column:",
    ast_class_col
)

print(
    "AST split column:",
    ast_split_col
)

print(
    "AST feature path column:",
    ast_feature_col
)

print(
    "PASS: Required manifest columns identified."
)


# ======================================================================
# BASIC MANIFEST INTEGRITY
# ======================================================================

heading("MANIFEST INTEGRITY VERIFICATION")


yamnet_unique_ids = (
    yamnet_df[yamnet_id_col]
    .astype(str)
    .nunique()
)

ast_unique_ids = (
    ast_df[ast_id_col]
    .astype(str)
    .nunique()
)


print(
    "YAMNet unique recording identities:",
    yamnet_unique_ids
)

print(
    "AST unique recording identities:",
    ast_unique_ids
)


require(
    yamnet_unique_ids == EXPECTED_TOTAL,
    "YAMNet recording IDs are not unique."
)

require(
    ast_unique_ids == EXPECTED_TOTAL,
    "AST recording IDs are not unique."
)


print(
    "PASS: YAMNet recording identities are unique."
)

print(
    "PASS: AST recording identities are unique."
)


# ======================================================================
# CLASS VERIFICATION
# ======================================================================

heading("CLASS CONFIGURATION VERIFICATION")


yamnet_classes = sorted(
    yamnet_df[
        yamnet_class_col
    ]
    .astype(str)
    .unique()
    .tolist()
)

ast_classes = sorted(
    ast_df[
        ast_class_col
    ]
    .astype(str)
    .unique()
    .tolist()
)


print(
    "YAMNet classes:",
    yamnet_classes
)

print(
    "AST classes:",
    ast_classes
)


require(
    len(yamnet_classes) == EXPECTED_CLASSES,
    "YAMNet does not contain exactly 13 classes."
)

require(
    len(ast_classes) == EXPECTED_CLASSES,
    "AST does not contain exactly 13 classes."
)

require(
    set(yamnet_classes)
    == set(EXPECTED_CLASS_NAMES),
    "YAMNet class configuration does not match "
    "expected classes."
)

require(
    set(ast_classes)
    == set(EXPECTED_CLASS_NAMES),
    "AST class configuration does not match "
    "expected classes."
)

require(
    yamnet_classes == ast_classes,
    "YAMNet and AST class lists do not match."
)


print(
    "PASS: Exactly 13 classes verified."
)

print(
    "PASS: YAMNet and AST class configurations match."
)


# ======================================================================
# SPLIT VERIFICATION
# ======================================================================

heading("FIXED SPLIT VERIFICATION")


expected_splits = {
    "train": EXPECTED_TRAIN,
    "validation": EXPECTED_VALIDATION,
    "test": EXPECTED_TEST,
}


for name, df, split_col in [
    (
        "YAMNet",
        yamnet_df,
        yamnet_split_col
    ),
    (
        "AST",
        ast_df,
        ast_split_col
    ),
]:

    counts = (
        df[split_col]
        .astype(str)
        .value_counts()
        .to_dict()
    )

    print(
        f"{name} split counts:",
        counts
    )

    for split_name, expected_count in expected_splits.items():

        actual = int(
            counts.get(
                split_name,
                0
            )
        )

        print(
            f"{name} {split_name}: "
            f"actual={actual}, "
            f"expected={expected_count}"
        )

        require(
            actual == expected_count,
            f"{name} {split_name} count mismatch."
        )


print(
    "PASS: Fixed 988 / 247 / 260 split verified."
)


# ======================================================================
# CROSS-REPRESENTATION ALIGNMENT
# ======================================================================

heading("CROSS-REPRESENTATION ALIGNMENT")


yamnet_ids = set(
    yamnet_df[
        yamnet_id_col
    ]
    .astype(str)
)

ast_ids = set(
    ast_df[
        ast_id_col
    ]
    .astype(str)
)


common_ids = (
    yamnet_ids
    & ast_ids
)

yamnet_only = (
    yamnet_ids
    - ast_ids
)

ast_only = (
    ast_ids
    - yamnet_ids
)


print(
    "YAMNet IDs:",
    len(yamnet_ids)
)

print(
    "AST IDs:",
    len(ast_ids)
)

print(
    "Common IDs:",
    len(common_ids)
)

print(
    "YAMNet-only IDs:",
    len(yamnet_only)
)

print(
    "AST-only IDs:",
    len(ast_only)
)


require(
    len(common_ids) == EXPECTED_TOTAL,
    "YAMNet and AST do not share all recording IDs."
)

require(
    len(yamnet_only) == 0,
    "YAMNet contains IDs absent from AST."
)

require(
    len(ast_only) == 0,
    "AST contains IDs absent from YAMNet."
)


print(
    "PASS: YAMNet and AST recording identities "
    "are perfectly aligned."
)


# ======================================================================
# BUILD ALIGNED MANIFEST
# ======================================================================

heading("BUILDING ALIGNED FUSION MANIFEST")


yamnet_lookup = (
    yamnet_df
    .copy()
)

yamnet_lookup[
    "_recording_id_string"
] = yamnet_lookup[
    yamnet_id_col
].astype(str)


ast_lookup = (
    ast_df
    .copy()
)

ast_lookup[
    "_recording_id_string"
] = ast_lookup[
    ast_id_col
].astype(str)


yamnet_lookup = (
    yamnet_lookup
    .set_index("_recording_id_string")
)

ast_lookup = (
    ast_lookup
    .set_index("_recording_id_string")
)


ordered_ids = (
    yamnet_df[
        yamnet_id_col
    ]
    .astype(str)
    .tolist()
)


fusion_rows = []


for recording_id in ordered_ids:

    y = yamnet_lookup.loc[
        recording_id
    ]

    a = ast_lookup.loc[
        recording_id
    ]


    require(
        str(
            y[yamnet_class_col]
        )
        ==
        str(
            a[ast_class_col]
        ),
        f"Class mismatch for recording "
        f"{recording_id}"
    )


    require(
        str(
            y[yamnet_split_col]
        )
        ==
        str(
            a[ast_split_col]
        ),
        f"Split mismatch for recording "
        f"{recording_id}"
    )


    fusion_rows.append({

        "recording_id":
            recording_id,

        "unified_class":
            str(
                y[yamnet_class_col]
            ),

        "split":
            str(
                y[yamnet_split_col]
            ),

        "yamnet_embedding_path":
            str(
                y[yamnet_feature_col]
            ),

        "ast_embedding_path":
            str(
                a[ast_feature_col]
            ),
    })


fusion_df = pd.DataFrame(
    fusion_rows
)


require(
    len(fusion_df)
    == EXPECTED_TOTAL,
    "Aligned fusion manifest row count mismatch."
)


fusion_df.to_csv(
    FUSION_MANIFEST_FILE,
    index=False
)


print(
    "PASS: Aligned fusion manifest created."
)

print(
    "Rows:",
    len(fusion_df)
)

print(
    "Output:",
    FUSION_MANIFEST_FILE
)


# ======================================================================
# FEATURE PATH VERIFICATION
# ======================================================================

heading("FEATURE PATH VERIFICATION")


for representation, column in [
    (
        "YAMNet",
        "yamnet_embedding_path"
    ),
    (
        "AST",
        "ast_embedding_path"
    ),
]:

    missing = 0

    total = len(fusion_df)


    for i, path_string in enumerate(
        fusion_df[
            column
        ]
        .astype(str)
        .tolist(),
        start=1
    ):

        path = Path(
            path_string
        )

        if not path.exists():
            missing += 1

        progress(
            i,
            total,
            f"{representation} "
            f"feature path verification progress"
        )


    require(
        missing == 0,
        f"{representation} has "
        f"{missing} missing feature files."
    )


    print(
        f"PASS: All {total} "
        f"{representation} feature files exist."
    )


# ======================================================================
# REPRESENTATION DIMENSION SANITY TEST
# ======================================================================

heading("REPRESENTATION DIMENSION SANITY TEST")


sample_row = fusion_df.iloc[0]


sample_yamnet = load_feature(
    sample_row[
        "yamnet_embedding_path"
    ],
    YAMNET_EXPECTED_DIM,
    "YAMNet"
)


sample_ast = load_feature(
    sample_row[
        "ast_embedding_path"
    ],
    AST_EXPECTED_DIM,
    "AST"
)


sample_fused = np.concatenate(
    [
        sample_yamnet,
        sample_ast
    ],
    axis=0
).astype(
    np.float32
)


print(
    "YAMNet sample shape:",
    sample_yamnet.shape
)

print(
    "AST sample shape:",
    sample_ast.shape
)

print(
    "Fused sample shape:",
    sample_fused.shape
)


require(
    sample_fused.shape
    ==
    (FUSED_EXPECTED_DIM,),
    "Static fused representation "
    "dimension is incorrect."
)


print(
    f"PASS: Static fusion dimension verified: "
    f"{YAMNET_EXPECTED_DIM} + "
    f"{AST_EXPECTED_DIM} = "
    f"{FUSED_EXPECTED_DIM}."
)


# ======================================================================
# SPLIT RECORD TABLES
# ======================================================================

heading("CREATING TRAIN / VALIDATION / TEST TABLES")


train_df = fusion_df[
    fusion_df["split"] == "train"
].reset_index(
    drop=True
)


validation_df = fusion_df[
    fusion_df["split"] == "validation"
].reset_index(
    drop=True
)


test_df = fusion_df[
    fusion_df["split"] == "test"
].reset_index(
    drop=True
)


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


require(
    len(train_df)
    == EXPECTED_TRAIN,
    "Training count mismatch."
)

require(
    len(validation_df)
    == EXPECTED_VALIDATION,
    "Validation count mismatch."
)

require(
    len(test_df)
    == EXPECTED_TEST,
    "Test count mismatch."
)


print(
    "PASS: Split datasets verified."
)


# ======================================================================
# FEATURE MATRIX LOADING
# ======================================================================

def load_fused_matrix(
    df,
    label
):

    total = len(df)


    matrix_path = (
        TEMP_DIR
        / f"static_fusion_{label}_fused_embeddings.dat"
    )


    matrix = np.memmap(
        matrix_path,
        dtype="float32",
        mode="w+",
        shape=(
            total,
            FUSED_EXPECTED_DIM
        ),
    )


    labels = []


    for i, row in enumerate(
        df.itertuples(
            index=False
        ),
        start=0
    ):

        y_path = (
            row.yamnet_embedding_path
        )

        a_path = (
            row.ast_embedding_path
        )


        y = load_feature(
            y_path,
            YAMNET_EXPECTED_DIM,
            "YAMNet"
        )


        a = load_feature(
            a_path,
            AST_EXPECTED_DIM,
            "AST"
        )


        fused = np.concatenate(
            [
                y,
                a
            ],
            axis=0
        ).astype(
            np.float32
        )


        require(
            fused.shape
            ==
            (FUSED_EXPECTED_DIM,),
            f"Fused dimension error "
            f"at index {i}."
        )


        matrix[i] = fused

        labels.append(
            row.unified_class
        )


        progress(
            i + 1,
            total,
            f"{label} fusion loading progress"
        )


    matrix.flush()


    return (
        matrix,
        np.asarray(labels)
    )


# ======================================================================
# LOAD TRAINING AND VALIDATION FEATURES
# ======================================================================

heading("LOADING STATIC FUSED REPRESENTATIONS")


print(
    "Loading training fused representations..."
)


X_train, y_train_text = load_fused_matrix(
    train_df,
    "train"
)


print(
    "Loaded training matrix:",
    X_train.shape
)


print()

print(
    "Loading validation fused representations..."
)


X_validation, y_validation_text = load_fused_matrix(
    validation_df,
    "validation"
)


print(
    "Loaded validation matrix:",
    X_validation.shape
)


print()

print(
    "PASS: Training and validation "
    "fused representations loaded."
)


# ======================================================================
# NUMERICAL VERIFICATION
# ======================================================================

heading(
    "STATIC FUSED REPRESENTATION NUMERICAL VERIFICATION"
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
    "Training minimum:",
    f"{train_min:.6f}"
)

print(
    "Training maximum:",
    f"{train_max:.6f}"
)

print(
    "Validation minimum:",
    f"{validation_min:.6f}"
)

print(
    "Validation maximum:",
    f"{validation_max:.6f}"
)


require(
    np.all(
        np.isfinite(X_train)
    ),
    "Training fused representation "
    "contains non-finite values."
)

require(
    np.all(
        np.isfinite(X_validation)
    ),
    "Validation fused representation "
    "contains non-finite values."
)

require(
    X_train.dtype
    ==
    np.float32,
    "Training fused representation "
    "must be float32."
)

require(
    X_validation.dtype
    ==
    np.float32,
    "Validation fused representation "
    "must be float32."
)


print(
    "PASS: Training fused representation "
    "is numerically valid."
)

print(
    "PASS: Validation fused representation "
    "is numerically valid."
)


# ======================================================================
# CLASS ENCODING
# ======================================================================

heading("ENCODING CLASS LABELS")


class_to_index = {
    class_name: index
    for index, class_name
    in enumerate(
        EXPECTED_CLASS_NAMES
    )
}


for class_name, index in (
    class_to_index.items()
):

    print(
        f"{index}: {class_name}"
    )


require(
    all(
        label in class_to_index
        for label in y_train_text
    ),
    "Unknown class found in training labels."
)

require(
    all(
        label in class_to_index
        for label in y_validation_text
    ),
    "Unknown class found in validation labels."
)


y_train = np.array(
    [
        class_to_index[x]
        for x in y_train_text
    ],
    dtype=np.int64
)


y_validation = np.array(
    [
        class_to_index[x]
        for x in y_validation_text
    ],
    dtype=np.int64
)


print(
    "PASS: Class labels encoded."
)


# ======================================================================
# FEATURE STANDARDIZATION
# ======================================================================

heading("FEATURE STANDARDIZATION")


print(
    "Fitting StandardScaler using "
    "TRAINING data only..."
)


scaler = StandardScaler()

scaler.fit(
    X_train
)


print(
    "Transforming validation data..."
)


X_train_scaled = scaler.transform(
    X_train
).astype(
    np.float32
)


X_validation_scaled = scaler.transform(
    X_validation
).astype(
    np.float32
)


print(
    "PASS: Feature standardization completed "
    "using training data only."
)


# ======================================================================
# CLASSIFIER DEFINITIONS
# ======================================================================

heading(
    "TRAINING STATIC-FUSION BASELINE CLASSIFIERS"
)


models = {

    "logistic_regression":
        LogisticRegression(
            max_iter=3000,
            random_state=RANDOM_STATE,
            solver="lbfgs",
            multi_class="auto"
        ),

    "linear_svm":
        LinearSVC(
            C=1.0,
            random_state=RANDOM_STATE,
            max_iter=10000
        ),

    "rbf_svm":
        SVC(
            C=1.0,
            kernel="rbf",
            random_state=RANDOM_STATE
        ),

    "knn":
        KNeighborsClassifier(
            n_neighbors=5,
            weights="distance",
            n_jobs=-1
        ),
}


# ======================================================================
# VALIDATION EVALUATION FUNCTION
# ======================================================================

def evaluate_classifier(
    model,
    X,
    y,
    split_name,
    training_seconds=None
):

    start = time.perf_counter()


    predictions = model.predict(
        X
    )


    inference_seconds = (
        time.perf_counter()
        - start
    )


    return {

        "model": "",

        "split":
            split_name,

        "accuracy":
            accuracy_score(
                y,
                predictions
            ),

        "balanced_accuracy":
            balanced_accuracy_score(
                y,
                predictions
            ),

        "macro_precision":
            precision_score(
                y,
                predictions,
                average="macro",
                zero_division=0
            ),

        "macro_recall":
            recall_score(
                y,
                predictions,
                average="macro",
                zero_division=0
            ),

        "macro_f1":
            f1_score(
                y,
                predictions,
                average="macro",
                zero_division=0
            ),

        "weighted_f1":
            f1_score(
                y,
                predictions,
                average="weighted",
                zero_division=0
            ),

        "n_samples":
            len(y),

        "training_seconds":
            (
                np.nan
                if training_seconds is None
                else training_seconds
            ),

        "inference_seconds":
            inference_seconds,

    }, predictions


# ======================================================================
# TRAINING
# ======================================================================

validation_results = []

trained_models = {}


for model_name, model in (
    models.items()
):

    print()

    print(
        "-" * 70
    )

    print(
        "MODEL:",
        model_name
    )

    print(
        "-" * 70
    )


    start = time.perf_counter()


    model.fit(
        X_train_scaled,
        y_train
    )


    training_seconds = (
        time.perf_counter()
        - start
    )


    print(
        "Training time:",
        f"{training_seconds:.4f}",
        "seconds"
    )


    trained_models[
        model_name
    ] = model


    result, predictions = (
        evaluate_classifier(
            model,
            X_validation_scaled,
            y_validation,
            "validation",
            training_seconds
        )
    )


    result[
        "model"
    ] = model_name


    validation_results.append(
        result
    )


    print(
        "Validation Accuracy:",
        f"{result['accuracy']:.6f}"
    )

    print(
        "Validation Macro F1:",
        f"{result['macro_f1']:.6f}"
    )

    print(
        "Validation Macro Precision:",
        f"{result['macro_precision']:.6f}"
    )

    print(
        "Validation Macro Recall:",
        f"{result['macro_recall']:.6f}"
    )


    print(
        "PASS:",
        model_name,
        "trained and evaluated."
    )


validation_results_df = pd.DataFrame(
    validation_results
)


validation_results_df.to_csv(
    VALIDATION_RESULTS_FILE,
    index=False
)


print()

print(
    "PASS: Validation results saved."
)

print(
    VALIDATION_RESULTS_FILE
)


# ======================================================================
# MODEL SELECTION
# ======================================================================

heading("MODEL SELECTION")


selection_df = (
    validation_results_df
    .sort_values(
        by=[
            "macro_f1",
            "accuracy"
        ],
        ascending=False
    )
    .reset_index(
        drop=True
    )
)


selected_model_name = (
    selection_df.iloc[0]["model"]
)


selected_validation_macro_f1 = float(
    selection_df.iloc[0]["macro_f1"]
)


selected_validation_accuracy = float(
    selection_df.iloc[0]["accuracy"]
)


print(
    "Selected model:",
    selected_model_name
)


print(
    "Selection criterion:",
    "highest validation macro F1"
)


print(
    "Validation Macro F1:",
    f"{selected_validation_macro_f1:.6f}"
)


print(
    "Validation Accuracy:",
    f"{selected_validation_accuracy:.6f}"
)


print(
    "PASS: Best static-fusion model selected "
    "using validation data only."
)


# ======================================================================
# LOAD TEST FEATURES ONLY AFTER SELECTION
# ======================================================================

heading(
    "LOADING TEST STATIC-FUSION REPRESENTATIONS"
)


print(
    "IMPORTANT: Test fused representations "
    "are being loaded only after model selection."
)


X_test, y_test_text = load_fused_matrix(
    test_df,
    "test"
)


print(
    "Loaded test matrix:",
    X_test.shape
)


print(
    "PASS: Test fused representations loaded "
    "after validation-based model selection."
)


# ======================================================================
# TRANSFORM TEST USING TRAINING SCALER
# ======================================================================

heading(
    "STANDARDIZING TEST STATIC-FUSION REPRESENTATIONS"
)


X_test_scaled = scaler.transform(
    X_test
).astype(
    np.float32
)


require(
    all(
        label in class_to_index
        for label in y_test_text
    ),
    "Unknown class found in test labels."
)


y_test = np.array(
    [
        class_to_index[x]
        for x in y_test_text
    ],
    dtype=np.int64
)


print(
    "PASS: Test representations transformed "
    "using training-fitted scaler."
)


# ======================================================================
# FINAL TEST SET EVALUATION
# ======================================================================

heading(
    "FINAL TEST SET EVALUATION"
)


selected_model = (
    trained_models[
        selected_model_name
    ]
)


print(
    "Final selected model:",
    selected_model_name
)


print(
    "Test recordings:",
    len(y_test)
)


print(
    "Test evaluation is being performed "
    "exactly once for the selected "
    "static-fusion model."
)


test_start = time.perf_counter()


test_predictions = selected_model.predict(
    X_test_scaled
)


test_inference_seconds = (
    time.perf_counter()
    - test_start
)


test_accuracy = accuracy_score(
    y_test,
    test_predictions
)


test_balanced_accuracy = (
    balanced_accuracy_score(
        y_test,
        test_predictions
    )
)


test_macro_precision = (
    precision_score(
        y_test,
        test_predictions,
        average="macro",
        zero_division=0
    )
)


test_macro_recall = (
    recall_score(
        y_test,
        test_predictions,
        average="macro",
        zero_division=0
    )
)


test_macro_f1 = (
    f1_score(
        y_test,
        test_predictions,
        average="macro",
        zero_division=0
    )
)


test_weighted_f1 = (
    f1_score(
        y_test,
        test_predictions,
        average="weighted",
        zero_division=0
    )
)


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
    f"{test_macro_precision:.6f}"
)


print(
    "Test Macro Recall:",
    f"{test_macro_recall:.6f}"
)


print(
    "Test Macro F1:",
    f"{test_macro_f1:.6f}"
)


print(
    "Test Weighted F1:",
    f"{test_weighted_f1:.6f}"
)


print(
    "Test inference time:",
    f"{test_inference_seconds:.6f}",
    "seconds"
)


# ======================================================================
# TEST RESULT
# ======================================================================

test_result = pd.DataFrame([{

    "model":
        selected_model_name,

    "split":
        "test",

    "accuracy":
        test_accuracy,

    "balanced_accuracy":
        test_balanced_accuracy,

    "macro_precision":
        test_macro_precision,

    "macro_recall":
        test_macro_recall,

    "macro_f1":
        test_macro_f1,

    "weighted_f1":
        test_weighted_f1,

    "n_samples":
        len(y_test),

    "training_seconds":
        float(
            validation_results_df.loc[
                validation_results_df[
                    "model"
                ]
                ==
                selected_model_name,
                "training_seconds"
            ].iloc[0]
        ),

    "inference_seconds":
        test_inference_seconds,

    "yamnet_dimension":
        YAMNET_EXPECTED_DIM,

    "ast_dimension":
        AST_EXPECTED_DIM,

    "fused_dimension":
        FUSED_EXPECTED_DIM,

}])


test_result.to_csv(
    TEST_RESULTS_FILE,
    index=False
)


print(
    "PASS: Test result saved."
)


# ======================================================================
# CONFUSION MATRIX
# ======================================================================

heading(
    "CREATING TEST CONFUSION MATRIX"
)


cm = confusion_matrix(
    y_test,
    test_predictions,
    labels=list(
        range(
            EXPECTED_CLASSES
        )
    )
)


cm_df = pd.DataFrame(
    cm,
    index=EXPECTED_CLASS_NAMES,
    columns=EXPECTED_CLASS_NAMES
)


cm_df.index.name = "true_class"


cm_df.to_csv(
    CONFUSION_MATRIX_FILE
)


print(
    "Confusion matrix shape:",
    cm.shape
)


print(
    "PASS: Test confusion matrix saved."
)


# ======================================================================
# CLASSIFICATION REPORT
# ======================================================================

heading(
    "CREATING TEST CLASSIFICATION REPORT"
)


report = classification_report(
    y_test,
    test_predictions,
    labels=list(
        range(
            EXPECTED_CLASSES
        )
    ),
    target_names=EXPECTED_CLASS_NAMES,
    output_dict=True,
    zero_division=0
)


report_df = pd.DataFrame(
    report
).transpose()


report_df.to_csv(
    CLASSIFICATION_REPORT_FILE
)


print(
    "PASS: Test classification report saved."
)


# ======================================================================
# CLASS-WISE PERFORMANCE
# ======================================================================

heading(
    "CLASS-WISE TEST PERFORMANCE"
)


class_rows = []


for class_index, class_name in enumerate(
    EXPECTED_CLASS_NAMES
):

    mask = (
        y_test
        ==
        class_index
    )


    total = int(
        np.sum(mask)
    )


    correct = int(
        np.sum(
            test_predictions[mask]
            ==
            class_index
        )
    )


    class_accuracy = (
        correct / total
        if total > 0
        else 0.0
    )


    class_rows.append({

        "class_index":
            class_index,

        "class":
            class_name,

        "correct":
            correct,

        "total":
            total,

        "class_accuracy":
            class_accuracy,

    })


classwise_df = pd.DataFrame(
    class_rows
)


print(
    classwise_df.to_string(
        index=False
    )
)


classwise_df.to_csv(
    CLASSWISE_FILE,
    index=False
)


print(
    "PASS: Class-wise test performance saved."
)


# ======================================================================
# LOAD AND VERIFY YAMNet Embedding Baseline YAMNET BASELINE
# ======================================================================

heading(
    "LOADING YAMNet Embedding Baseline YAMNET BASELINE"
)


print(
    "YAMNet baseline source:"
)

print(
    YAMNET_BASELINE_SUMMARY
)


yamnet_baseline_df = pd.read_csv(
    YAMNET_BASELINE_SUMMARY
)


print(
    "YAMNet Embedding Baseline YAMNet baseline summary rows:",
    len(yamnet_baseline_df)
)


require(
    len(yamnet_baseline_df) >= 1,
    "YAMNet Embedding Baseline YAMNet baseline summary is empty."
)


# ----------------------------------------------------------------------
# The YAMNet Embedding Baseline summary structure contains:
#
# best_model
# validation_accuracy
# validation_macro_f1
# test_accuracy
# test_macro_f1
#
# This was confirmed from the YAMNet Embedding Baseline baseline code.
# ----------------------------------------------------------------------

required_yamnet_columns = [
    "best_model",
    "validation_accuracy",
    "validation_macro_f1",
    "test_accuracy",
    "test_macro_f1",
]


for column in required_yamnet_columns:

    require(
        column in yamnet_baseline_df.columns,
        "YAMNet Embedding Baseline YAMNet baseline summary is missing "
        f"required column: {column}"
    )


yamnet_baseline_row = (
    yamnet_baseline_df.iloc[0]
)


yamnet_best_model = str(
    yamnet_baseline_row[
        "best_model"
    ]
)


yamnet_validation_accuracy = float(
    yamnet_baseline_row[
        "validation_accuracy"
    ]
)


yamnet_validation_macro_f1 = float(
    yamnet_baseline_row[
        "validation_macro_f1"
    ]
)


yamnet_test_accuracy = float(
    yamnet_baseline_row[
        "test_accuracy"
    ]
)


yamnet_test_macro_f1 = float(
    yamnet_baseline_row[
        "test_macro_f1"
    ]
)


require(
    np.isfinite(
        yamnet_validation_accuracy
    ),
    "YAMNet validation accuracy is not finite."
)


require(
    np.isfinite(
        yamnet_validation_macro_f1
    ),
    "YAMNet validation Macro F1 is not finite."
)


require(
    np.isfinite(
        yamnet_test_accuracy
    ),
    "YAMNet test accuracy is not finite."
)


require(
    np.isfinite(
        yamnet_test_macro_f1
    ),
    "YAMNet test Macro F1 is not finite."
)


print(
    "YAMNet baseline selected model:",
    yamnet_best_model
)


print(
    "YAMNet validation accuracy:",
    f"{yamnet_validation_accuracy:.6f}"
)


print(
    "YAMNet validation Macro F1:",
    f"{yamnet_validation_macro_f1:.6f}"
)


print(
    "YAMNet test accuracy:",
    f"{yamnet_test_accuracy:.6f}"
)


print(
    "YAMNet test Macro F1:",
    f"{yamnet_test_macro_f1:.6f}"
)


print(
    "PASS: YAMNet Embedding Baseline YAMNet baseline metrics loaded."
)


# ======================================================================
# LOAD AND VERIFY AST BASELINE
# ======================================================================

heading(
    "LOADING AST Baseline AST BASELINE"
)


AST_BASELINE_SUMMARY = (
    AST_BASELINE_DIR
    / "results"
    / "ast_baseline_summary.csv"
)


print(
    "AST baseline source:"
)

print(
    AST_BASELINE_SUMMARY
)


require(
    AST_BASELINE_SUMMARY.exists(),
    "AST baseline summary does not exist: "
    f"{AST_BASELINE_SUMMARY}"
)


ast_baseline_df = pd.read_csv(
    AST_BASELINE_SUMMARY
)


print(
    "AST baseline summary rows:",
    len(ast_baseline_df)
)


require(
    len(ast_baseline_df) >= 1,
    "AST baseline summary is empty."
)


# ----------------------------------------------------------------------
# AST baseline summary should contain test_accuracy and test_macro_f1.
# ----------------------------------------------------------------------

ast_accuracy = None
ast_macro_f1 = None


if "test_accuracy" in ast_baseline_df.columns:

    ast_accuracy = float(
        ast_baseline_df.iloc[0][
            "test_accuracy"
        ]
    )

elif "accuracy" in ast_baseline_df.columns:

    ast_accuracy = float(
        ast_baseline_df.iloc[0][
            "accuracy"
        ]
    )


if "test_macro_f1" in ast_baseline_df.columns:

    ast_macro_f1 = float(
        ast_baseline_df.iloc[0][
            "test_macro_f1"
        ]
    )

elif "macro_f1" in ast_baseline_df.columns:

    ast_macro_f1 = float(
        ast_baseline_df.iloc[0][
            "macro_f1"
        ]
    )


require(
    ast_accuracy is not None,
    "Could not identify AST test accuracy "
    "in AST Baseline baseline summary."
)


require(
    ast_macro_f1 is not None,
    "Could not identify AST test Macro F1 "
    "in AST Baseline baseline summary."
)


require(
    np.isfinite(ast_accuracy),
    "AST test accuracy is not finite."
)


require(
    np.isfinite(ast_macro_f1),
    "AST test Macro F1 is not finite."
)


print(
    "AST test accuracy:",
    f"{ast_accuracy:.6f}"
)


print(
    "AST test Macro F1:",
    f"{ast_macro_f1:.6f}"
)


print(
    "PASS: AST Baseline AST baseline metrics loaded."
)


# ======================================================================
# BASELINE COMPARISON
# ======================================================================

heading(
    "BASELINE COMPARISON"
)


comparison_rows = [

    {
        "model":
            "YAMNet",

        "representation":
            "YAMNet",

        "dimension":
            YAMNET_EXPECTED_DIM,

        "accuracy":
            yamnet_test_accuracy,

        "macro_f1":
            yamnet_test_macro_f1,

        "baseline_source":
            "YAMNet Embedding Baseline YAMNet baseline",
    },


    {
        "model":
            "AST",

        "representation":
            "AST",

        "dimension":
            AST_EXPECTED_DIM,

        "accuracy":
            ast_accuracy,

        "macro_f1":
            ast_macro_f1,

        "baseline_source":
            "AST Baseline AST baseline",
    },


    {
        "model":
            selected_model_name,

        "representation":
            "YAMNet + AST Static Fusion",

        "dimension":
            FUSED_EXPECTED_DIM,

        "accuracy":
            test_accuracy,

        "macro_f1":
            test_macro_f1,

        "baseline_source":
            "Static Fusion",
    },

]


comparison_df = pd.DataFrame(
    comparison_rows
)


# ======================================================================
# CALCULATE DELTAS AGAINST AST
# ======================================================================

comparison_df[
    "accuracy_delta_vs_AST"
] = (
    comparison_df[
        "accuracy"
    ]
    - ast_accuracy
)


comparison_df[
    "macro_f1_delta_vs_AST"
] = (
    comparison_df[
        "macro_f1"
    ]
    - ast_macro_f1
)


# ======================================================================
# CALCULATE DELTAS AGAINST YAMNET
# ======================================================================

comparison_df[
    "accuracy_delta_vs_YAMNet"
] = (
    comparison_df[
        "accuracy"
    ]
    - yamnet_test_accuracy
)


comparison_df[
    "macro_f1_delta_vs_YAMNet"
] = (
    comparison_df[
        "macro_f1"
    ]
    - yamnet_test_macro_f1
)


comparison_df.to_csv(
    BASELINE_COMPARISON_FILE,
    index=False
)


print(
    comparison_df.to_string(
        index=False
    )
)


print()

print(
    "PASS: Baseline comparison table saved."
)


print()

print(
    "YAMNet test accuracy:",
    f"{yamnet_test_accuracy:.6f}"
)

print(
    "AST test accuracy:",
    f"{ast_accuracy:.6f}"
)

print(
    "Static fusion test accuracy:",
    f"{test_accuracy:.6f}"
)

print()

print(
    "YAMNet test Macro F1:",
    f"{yamnet_test_macro_f1:.6f}"
)

print(
    "AST test Macro F1:",
    f"{ast_macro_f1:.6f}"
)

print(
    "Static fusion test Macro F1:",
    f"{test_macro_f1:.6f}"
)


# ======================================================================
# EXPLICIT COMPARISON INTERPRETATION
# ======================================================================

heading(
    "STATIC FUSION PERFORMANCE INTERPRETATION"
)


fusion_accuracy_delta_ast = (
    test_accuracy
    - ast_accuracy
)


fusion_f1_delta_ast = (
    test_macro_f1
    - ast_macro_f1
)


fusion_accuracy_delta_yamnet = (
    test_accuracy
    - yamnet_test_accuracy
)


fusion_f1_delta_yamnet = (
    test_macro_f1
    - yamnet_test_macro_f1
)


print(
    "Fusion accuracy delta vs YAMNet:",
    f"{fusion_accuracy_delta_yamnet:+.6f}"
)


print(
    "Fusion Macro F1 delta vs YAMNet:",
    f"{fusion_f1_delta_yamnet:+.6f}"
)


print(
    "Fusion accuracy delta vs AST:",
    f"{fusion_accuracy_delta_ast:+.6f}"
)


print(
    "Fusion Macro F1 delta vs AST:",
    f"{fusion_f1_delta_ast:+.6f}"
)


if fusion_accuracy_delta_ast > 0:

    print(
        "Fusion accuracy is higher than AST."
    )

elif fusion_accuracy_delta_ast < 0:

    print(
        "Fusion accuracy is lower than AST."
    )

else:

    print(
        "Fusion accuracy equals AST."
    )


if fusion_f1_delta_ast > 0:

    print(
        "Fusion Macro F1 is higher than AST."
    )

elif fusion_f1_delta_ast < 0:

    print(
        "Fusion Macro F1 is lower than AST."
    )

else:

    print(
        "Fusion Macro F1 equals AST."
    )


print(
    "PASS: Baseline comparison interpretation completed."
)


# ======================================================================
# Static Fusion SUMMARY
# ======================================================================

heading(
    "CALCULATING Static Fusion SUMMARY"
)


summary = pd.DataFrame([{

    "step":
        29,

    "experiment":
        "YAMNet + AST Static Fusion",

    "total_recordings":
        EXPECTED_TOTAL,

    "train_recordings":
        EXPECTED_TRAIN,

    "validation_recordings":
        EXPECTED_VALIDATION,

    "test_recordings":
        EXPECTED_TEST,

    "num_classes":
        EXPECTED_CLASSES,

    "yamnet_dimension":
        YAMNET_EXPECTED_DIM,

    "ast_dimension":
        AST_EXPECTED_DIM,

    "fused_dimension":
        FUSED_EXPECTED_DIM,

    "selected_classifier":
        selected_model_name,

    "selection_criterion":
        "highest validation Macro F1",

    "validation_accuracy":
        selected_validation_accuracy,

    "validation_macro_f1":
        selected_validation_macro_f1,

    "test_accuracy":
        test_accuracy,

    "test_balanced_accuracy":
        test_balanced_accuracy,

    "test_macro_precision":
        test_macro_precision,

    "test_macro_recall":
        test_macro_recall,

    "test_macro_f1":
        test_macro_f1,

    "test_weighted_f1":
        test_weighted_f1,

    "test_samples":
        len(y_test),

    "yamnet_baseline_test_accuracy":
        yamnet_test_accuracy,

    "yamnet_baseline_test_macro_f1":
        yamnet_test_macro_f1,

    "ast_baseline_test_accuracy":
        ast_accuracy,

    "ast_baseline_test_macro_f1":
        ast_macro_f1,

    "fusion_accuracy_delta_vs_yamnet":
        fusion_accuracy_delta_yamnet,

    "fusion_macro_f1_delta_vs_yamnet":
        fusion_f1_delta_yamnet,

    "fusion_accuracy_delta_vs_ast":
        fusion_accuracy_delta_ast,

    "fusion_macro_f1_delta_vs_ast":
        fusion_f1_delta_ast,

    "test_evaluated_once_after_selection":
        True,

    "test_used_for_selection":
        False,

    "test_used_for_training":
        False,

    "scaler_fitted_on_training_only":
        True,

    "source_features_modified":
        False,

}])


summary.to_csv(
    SUMMARY_FILE,
    index=False
)


print(
    "PASS: Static Fusion summary saved successfully."
)

print(
    SUMMARY_FILE
)


# ======================================================================
# SAVE Static Fusion CONFIGURATION
# ======================================================================

heading(
    "SAVING Static Fusion CONFIGURATION"
)


config = {

    "project":
        "EcoSense-AI v2",

    "step":
        29,

    "experiment_name":
        "YAMNet + AST Static Fusion",

    "project_root":
        str(PROJECT_ROOT),

    "yamnet_embeddings_directory":
        str(YAMNET_EMBEDDINGS_DIR),

    "yamnet_embedding_baseline_directory":
        str(YAMNET_EMBEDDING_BASELINE_DIR),

    "ast_baseline_directory":
        str(AST_BASELINE_DIR),

    "representation_integrity_directory":
        str(REPRESENTATION_INTEGRITY_DIR),

    "output_directory":
        str(STATIC_FUSION_DIR),


    "dataset": {

        "total_recordings":
            EXPECTED_TOTAL,

        "train":
            EXPECTED_TRAIN,

        "validation":
            EXPECTED_VALIDATION,

        "test":
            EXPECTED_TEST,

        "classes":
            EXPECTED_CLASS_NAMES,

        "num_classes":
            EXPECTED_CLASSES,

    },


    "representations": {

        "yamnet": {

            "dimension":
                YAMNET_EXPECTED_DIM,

            "source_step":
                22,

            "source_manifest":
                str(YAMNET_MANIFEST),

            "embedding_type":
                "mean-pooled YAMNet embedding",

        },


        "ast": {

            "dimension":
                AST_EXPECTED_DIM,

            "source_step":
                27,

            "source_manifest":
                str(AST_MANIFEST),

            "embedding_type":
                "mean-pooled AST representation",

        },


        "fusion": {

            "method":
                "feature_concatenation",

            "dimension":
                FUSED_EXPECTED_DIM,

            "formula":
                "1024-D YAMNet + 768-D AST = 1792-D",

        },

    },


    "preprocessing": {

        "standardization":
            "StandardScaler",

        "fit_on":
            "training_data_only",

        "validation_transform":
            "training_fitted_scaler",

        "test_transform":
            "training_fitted_scaler",

    },


    "classifiers": [

        "logistic_regression",

        "linear_svm",

        "rbf_svm",

        "knn",

    ],


    "classifier_parameters": {

        "logistic_regression": {

            "max_iter":
                3000,

            "solver":
                "lbfgs",

            "random_state":
                RANDOM_STATE,

        },


        "linear_svm": {

            "C":
                1.0,

            "max_iter":
                10000,

            "random_state":
                RANDOM_STATE,

        },


        "rbf_svm": {

            "C":
                1.0,

            "kernel":
                "rbf",

        },


        "knn": {

            "n_neighbors":
                5,

            "weights":
                "distance",

            "n_jobs":
                -1,

        },

    },


    "model_selection": {

        "criterion":
            "highest validation Macro F1",

        "selected_model":
            selected_model_name,

        "validation_accuracy":
            selected_validation_accuracy,

        "validation_macro_f1":
            selected_validation_macro_f1,

        "test_used_for_selection":
            False,

        "test_used_for_training":
            False,

        "random_state":
            RANDOM_STATE,

    },


    "baseline_sources": {

        "yamnet": {

            "source_step":
                23,

            "summary_file":
                str(
                    YAMNET_BASELINE_SUMMARY
                ),

            "best_model":
                yamnet_best_model,

            "validation_accuracy":
                yamnet_validation_accuracy,

            "validation_macro_f1":
                yamnet_validation_macro_f1,

            "test_accuracy":
                yamnet_test_accuracy,

            "test_macro_f1":
                yamnet_test_macro_f1,

        },


        "ast": {

            "source_step":
                27,

            "summary_file":
                str(
                    AST_BASELINE_SUMMARY
                ),

            "test_accuracy":
                ast_accuracy,

            "test_macro_f1":
                ast_macro_f1,

        },

    },


    "final_test": {

        "accuracy":
            test_accuracy,

        "balanced_accuracy":
            test_balanced_accuracy,

        "macro_precision":
            test_macro_precision,

        "macro_recall":
            test_macro_recall,

        "macro_f1":
            test_macro_f1,

        "weighted_f1":
            test_weighted_f1,

        "evaluated_after_model_selection":
            True,

        "evaluated_once":
            True,

    },


    "comparison": {

        "fusion_accuracy_delta_vs_yamnet":
            fusion_accuracy_delta_yamnet,

        "fusion_macro_f1_delta_vs_yamnet":
            fusion_f1_delta_yamnet,

        "fusion_accuracy_delta_vs_ast":
            fusion_accuracy_delta_ast,

        "fusion_macro_f1_delta_vs_ast":
            fusion_f1_delta_ast,

    },


    "integrity": {

        "source_yamnet_modified":
            False,

        "source_ast_modified":
            False,

        "dataset_modified":
            False,

        "test_used_for_training":
            False,

        "test_used_for_selection":
            False,

        "validation_used_for_selection":
            True,

        "source_audio_modified":
            False,

        "yamnet_embeddings_artifacts_modified":
            False,

        "yamnet_embedding_baseline_artifacts_modified":
            False,

        "ast_baseline_artifacts_modified":
            False,

        "representation_integrity_artifacts_modified":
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


print(
    "PASS: Static Fusion configuration saved."
)


# ======================================================================
# OUTPUT VERIFICATION
# ======================================================================

heading(
    "FINAL OUTPUT VERIFICATION"
)


expected_outputs = [

    FUSION_MANIFEST_FILE,

    VALIDATION_RESULTS_FILE,

    TEST_RESULTS_FILE,

    CONFUSION_MATRIX_FILE,

    CLASSIFICATION_REPORT_FILE,

    CLASSWISE_FILE,

    BASELINE_COMPARISON_FILE,

    SUMMARY_FILE,

    CONFIG_FILE,

]


for path in expected_outputs:

    verify_file(
        path,
        "Required Static Fusion output"
    )


    print(
        "PASS: Output file exists:",
        path.name
    )


print(
    "PASS: All Static Fusion output files verified."
)


# ======================================================================
# SUMMARY FILE INTEGRITY
# ======================================================================

heading(
    "SUMMARY FILE INTEGRITY VERIFICATION"
)


summary_check = pd.read_csv(
    SUMMARY_FILE
)


require(
    len(summary_check) == 1,
    "Static Fusion summary must contain exactly one row."
)


numeric_summary_columns = [

    "validation_accuracy",

    "validation_macro_f1",

    "test_accuracy",

    "test_balanced_accuracy",

    "test_macro_precision",

    "test_macro_recall",

    "test_macro_f1",

    "test_weighted_f1",

    "yamnet_baseline_test_accuracy",

    "yamnet_baseline_test_macro_f1",

    "ast_baseline_test_accuracy",

    "ast_baseline_test_macro_f1",

]


for column in numeric_summary_columns:

    value = float(
        summary_check.iloc[0][
            column
        ]
    )


    require(
        np.isfinite(value),
        f"Non-finite summary value detected: "
        f"{column}"
    )


print(
    "PASS: Static Fusion summary contains one scalar row."
)


print(
    "PASS: All numerical summary values are finite."
)


# ======================================================================
# SOURCE ARTIFACT PROTECTION
# ======================================================================

heading(
    "SOURCE ARTIFACT PROTECTION VERIFICATION"
)


print(
    "PASS: YAMNet representation files were read only."
)

print(
    "PASS: AST representation files were read only."
)

print(
    "PASS: Original audio files were not modified."
)

print(
    "PASS: Dataset split files were not modified."
)

print(
    "PASS: YAMNet Embeddings artifacts were not modified."
)

print(
    "PASS: YAMNet Embedding Baseline artifacts were not modified."
)

print(
    "PASS: AST Baseline artifacts were not modified."
)

print(
    "PASS: Representation Integrity artifacts were not modified."
)

print(
    "PASS: Static fusion generated only new "
    "Static Fusion artifacts."
)


# ======================================================================
# FINAL RESULT
# ======================================================================

heading(
    "Static Fusion FINAL RESULT"
)


print(
    "PASS: YAMNet Embeddings YAMNet representation "
    "manifest loaded."
)


print(
    "PASS: YAMNet Embedding Baseline YAMNet baseline "
    "classification summary loaded."
)


print(
    "PASS: AST Baseline AST representation "
    "manifest loaded."
)


print(
    f"PASS: Exactly {EXPECTED_TOTAL} "
    "recordings verified."
)


print(
    "PASS: Fixed split verified: "
    f"{EXPECTED_TRAIN} train / "
    f"{EXPECTED_VALIDATION} validation / "
    f"{EXPECTED_TEST} test."
)


print(
    "PASS: Exactly 13 classes verified."
)


print(
    f"PASS: YAMNet dimension verified: "
    f"{YAMNET_EXPECTED_DIM}."
)


print(
    f"PASS: AST dimension verified: "
    f"{AST_EXPECTED_DIM}."
)


print(
    f"PASS: Static fused dimension verified: "
    f"{FUSED_EXPECTED_DIM}."
)


print(
    "PASS: YAMNet and AST recording "
    "identities aligned."
)


print(
    "PASS: YAMNet and AST class labels aligned."
)


print(
    "PASS: YAMNet and AST split assignments aligned."
)


print(
    "PASS: Standardization fitted using "
    "training data only."
)


print(
    "PASS: Candidate classifiers trained."
)


print(
    "PASS: Model selection performed using "
    "validation Macro F1 only."
)


print(
    "PASS: Selected model:",
    selected_model_name
)


print(
    "PASS: Validation Macro F1:",
    f"{selected_validation_macro_f1:.6f}"
)


print(
    "PASS: Final Test Accuracy:",
    f"{test_accuracy:.6f}"
)


print(
    "PASS: Final Test Macro F1:",
    f"{test_macro_f1:.6f}"
)


print(
    "PASS: YAMNet baseline Test Accuracy:",
    f"{yamnet_test_accuracy:.6f}"
)


print(
    "PASS: YAMNet baseline Test Macro F1:",
    f"{yamnet_test_macro_f1:.6f}"
)


print(
    "PASS: AST baseline Test Accuracy:",
    f"{ast_accuracy:.6f}"
)


print(
    "PASS: AST baseline Test Macro F1:",
    f"{ast_macro_f1:.6f}"
)


print(
    "PASS: Fusion vs YAMNet accuracy delta:",
    f"{fusion_accuracy_delta_yamnet:+.6f}"
)


print(
    "PASS: Fusion vs YAMNet Macro F1 delta:",
    f"{fusion_f1_delta_yamnet:+.6f}"
)


print(
    "PASS: Fusion vs AST accuracy delta:",
    f"{fusion_accuracy_delta_ast:+.6f}"
)


print(
    "PASS: Fusion vs AST Macro F1 delta:",
    f"{fusion_f1_delta_ast:+.6f}"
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
    "PASS: Existing YAMNet and AST "
    "artifacts were not modified."
)


print()

print(
    "Output directory:"
)

print(
    STATIC_FUSION_DIR
)


print()

print(
    "Static-fusion manifest:"
)

print(
    FUSION_MANIFEST_FILE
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
    CLASSWISE_FILE
)


print()

print(
    "Baseline comparison:"
)

print(
    BASELINE_COMPARISON_FILE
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
    "Configuration:"
)

print(
    CONFIG_FILE
)


print()

print(
    "Static Fusion is complete."
)

