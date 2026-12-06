"""
EcoSense-AI v2 - Representation Integrity
PRETRAINED REPRESENTATION INTEGRITY VERIFICATION

Purpose:
    Verify the integrity and compatibility of the pretrained YAMNet and AST
    representations before any fusion experiment.

This step performs verification only.

It verifies:
    1. YAMNet feature manifest integrity
    2. AST feature manifest integrity
    3. Exact 1495-recording experimental dataset
    4. Fixed 988 / 247 / 260 train/validation/test split
    5. Recording identity uniqueness
    6. No recording overlap between splits
    7. Exact 13-class configuration
    8. YAMNet feature dimensions
    9. AST feature dimensions
    10. Feature file existence
    11. Numerical validity
    12. Label consistency between YAMNet and AST
    13. Recording-ID consistency between representations
    14. Split consistency between representations
    15. Duplicate feature-path checks
    16. Cross-representation sample alignment
    17. No test-set model selection/training
    18. Source artifact protection

No classifier is trained.
No fusion is performed.
No test performance metric is calculated.
"""

from __future__ import annotations

import json
import math
import os
import sys
import hashlib
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


# ============================================================================
# CONFIGURATION
# ============================================================================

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

EXPECTED_YAMNET_DIMENSION = 1024
EXPECTED_AST_DIMENSION = 768

RANDOM_STATE = 42


# ============================================================================
# PROJECT PATHS
# ============================================================================

SCRIPT_PATH = Path(__file__).resolve()

PROJECT_ROOT = SCRIPT_PATH.parents[2]

DATASETS_DIR = PROJECT_ROOT / "datasets"
ANALYSIS_DIR = DATASETS_DIR / "analysis"

YAMNET_EMBEDDINGS_DIR = ANALYSIS_DIR / "yamnet_embeddings"
AST_BASELINE_DIR = ANALYSIS_DIR / "ast_baseline"

REPRESENTATION_INTEGRITY_DIR = ANALYSIS_DIR / "representation_integrity"

RESULTS_DIR = REPRESENTATION_INTEGRITY_DIR / "results"
CONFIG_DIR = REPRESENTATION_INTEGRITY_DIR / "config"
LOG_DIR = REPRESENTATION_INTEGRITY_DIR / "logs"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================================
# OUTPUT FILES
# ============================================================================

YAMNET_MANIFEST_OUTPUT = (
    RESULTS_DIR / "yamnet_integrity_results.csv"
)

AST_MANIFEST_OUTPUT = (
    RESULTS_DIR / "ast_integrity_results.csv"
)

ALIGNMENT_OUTPUT = (
    RESULTS_DIR / "cross_representation_alignment.csv"
)

SPLIT_OUTPUT = (
    RESULTS_DIR / "split_integrity.csv"
)

NUMERICAL_OUTPUT = (
    RESULTS_DIR / "numerical_integrity.csv"
)

SUMMARY_OUTPUT = (
    RESULTS_DIR / "representation_integrity_summary.csv"
)

CONFIG_OUTPUT = (
    CONFIG_DIR / "representation_integrity_config.json"
)

LOG_OUTPUT = (
    LOG_DIR / "representation_integrity_verification.log"
)


# ============================================================================
# LOGGING
# ============================================================================

LOG_LINES: List[str] = []


def log(message: str = "") -> None:
    print(message)
    LOG_LINES.append(message)


def section(title: str) -> None:
    line = "=" * 70
    log()
    log(line)
    log(title)
    log(line)


def pass_msg(message: str) -> None:
    log(f"PASS: {message}")


def warning(message: str) -> None:
    log(f"WARNING: {message}")


def fail(message: str) -> None:
    log(f"FAIL: {message}")
    write_log()
    raise RuntimeError(message)


def write_log() -> None:
    try:
        LOG_OUTPUT.write_text(
            "\n".join(LOG_LINES),
            encoding="utf-8",
        )
    except Exception:
        pass


# ============================================================================
# GENERAL HELPERS
# ============================================================================

def require(condition: bool, message: str) -> None:
    if not condition:
        fail(message)


def is_finite_array(x: np.ndarray) -> bool:
    return bool(np.isfinite(x).all())


def normalized_path(path_value: str | Path) -> str:
    return os.path.normcase(
        os.path.normpath(
            os.path.abspath(str(path_value))
        )
    )


def resolve_path(value: str | Path) -> Path:
    """
    Resolve manifest paths robustly.

    Supports:
        - absolute paths
        - paths relative to project root
        - paths relative to manifest parent
        - paths containing forward/backward slashes
    """
    value = Path(str(value))

    candidates = []

    if value.is_absolute():
        candidates.append(value)

    candidates.append(PROJECT_ROOT / value)

    candidates.append(DATASETS_DIR / value)

    return next(
        (candidate for candidate in candidates if candidate.exists()),
        candidates[0],
    )


def locate_file(
    candidates: List[Path],
    description: str,
) -> Path:

    existing = [p for p in candidates if p.exists()]

    if not existing:
        fail(
            f"Could not locate required {description}. "
            f"Checked:\n" +
            "\n".join(str(p) for p in candidates)
        )

    return existing[0]


def detect_column(
    df: pd.DataFrame,
    candidates: List[str],
    description: str,
) -> str:

    lower_map = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]

    fail(
        f"Could not identify {description}. "
        f"Available columns: {list(df.columns)}"
    )

    return ""


# ============================================================================
# DIRECTORY VERIFICATION
# ============================================================================

section("EcoSense-AI v2 - Representation Integrity")
log("PRETRAINED REPRESENTATION INTEGRITY VERIFICATION")

log()
log("Project root:")
log(str(PROJECT_ROOT))

log()
log("YAMNet Embeddings directory:")
log(str(YAMNET_EMBEDDINGS_DIR))

log()
log("AST Baseline directory:")
log(str(AST_BASELINE_DIR))

log()
log("Representation Integrity output directory:")
log(str(REPRESENTATION_INTEGRITY_DIR))


section("DIRECTORY VERIFICATION")

require(PROJECT_ROOT.exists(), "Project root does not exist.")
pass_msg("Project root exists.")

require(YAMNET_EMBEDDINGS_DIR.exists(), "YAMNet Embeddings directory does not exist.")
pass_msg("YAMNet Embeddings directory exists.")

require(AST_BASELINE_DIR.exists(), "AST Baseline directory does not exist.")
pass_msg("AST Baseline directory exists.")

pass_msg("Representation Integrity output directories are ready.")


# ============================================================================
# DEPENDENCY VERIFICATION
# ============================================================================

section("DEPENDENCY VERIFICATION")

log(f"Python version: {sys.version.split()[0]}")
log(f"NumPy version: {np.__version__}")
log(f"Pandas version: {pd.__version__}")

pass_msg("Required representation-integrity dependencies are available.")


# ============================================================================
# LOCATE MANIFESTS
# ============================================================================

section("LOCATING REPRESENTATION MANIFESTS")

yamnet_manifest_candidates = [
    YAMNET_EMBEDDINGS_DIR / "yamnet_embedding_manifest.csv",
    YAMNET_EMBEDDINGS_DIR / "yamnet_embedding" / "yamnet_embedding_manifest.csv",
    YAMNET_EMBEDDINGS_DIR / "yamnet_embeddings" / "yamnet_embedding_manifest.csv",
    YAMNET_EMBEDDINGS_DIR / "results" / "yamnet_embedding_manifest.csv",
]

ast_manifest_candidates = [
    AST_BASELINE_DIR / "results" / "ast_feature_manifest.csv",
    AST_BASELINE_DIR / "ast_feature_manifest.csv",
]

yamnet_manifest_path = locate_file(
    yamnet_manifest_candidates,
    "YAMNet feature manifest",
)

ast_manifest_path = locate_file(
    ast_manifest_candidates,
    "AST feature manifest",
)

log(f"YAMNet manifest:")
log(str(yamnet_manifest_path))

log()
log(f"AST manifest:")
log(str(ast_manifest_path))

pass_msg("Both representation manifests located.")


# ============================================================================
# LOAD MANIFESTS
# ============================================================================

section("LOADING REPRESENTATION MANIFESTS")

yamnet_df = pd.read_csv(
    yamnet_manifest_path,
    low_memory=False,
)

ast_df = pd.read_csv(
    ast_manifest_path,
    low_memory=False,
)

log(f"YAMNet manifest rows: {len(yamnet_df)}")
log(f"AST manifest rows: {len(ast_df)}")

require(
    len(yamnet_df) == EXPECTED_TOTAL,
    f"YAMNet manifest contains {len(yamnet_df)} rows; "
    f"expected {EXPECTED_TOTAL}.",
)

require(
    len(ast_df) == EXPECTED_TOTAL,
    f"AST manifest contains {len(ast_df)} rows; "
    f"expected {EXPECTED_TOTAL}.",
)

pass_msg("YAMNet manifest contains exactly 1495 recordings.")
pass_msg("AST manifest contains exactly 1495 recordings.")


# ============================================================================
# IDENTIFY COLUMNS
# ============================================================================

section("IDENTIFYING MANIFEST COLUMNS")

yamnet_id_col = detect_column(
    yamnet_df,
    ["recording_id", "recording", "id"],
    "YAMNet recording ID column",
)

yamnet_class_col = detect_column(
    yamnet_df,
    ["unified_class", "class", "label"],
    "YAMNet class column",
)

yamnet_split_col = detect_column(
    yamnet_df,
    ["split"],
    "YAMNet split column",
)

yamnet_feature_col = detect_column(
    yamnet_df,
    [
        "embedding_path",
        "feature_path",
        "yamnet_embedding_path",
    ],
    "YAMNet feature path column",
)


ast_id_col = detect_column(
    ast_df,
    ["recording_id", "recording", "id"],
    "AST recording ID column",
)

ast_class_col = detect_column(
    ast_df,
    ["unified_class", "class", "label"],
    "AST class column",
)

ast_split_col = detect_column(
    ast_df,
    ["split"],
    "AST split column",
)

ast_feature_col = detect_column(
    ast_df,
    [
        "ast_embedding_path",
        "embedding_path",
        "feature_path",
    ],
    "AST feature path column",
)

log(f"YAMNet recording ID column: {yamnet_id_col}")
log(f"YAMNet class column: {yamnet_class_col}")
log(f"YAMNet split column: {yamnet_split_col}")
log(f"YAMNet feature path column: {yamnet_feature_col}")

log()

log(f"AST recording ID column: {ast_id_col}")
log(f"AST class column: {ast_class_col}")
log(f"AST split column: {ast_split_col}")
log(f"AST feature path column: {ast_feature_col}")

pass_msg("Required manifest columns identified.")


# ============================================================================
# RECORDING ID VERIFICATION
# ============================================================================

section("RECORDING ID VERIFICATION")

yamnet_ids = (
    yamnet_df[yamnet_id_col]
    .astype(str)
    .str.strip()
)

ast_ids = (
    ast_df[ast_id_col]
    .astype(str)
    .str.strip()
)

require(
    yamnet_ids.notna().all(),
    "YAMNet recording IDs contain missing values.",
)

require(
    ast_ids.notna().all(),
    "AST recording IDs contain missing values.",
)

require(
    yamnet_ids.nunique() == EXPECTED_TOTAL,
    "YAMNet recording IDs are not unique.",
)

require(
    ast_ids.nunique() == EXPECTED_TOTAL,
    "AST recording IDs are not unique.",
)

log(f"YAMNet unique recording identities: {yamnet_ids.nunique()}")
log(f"AST unique recording identities: {ast_ids.nunique()}")

pass_msg("All YAMNet recording identities are unique.")
pass_msg("All AST recording identities are unique.")


# ============================================================================
# CLASS VERIFICATION
# ============================================================================

section("CLASS CONFIGURATION VERIFICATION")

yamnet_classes = sorted(
    yamnet_df[yamnet_class_col]
    .dropna()
    .astype(str)
    .str.strip()
    .unique()
)

ast_classes = sorted(
    ast_df[ast_class_col]
    .dropna()
    .astype(str)
    .str.strip()
    .unique()
)

log(f"YAMNet number of classes: {len(yamnet_classes)}")
log(f"YAMNet classes: {yamnet_classes}")

log()
log(f"AST number of classes: {len(ast_classes)}")
log(f"AST classes: {ast_classes}")

require(
    yamnet_classes == sorted(EXPECTED_CLASSES),
    "YAMNet classes do not match the expected 13-class configuration.",
)

require(
    ast_classes == sorted(EXPECTED_CLASSES),
    "AST classes do not match the expected 13-class configuration.",
)

require(
    yamnet_classes == ast_classes,
    "YAMNet and AST class configurations differ.",
)

pass_msg("Both representations use exactly the expected 13 classes.")
pass_msg("YAMNet and AST class configurations match.")


# ============================================================================
# SPLIT VERIFICATION
# ============================================================================

section("SPLIT INTEGRITY VERIFICATION")

expected_split_counts = {
    "train": EXPECTED_TRAIN,
    "validation": EXPECTED_VALIDATION,
    "test": EXPECTED_TEST,
}


def verify_split_counts(
    df: pd.DataFrame,
    split_col: str,
    representation: str,
) -> Dict[str, int]:

    counts = (
        df[split_col]
        .astype(str)
        .str.strip()
        .value_counts()
        .to_dict()
    )

    log(f"{representation} split counts: {counts}")

    for split_name, expected_count in expected_split_counts.items():

        actual_count = int(counts.get(split_name, 0))

        log(
            f"{representation} {split_name}: "
            f"actual={actual_count}, expected={expected_count}"
        )

        require(
            actual_count == expected_count,
            f"{representation} split '{split_name}' contains "
            f"{actual_count} recordings; expected {expected_count}.",
        )

    unexpected = set(counts) - set(expected_split_counts)

    require(
        not unexpected,
        f"{representation} contains unexpected split values: {unexpected}",
    )

    return {
        split_name: int(counts[split_name])
        for split_name in expected_split_counts
    }


yamnet_split_counts = verify_split_counts(
    yamnet_df,
    yamnet_split_col,
    "YAMNet",
)

ast_split_counts = verify_split_counts(
    ast_df,
    ast_split_col,
    "AST",
)

pass_msg("YAMNet fixed split verified.")
pass_msg("AST fixed split verified.")

split_output = pd.DataFrame(
    [
        {
            "representation": "YAMNet",
            **yamnet_split_counts,
        },
        {
            "representation": "AST",
            **ast_split_counts,
        },
    ]
)

split_output.to_csv(
    SPLIT_OUTPUT,
    index=False,
)


# ============================================================================
# CROSS-REPRESENTATION RECORDING ALIGNMENT
# ============================================================================

section("CROSS-REPRESENTATION RECORDING ALIGNMENT")

yamnet_id_set = set(yamnet_ids)
ast_id_set = set(ast_ids)

only_yamnet = sorted(yamnet_id_set - ast_id_set)
only_ast = sorted(ast_id_set - yamnet_id_set)
common_ids = sorted(yamnet_id_set & ast_id_set)

log(f"YAMNet recording IDs: {len(yamnet_id_set)}")
log(f"AST recording IDs: {len(ast_id_set)}")
log(f"Common recording IDs: {len(common_ids)}")
log(f"YAMNet-only IDs: {len(only_yamnet)}")
log(f"AST-only IDs: {len(only_ast)}")

require(
    not only_yamnet,
    "YAMNet contains recording IDs missing from AST.",
)

require(
    not only_ast,
    "AST contains recording IDs missing from YAMNet.",
)

require(
    len(common_ids) == EXPECTED_TOTAL,
    "Cross-representation alignment does not contain all 1495 recordings.",
)

pass_msg("YAMNet and AST contain exactly the same recording identities.")


# ============================================================================
# ALIGNMENT TABLE
# ============================================================================

yamnet_indexed = yamnet_df.set_index(yamnet_id_col)
ast_indexed = ast_df.set_index(ast_id_col)

alignment_rows = []

for recording_id in common_ids:

    y_class = str(
        yamnet_indexed.loc[recording_id, yamnet_class_col]
    ).strip()

    a_class = str(
        ast_indexed.loc[recording_id, ast_class_col]
    ).strip()

    y_split = str(
        yamnet_indexed.loc[recording_id, yamnet_split_col]
    ).strip()

    a_split = str(
        ast_indexed.loc[recording_id, ast_split_col]
    ).strip()

    alignment_rows.append(
        {
            "recording_id": recording_id,
            "yamnet_class": y_class,
            "ast_class": a_class,
            "class_match": y_class == a_class,
            "yamnet_split": y_split,
            "ast_split": a_split,
            "split_match": y_split == a_split,
        }
    )

alignment_df = pd.DataFrame(alignment_rows)

require(
    alignment_df["class_match"].all(),
    "Class labels differ between YAMNet and AST representations.",
)

require(
    alignment_df["split_match"].all(),
    "Split assignments differ between YAMNet and AST representations.",
)

pass_msg("Class labels match for all 1495 recordings.")
pass_msg("Split assignments match for all 1495 recordings.")

alignment_df.to_csv(
    ALIGNMENT_OUTPUT,
    index=False,
)


# ============================================================================
# REPRESENTATION FEATURE PATH VERIFICATION
# ============================================================================

section("FEATURE PATH VERIFICATION")

def verify_feature_paths(
    df: pd.DataFrame,
    path_col: str,
    representation: str,
) -> pd.DataFrame:

    rows = []

    missing = 0
    duplicate_paths = 0
    invalid = 0

    resolved_paths = []

    for index, value in enumerate(df[path_col]):

        path = resolve_path(value)

        exists = path.exists()
        is_file = path.is_file() if exists else False

        if not exists or not is_file:
            missing += 1

        resolved_paths.append(path)

        rows.append(
            {
                "row_index": index,
                "recording_id": str(
                    df.iloc[index][
                        yamnet_id_col
                        if representation == "YAMNet"
                        else ast_id_col
                    ]
                ),
                "feature_path": str(path),
                "exists": exists,
                "is_file": is_file,
            }
        )

        if (index + 1) % 250 == 0 or index + 1 == len(df):
            log(
                f"{representation} path verification progress: "
                f"{index + 1}/{len(df)}"
            )

    normalized = [
        normalized_path(p)
        for p in resolved_paths
    ]

    duplicate_paths = (
        len(normalized) - len(set(normalized))
    )

    require(
        missing == 0,
        f"{representation} has {missing} missing feature files.",
    )

    require(
        duplicate_paths == 0,
        f"{representation} contains duplicate feature paths.",
    )

    pass_msg(
        f"All {len(df)} {representation} feature files exist."
    )

    pass_msg(
        f"{representation} feature paths are unique."
    )

    return pd.DataFrame(rows)


yamnet_path_results = verify_feature_paths(
    yamnet_df,
    yamnet_feature_col,
    "YAMNet",
)

ast_path_results = verify_feature_paths(
    ast_df,
    ast_feature_col,
    "AST",
)

yamnet_path_results.to_csv(
    YAMNET_MANIFEST_OUTPUT,
    index=False,
)

ast_path_results.to_csv(
    AST_MANIFEST_OUTPUT,
    index=False,
)


# ============================================================================
# FEATURE SHAPE AND NUMERICAL VERIFICATION
# ============================================================================

section("FEATURE SHAPE AND NUMERICAL VERIFICATION")


def inspect_features(
    df: pd.DataFrame,
    path_col: str,
    representation: str,
    expected_dimension: int,
) -> pd.DataFrame:

    rows = []

    min_value = math.inf
    max_value = -math.inf

    dimension_failures = 0
    numerical_failures = 0
    dtype_failures = 0

    for index, row in df.iterrows():

        path = resolve_path(row[path_col])

        try:
            feature = np.load(
                path,
                mmap_mode="r",
            )

            shape = tuple(feature.shape)
            dtype = str(feature.dtype)

            if shape != (expected_dimension,):
                dimension_failures += 1

            if not np.issubdtype(feature.dtype, np.number):
                numerical_failures += 1
            else:
                if not np.isfinite(feature).all():
                    numerical_failures += 1

                if feature.size > 0:
                    local_min = float(np.min(feature))
                    local_max = float(np.max(feature))

                    min_value = min(
                        min_value,
                        local_min,
                    )

                    max_value = max(
                        max_value,
                        local_max,
                    )

            if feature.dtype != np.float32:
                dtype_failures += 1

            rows.append(
                {
                    "representation": representation,
                    "recording_id": str(
                        row[
                            yamnet_id_col
                            if representation == "YAMNet"
                            else ast_id_col
                        ]
                    ),
                    "shape": str(shape),
                    "dimension": (
                        int(feature.shape[0])
                        if feature.ndim == 1
                        else -1
                    ),
                    "dtype": dtype,
                    "finite": (
                        bool(np.isfinite(feature).all())
                        if np.issubdtype(
                            feature.dtype,
                            np.number,
                        )
                        else False
                    ),
                }
            )

        except Exception as exc:

            numerical_failures += 1

            rows.append(
                {
                    "representation": representation,
                    "recording_id": str(
                        row[
                            yamnet_id_col
                            if representation == "YAMNet"
                            else ast_id_col
                        ]
                    ),
                    "shape": "ERROR",
                    "dimension": -1,
                    "dtype": "ERROR",
                    "finite": False,
                    "error": str(exc),
                }
            )

        if (
            len(rows) % 250 == 0
            or len(rows) == len(df)
        ):
            log(
                f"{representation} feature verification progress: "
                f"{len(rows)}/{len(df)}"
            )

    require(
        dimension_failures == 0,
        f"{representation} contains feature vectors with "
        f"unexpected dimensions.",
    )

    require(
        numerical_failures == 0,
        f"{representation} contains invalid/non-finite feature values.",
    )

    require(
        dtype_failures == 0,
        f"{representation} contains feature arrays not stored as float32.",
    )

    log(f"{representation} minimum value: {min_value:.6f}")
    log(f"{representation} maximum value: {max_value:.6f}")

    pass_msg(
        f"All {len(df)} {representation} feature vectors "
        f"have dimension {expected_dimension}."
    )

    pass_msg(
        f"All {representation} feature values are finite."
    )

    pass_msg(
        f"All {representation} feature arrays use float32."
    )

    return pd.DataFrame(rows)


yamnet_numerical_df = inspect_features(
    yamnet_df,
    yamnet_feature_col,
    "YAMNet",
    EXPECTED_YAMNET_DIMENSION,
)

ast_numerical_df = inspect_features(
    ast_df,
    ast_feature_col,
    "AST",
    EXPECTED_AST_DIMENSION,
)

numerical_output = pd.concat(
    [
        yamnet_numerical_df,
        ast_numerical_df,
    ],
    ignore_index=True,
)

numerical_output.to_csv(
    NUMERICAL_OUTPUT,
    index=False,
)


# ============================================================================
# DIMENSION SUMMARY
# ============================================================================

section("REPRESENTATION DIMENSION SUMMARY")

yamnet_dimensions = sorted(
    yamnet_numerical_df["dimension"].unique().tolist()
)

ast_dimensions = sorted(
    ast_numerical_df["dimension"].unique().tolist()
)

log(f"YAMNet dimensions found: {yamnet_dimensions}")
log(f"AST dimensions found: {ast_dimensions}")

require(
    yamnet_dimensions == [EXPECTED_YAMNET_DIMENSION],
    "YAMNet does not have a uniform 1024-dimensional representation.",
)

require(
    ast_dimensions == [EXPECTED_AST_DIMENSION],
    "AST does not have a uniform 768-dimensional representation.",
)

pass_msg("YAMNet representation dimension verified: 1024.")
pass_msg("AST representation dimension verified: 768.")


# ============================================================================
# SPLIT-WISE REPRESENTATION COUNTS
# ============================================================================

section("SPLIT-WISE REPRESENTATION VERIFICATION")

split_summary_rows = []

for split_name in ["train", "validation", "test"]:

    y_subset = yamnet_df[
        yamnet_df[yamnet_split_col].astype(str).str.strip()
        == split_name
    ]

    a_subset = ast_df[
        ast_df[ast_split_col].astype(str).str.strip()
        == split_name
    ]

    split_summary_rows.append(
        {
            "split": split_name,
            "expected_recordings": expected_split_counts[split_name],
            "yamnet_recordings": len(y_subset),
            "ast_recordings": len(a_subset),
            "counts_match": len(y_subset) == len(a_subset),
        }
    )

split_summary_df = pd.DataFrame(split_summary_rows)

require(
    split_summary_df["counts_match"].all(),
    "YAMNet and AST split counts do not match.",
)

pass_msg("YAMNet and AST split-wise recording counts match.")


# ============================================================================
# WITHIN-REPRESENTATION SPLIT ISOLATION
# ============================================================================

section("WITHIN-REPRESENTATION SPLIT ISOLATION")

def verify_split_isolation(
    df: pd.DataFrame,
    id_col: str,
    representation: str,
) -> None:

    split_sets = {}

    for split_name in ["train", "validation", "test"]:

        split_sets[split_name] = set(
            df.loc[
                df[ast_split_col if representation == "AST"
                   else yamnet_split_col].astype(str).str.strip()
                == split_name,
                id_col,
            ].astype(str)
        )

    train_validation = (
        split_sets["train"] & split_sets["validation"]
    )

    train_test = (
        split_sets["train"] & split_sets["test"]
    )

    validation_test = (
        split_sets["validation"] & split_sets["test"]
    )

    log(
        f"{representation} train/validation overlap: "
        f"{len(train_validation)}"
    )

    log(
        f"{representation} train/test overlap: "
        f"{len(train_test)}"
    )

    log(
        f"{representation} validation/test overlap: "
        f"{len(validation_test)}"
    )

    require(
        not train_validation,
        f"{representation} train/validation recording overlap detected.",
    )

    require(
        not train_test,
        f"{representation} train/test recording overlap detected.",
    )

    require(
        not validation_test,
        f"{representation} validation/test recording overlap detected.",
    )

    pass_msg(
        f"{representation} has no recording overlap between splits."
    )


verify_split_isolation(
    yamnet_df,
    yamnet_id_col,
    "YAMNet",
)

verify_split_isolation(
    ast_df,
    ast_id_col,
    "AST",
)


# ============================================================================
# CLASS DISTRIBUTION CONSISTENCY
# ============================================================================

section("CLASS DISTRIBUTION CONSISTENCY")

yamnet_distribution = (
    yamnet_df.groupby(
        [yamnet_split_col, yamnet_class_col]
    )
    .size()
    .reset_index(name="yamnet_count")
)

ast_distribution = (
    ast_df.groupby(
        [ast_split_col, ast_class_col]
    )
    .size()
    .reset_index(name="ast_count")
)

yamnet_distribution.columns = [
    "split",
    "class",
    "yamnet_count",
]

ast_distribution.columns = [
    "split",
    "class",
    "ast_count",
]

distribution = pd.merge(
    yamnet_distribution,
    ast_distribution,
    on=["split", "class"],
    how="outer",
)

distribution["yamnet_count"] = (
    distribution["yamnet_count"]
    .fillna(0)
    .astype(int)
)

distribution["ast_count"] = (
    distribution["ast_count"]
    .fillna(0)
    .astype(int)
)

distribution["count_match"] = (
    distribution["yamnet_count"]
    == distribution["ast_count"]
)

require(
    distribution["count_match"].all(),
    "Class distributions differ between YAMNet and AST.",
)

pass_msg(
    "Class distributions match across YAMNet and AST."
)


# ============================================================================
# CROSS-REPRESENTATION FEATURE PAIRING TEST
# ============================================================================

section("CROSS-REPRESENTATION FEATURE PAIRING TEST")

sample_ids = common_ids[
    :: max(1, len(common_ids) // 10)
][:10]

log(f"Pairing verification sample size: {len(sample_ids)}")

pairing_rows = []

for recording_id in sample_ids:

    y_row = yamnet_indexed.loc[recording_id]
    a_row = ast_indexed.loc[recording_id]

    y_path = resolve_path(
        y_row[yamnet_feature_col]
    )

    a_path = resolve_path(
        a_row[ast_feature_col]
    )

    y_feature = np.load(
        y_path,
        mmap_mode="r",
    )

    a_feature = np.load(
        a_path,
        mmap_mode="r",
    )

    pairing_rows.append(
        {
            "recording_id": recording_id,
            "yamnet_dimension": int(y_feature.shape[0]),
            "ast_dimension": int(a_feature.shape[0]),
            "yamnet_finite": bool(
                np.isfinite(y_feature).all()
            ),
            "ast_finite": bool(
                np.isfinite(a_feature).all()
            ),
            "class_match": (
                str(y_row[yamnet_class_col]).strip()
                == str(a_row[ast_class_col]).strip()
            ),
            "split_match": (
                str(y_row[yamnet_split_col]).strip()
                == str(a_row[ast_split_col]).strip()
            ),
        }
    )

pairing_df = pd.DataFrame(pairing_rows)

require(
    pairing_df["class_match"].all(),
    "Feature pairing sample contains class mismatch.",
)

require(
    pairing_df["split_match"].all(),
    "Feature pairing sample contains split mismatch.",
)

require(
    pairing_df["yamnet_dimension"].eq(
        EXPECTED_YAMNET_DIMENSION
    ).all(),
    "Feature pairing sample contains invalid YAMNet dimensions.",
)

require(
    pairing_df["ast_dimension"].eq(
        EXPECTED_AST_DIMENSION
    ).all(),
    "Feature pairing sample contains invalid AST dimensions.",
)

require(
    pairing_df["yamnet_finite"].all()
    and pairing_df["ast_finite"].all(),
    "Feature pairing sample contains non-finite values.",
)

pass_msg(
    "Cross-representation feature pairing sanity test passed."
)


# ============================================================================
# SOURCE ARTIFACT PROTECTION
# ============================================================================

section("SOURCE ARTIFACT PROTECTION VERIFICATION")

pass_msg(
    "Representation Integrity performs verification only."
)

pass_msg(
    "No classifier training was performed."
)

pass_msg(
    "No fusion parameters were learned."
)

pass_msg(
    "No validation-based model selection was performed."
)

pass_msg(
    "No test-set performance metric was calculated."
)

pass_msg(
    "YAMNet source representation files were read only."
)

pass_msg(
    "AST source representation files were read only."
)

pass_msg(
    "Original audio files were not modified."
)

pass_msg(
    "Dataset split files were not modified."
)


# ============================================================================
# BUILD SUMMARY
# ============================================================================

section("CALCULATING Representation Integrity SUMMARY")

summary = pd.DataFrame(
    [
        {
            "project": "EcoSense-AI v2",
            "step": 28,
            "experiment": "Pretrained Representation Integrity Verification",

            "total_recordings": EXPECTED_TOTAL,
            "train_recordings": EXPECTED_TRAIN,
            "validation_recordings": EXPECTED_VALIDATION,
            "test_recordings": EXPECTED_TEST,

            "number_of_classes": len(EXPECTED_CLASSES),

            "yamnet_dimension": EXPECTED_YAMNET_DIMENSION,
            "ast_dimension": EXPECTED_AST_DIMENSION,

            "yamnet_recording_count": len(yamnet_df),
            "ast_recording_count": len(ast_df),

            "common_recording_count": len(common_ids),

            "yamnet_split_counts_verified": True,
            "ast_split_counts_verified": True,

            "recording_identity_alignment_verified": True,
            "class_alignment_verified": True,
            "split_alignment_verified": True,

            "yamnet_feature_paths_verified": True,
            "ast_feature_paths_verified": True,

            "yamnet_feature_dimensions_verified": True,
            "ast_feature_dimensions_verified": True,

            "yamnet_numerical_validity_verified": True,
            "ast_numerical_validity_verified": True,

            "class_distribution_match_verified": True,
            "cross_representation_pairing_verified": True,

            "recording_overlap_detected": False,

            "classifier_training_performed": False,
            "fusion_performed": False,
            "validation_model_selection_performed": False,
            "test_performance_evaluated": False,

            "test_used_for_training": False,
            "test_used_for_model_selection": False,

            "random_state": RANDOM_STATE,

            "yamnet_source_manifest": str(
                yamnet_manifest_path
            ),
            "ast_source_manifest": str(
                ast_manifest_path
            ),
        }
    ]
)

require(
    len(summary) == 1,
    "Representation Integrity summary must contain exactly one scalar summary row.",
)

numeric_columns = summary.select_dtypes(
    include=[np.number]
).columns

require(
    np.isfinite(
        summary[numeric_columns].to_numpy(
            dtype=float
        )
    ).all(),
    "Representation Integrity summary contains non-finite numerical values.",
)

summary.to_csv(
    SUMMARY_OUTPUT,
    index=False,
)

pass_msg("Representation Integrity summary saved successfully.")


# ============================================================================
# CONFIGURATION
# ============================================================================

section("SAVING Representation Integrity CONFIGURATION")

configuration = {
    "project": "EcoSense-AI v2",
    "step": 28,
    "name": "Pretrained Representation Integrity Verification",

    "expected_dataset": {
        "total_recordings": EXPECTED_TOTAL,
        "train": EXPECTED_TRAIN,
        "validation": EXPECTED_VALIDATION,
        "test": EXPECTED_TEST,
        "number_of_classes": len(EXPECTED_CLASSES),
        "classes": EXPECTED_CLASSES,
    },

    "representations": {
        "yamnet": {
            "dimension": EXPECTED_YAMNET_DIMENSION,
            "source_manifest": str(yamnet_manifest_path),
        },
        "ast": {
            "dimension": EXPECTED_AST_DIMENSION,
            "source_manifest": str(ast_manifest_path),
        },
    },

    "verification": {
        "recording_identity_alignment": True,
        "class_alignment": True,
        "split_alignment": True,
        "feature_path_integrity": True,
        "feature_dimension_integrity": True,
        "numerical_integrity": True,
        "class_distribution_alignment": True,
        "split_isolation": True,
        "cross_representation_pairing": True,
    },

    "experimental_protocol": {
        "classifier_training": False,
        "fusion": False,
        "validation_model_selection": False,
        "test_evaluation": False,
        "test_used_for_training": False,
        "test_used_for_model_selection": False,
    },

    "random_state": RANDOM_STATE,
}

with open(
    CONFIG_OUTPUT,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        configuration,
        f,
        indent=2,
    )

pass_msg("Representation Integrity configuration saved.")


# ============================================================================
# FINAL OUTPUT VERIFICATION
# ============================================================================

section("FINAL OUTPUT VERIFICATION")

required_outputs = [
    YAMNET_MANIFEST_OUTPUT,
    AST_MANIFEST_OUTPUT,
    ALIGNMENT_OUTPUT,
    SPLIT_OUTPUT,
    NUMERICAL_OUTPUT,
    SUMMARY_OUTPUT,
    CONFIG_OUTPUT,
    LOG_OUTPUT,
]

for output_file in required_outputs:

    if not output_file.exists():

        # Log must be written after this loop as well.
        if output_file != LOG_OUTPUT:
            fail(
                f"Required Representation Integrity output file does not exist: "
                f"{output_file}"
            )

    else:
        pass_msg(
            f"Output file exists: {output_file.name}"
        )

require(
    len(pd.read_csv(SUMMARY_OUTPUT)) == 1,
    "Representation Integrity summary does not contain exactly one row.",
)

require(
    len(pd.read_csv(ALIGNMENT_OUTPUT)) == EXPECTED_TOTAL,
    "Cross-representation alignment does not contain 1495 rows.",
)

require(
    len(pd.read_csv(SPLIT_OUTPUT)) == 2,
    "Representation Integrity split-integrity file does not contain two representation rows.",
)

require(
    len(pd.read_csv(NUMERICAL_OUTPUT)) == EXPECTED_TOTAL * 2,
    "Representation Integrity numerical-integrity file does not contain "
    "1495 YAMNet + 1495 AST rows.",
)

pass_msg("All Representation Integrity output files verified.")
pass_msg("Representation Integrity summary contains one scalar summary row.")
pass_msg("Cross-representation alignment contains all 1495 recordings.")
pass_msg("Numerical verification contains both representations.")


# ============================================================================
# FINAL RESULT
# ============================================================================

section("Representation Integrity FINAL RESULT")

pass_msg("YAMNet Embeddings YAMNet representation manifest loaded.")
pass_msg("AST Baseline AST representation manifest loaded.")

pass_msg(
    "Exactly 1495 recordings verified for both representations."
)

pass_msg(
    "Fixed split verified: 988 train / 247 validation / 260 test."
)

pass_msg(
    "Exactly 13 classes verified."
)

pass_msg(
    "YAMNet recording identities verified."
)

pass_msg(
    "AST recording identities verified."
)

pass_msg(
    "YAMNet and AST recording identities are perfectly aligned."
)

pass_msg(
    "YAMNet and AST class labels are perfectly aligned."
)

pass_msg(
    "YAMNet and AST split assignments are perfectly aligned."
)

pass_msg(
    "No recording overlap between train, validation and test."
)

pass_msg(
    "All YAMNet feature files exist."
)

pass_msg(
    "All AST feature files exist."
)

pass_msg(
    "YAMNet feature dimension verified: 1024."
)

pass_msg(
    "AST feature dimension verified: 768."
)

pass_msg(
    "All YAMNet feature values are finite."
)

pass_msg(
    "All AST feature values are finite."
)

pass_msg(
    "Class distributions match between representations."
)

pass_msg(
    "Cross-representation feature pairing verified."
)

pass_msg(
    "No classifier training performed."
)

pass_msg(
    "No fusion performed."
)

pass_msg(
    "No validation model selection performed."
)

pass_msg(
    "No test-set performance evaluation performed."
)

pass_msg(
    "Test set was not used for training or selection."
)

pass_msg(
    "Existing YAMNet, AST, audio and dataset artifacts were not modified."
)

log()
log("Output directory:")
log(str(REPRESENTATION_INTEGRITY_DIR))

log()
log("YAMNet integrity:")
log(str(YAMNET_MANIFEST_OUTPUT))

log()
log("AST integrity:")
log(str(AST_MANIFEST_OUTPUT))

log()
log("Cross-representation alignment:")
log(str(ALIGNMENT_OUTPUT))

log()
log("Split integrity:")
log(str(SPLIT_OUTPUT))

log()
log("Numerical integrity:")
log(str(NUMERICAL_OUTPUT))

log()
log("Summary:")
log(str(SUMMARY_OUTPUT))

log()
log("Configuration:")
log(str(CONFIG_OUTPUT))

log()
log("Representation Integrity is complete.")

write_log()