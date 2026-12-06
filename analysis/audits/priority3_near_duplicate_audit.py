from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import platform
import sys
import traceback
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import sklearn
from sklearn.neighbors import NearestNeighbors


# ============================================================================
# PRIORITY 3B - CROSS-DATASET NEAR-DUPLICATE AUDIT
# ============================================================================
#
# Purpose
# -------
# Audit the frozen 1,495-recording Common-13 population for:
#
# 1. Exact byte-identical audio across FSC22 and ESC-50.
# 2. Cross-dataset near-duplicate candidates using frozen YAMNet embeddings.
# 3. Cross-dataset near-duplicate candidates using frozen acoustic descriptors.
# 4. Cross-split near-duplicate candidates within each source dataset.
#
# This script:
# - DOES NOT train a model.
# - DOES NOT fit a scaler.
# - DOES NOT perform model selection.
# - DOES NOT modify the frozen train/validation/test split.
# - DOES NOT modify any existing feature artifacts.
#
# All representations are loaded from existing frozen artifacts.
#
# IMPORTANT:
# Priority 3A uses:
#     resolved_dataset
#     resolved_source_path
#
# It does NOT use a source_dataset column.
#
# YAMNet Embeddings uses:
#     embedding_path
#
# The VALUE of that column is treated as the embedding path.
# It is NOT treated as an artifact type.
#
# ============================================================================


# ============================================================================
# FROZEN PROTOCOL
# ============================================================================

EXPECTED_TOTAL = 1495
EXPECTED_TRAIN = 988
EXPECTED_VALIDATION = 247
EXPECTED_TEST = 260
EXPECTED_CLASSES = 13

EXPECTED_SOURCE_COUNTS = {
    "FSC22": 975,
    "ESC-50": 520,
}

EXPECTED_YAMNET_DIM = 1024
EXPECTED_ACOUSTIC_DIM = 52

# Screening parameters.
#
# These are deliberately described as SCREENING thresholds, not as a
# validated definition of duplicate audio.
TOP_K = 10
YAMNET_COSINE_THRESHOLD = 0.98
ACOUSTIC_EUCLIDEAN_THRESHOLD = 3.0

# Number of rows reported in logs.
LOG_PROGRESS_EVERY = 250


# ============================================================================
# PROJECT PATHS
# ============================================================================

PROJECT_ROOT = Path(
    __import__("os").environ.get("ECOSENSE_ROOT", ".")
).resolve()

ANALYSIS_ROOT = PROJECT_ROOT / "datasets" / "analysis"

YAMNET_EMBEDDINGS_DIR = ANALYSIS_ROOT / "yamnet_embeddings"
YAMNET_EMBEDDINGS_MANIFEST = YAMNET_EMBEDDINGS_DIR / "yamnet_embedding_manifest.csv"

PRIORITY3A_DIR = ANALYSIS_ROOT / "priority3_cross_dataset_leakage_analysis"
PRIORITY3A_SOURCE_TABLE = (
    PRIORITY3A_DIR
    / "tables"
    / "priority3_source_attribution.csv"
)

PRIORITY3B_DIR = ANALYSIS_ROOT / "priority3_near_duplicate_audit"

TABLE_DIR = PRIORITY3B_DIR / "tables"
CONFIG_DIR = PRIORITY3B_DIR / "config"
REPORT_DIR = PRIORITY3B_DIR / "reports"
LOG_DIR = PRIORITY3B_DIR / "logs"


# ============================================================================
# LOGGING
# ============================================================================

LOGGER: Optional[logging.Logger] = None


def setup_logging() -> logging.Logger:
    global LOGGER

    for directory in [TABLE_DIR, CONFIG_DIR, REPORT_DIR, LOG_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("priority3_near_duplicate_audit")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(
        LOG_DIR / "priority3_near_duplicate_audit_log.txt",
        mode="w",
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    LOGGER = logger
    return logger


def log(message: str = "") -> None:
    if LOGGER is None:
        print(message)
    else:
        LOGGER.info(message)


def section(title: str) -> None:
    log("=" * 72)
    log(title)
    log("=" * 72)


# ============================================================================
# GENERAL HELPERS
# ============================================================================

def fail(message: str) -> None:
    raise RuntimeError(message)


def require_file(path: Path, description: str) -> Path:
    if not path.exists():
        fail(f"{description} not found: {path}")

    if not path.is_file():
        fail(f"{description} is not a file: {path}")

    return path


def normalize_text(value) -> str:
    if pd.isna(value):
        return ""

    return str(value).strip()


def normalize_dataset_name(value) -> str:
    text = normalize_text(value).lower()

    if text in {"fsc22", "fsc-22"}:
        return "FSC22"

    if text in {
        "esc50",
        "esc-50",
        "esc_50",
        "esc 50",
    }:
        return "ESC-50"

    return normalize_text(value)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def resolve_existing_path(
    raw_value,
    base_directories: Sequence[Path],
    recursive_search_roots: Sequence[Path],
) -> Optional[Path]:

    value = normalize_text(raw_value)

    if not value:
        return None

    raw_path = Path(value)

    candidates: List[Path] = []

    if raw_path.is_absolute():
        candidates.append(raw_path)
    else:
        for base in base_directories:
            candidates.append(base / raw_path)

    for candidate in candidates:
        try:
            if candidate.exists() and candidate.is_file():
                return candidate.resolve()
        except OSError:
            continue

    basename = raw_path.name

    if basename:
        for root in recursive_search_roots:
            if not root.exists():
                continue

            try:
                matches = list(root.rglob(basename))
            except Exception:
                matches = []

            valid_matches = [
                match.resolve()
                for match in matches
                if match.is_file()
            ]

            if len(valid_matches) == 1:
                return valid_matches[0]

            if len(valid_matches) > 1:
                # Prefer an exact relative suffix if possible.
                for match in valid_matches:
                    if str(match).endswith(str(raw_path)):
                        return match

    return None


def find_unique_file(
    root: Path,
    filename: str,
    description: str,
) -> Optional[Path]:

    if not root.exists():
        return None

    matches = [
        path.resolve()
        for path in root.rglob(filename)
        if path.is_file()
    ]

    if len(matches) == 0:
        log(
            f"WARNING | {description} not found under {root}"
        )
        return None

    if len(matches) > 1:
        log(
            f"WARNING | Multiple {description} files found. "
            f"Using first deterministic path."
        )

        matches = sorted(matches, key=lambda p: str(p).lower())

    return matches[0]


def find_unique_file_by_candidates(
    root: Path,
    filenames: Sequence[str],
    description: str,
) -> Optional[Path]:

    for filename in filenames:
        found = find_unique_file(
            root=root,
            filename=filename,
            description=description,
        )

        if found is not None:
            return found

    return None


def resolve_column(
    dataframe: pd.DataFrame,
    candidates: Sequence[str],
    description: str,
) -> str:

    normalized = {
        str(column).strip().lower(): column
        for column in dataframe.columns
    }

    for candidate in candidates:
        key = candidate.strip().lower()

        if key in normalized:
            return normalized[key]

    fail(
        f"Could not resolve required {description} column. "
        f"Candidates: {list(candidates)}. "
        f"Available columns: {list(dataframe.columns)}"
    )


def assert_unique_ids(
    dataframe: pd.DataFrame,
    id_column: str,
    description: str,
) -> None:

    ids = dataframe[id_column].astype(str)

    if ids.isna().any():
        fail(f"{description}: missing recording IDs.")

    duplicate_count = int(ids.duplicated().sum())

    if duplicate_count > 0:
        fail(
            f"{description}: {duplicate_count} duplicate recording IDs."
        )


def ensure_finite_matrix(
    matrix: np.ndarray,
    description: str,
) -> None:

    if not np.isfinite(matrix).all():
        fail(f"{description} contains NaN or infinite values.")


# ============================================================================
# PROJECT ROOT VERIFICATION
# ============================================================================

def verify_project_root() -> None:

    section("VERIFYING PROJECT ROOT")

    if not PROJECT_ROOT.exists():
        fail(f"Project root does not exist: {PROJECT_ROOT}")

    required_directories = [
        PROJECT_ROOT / "datasets",
        PROJECT_ROOT / "code",
        ANALYSIS_ROOT,
    ]

    for directory in required_directories:
        if not directory.exists():
            fail(
                f"Required project directory missing: {directory}"
            )

    log(
        f"PASS | Project root verified: {PROJECT_ROOT}"
    )


# ============================================================================
# YAMNet Embeddings MANIFEST
# ============================================================================

def load_yamnet_embeddings_manifest() -> pd.DataFrame:

    section("LOADING FROZEN YAMNet Embeddings YAMNET MANIFEST")

    require_file(
        YAMNET_EMBEDDINGS_MANIFEST,
        "YAMNet Embeddings YAMNet embedding manifest",
    )

    log(
        f"YAMNet Embeddings YAMNet embedding manifest located: "
        f"{YAMNET_EMBEDDINGS_MANIFEST}"
    )

    manifest = pd.read_csv(YAMNET_EMBEDDINGS_MANIFEST)

    if len(manifest) != EXPECTED_TOTAL:
        fail(
            f"YAMNet Embeddings manifest row count mismatch: "
            f"{len(manifest)} != {EXPECTED_TOTAL}"
        )

    recording_id_column = resolve_column(
        manifest,
        [
            "recording_id",
            "id",
        ],
        "YAMNet Embeddings recording ID",
    )

    split_column = resolve_column(
        manifest,
        [
            "split",
            "dataset_split",
        ],
        "YAMNet Embeddings split",
    )

    embedding_path_column = resolve_column(
        manifest,
        [
            "embedding_path",
            "embedding_file",
            "embedding_filepath",
            "embedding",
            "path",
        ],
        "YAMNet Embeddings embedding path",
    )

    manifest = manifest.copy()

    manifest["_recording_id"] = (
        manifest[recording_id_column]
        .astype(str)
        .str.strip()
    )

    manifest["_split"] = (
        manifest[split_column]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    manifest["_embedding_path_raw"] = (
        manifest[embedding_path_column]
        .astype(str)
        .str.strip()
    )

    assert_unique_ids(
        manifest,
        "_recording_id",
        "YAMNet Embeddings manifest",
    )

    split_counts = (
        manifest["_split"]
        .value_counts()
        .to_dict()
    )

    log(f"YAMNet Embeddings rows: {len(manifest)}")
    log(f"YAMNet Embeddings split counts: {split_counts}")

    expected_split_counts = {
        "train": EXPECTED_TRAIN,
        "validation": EXPECTED_VALIDATION,
        "test": EXPECTED_TEST,
    }

    if split_counts != expected_split_counts:
        fail(
            "YAMNet Embeddings split counts do not match frozen protocol. "
            f"Observed={split_counts}, "
            f"Expected={expected_split_counts}"
        )

    if set(manifest["_split"]) != {
        "train",
        "validation",
        "test",
    }:
        fail(
            "YAMNet Embeddings contains unexpected split values."
        )

    log("PASS | YAMNet Embeddings manifest validation")

    return manifest


# ============================================================================
# YAMNet Embeddings EMBEDDING PATH RESOLUTION
# ============================================================================

def resolve_yamnet_embeddings_embedding_paths(
    manifest: pd.DataFrame,
) -> pd.DataFrame:

    section("RESOLVING FROZEN YAMNet Embeddings EMBEDDING PATHS")

    resolved_paths: List[Optional[Path]] = []

    base_directories = [
        YAMNET_EMBEDDINGS_DIR,
        YAMNET_EMBEDDINGS_DIR / "embeddings",
        PROJECT_ROOT,
        ANALYSIS_ROOT,
    ]

    recursive_roots = [
        YAMNET_EMBEDDINGS_DIR,
    ]

    for index, raw_value in enumerate(
        manifest["_embedding_path_raw"].tolist(),
        start=1,
    ):

        resolved = resolve_existing_path(
            raw_value=raw_value,
            base_directories=base_directories,
            recursive_search_roots=recursive_roots,
        )

        resolved_paths.append(resolved)

        if index % LOG_PROGRESS_EVERY == 0:
            log(
                f"Resolved embedding paths: "
                f"{index}/{len(manifest)}"
            )

    manifest = manifest.copy()
    manifest["_embedding_path"] = resolved_paths

    missing = manifest[
        manifest["_embedding_path"].isna()
    ]

    if len(missing) > 0:

        examples = missing[
            [
                "_recording_id",
                "_embedding_path_raw",
            ]
        ].head(10)

        fail(
            "Could not resolve "
            f"{len(missing)} YAMNet Embeddings embedding paths. "
            f"Examples:\n{examples.to_string(index=False)}"
        )

    log(
        f"Resolved YAMNet Embeddings embedding paths: "
        f"{len(manifest)}/{len(manifest)}"
    )

    log(
        "PASS | All YAMNet Embeddings embedding paths resolved"
    )

    return manifest


# ============================================================================
# YAMNET EMBEDDING LOADING
# ============================================================================

def convert_embedding_to_vector(
    array: np.ndarray,
    path: Path,
) -> np.ndarray:

    array = np.asarray(array)

    if array.ndim == 1:

        if array.shape[0] != EXPECTED_YAMNET_DIM:
            fail(
                f"YAMNet embedding dimension mismatch at {path}: "
                f"shape={array.shape}, "
                f"expected {EXPECTED_YAMNET_DIM}"
            )

        vector = array.astype(np.float32)

    elif array.ndim == 2:

        # Shape: frames x 1024
        if array.shape[1] == EXPECTED_YAMNET_DIM:
            vector = array.mean(axis=0).astype(np.float32)

        # Shape: 1024 x frames
        elif array.shape[0] == EXPECTED_YAMNET_DIM:
            vector = array.mean(axis=1).astype(np.float32)

        else:
            fail(
                f"Unsupported YAMNet embedding shape at {path}: "
                f"{array.shape}. "
                f"Expected 1024-D vector or a temporal matrix "
                f"containing a 1024-D axis."
            )

    else:
        fail(
            f"Unsupported YAMNet embedding ndim at {path}: "
            f"{array.ndim}"
        )

    if vector.shape != (EXPECTED_YAMNET_DIM,):
        fail(
            f"Converted YAMNet vector has unexpected shape at "
            f"{path}: {vector.shape}"
        )

    if not np.isfinite(vector).all():
        fail(
            f"Non-finite YAMNet values found at {path}"
        )

    return vector


def load_yamnet_embeddings(
    manifest: pd.DataFrame,
) -> Tuple[pd.DataFrame, np.ndarray]:

    section("LOADING EXISTING FROZEN YAMNet Embeddings YAMNET EMBEDDINGS")

    vectors: List[np.ndarray] = []

    total = len(manifest)

    for index, row in manifest.iterrows():

        embedding_path = Path(row["_embedding_path"])

        try:
            array = np.load(
                embedding_path,
                allow_pickle=False,
            )
        except Exception as exc:
            fail(
                f"Could not load YAMNet embedding: "
                f"{embedding_path}\n{exc}"
            )

        vector = convert_embedding_to_vector(
            array=array,
            path=embedding_path,
        )

        vectors.append(vector)

        count = index + 1

        if (
            count % LOG_PROGRESS_EVERY == 0
            or count == total
        ):
            log(
                f"Loaded YAMNet embeddings: "
                f"{count}/{total}"
            )

    matrix = np.vstack(vectors).astype(
        np.float32,
        copy=False,
    )

    ensure_finite_matrix(
        matrix,
        "Frozen YAMNet matrix",
    )

    if matrix.shape != (
        EXPECTED_TOTAL,
        EXPECTED_YAMNET_DIM,
    ):
        fail(
            f"Frozen YAMNet matrix shape mismatch: "
            f"{matrix.shape}"
        )

    log(
        f"Frozen YAMNet matrix shape: {matrix.shape}"
    )

    log(
        "PASS | Frozen YAMNet Embeddings YAMNet embeddings loaded"
    )

    return manifest, matrix


# ============================================================================
# Acoustic Feature Scaling ACOUSTIC REPRESENTATION
# ============================================================================

def locate_acoustic_feature_scaling_acoustic_artifacts() -> Dict[str, Optional[Path]]:

    section("LOCATING FROZEN Acoustic Feature Scaling ACOUSTIC REPRESENTATION")

    matrix_path = find_unique_file(
        root=ANALYSIS_ROOT,
        filename="scaled_acoustic_feature_matrix.npy",
        description="Acoustic Feature Scaling scaled acoustic matrix",
    )

    manifest_path = find_unique_file(
        root=ANALYSIS_ROOT,
        filename="scaled_acoustic_feature_manifest.csv",
        description="Acoustic Feature Scaling scaled acoustic manifest",
    )

    config_path = find_unique_file(
        root=ANALYSIS_ROOT,
        filename="acoustic_feature_scaling_config.json",
        description="Acoustic Feature Scaling acoustic scaling config",
    )

    if matrix_path is None or manifest_path is None:
        log(
            "WARNING | Frozen Acoustic Feature Scaling acoustic artifacts "
            "are incomplete. Acoustic similarity screening "
            "will be disabled."
        )

        return {
            "matrix": None,
            "manifest": None,
            "config": config_path,
        }

    log(
        f"Acoustic Feature Scaling scaled acoustic matrix: {matrix_path}"
    )

    log(
        f"Acoustic Feature Scaling scaled acoustic manifest: {manifest_path}"
    )

    if config_path is not None:
        log(
            f"Acoustic Feature Scaling acoustic config: {config_path}"
        )

    matrix = np.load(
        matrix_path,
        allow_pickle=False,
    )

    if matrix.shape != (
        EXPECTED_TOTAL,
        EXPECTED_ACOUSTIC_DIM,
    ):
        fail(
            "Acoustic Feature Scaling acoustic matrix shape mismatch: "
            f"{matrix.shape}. "
            f"Expected "
            f"({EXPECTED_TOTAL}, {EXPECTED_ACOUSTIC_DIM})."
        )

    ensure_finite_matrix(
        matrix,
        "Frozen Acoustic Feature Scaling acoustic matrix",
    )

    manifest = pd.read_csv(manifest_path)

    if len(manifest) != EXPECTED_TOTAL:
        fail(
            "Acoustic Feature Scaling acoustic manifest row count mismatch: "
            f"{len(manifest)}"
        )

    acoustic_id_column = resolve_column(
        manifest,
        [
            "recording_id",
            "id",
        ],
        "Acoustic Feature Scaling acoustic recording ID",
    )

    acoustic_ids = (
        manifest[acoustic_id_column]
        .astype(str)
        .str.strip()
        .tolist()
    )

    yamnet_embeddings_ids = (
        YAMNET_EMBEDDINGS_ID_ORDER.copy()
    )

    if set(acoustic_ids) != set(yamnet_embeddings_ids):
        fail(
            "Acoustic Feature Scaling acoustic manifest recording IDs "
            "do not match YAMNet Embeddings recording IDs."
        )

    acoustic_lookup = {
        recording_id: index
        for index, recording_id
        in enumerate(acoustic_ids)
    }

    reorder_indices = [
        acoustic_lookup[recording_id]
        for recording_id in yamnet_embeddings_ids
    ]

    matrix = matrix[
        np.asarray(reorder_indices, dtype=np.int64)
    ]

    ensure_finite_matrix(
        matrix,
        "Aligned Acoustic Feature Scaling acoustic matrix",
    )

    log(
        f"Frozen acoustic matrix shape: {matrix.shape}"
    )

    log(
        "PASS | Frozen Acoustic Feature Scaling acoustic features loaded "
        "and aligned to YAMNet Embeddings identity order"
    )

    return {
        "matrix": matrix,
        "manifest": manifest_path,
        "config": config_path,
    }


# Global identity order used to align Acoustic Feature Scaling.
YAMNET_EMBEDDINGS_ID_ORDER: List[str] = []


# ============================================================================
# PRIORITY 3A SOURCE ATTRIBUTION
# ============================================================================

def load_priority3a_source_attribution(
    yamnet_embeddings_manifest: pd.DataFrame,
) -> pd.DataFrame:

    section("LOADING PRIORITY 3A EXACT SOURCE ATTRIBUTION")

    require_file(
        PRIORITY3A_SOURCE_TABLE,
        "Priority 3A source attribution table",
    )

    log(
        f"Priority 3A source attribution table located: "
        f"{PRIORITY3A_SOURCE_TABLE}"
    )

    source = pd.read_csv(
        PRIORITY3A_SOURCE_TABLE
    )

    if len(source) != EXPECTED_TOTAL:
        fail(
            "Priority 3A source attribution row count mismatch: "
            f"{len(source)} != {EXPECTED_TOTAL}"
        )

    recording_id_column = resolve_column(
        source,
        [
            "recording_id",
        ],
        "Priority 3A recording ID",
    )

    dataset_column = resolve_column(
        source,
        [
            "resolved_dataset",
        ],
        "Priority 3A resolved dataset",
    )

    source_path_column = resolve_column(
        source,
        [
            "resolved_source_path",
        ],
        "Priority 3A resolved source path",
    )

    status_column = resolve_column(
        source,
        [
            "resolution_status",
        ],
        "Priority 3A resolution status",
    )

    source = source.copy()

    source["_recording_id"] = (
        source[recording_id_column]
        .astype(str)
        .str.strip()
    )

    source["_dataset"] = (
        source[dataset_column]
        .apply(normalize_dataset_name)
    )

    source["_source_path"] = (
        source[source_path_column]
        .astype(str)
        .str.strip()
    )

    source["_resolution_status"] = (
        source[status_column]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    assert_unique_ids(
        source,
        "_recording_id",
        "Priority 3A source attribution",
    )

    status_counts = (
        source["_resolution_status"]
        .value_counts()
        .to_dict()
    )

    log(
        f"Priority 3A resolution statuses: "
        f"{status_counts}"
    )

    if status_counts != {"resolved": EXPECTED_TOTAL}:
        fail(
            "Priority 3A source attribution is not fully resolved."
        )

    dataset_counts = (
        source["_dataset"]
        .value_counts()
        .to_dict()
    )

    log(
        f"Priority 3A source dataset counts: "
        f"{dataset_counts}"
    )

    if dataset_counts != EXPECTED_SOURCE_COUNTS:
        fail(
            "Priority 3A source dataset counts mismatch. "
            f"Observed={dataset_counts}, "
            f"Expected={EXPECTED_SOURCE_COUNTS}"
        )

    yamnet_embeddings_ids = set(
        yamnet_embeddings_manifest["_recording_id"]
    )

    source_ids = set(
        source["_recording_id"]
    )

    if yamnet_embeddings_ids != source_ids:
        missing_from_source = sorted(
            yamnet_embeddings_ids - source_ids
        )[:10]

        missing_from_yamnet_embeddings = sorted(
            source_ids - yamnet_embeddings_ids
        )[:10]

        fail(
            "YAMNet Embeddings / Priority 3A recording identity mismatch.\n"
            f"Missing from Priority 3A: {missing_from_source}\n"
            f"Missing from YAMNet Embeddings: {missing_from_yamnet_embeddings}"
        )

    # ----------------------------------------------------------------------
    # CRITICAL FIX:
    #
    # Priority 3A does not contain "_split".
    #
    # Split information is owned by the frozen YAMNet Embeddings manifest.
    # Join it explicitly by recording_id.
    # ----------------------------------------------------------------------

    split_lookup = (
        yamnet_embeddings_manifest[
            [
                "_recording_id",
                "_split",
            ]
        ]
        .drop_duplicates(
            subset=["_recording_id"]
        )
        .set_index("_recording_id")[
            "_split"
        ]
        .to_dict()
    )

    source["_split"] = (
        source["_recording_id"]
        .map(split_lookup)
    )

    if source["_split"].isna().any():
        fail(
            "Could not align frozen YAMNet Embeddings split to "
            "Priority 3A source attribution."
        )

    source["_split"] = (
        source["_split"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    expected_split_counts = {
        "train": EXPECTED_TRAIN,
        "validation": EXPECTED_VALIDATION,
        "test": EXPECTED_TEST,
    }

    observed_split_counts = (
        source["_split"]
        .value_counts()
        .to_dict()
    )

    if observed_split_counts != expected_split_counts:
        fail(
            "Aligned source split counts mismatch. "
            f"Observed={observed_split_counts}, "
            f"Expected={expected_split_counts}"
        )

    log(
        "PASS | Priority 3A complete source attribution"
    )

    log(
        "PASS | YAMNet Embeddings / Priority 3A recording identity alignment"
    )

    return source


# ============================================================================
# SOURCE PATH VERIFICATION
# ============================================================================

def verify_source_paths(
    source: pd.DataFrame,
) -> pd.DataFrame:

    section("VERIFYING FROZEN SOURCE AUDIO PATHS")

    resolved_paths: List[Optional[Path]] = []

    missing = []

    for index, raw_path in enumerate(
        source["_source_path"].tolist(),
        start=1,
    ):

        path = Path(raw_path)

        if path.exists() and path.is_file():
            resolved_paths.append(
                path.resolve()
            )
        else:
            resolved_paths.append(None)
            missing.append(raw_path)

        if (
            index % LOG_PROGRESS_EVERY == 0
            or index == len(source)
        ):
            log(
                f"Verified source audio paths: "
                f"{index}/{len(source)}"
            )

    source = source.copy()
    source["_resolved_source_path"] = resolved_paths

    if missing:
        fail(
            f"{len(missing)} Priority 3A source audio paths "
            f"do not exist. Examples: {missing[:10]}"
        )

    log(
        "PASS | All 1,495 resolved source audio paths exist"
    )

    return source


# ============================================================================
# EXACT SHA-256 DUPLICATE AUDIT
# ============================================================================

def locate_priority3a_hash_inventory() -> Optional[Path]:

    return find_unique_file_by_candidates(
        root=PRIORITY3A_DIR,
        filenames=[
            "priority3_source_hash_inventory.csv",
            "priority3_audio_hash_inventory.csv",
            "priority3_source_audio_hash_inventory.csv",
            "priority3_exact_hash_inventory.csv",
        ],
        description="Priority 3A source hash inventory",
    )


def load_or_compute_source_hashes(
    source: pd.DataFrame,
) -> pd.DataFrame:

    section("LOADING PRIORITY 3A EXACT-DUPLICATE BASELINE")

    inventory_path = locate_priority3a_hash_inventory()

    if inventory_path is not None:

        hash_table = pd.read_csv(
            inventory_path
        )

        log(
            f"Priority 3A source hash inventory rows: "
            f"{len(hash_table)}"
        )

        try:
            id_column = resolve_column(
                hash_table,
                [
                    "recording_id",
                    "id",
                ],
                "source hash recording ID",
            )

            dataset_column = resolve_column(
                hash_table,
                [
                    "dataset",
                    "source_dataset",
                    "resolved_dataset",
                ],
                "source hash dataset",
            )

            hash_column = resolve_column(
                hash_table,
                [
                    "sha256",
                    "sha_256",
                    "sha256_hash",
                    "file_sha256",
                ],
                "source SHA-256",
            )

            hash_table = hash_table.copy()

            hash_table["_recording_id"] = (
                hash_table[id_column]
                .astype(str)
                .str.strip()
            )

            hash_table["_dataset"] = (
                hash_table[dataset_column]
                .apply(normalize_dataset_name)
            )

            hash_table["_sha256"] = (
                hash_table[hash_column]
                .astype(str)
                .str.strip()
                .str.lower()
            )

            if set(
                source["_recording_id"]
            ).issubset(
                set(hash_table["_recording_id"])
            ):

                source = source.copy()

                hash_lookup = (
                    hash_table[
                        [
                            "_recording_id",
                            "_sha256",
                        ]
                    ]
                    .drop_duplicates(
                        subset=["_recording_id"]
                    )
                    .set_index("_recording_id")[
                        "_sha256"
                    ]
                    .to_dict()
                )

                source["_sha256"] = (
                    source["_recording_id"]
                    .map(hash_lookup)
                )

                if not source["_sha256"].isna().any():

                    log(
                        "PASS | Priority 3A SHA-256 inventory "
                        "aligned to frozen recording IDs"
                    )

                    return source

        except Exception as exc:

            log(
                "WARNING | Could not safely reuse Priority 3A "
                f"hash inventory: {exc}"
            )

    # ----------------------------------------------------------------------
    # Fallback: compute SHA-256 for the frozen 1,495 recordings.
    # ----------------------------------------------------------------------

    log(
        "Priority 3A hash inventory could not be reused. "
        "Computing SHA-256 for the frozen 1,495 recordings."
    )

    hashes: List[str] = []

    for index, row in source.iterrows():

        path = Path(
            row["_resolved_source_path"]
        )

        digest = sha256_file(path)
        hashes.append(digest)

        count = index + 1

        if (
            count % LOG_PROGRESS_EVERY == 0
            or count == len(source)
        ):
            log(
                f"Computed source SHA-256: "
                f"{count}/{len(source)}"
            )

    source = source.copy()
    source["_sha256"] = hashes

    return source


def exact_duplicate_audit(
    source: pd.DataFrame,
) -> pd.DataFrame:

    records: List[Dict[str, object]] = []

    grouped = (
        source
        .groupby("_sha256", dropna=False)
    )

    for sha256_value, group in grouped:

        if pd.isna(sha256_value):
            continue

        if len(group) <= 1:
            continue

        datasets = sorted(
            group["_dataset"]
            .unique()
            .tolist()
        )

        splits = sorted(
            group["_split"]
            .unique()
            .tolist()
        )

        records.append(
            {
                "sha256": sha256_value,
                "duplicate_count": len(group),
                "datasets": "|".join(datasets),
                "splits": "|".join(splits),
                "recording_ids": "|".join(
                    group["_recording_id"]
                    .astype(str)
                    .tolist()
                ),
                "source_paths": "|".join(
                    group["_resolved_source_path"]
                    .astype(str)
                    .tolist()
                ),
                "cross_dataset_duplicate": (
                    len(datasets) > 1
                ),
                "cross_split_duplicate": (
                    len(splits) > 1
                ),
            }
        )

    result = pd.DataFrame(records)

    if result.empty:

        result = pd.DataFrame(
            columns=[
                "sha256",
                "duplicate_count",
                "datasets",
                "splits",
                "recording_ids",
                "source_paths",
                "cross_dataset_duplicate",
                "cross_split_duplicate",
            ]
        )

    return result


# ============================================================================
# NORMALIZED YAMNET REPRESENTATION
# ============================================================================

def l2_normalize_rows(
    matrix: np.ndarray,
) -> np.ndarray:

    norms = np.linalg.norm(
        matrix,
        axis=1,
        keepdims=True,
    )

    if np.any(norms <= 0):
        fail(
            "At least one representation has zero L2 norm."
        )

    return matrix / norms


# ============================================================================
# NEAREST-NEIGHBOR SCREENING
# ============================================================================

def build_cross_group_candidates(
    left_indices: np.ndarray,
    right_indices: np.ndarray,
    yamnet_matrix: np.ndarray,
    acoustic_matrix: Optional[np.ndarray],
    source: pd.DataFrame,
    group_name: str,
) -> pd.DataFrame:

    left_indices = np.asarray(
        left_indices,
        dtype=np.int64,
    )

    right_indices = np.asarray(
        right_indices,
        dtype=np.int64,
    )

    if len(left_indices) == 0 or len(right_indices) == 0:
        return pd.DataFrame()

    yamnet_normalized = l2_normalize_rows(
        yamnet_matrix
    )

    left_yamnet = yamnet_normalized[
        left_indices
    ]

    right_yamnet = yamnet_normalized[
        right_indices
    ]

    k = min(
        TOP_K,
        len(right_indices),
    )

    # ----------------------------------------------------------------------
    # YAMNet cosine nearest neighbors.
    # ----------------------------------------------------------------------

    yamnet_model = NearestNeighbors(
        n_neighbors=k,
        metric="cosine",
        algorithm="brute",
        n_jobs=1,
    )

    yamnet_model.fit(
        right_yamnet
    )

    yamnet_distances, yamnet_neighbors = (
        yamnet_model.kneighbors(
            left_yamnet,
            return_distance=True,
        )
    )

    # ----------------------------------------------------------------------
    # Acoustic nearest neighbors, if available.
    # ----------------------------------------------------------------------

    acoustic_distances = None
    acoustic_neighbors = None

    if acoustic_matrix is not None:

        left_acoustic = acoustic_matrix[
            left_indices
        ]

        right_acoustic = acoustic_matrix[
            right_indices
        ]

        acoustic_model = NearestNeighbors(
            n_neighbors=k,
            metric="euclidean",
            algorithm="brute",
            n_jobs=1,
        )

        acoustic_model.fit(
            right_acoustic
        )

        acoustic_distances, acoustic_neighbors = (
            acoustic_model.kneighbors(
                left_acoustic,
                return_distance=True,
            )
        )

    candidate_keys = set()

    rows: List[Dict[str, object]] = []

    # ----------------------------------------------------------------------
    # Add YAMNet top-k candidates.
    # ----------------------------------------------------------------------

    for left_position, left_index in enumerate(
        left_indices
    ):

        for neighbor_position in range(k):

            right_position = int(
                yamnet_neighbors[
                    left_position,
                    neighbor_position,
                ]
            )

            right_index = int(
                right_indices[right_position]
            )

            cosine_similarity = 1.0 - float(
                yamnet_distances[
                    left_position,
                    neighbor_position,
                ]
            )

            key = (
                int(left_index),
                int(right_index),
            )

            candidate_keys.add(key)

            row = {
                "screening_group": group_name,
                "left_recording_id": source.loc[
                    left_index,
                    "_recording_id",
                ],
                "right_recording_id": source.loc[
                    right_index,
                    "_recording_id",
                ],
                "left_dataset": source.loc[
                    left_index,
                    "_dataset",
                ],
                "right_dataset": source.loc[
                    right_index,
                    "_dataset",
                ],
                "left_split": source.loc[
                    left_index,
                    "_split",
                ],
                "right_split": source.loc[
                    right_index,
                    "_split",
                ],
                "yamnet_cosine": cosine_similarity,
                "yamnet_high_similarity": (
                    cosine_similarity
                    >= YAMNET_COSINE_THRESHOLD
                ),
                "acoustic_euclidean": np.nan,
                "acoustic_high_similarity": False,
                "dual_representation_candidate": False,
                "candidate_source": "yamnet_top_k",
            }

            rows.append(row)

    # ----------------------------------------------------------------------
    # Add acoustic top-k candidates.
    # ----------------------------------------------------------------------

    if (
        acoustic_matrix is not None
        and acoustic_distances is not None
        and acoustic_neighbors is not None
    ):

        for left_position, left_index in enumerate(
            left_indices
        ):

            for neighbor_position in range(k):

                right_position = int(
                    acoustic_neighbors[
                        left_position,
                        neighbor_position,
                    ]
                )

                right_index = int(
                    right_indices[right_position]
                )

                distance = float(
                    acoustic_distances[
                        left_position,
                        neighbor_position,
                    ]
                )

                key = (
                    int(left_index),
                    int(right_index),
                )

                if key in candidate_keys:

                    # Find existing row.
                    for row in rows:
                        if (
                            row["left_recording_id"]
                            == source.loc[
                                left_index,
                                "_recording_id",
                            ]
                            and
                            row["right_recording_id"]
                            == source.loc[
                                right_index,
                                "_recording_id",
                            ]
                        ):
                            row[
                                "acoustic_euclidean"
                            ] = distance

                            row[
                                "acoustic_high_similarity"
                            ] = (
                                distance
                                <= ACOUSTIC_EUCLIDEAN_THRESHOLD
                            )

                            row[
                                "dual_representation_candidate"
                            ] = (
                                bool(
                                    row[
                                        "yamnet_high_similarity"
                                    ]
                                )
                                and
                                distance
                                <= ACOUSTIC_EUCLIDEAN_THRESHOLD
                            )

                            candidate_keys.discard(
                                key
                            )

                            break

                else:

                    candidate_keys.add(key)

                    cosine_similarity = float(
                        np.dot(
                            yamnet_normalized[
                                left_index
                            ],
                            yamnet_normalized[
                                right_index
                            ],
                        )
                    )

                    rows.append(
                        {
                            "screening_group": group_name,
                            "left_recording_id": source.loc[
                                left_index,
                                "_recording_id",
                            ],
                            "right_recording_id": source.loc[
                                right_index,
                                "_recording_id",
                            ],
                            "left_dataset": source.loc[
                                left_index,
                                "_dataset",
                            ],
                            "right_dataset": source.loc[
                                right_index,
                                "_dataset",
                            ],
                            "left_split": source.loc[
                                left_index,
                                "_split",
                            ],
                            "right_split": source.loc[
                                right_index,
                                "_split",
                            ],
                            "yamnet_cosine": cosine_similarity,
                            "yamnet_high_similarity": (
                                cosine_similarity
                                >= YAMNET_COSINE_THRESHOLD
                            ),
                            "acoustic_euclidean": distance,
                            "acoustic_high_similarity": (
                                distance
                                <= ACOUSTIC_EUCLIDEAN_THRESHOLD
                            ),
                            "dual_representation_candidate": (
                                cosine_similarity
                                >= YAMNET_COSINE_THRESHOLD
                                and
                                distance
                                <= ACOUSTIC_EUCLIDEAN_THRESHOLD
                            ),
                            "candidate_source": (
                                "acoustic_top_k"
                            ),
                        }
                    )

    # ----------------------------------------------------------------------
    # For every retained pair, calculate the exact acoustic distance when
    # available. This ensures a YAMNet candidate also receives an acoustic
    # measurement even if it was not independently in the acoustic top-k.
    # ----------------------------------------------------------------------

    if acoustic_matrix is not None:

        id_to_index = {
            str(
                source.loc[index, "_recording_id"]
            ): int(index)
            for index in source.index
        }

        for row in rows:

            left_id = str(
                row["left_recording_id"]
            )

            right_id = str(
                row["right_recording_id"]
            )

            left_index = id_to_index[left_id]
            right_index = id_to_index[right_id]

            distance = float(
                np.linalg.norm(
                    acoustic_matrix[left_index]
                    - acoustic_matrix[right_index]
                )
            )

            row[
                "acoustic_euclidean"
            ] = distance

            row[
                "acoustic_high_similarity"
            ] = (
                distance
                <= ACOUSTIC_EUCLIDEAN_THRESHOLD
            )

            row[
                "dual_representation_candidate"
            ] = (
                bool(
                    row[
                        "yamnet_high_similarity"
                    ]
                )
                and
                distance
                <= ACOUSTIC_EUCLIDEAN_THRESHOLD
            )

    result = pd.DataFrame(rows)

    if result.empty:
        return result

    # Remove duplicate directional entries.
    result["_pair_key"] = (
        result["left_recording_id"].astype(str)
        + "||"
        + result["right_recording_id"].astype(str)
    )

    result = (
        result
        .drop_duplicates(
            subset=["_pair_key"]
        )
        .drop(columns=["_pair_key"])
        .reset_index(drop=True)
    )

    return result


# ============================================================================
# CROSS-DATASET SCREENING
# ============================================================================

def cross_dataset_screening(
    source: pd.DataFrame,
    yamnet_matrix: np.ndarray,
    acoustic_matrix: Optional[np.ndarray],
) -> Tuple[pd.DataFrame, pd.DataFrame]:

    section("CROSS-DATASET NEAR-DUPLICATE SCREENING")

    fsc_indices = np.asarray(
        source.index[
            source["_dataset"] == "FSC22"
        ],
        dtype=np.int64,
    )

    esc_indices = np.asarray(
        source.index[
            source["_dataset"] == "ESC-50"
        ],
        dtype=np.int64,
    )

    log(
        f"FSC22 recordings in frozen population: "
        f"{len(fsc_indices)}"
    )

    log(
        f"ESC-50 recordings in frozen population: "
        f"{len(esc_indices)}"
    )

    forward = build_cross_group_candidates(
        left_indices=fsc_indices,
        right_indices=esc_indices,
        yamnet_matrix=yamnet_matrix,
        acoustic_matrix=acoustic_matrix,
        source=source,
        group_name="FSC22_vs_ESC50",
    )

    reverse = build_cross_group_candidates(
        left_indices=esc_indices,
        right_indices=fsc_indices,
        yamnet_matrix=yamnet_matrix,
        acoustic_matrix=acoustic_matrix,
        source=source,
        group_name="ESC50_vs_FSC22",
    )

    combined = pd.concat(
        [forward, reverse],
        ignore_index=True,
    )

    if combined.empty:
        fail(
            "Cross-dataset screening produced no candidate pairs."
        )

    # Canonical unordered pair.
    combined["_pair_a"] = combined[
        [
            "left_recording_id",
            "right_recording_id",
        ]
    ].min(axis=1)

    combined["_pair_b"] = combined[
        [
            "left_recording_id",
            "right_recording_id",
        ]
    ].max(axis=1)

    combined["_pair_key"] = (
        combined["_pair_a"].astype(str)
        + "||"
        + combined["_pair_b"].astype(str)
    )

    combined = (
        combined
        .sort_values(
            [
                "_pair_key",
                "yamnet_cosine",
            ],
            ascending=[
                True,
                False,
            ],
        )
        .drop_duplicates(
            subset=["_pair_key"]
        )
        .reset_index(drop=True)
    )

    combined = combined.drop(
        columns=[
            "_pair_a",
            "_pair_b",
            "_pair_key",
        ]
    )

    log(
        "Unique cross-dataset candidate pairs after "
        f"top-{TOP_K} union: {len(combined)}"
    )

    screening_path = (
        TABLE_DIR
        / "priority3_cross_dataset_nearest_neighbors.csv"
    )

    combined.to_csv(
        screening_path,
        index=False,
    )

    log(
        f"Saved cross-dataset screening table: "
        f"{screening_path}"
    )

    candidate_table = combined[
        combined[
            "dual_representation_candidate"
        ].astype(bool)
    ].copy()

    candidate_path = (
        TABLE_DIR
        / "priority3_cross_dataset_near_duplicate_candidates.csv"
    )

    candidate_table.to_csv(
        candidate_path,
        index=False,
    )

    log(
        f"Saved cross-dataset candidate table: "
        f"{candidate_path}"
    )

    return combined, candidate_table


# ============================================================================
# CROSS-SPLIT SCREENING
# ============================================================================

def cross_split_screening(
    source: pd.DataFrame,
    yamnet_matrix: np.ndarray,
    acoustic_matrix: Optional[np.ndarray],
) -> Tuple[pd.DataFrame, pd.DataFrame]:

    section("CROSS-SPLIT NEAR-DUPLICATE SCREENING")

    all_results: List[pd.DataFrame] = []

    datasets = [
        "FSC22",
        "ESC-50",
    ]

    split_pairs = [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ]

    for dataset_name in datasets:

        for left_split, right_split in split_pairs:

            left_indices = np.asarray(
                source.index[
                    (
                        source["_dataset"]
                        == dataset_name
                    )
                    &
                    (
                        source["_split"]
                        == left_split
                    )
                ],
                dtype=np.int64,
            )

            right_indices = np.asarray(
                source.index[
                    (
                        source["_dataset"]
                        == dataset_name
                    )
                    &
                    (
                        source["_split"]
                        == right_split
                    )
                ],
                dtype=np.int64,
            )

            if (
                len(left_indices) == 0
                or len(right_indices) == 0
            ):
                continue

            group_name = (
                f"{dataset_name}_"
                f"{left_split}_vs_"
                f"{right_split}"
            )

            log(
                f"Screening {group_name}: "
                f"{len(left_indices)} x "
                f"{len(right_indices)}"
            )

            result = build_cross_group_candidates(
                left_indices=left_indices,
                right_indices=right_indices,
                yamnet_matrix=yamnet_matrix,
                acoustic_matrix=acoustic_matrix,
                source=source,
                group_name=group_name,
            )

            if not result.empty:
                all_results.append(result)

    if not all_results:
        fail(
            "Cross-split screening produced no candidate pairs."
        )

    combined = pd.concat(
        all_results,
        ignore_index=True,
    )

    combined["_pair_a"] = combined[
        [
            "left_recording_id",
            "right_recording_id",
        ]
    ].min(axis=1)

    combined["_pair_b"] = combined[
        [
            "left_recording_id",
            "right_recording_id",
        ]
    ].max(axis=1)

    combined["_pair_key"] = (
        combined["_pair_a"].astype(str)
        + "||"
        + combined["_pair_b"].astype(str)
    )

    combined = (
        combined
        .sort_values(
            [
                "_pair_key",
                "yamnet_cosine",
            ],
            ascending=[
                True,
                False,
            ],
        )
        .drop_duplicates(
            subset=["_pair_key"]
        )
        .reset_index(drop=True)
    )

    combined = combined.drop(
        columns=[
            "_pair_a",
            "_pair_b",
            "_pair_key",
        ]
    )

    screening_path = (
        TABLE_DIR
        / "priority3_cross_split_nearest_neighbors.csv"
    )

    combined.to_csv(
        screening_path,
        index=False,
    )

    log(
        f"Saved cross-split screening table: "
        f"{screening_path}"
    )

    candidate_table = combined[
        combined[
            "dual_representation_candidate"
        ].astype(bool)
    ].copy()

    candidate_path = (
        TABLE_DIR
        / "priority3_cross_split_near_duplicate_candidates.csv"
    )

    candidate_table.to_csv(
        candidate_path,
        index=False,
    )

    log(
        f"Saved cross-split candidate table: "
        f"{candidate_path}"
    )

    return combined, candidate_table


# ============================================================================
# SUMMARY
# ============================================================================

def build_summary(
    source: pd.DataFrame,
    exact_duplicates: pd.DataFrame,
    cross_dataset_screening_table: pd.DataFrame,
    cross_dataset_candidates: pd.DataFrame,
    cross_split_screening_table: pd.DataFrame,
    cross_split_candidates: pd.DataFrame,
    acoustic_available: bool,
) -> pd.DataFrame:

    cross_dataset_high_yamnet = int(
        cross_dataset_screening_table[
            "yamnet_high_similarity"
        ].astype(bool).sum()
    )

    cross_dataset_high_acoustic = int(
        cross_dataset_screening_table[
            "acoustic_high_similarity"
        ].astype(bool).sum()
    )

    cross_dataset_dual = int(
        len(cross_dataset_candidates)
    )

    cross_split_high_yamnet = int(
        cross_split_screening_table[
            "yamnet_high_similarity"
        ].astype(bool).sum()
    )

    cross_split_high_acoustic = int(
        cross_split_screening_table[
            "acoustic_high_similarity"
        ].astype(bool).sum()
    )

    cross_split_dual = int(
        len(cross_split_candidates)
    )

    cross_dataset_exact = int(
        exact_duplicates[
            "cross_dataset_duplicate"
        ].astype(bool).sum()
    )

    cross_split_exact = int(
        exact_duplicates[
            "cross_split_duplicate"
        ].astype(bool).sum()
    )

    summary_rows = [
        {
            "metric": "frozen_total_recordings",
            "value": EXPECTED_TOTAL,
        },
        {
            "metric": "frozen_train_recordings",
            "value": EXPECTED_TRAIN,
        },
        {
            "metric": "frozen_validation_recordings",
            "value": EXPECTED_VALIDATION,
        },
        {
            "metric": "frozen_test_recordings",
            "value": EXPECTED_TEST,
        },
        {
            "metric": "fsc22_recordings",
            "value": EXPECTED_SOURCE_COUNTS["FSC22"],
        },
        {
            "metric": "esc50_recordings",
            "value": EXPECTED_SOURCE_COUNTS["ESC-50"],
        },
        {
            "metric": "yamnet_dimension",
            "value": EXPECTED_YAMNET_DIM,
        },
        {
            "metric": "acoustic_dimension",
            "value": (
                EXPECTED_ACOUSTIC_DIM
                if acoustic_available
                else "not_available"
            ),
        },
        {
            "metric": "acoustic_similarity_available",
            "value": acoustic_available,
        },
        {
            "metric": "top_k_per_representation",
            "value": TOP_K,
        },
        {
            "metric": "yamnet_cosine_screening_threshold",
            "value": YAMNET_COSINE_THRESHOLD,
        },
        {
            "metric": "acoustic_euclidean_screening_threshold",
            "value": ACOUSTIC_EUCLIDEAN_THRESHOLD,
        },
        {
            "metric": "exact_duplicate_groups_total",
            "value": len(exact_duplicates),
        },
        {
            "metric": "exact_cross_dataset_duplicate_groups",
            "value": cross_dataset_exact,
        },
        {
            "metric": "exact_cross_split_duplicate_groups",
            "value": cross_split_exact,
        },
        {
            "metric": "cross_dataset_screened_pairs",
            "value": len(
                cross_dataset_screening_table
            ),
        },
        {
            "metric": "cross_dataset_high_yamnet_pairs",
            "value": cross_dataset_high_yamnet,
        },
        {
            "metric": "cross_dataset_high_acoustic_pairs",
            "value": cross_dataset_high_acoustic,
        },
        {
            "metric": "cross_dataset_dual_representation_candidates",
            "value": cross_dataset_dual,
        },
        {
            "metric": "cross_split_screened_pairs",
            "value": len(
                cross_split_screening_table
            ),
        },
        {
            "metric": "cross_split_high_yamnet_pairs",
            "value": cross_split_high_yamnet,
        },
        {
            "metric": "cross_split_high_acoustic_pairs",
            "value": cross_split_high_acoustic,
        },
        {
            "metric": "cross_split_dual_representation_candidates",
            "value": cross_split_dual,
        },
    ]

    summary = pd.DataFrame(
        summary_rows
    )

    summary_path = (
        TABLE_DIR
        / "priority3_near_duplicate_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    log(
        f"Saved summary: {summary_path}"
    )

    return summary


# ============================================================================
# SOURCE EXPORT
# ============================================================================

def export_source_attribution(
    source: pd.DataFrame,
) -> Path:

    section("EXPORTING SOURCE ATTRIBUTION AUDIT TABLE")

    # ----------------------------------------------------------------------
    # CRITICAL FIX:
    #
    # "_split" is now explicitly created by joining YAMNet Embeddings split metadata
    # inside load_priority3a_source_attribution().
    #
    # Therefore this export is safe.
    # ----------------------------------------------------------------------

    export_columns = [
        "_recording_id",
        "_dataset",
        "_split",
        "_source_path",
        "_resolved_source_path",
        "_sha256",
    ]

    missing_columns = [
        column
        for column in export_columns
        if column not in source.columns
    ]

    if missing_columns:
        fail(
            "Source export is missing expected generated columns: "
            f"{missing_columns}"
        )

    source_export = source[
        export_columns
    ].copy()

    source_export = source_export.rename(
        columns={
            "_recording_id": "recording_id",
            "_dataset": "resolved_dataset",
            "_split": "split",
            "_source_path": "source_path_from_priority3a",
            "_resolved_source_path": "resolved_source_path",
            "_sha256": "sha256",
        }
    )

    output_path = (
        TABLE_DIR
        / "priority3_source_attribution_audit.csv"
    )

    source_export.to_csv(
        output_path,
        index=False,
    )

    log(
        f"Saved source attribution audit: {output_path}"
    )

    return output_path


# ============================================================================
# VERIFICATION
# ============================================================================

def build_verification_table(
    source: pd.DataFrame,
    exact_duplicates: pd.DataFrame,
    cross_dataset_screening: pd.DataFrame,
    cross_dataset_candidates: pd.DataFrame,
    cross_split_screening: pd.DataFrame,
    cross_split_candidates: pd.DataFrame,
    yamnet_matrix: np.ndarray,
    acoustic_matrix: Optional[np.ndarray],
) -> pd.DataFrame:

    checks = []

    def add_check(
        name: str,
        passed: bool,
        observed,
        expected,
    ) -> None:

        checks.append(
            {
                "check": name,
                "status": "PASS" if passed else "FAIL",
                "observed": observed,
                "expected": expected,
            }
        )

    add_check(
        "project_total_recordings",
        len(source) == EXPECTED_TOTAL,
        len(source),
        EXPECTED_TOTAL,
    )

    add_check(
        "fsc22_source_count",
        int(
            (
                source["_dataset"] == "FSC22"
            ).sum()
        ) == EXPECTED_SOURCE_COUNTS["FSC22"],
        int(
            (
                source["_dataset"] == "FSC22"
            ).sum()
        ),
        EXPECTED_SOURCE_COUNTS["FSC22"],
    )

    add_check(
        "esc50_source_count",
        int(
            (
                source["_dataset"] == "ESC-50"
            ).sum()
        ) == EXPECTED_SOURCE_COUNTS["ESC-50"],
        int(
            (
                source["_dataset"] == "ESC-50"
            ).sum()
        ),
        EXPECTED_SOURCE_COUNTS["ESC-50"],
    )

    split_counts = (
        source["_split"]
        .value_counts()
        .to_dict()
    )

    add_check(
        "train_count",
        split_counts.get("train", 0)
        == EXPECTED_TRAIN,
        split_counts.get("train", 0),
        EXPECTED_TRAIN,
    )

    add_check(
        "validation_count",
        split_counts.get("validation", 0)
        == EXPECTED_VALIDATION,
        split_counts.get("validation", 0),
        EXPECTED_VALIDATION,
    )

    add_check(
        "test_count",
        split_counts.get("test", 0)
        == EXPECTED_TEST,
        split_counts.get("test", 0),
        EXPECTED_TEST,
    )

    add_check(
        "yamnet_matrix_shape",
        yamnet_matrix.shape
        == (
            EXPECTED_TOTAL,
            EXPECTED_YAMNET_DIM,
        ),
        str(yamnet_matrix.shape),
        str(
            (
                EXPECTED_TOTAL,
                EXPECTED_YAMNET_DIM,
            )
        ),
    )

    acoustic_shape_expected = (
        (
            EXPECTED_TOTAL,
            EXPECTED_ACOUSTIC_DIM,
        )
        if acoustic_matrix is not None
        else "not loaded"
    )

    acoustic_shape_observed = (
        str(acoustic_matrix.shape)
        if acoustic_matrix is not None
        else "not loaded"
    )

    add_check(
        "acoustic_matrix_shape",
        (
            acoustic_matrix is not None
            and acoustic_matrix.shape
            == (
                EXPECTED_TOTAL,
                EXPECTED_ACOUSTIC_DIM,
            )
        )
        or acoustic_matrix is None,
        acoustic_shape_observed,
        str(acoustic_shape_expected),
    )

    cross_dataset_exact = int(
        exact_duplicates[
            "cross_dataset_duplicate"
        ].astype(bool).sum()
    )

    add_check(
        "exact_cross_dataset_duplicate_groups",
        cross_dataset_exact == 0,
        cross_dataset_exact,
        0,
    )

    # This is a screening audit, so a non-zero candidate count is not a
    # verification failure.
    add_check(
        "cross_dataset_screening_completed",
        len(cross_dataset_screening) > 0,
        len(cross_dataset_screening),
        "> 0",
    )

    add_check(
        "cross_split_screening_completed",
        len(cross_split_screening) > 0,
        len(cross_split_screening),
        "> 0",
    )

    add_check(
        "no_nan_yamnet",
        bool(np.isfinite(yamnet_matrix).all()),
        bool(np.isfinite(yamnet_matrix).all()),
        True,
    )

    if acoustic_matrix is not None:
        add_check(
            "no_nan_acoustic",
            bool(np.isfinite(acoustic_matrix).all()),
            bool(np.isfinite(acoustic_matrix).all()),
            True,
        )

    verification = pd.DataFrame(
        checks
    )

    verification_path = (
        TABLE_DIR
        / "priority3_verification.csv"
    )

    verification.to_csv(
        verification_path,
        index=False,
    )

    log(
        f"Saved verification table: "
        f"{verification_path}"
    )

    failed = verification[
        verification["status"] == "FAIL"
    ]

    if not failed.empty:
        fail(
            "Priority 3B verification failed:\n"
            f"{failed.to_string(index=False)}"
        )

    log(
        "PASS | Priority 3B verification"
    )

    return verification


# ============================================================================
# CONFIGURATION
# ============================================================================

def save_configuration(
    acoustic_available: bool,
) -> Path:

    config = {
        "analysis_name": (
            "Priority 3B - Cross-Dataset Near-Duplicate Audit"
        ),
        "project_root": str(PROJECT_ROOT),
        "frozen_protocol": {
            "total_recordings": EXPECTED_TOTAL,
            "train": EXPECTED_TRAIN,
            "validation": EXPECTED_VALIDATION,
            "test": EXPECTED_TEST,
            "classes": EXPECTED_CLASSES,
            "sources": EXPECTED_SOURCE_COUNTS,
        },
        "representations": {
            "yamnet_dimension": EXPECTED_YAMNET_DIM,
            "acoustic_dimension": (
                EXPECTED_ACOUSTIC_DIM
                if acoustic_available
                else None
            ),
            "acoustic_similarity_available": (
                acoustic_available
            ),
        },
        "screening": {
            "top_k": TOP_K,
            "yamnet_cosine_threshold": (
                YAMNET_COSINE_THRESHOLD
            ),
            "acoustic_euclidean_threshold": (
                ACOUSTIC_EUCLIDEAN_THRESHOLD
            ),
            "threshold_interpretation": (
                "screening thresholds only; "
                "not independently validated duplicate definitions"
            ),
        },
        "data_handling": {
            "training": (
                "no training performed"
            ),
            "scaler_fitting": (
                "no scaler fitting performed"
            ),
            "model_selection": (
                "no model selection performed"
            ),
            "split_modification": (
                "no split modification performed"
            ),
            "test_retraining": (
                "no retraining performed"
            ),
        },
        "source_schema": {
            "dataset_column": "resolved_dataset",
            "source_path_column": "resolved_source_path",
            "split_source": (
                "YAMNet Embeddings manifest joined by recording_id"
            ),
        },
        "embedding_schema": {
            "path_column": "embedding_path",
            "path_column_interpretation": (
                "column value is resolved as a filesystem path"
            ),
        },
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "platform": platform.platform(),
        },
    }

    path = (
        CONFIG_DIR
        / "priority3_near_duplicate_audit_config.json"
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            config,
            handle,
            indent=2,
        )

    log(
        f"Saved configuration: {path}"
    )

    return path


# ============================================================================
# REPORT
# ============================================================================

def save_report(
    source: pd.DataFrame,
    exact_duplicates: pd.DataFrame,
    cross_dataset_screening: pd.DataFrame,
    cross_dataset_candidates: pd.DataFrame,
    cross_split_screening: pd.DataFrame,
    cross_split_candidates: pd.DataFrame,
    acoustic_available: bool,
) -> Path:

    cross_dataset_exact = int(
        exact_duplicates[
            "cross_dataset_duplicate"
        ].astype(bool).sum()
    )

    cross_split_exact = int(
        exact_duplicates[
            "cross_split_duplicate"
        ].astype(bool).sum()
    )

    cross_dataset_high_yamnet = int(
        cross_dataset_screening[
            "yamnet_high_similarity"
        ].astype(bool).sum()
    )

    cross_dataset_high_acoustic = int(
        cross_dataset_screening[
            "acoustic_high_similarity"
        ].astype(bool).sum()
    )

    cross_dataset_dual = int(
        len(cross_dataset_candidates)
    )

    cross_split_high_yamnet = int(
        cross_split_screening[
            "yamnet_high_similarity"
        ].astype(bool).sum()
    )

    cross_split_high_acoustic = int(
        cross_split_screening[
            "acoustic_high_similarity"
        ].astype(bool).sum()
    )

    cross_split_dual = int(
        len(cross_split_candidates)
    )

    lines = [
        "Priority 3B - Cross-Dataset Near-Duplicate Audit",
        "=" * 72,
        "",
        "Purpose",
        "-------",
        (
            "Audit the frozen 1,495-recording Common-13 population "
            "for exact and representation-level near-duplicate "
            "evidence across FSC22 and ESC-50, and across train/"
            "validation/test splits within each source dataset."
        ),
        "",
        "Frozen population",
        "-----------------",
        f"Total recordings: {EXPECTED_TOTAL}",
        f"Train: {EXPECTED_TRAIN}",
        f"Validation: {EXPECTED_VALIDATION}",
        f"Test: {EXPECTED_TEST}",
        f"FSC22: {EXPECTED_SOURCE_COUNTS['FSC22']}",
        f"ESC-50: {EXPECTED_SOURCE_COUNTS['ESC-50']}",
        "",
        "Exact duplicate audit",
        "----------------------",
        f"Exact duplicate groups: {len(exact_duplicates)}",
        (
            "Exact cross-dataset duplicate groups: "
            f"{cross_dataset_exact}"
        ),
        (
            "Exact cross-split duplicate groups: "
            f"{cross_split_exact}"
        ),
        "",
        "Representation-level screening",
        "--------------------------------",
        f"YAMNet dimension: {EXPECTED_YAMNET_DIM}",
        (
            f"Acoustic representation available: "
            f"{acoustic_available}"
        ),
        f"Top-k per representation: {TOP_K}",
        (
            "YAMNet cosine screening threshold: "
            f"{YAMNET_COSINE_THRESHOLD}"
        ),
        (
            "Acoustic Euclidean screening threshold: "
            f"{ACOUSTIC_EUCLIDEAN_THRESHOLD}"
        ),
        "",
        "Cross-dataset",
        "--------------",
        (
            "Unique screened candidate pairs: "
            f"{len(cross_dataset_screening)}"
        ),
        (
            "High YAMNet similarity pairs: "
            f"{cross_dataset_high_yamnet}"
        ),
        (
            "High acoustic similarity pairs: "
            f"{cross_dataset_high_acoustic}"
        ),
        (
            "Dual-representation near-duplicate candidates: "
            f"{cross_dataset_dual}"
        ),
        "",
        "Cross-split",
        "-----------",
        (
            "Unique screened candidate pairs: "
            f"{len(cross_split_screening)}"
        ),
        (
            "High YAMNet similarity pairs: "
            f"{cross_split_high_yamnet}"
        ),
        (
            "High acoustic similarity pairs: "
            f"{cross_split_high_acoustic}"
        ),
        (
            "Dual-representation near-duplicate candidates: "
            f"{cross_split_dual}"
        ),
        "",
        "Interpretation",
        "--------------",
        (
            "The representation-level thresholds are screening "
            "criteria rather than independently validated definitions "
            "of duplicate audio. Candidate pairs require manual or "
            "additional source-level review before being described "
            "as confirmed near-duplicates."
        ),
        "",
        (
            "Exact SHA-256 equality provides evidence of byte-identical "
            "audio. Representation-level similarity is not equivalent "
            "to byte identity and may reflect acoustically similar but "
            "independent recordings."
        ),
        "",
        "Data integrity",
        "---------------",
        (
            "The audit consumed frozen YAMNet Embeddings YAMNet embeddings, "
            "frozen Acoustic Feature Scaling acoustic features, frozen YAMNet Embeddings split "
            "assignments, and Priority 3A source attribution."
        ),
        (
            "No model training, scaler fitting, model selection, "
            "split modification, or test-set retraining was performed."
        ),
        "",
    ]

    path = (
        REPORT_DIR
        / "priority3_near_duplicate_audit_report.txt"
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as handle:
        handle.write(
            "\n".join(lines)
        )

    log(
        f"Saved report: {path}"
    )

    return path


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:

    setup_logging()

    section(
        "Priority 3B - Cross-Dataset Near-Duplicate Audit"
    )

    log(
        f"Python version: {platform.python_version()}"
    )

    log(
        f"NumPy version: {np.__version__}"
    )

    log(
        f"Pandas version: {pd.__version__}"
    )

    log(
        f"scikit-learn version: {sklearn.__version__}"
    )

    section("INITIALIZING OUTPUT DIRECTORIES")

    for directory in [
        TABLE_DIR,
        CONFIG_DIR,
        REPORT_DIR,
        LOG_DIR,
    ]:
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    verify_project_root()

    # ----------------------------------------------------------------------
    # YAMNet Embeddings
    # ----------------------------------------------------------------------

    yamnet_embeddings_manifest = load_yamnet_embeddings_manifest()

    yamnet_embeddings_manifest = resolve_yamnet_embeddings_embedding_paths(
        yamnet_embeddings_manifest
    )

    global YAMNET_EMBEDDINGS_ID_ORDER

    YAMNET_EMBEDDINGS_ID_ORDER = (
        yamnet_embeddings_manifest["_recording_id"]
        .astype(str)
        .tolist()
    )

    # ----------------------------------------------------------------------
    # Priority 3A
    # ----------------------------------------------------------------------

    source = load_priority3a_source_attribution(
        yamnet_embeddings_manifest
    )

    source = verify_source_paths(
        source
    )

    # Reorder Priority 3A source table to exactly match YAMNet Embeddings order.
    source_lookup = {
        recording_id: index
        for index, recording_id
        in enumerate(
            source["_recording_id"]
            .astype(str)
            .tolist()
        )
    }

    source_reorder_indices = [
        source_lookup[recording_id]
        for recording_id in YAMNET_EMBEDDINGS_ID_ORDER
    ]

    source = (
        source.iloc[
            source_reorder_indices
        ]
        .reset_index(drop=True)
    )

    # Reset index because representation matrices use this exact order.
    source.index = np.arange(
        len(source)
    )

    # ----------------------------------------------------------------------
    # YAMNet
    # ----------------------------------------------------------------------

    _, yamnet_matrix = load_yamnet_embeddings(
        yamnet_embeddings_manifest
    )

    # ----------------------------------------------------------------------
    # Acoustic Feature Scaling acoustic representation
    # ----------------------------------------------------------------------

    acoustic_artifacts = (
        locate_acoustic_feature_scaling_acoustic_artifacts()
    )

    acoustic_matrix = acoustic_artifacts[
        "matrix"
    ]

    acoustic_available = (
        acoustic_matrix is not None
    )

    # ----------------------------------------------------------------------
    # Exact duplicate baseline
    # ----------------------------------------------------------------------

    source = load_or_compute_source_hashes(
        source
    )

    exact_duplicates = exact_duplicate_audit(
        source
    )

    exact_path = (
        TABLE_DIR
        / "priority3_exact_duplicate_audit.csv"
    )

    exact_duplicates.to_csv(
        exact_path,
        index=False,
    )

    log(
        f"Saved exact duplicate audit: {exact_path}"
    )

    # ----------------------------------------------------------------------
    # Cross-dataset screening
    # ----------------------------------------------------------------------

    (
        cross_dataset_screening_table,
        cross_dataset_candidates,
    ) = cross_dataset_screening(
        source=source,
        yamnet_matrix=yamnet_matrix,
        acoustic_matrix=acoustic_matrix,
    )

    # ----------------------------------------------------------------------
    # Cross-split screening
    # ----------------------------------------------------------------------

    (
        cross_split_screening_table,
        cross_split_candidates,
    ) = cross_split_screening(
        source=source,
        yamnet_matrix=yamnet_matrix,
        acoustic_matrix=acoustic_matrix,
    )

    # ----------------------------------------------------------------------
    # Summary
    # ----------------------------------------------------------------------

    build_summary(
        source=source,
        exact_duplicates=exact_duplicates,
        cross_dataset_screening_table=(
            cross_dataset_screening_table
        ),
        cross_dataset_candidates=(
            cross_dataset_candidates
        ),
        cross_split_screening_table=(
            cross_split_screening_table
        ),
        cross_split_candidates=(
            cross_split_candidates
        ),
        acoustic_available=acoustic_available,
    )

    # ----------------------------------------------------------------------
    # Source attribution export
    #
    # This is where the previous run failed.
    # The split now comes from the YAMNet Embeddings manifest and is guaranteed to
    # exist in source["_split"].
    # ----------------------------------------------------------------------

    export_source_attribution(
        source
    )

    # ----------------------------------------------------------------------
    # Verification
    # ----------------------------------------------------------------------

    verification = build_verification_table(
        source=source,
        exact_duplicates=exact_duplicates,
        cross_dataset_screening=(
            cross_dataset_screening_table
        ),
        cross_dataset_candidates=(
            cross_dataset_candidates
        ),
        cross_split_screening=(
            cross_split_screening_table
        ),
        cross_split_candidates=(
            cross_split_candidates
        ),
        yamnet_matrix=yamnet_matrix,
        acoustic_matrix=acoustic_matrix,
    )

    # ----------------------------------------------------------------------
    # Config
    # ----------------------------------------------------------------------

    save_configuration(
        acoustic_available=acoustic_available
    )

    # ----------------------------------------------------------------------
    # Report
    # ----------------------------------------------------------------------

    save_report(
        source=source,
        exact_duplicates=exact_duplicates,
        cross_dataset_screening=(
            cross_dataset_screening_table
        ),
        cross_dataset_candidates=(
            cross_dataset_candidates
        ),
        cross_split_screening=(
            cross_split_screening_table
        ),
        cross_split_candidates=(
            cross_split_candidates
        ),
        acoustic_available=acoustic_available,
    )

    # ----------------------------------------------------------------------
    # Final console summary
    # ----------------------------------------------------------------------

    section(
        "PRIORITY 3B COMPLETE"
    )

    cross_dataset_exact = int(
        exact_duplicates[
            "cross_dataset_duplicate"
        ].astype(bool).sum()
    )

    cross_split_exact = int(
        exact_duplicates[
            "cross_split_duplicate"
        ].astype(bool).sum()
    )

    log(
        f"Exact cross-dataset duplicate groups: "
        f"{cross_dataset_exact}"
    )

    log(
        f"Exact cross-split duplicate groups: "
        f"{cross_split_exact}"
    )

    log(
        f"Cross-dataset screened pairs: "
        f"{len(cross_dataset_screening_table)}"
    )

    log(
        f"Cross-dataset dual-representation candidates: "
        f"{len(cross_dataset_candidates)}"
    )

    log(
        f"Cross-split screened pairs: "
        f"{len(cross_split_screening_table)}"
    )

    log(
        f"Cross-split dual-representation candidates: "
        f"{len(cross_split_candidates)}"
    )

    log(
        f"Output directory: {PRIORITY3B_DIR}"
    )

    log(
        "PASS | Priority 3B completed successfully."
    )


if __name__ == "__main__":
    try:
        main()

    except Exception:

        if LOGGER is not None:
            log("Priority 3B failed.")
            LOGGER.error(
                traceback.format_exc()
            )

        else:
            traceback.print_exc()

        raise