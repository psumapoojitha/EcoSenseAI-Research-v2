from __future__ import annotations

import hashlib
import json
import logging
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd


# ============================================================
# Priority 3A - Exact Source Identity Resolution
# ============================================================
#
# Purpose:
#   Resolve frozen YAMNet Embeddings recording_id values back to the
#   original FSC22 / ESC-50 source audio files.
#
# Frozen YAMNet Embeddings schema:
#   recording_id
#   source_filename
#   unified_class
#   split
#   cache_path
#   embedding_path
#   yamnet_embedding_frames
#   yamnet_embedding_dimension
#   embedding_pooling
#   embedding_min
#   embedding_max
#   embedding_mean
#   embedding_std
#   status
#
# Important:
#   source_filename is allowed to contain missing values.
#   It is metadata and is NOT required for exact identity
#   resolution.
#
# Exact cache identity:
#
#   SHA1(
#       str(Path(audio_path).resolve()).encode("utf-8")
#   )
#
# The resulting 40-character hexadecimal identifier is matched
# against YAMNet Embeddings recording_id.
#
# No:
#   - dataset membership guessing
#   - split modification
#   - feature extraction
#   - model training
#   - scaler fitting
#   - model selection
#   - test-set tuning
#
# ============================================================


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(
    __import__("os").environ.get("ECOSENSE_ROOT", ".")
)

DATASETS_ROOT = PROJECT_ROOT / "datasets"

FSC22_CANDIDATES = [
    DATASETS_ROOT / "FSC22",
    DATASETS_ROOT / "fsc22",
]

ESC50_CANDIDATES = [
    DATASETS_ROOT / "ESC50",
    DATASETS_ROOT / "esc50",
]

YAMNET_EMBEDDINGS_CANDIDATES = [
    DATASETS_ROOT
    / "analysis"
    / "yamnet_embeddings"
    / "yamnet_embedding_manifest.csv",
]

AST_BASELINE_CANDIDATES = [
    DATASETS_ROOT
    / "analysis"
    / "ast_baseline"
    / "ast_baseline_feature_manifest.csv",

    DATASETS_ROOT
    / "analysis"
    / "ast_baseline_feature_extraction_classification"
    / "ast_baseline_feature_manifest.csv",
]

OUTPUT_DIR = (
    DATASETS_ROOT
    / "analysis"
    / "priority3_cross_dataset_leakage_analysis"
)

TABLE_DIR = OUTPUT_DIR / "tables"
CONFIG_DIR = OUTPUT_DIR / "config"
REPORT_DIR = OUTPUT_DIR / "reports"
LOG_DIR = OUTPUT_DIR / "logs"


# Frozen protocol
EXPECTED_TOTAL = 1495
EXPECTED_TRAIN = 988
EXPECTED_VALIDATION = 247
EXPECTED_TEST = 260
EXPECTED_CLASSES = 13

EXPECTED_CLASSES_LIST = [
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


AUDIO_EXTENSIONS = {
    ".wav",
    ".wave",
    ".flac",
    ".mp3",
    ".ogg",
    ".m4a",
    ".aac",
    ".wma",
    ".aiff",
    ".aif",
    ".au",
    ".opus",
}


# ============================================================
# LOGGING
# ============================================================

def setup_logging() -> logging.Logger:

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    TABLE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    CONFIG_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    LOG_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    log_path = (
        LOG_DIR
        / "priority3_source_identity_resolution.log"
    )

    logger = logging.getLogger(
        "priority3_source_identity_resolution"
    )

    logger.setLevel(
        logging.INFO
    )

    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )

    console_handler = logging.StreamHandler(
        sys.stdout
    )

    console_handler.setFormatter(
        formatter
    )

    file_handler = logging.FileHandler(
        log_path,
        encoding="utf-8"
    )

    file_handler.setFormatter(
        formatter
    )

    logger.addHandler(
        console_handler
    )

    logger.addHandler(
        file_handler
    )

    return logger


LOGGER = setup_logging()


# ============================================================
# GENERAL HELPERS
# ============================================================

def log(message: str = "") -> None:
    LOGGER.info(message)


def fail(message: str) -> None:
    LOGGER.error(message)
    raise RuntimeError(message)


def ensure_exists(
    path: Path,
    description: str,
) -> Path:

    if not path.exists():
        fail(
            f"{description} not found: {path}"
        )

    return path


def locate_first_existing(
    candidates: Iterable[Path],
    description: str,
) -> Path:

    candidates = list(candidates)

    for candidate in candidates:

        if candidate.exists():

            log(
                f"{description} located: {candidate}"
            )

            return candidate

    checked = "\n".join(
        f"  - {candidate}"
        for candidate in candidates
    )

    fail(
        f"{description} could not be located.\n"
        f"Checked:\n{checked}"
    )

    raise AssertionError


def sha1_cache_identity(
    audio_path: Path,
) -> str:
    """
    Exact cache identity rule used by the project.
    """

    resolved_path = str(
        audio_path.resolve()
    )

    return hashlib.sha1(
        resolved_path.encode("utf-8")
    ).hexdigest()


def sha256_file(
    path: Path,
    chunk_size: int = 1024 * 1024,
) -> str:

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        while True:

            chunk = handle.read(
                chunk_size
            )

            if not chunk:
                break

            digest.update(
                chunk
            )

    return digest.hexdigest()


def normalize_filename(
    value: object,
) -> str:

    if value is None:
        return ""

    if pd.isna(value):
        return ""

    text = str(value).strip()

    if not text:
        return ""

    return Path(text).name.casefold()


def write_dataframe(
    dataframe: pd.DataFrame,
    path: Path,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    dataframe.to_csv(
        path,
        index=False,
        encoding="utf-8"
    )


def write_json(
    data: dict,
    path: Path,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open(
        "w",
        encoding="utf-8"
    ) as handle:

        json.dump(
            data,
            handle,
            indent=2,
            ensure_ascii=False
        )


# ============================================================
# YAMNet Embeddings MANIFEST
# ============================================================

def load_yamnet_embeddings_manifest(
    yamnet_embeddings_manifest_path: Path,
) -> pd.DataFrame:

    log(
        "Loading frozen YAMNet Embeddings manifest..."
    )

    df = pd.read_csv(
        yamnet_embeddings_manifest_path
    )

    required_columns = [
        "recording_id",
        "unified_class",
        "split",
    ]

    optional_columns = [
        "source_filename",
        "cache_path",
        "embedding_path",
        "yamnet_embedding_frames",
        "yamnet_embedding_dimension",
        "embedding_pooling",
        "embedding_min",
        "embedding_max",
        "embedding_mean",
        "embedding_std",
        "status",
    ]

    missing_required = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_required:

        fail(
            "YAMNet Embeddings manifest is missing required columns: "
            + ", ".join(
                missing_required
            )
        )

    # --------------------------------------------------------
    # Ensure optional metadata columns exist.
    #
    # Missing source_filename values are legitimate for this
    # analysis. Missing COLUMN itself is also tolerated.
    # --------------------------------------------------------

    for column in optional_columns:

        if column not in df.columns:

            df[column] = pd.NA

    log(
        f"YAMNet Embeddings rows: {len(df)}"
    )

    # --------------------------------------------------------
    # Row count
    # --------------------------------------------------------

    if len(df) != EXPECTED_TOTAL:

        fail(
            f"Expected {EXPECTED_TOTAL} YAMNet Embeddings rows, "
            f"found {len(df)}."
        )

    # --------------------------------------------------------
    # Recording IDs
    # --------------------------------------------------------

    df["recording_id"] = (
        df["recording_id"]
        .astype(str)
        .str.strip()
    )

    if df["recording_id"].isna().any():

        fail(
            "YAMNet Embeddings contains missing recording_id values."
        )

    if (
        df["recording_id"]
        .duplicated()
        .any()
    ):

        duplicate_count = int(
            df["recording_id"]
            .duplicated()
            .sum()
        )

        fail(
            "YAMNet Embeddings contains duplicate recording_id "
            f"values: {duplicate_count}"
        )

    invalid_id_lengths = df[
        df["recording_id"].str.len() != 40
    ]

    if len(invalid_id_lengths) > 0:

        fail(
            "Not all YAMNet Embeddings recording_id values are "
            "40 characters long. "
            f"Invalid rows: {len(invalid_id_lengths)}"
        )

    invalid_id_chars = df[
        ~df["recording_id"].str.fullmatch(
            r"[0-9a-fA-F]{40}"
        )
    ]

    if len(invalid_id_chars) > 0:

        fail(
            "Not all YAMNet Embeddings recording_id values are "
            "valid hexadecimal SHA-1-style identifiers. "
            f"Invalid rows: {len(invalid_id_chars)}"
        )

    # --------------------------------------------------------
    # Unified class
    # --------------------------------------------------------

    if df["unified_class"].isna().any():

        fail(
            "YAMNet Embeddings contains missing unified_class values."
        )

    df["unified_class"] = (
        df["unified_class"]
        .astype(str)
        .str.strip()
    )

    classes = sorted(
        df["unified_class"]
        .unique()
        .tolist()
    )

    if len(classes) != EXPECTED_CLASSES:

        fail(
            f"Expected {EXPECTED_CLASSES} classes, "
            f"found {len(classes)}: {classes}"
        )

    if set(classes) != set(
        EXPECTED_CLASSES_LIST
    ):

        fail(
            "YAMNet Embeddings classes do not match the frozen "
            "13-class protocol.\n"
            f"Expected: {EXPECTED_CLASSES_LIST}\n"
            f"Found: {classes}"
        )

    # --------------------------------------------------------
    # Split
    # --------------------------------------------------------

    if df["split"].isna().any():

        fail(
            "YAMNet Embeddings contains missing split values."
        )

    df["split"] = (
        df["split"]
        .astype(str)
        .str.strip()
    )

    split_counts = (
        df["split"]
        .value_counts()
        .to_dict()
    )

    log(
        f"YAMNet Embeddings split counts: {split_counts}"
    )

    expected_split_counts = {
        "train": EXPECTED_TRAIN,
        "validation": EXPECTED_VALIDATION,
        "test": EXPECTED_TEST,
    }

    if split_counts != expected_split_counts:

        fail(
            "YAMNet Embeddings split counts do not match the "
            "frozen protocol.\n"
            f"Expected: {expected_split_counts}\n"
            f"Found: {split_counts}"
        )

    # --------------------------------------------------------
    # Source filename diagnostics
    # --------------------------------------------------------

    missing_source_filename = (
        df["source_filename"]
        .isna()
        |
        (
            df["source_filename"]
            .astype(str)
            .str.strip()
            .eq("")
        )
    )

    missing_source_filename_count = int(
        missing_source_filename.sum()
    )

    log(
        "YAMNet Embeddings missing source_filename values: "
        f"{missing_source_filename_count}"
    )

    if missing_source_filename_count > 0:

        log(
            "source_filename is treated as optional metadata. "
            "Exact recording identity resolution will proceed "
            "using recording_id."
        )

    else:

        log(
            "YAMNet Embeddings source_filename metadata: complete."
        )

    # --------------------------------------------------------
    # Save missing-source-filename diagnostic
    # --------------------------------------------------------

    missing_filename_df = df[
        missing_source_filename
    ].copy()

    write_dataframe(
        missing_filename_df,
        TABLE_DIR
        / "priority3_yamnet_embeddings_missing_source_filename.csv"
    )

    log(
        "YAMNet Embeddings manifest validation: PASS"
    )

    return df


# ============================================================
# AST Baseline IDENTITY CHECK
# ============================================================

def locate_ast_baseline_manifest() -> Optional[Path]:

    for candidate in AST_BASELINE_CANDIDATES:

        if candidate.exists():

            log(
                f"AST Baseline identity manifest located: "
                f"{candidate}"
            )

            return candidate

    log(
        "AST Baseline identity manifest not found in the "
        "configured candidate locations. "
        "Continuing without it."
    )

    return None


def validate_ast_baseline_identity(
    yamnet_embeddings: pd.DataFrame,
    ast_baseline_path: Optional[Path],
) -> dict:

    result = {
        "manifest_found": False,
        "rows": None,
        "identity_matches_yamnet_embeddings": None,
        "error": "",
    }

    if ast_baseline_path is None:
        return result

    try:

        ast_baseline = pd.read_csv(
            ast_baseline_path
        )

        result[
            "manifest_found"
        ] = True

        result[
            "rows"
        ] = len(ast_baseline)

        if "recording_id" not in ast_baseline.columns:

            result[
                "error"
            ] = (
                "AST Baseline manifest has no recording_id column."
            )

            log(
                "AST Baseline identity check: NOT AVAILABLE"
            )

            return result

        yamnet_embeddings_ids = set(
            yamnet_embeddings["recording_id"]
        )

        ast_baseline_ids = set(
            ast_baseline["recording_id"]
            .astype(str)
            .str.strip()
        )

        matches = (
            yamnet_embeddings_ids
            ==
            ast_baseline_ids
        )

        result[
            "identity_matches_yamnet_embeddings"
        ] = matches

        if matches:

            log(
                "AST Baseline identity population matches "
                "YAMNet Embeddings: PASS"
            )

        else:

            only_yamnet_embeddings = len(
                yamnet_embeddings_ids
                -
                ast_baseline_ids
            )

            only_ast_baseline = len(
                ast_baseline_ids
                -
                yamnet_embeddings_ids
            )

            result[
                "error"
            ] = (
                f"YAMNet Embeddings-only IDs: {only_yamnet_embeddings}; "
                f"AST Baseline-only IDs: {only_ast_baseline}"
            )

            log(
                "AST Baseline identity population mismatch: WARNING"
            )

    except Exception as exc:

        result[
            "error"
        ] = str(exc)

        log(
            "AST Baseline identity verification could not "
            f"be completed: {exc}"
        )

    return result


# ============================================================
# SOURCE AUDIO DISCOVERY
# ============================================================

def discover_audio_files(
    dataset_root: Path,
) -> List[Path]:

    log(
        f"Indexing audio files under: {dataset_root}"
    )

    files: List[Path] = []

    for path in dataset_root.rglob("*"):

        if not path.is_file():
            continue

        if (
            path.suffix.casefold()
            not in AUDIO_EXTENSIONS
        ):
            continue

        files.append(
            path.resolve()
        )

    files.sort(
        key=lambda p: str(p).casefold()
    )

    log(
        f"Audio files indexed under "
        f"{dataset_root.name}: {len(files)}"
    )

    return files


# ============================================================
# EXACT SOURCE IDENTITY INDEX
# ============================================================

def build_source_identity_index(
    dataset_name: str,
    dataset_root: Path,
) -> Tuple[
    pd.DataFrame,
    Dict[str, List[dict]],
]:

    audio_files = discover_audio_files(
        dataset_root
    )

    records = []

    identity_index: Dict[
        str,
        List[dict]
    ] = defaultdict(list)

    for index, audio_path in enumerate(
        audio_files,
        start=1,
    ):

        try:

            identity = sha1_cache_identity(
                audio_path
            )

            record = {
                "dataset": dataset_name,
                "source_path": str(
                    audio_path
                ),
                "source_filename": (
                    audio_path.name
                ),
                "source_filename_normalized": (
                    normalize_filename(
                        audio_path.name
                    )
                ),
                "cache_identity_sha1": identity,
            }

            records.append(
                record
            )

            identity_index[
                identity
            ].append(
                record
            )

        except Exception as exc:

            log(
                f"WARNING: failed to index "
                f"{audio_path}: {exc}"
            )

        if index % 500 == 0:

            log(
                f"{dataset_name}: indexed "
                f"{index} audio files..."
            )

    dataframe = pd.DataFrame(
        records
    )

    if dataframe.empty:

        fail(
            f"No audio files were indexed "
            f"for {dataset_name}."
        )

    duplicate_identity_count = int(
        dataframe[
            "cache_identity_sha1"
        ]
        .duplicated(
            keep=False
        )
        .sum()
    )

    if duplicate_identity_count > 0:

        log(
            f"WARNING: {dataset_name} contains "
            f"{duplicate_identity_count} files sharing "
            "a cache identity."
        )

    log(
        f"{dataset_name} identity index complete: "
        f"{len(dataframe)} files"
    )

    return (
        dataframe,
        identity_index,
    )


# ============================================================
# EXACT SOURCE RESOLUTION
# ============================================================

def resolve_frozen_recordings(
    yamnet_embeddings: pd.DataFrame,
    fsc22_index: Dict[str, List[dict]],
    esc50_index: Dict[str, List[dict]],
) -> pd.DataFrame:

    log(
        "Resolving frozen YAMNet Embeddings recording IDs "
        "against exact source-file cache identities..."
    )

    rows = []

    for _, row in yamnet_embeddings.iterrows():

        recording_id = str(
            row["recording_id"]
        ).strip()

        source_filename_value = (
            row.get(
                "source_filename",
                pd.NA
            )
        )

        if (
            pd.isna(
                source_filename_value
            )
        ):

            source_filename = ""

        else:

            source_filename = str(
                source_filename_value
            ).strip()

        unified_class = str(
            row["unified_class"]
        ).strip()

        split = str(
            row["split"]
        ).strip()

        fsc_matches = fsc22_index.get(
            recording_id,
            []
        )

        esc_matches = esc50_index.get(
            recording_id,
            []
        )

        all_matches = (
            [
                ("FSC22", item)
                for item in fsc_matches
            ]
            +
            [
                ("ESC-50", item)
                for item in esc_matches
            ]
        )

        # ----------------------------------------------------
        # Resolution state
        # ----------------------------------------------------

        if len(all_matches) == 0:

            resolution_status = (
                "unresolved"
            )

            resolved_dataset = ""
            resolved_source_path = ""
            resolved_source_filename = ""
            identity_match_count = 0

        elif len(all_matches) == 1:

            resolution_status = (
                "resolved"
            )

            resolved_dataset = (
                all_matches[0][0]
            )

            resolved_source_path = (
                all_matches[0][1][
                    "source_path"
                ]
            )

            resolved_source_filename = (
                all_matches[0][1][
                    "source_filename"
                ]
            )

            identity_match_count = 1

        else:

            resolution_status = (
                "ambiguous"
            )

            resolved_dataset = "|".join(
                sorted(
                    {
                        dataset
                        for dataset, _ in
                        all_matches
                    }
                )
            )

            resolved_source_path = "|".join(
                item["source_path"]
                for _, item in all_matches
            )

            resolved_source_filename = "|".join(
                item["source_filename"]
                for _, item in all_matches
            )

            identity_match_count = len(
                all_matches
            )

        # ----------------------------------------------------
        # Filename validation
        #
        # Only performed if the frozen manifest actually has
        # a source filename.
        # ----------------------------------------------------

        if source_filename:

            if resolution_status == "resolved":

                source_filename_match = (
                    normalize_filename(
                        resolved_source_filename
                    )
                    ==
                    normalize_filename(
                        source_filename
                    )
                )

            elif resolution_status == "ambiguous":

                source_filename_match = any(
                    normalize_filename(
                        item["source_filename"]
                    )
                    ==
                    normalize_filename(
                        source_filename
                    )
                    for _, item
                    in all_matches
                )

            else:

                source_filename_match = ""

        else:

            source_filename_match = (
                "not_available"
            )

        rows.append(
            {
                "recording_id": recording_id,
                "source_filename": (
                    source_filename
                ),
                "unified_class": (
                    unified_class
                ),
                "split": split,
                "resolution_status": (
                    resolution_status
                ),
                "resolved_dataset": (
                    resolved_dataset
                ),
                "resolved_source_path": (
                    resolved_source_path
                ),
                "resolved_source_filename": (
                    resolved_source_filename
                ),
                "identity_match_count": (
                    identity_match_count
                ),
                "source_filename_match": (
                    source_filename_match
                ),
                "cache_identity_rule": (
                    "sha1("
                    "str(Path(audio_path).resolve())"
                    ".encode('utf-8'))"
                ),
            }
        )

    return pd.DataFrame(
        rows
    )


# ============================================================
# RESOLUTION VALIDATION
# ============================================================

def validate_resolution(
    resolved: pd.DataFrame,
) -> dict:

    counts = (
        resolved[
            "resolution_status"
        ]
        .value_counts()
        .to_dict()
    )

    resolved_count = int(
        counts.get(
            "resolved",
            0
        )
    )

    unresolved_count = int(
        counts.get(
            "unresolved",
            0
        )
    )

    ambiguous_count = int(
        counts.get(
            "ambiguous",
            0
        )
    )

    total = len(
        resolved
    )

    log(
        f"Source attribution: "
        f"resolved {resolved_count}, "
        f"unresolved {unresolved_count}, "
        f"ambiguous {ambiguous_count}"
    )

    if total != EXPECTED_TOTAL:

        fail(
            "Resolution table does not contain "
            f"the expected {EXPECTED_TOTAL} records."
        )

    if (
        resolved_count
        == EXPECTED_TOTAL
    ):

        overall_status = (
            "complete"
        )

        log(
            "Complete source attribution established: PASS"
        )

    else:

        overall_status = (
            "incomplete"
        )

        log(
            "Complete source attribution NOT established."
        )

        log(
            "No unresolved or ambiguous dataset "
            "membership will be guessed."
        )

    resolved_subset = resolved[
        resolved[
            "resolution_status"
        ]
        == "resolved"
    ].copy()

    if not resolved_subset.empty:

        source_counts = (
            resolved_subset[
                "resolved_dataset"
            ]
            .value_counts()
            .to_dict()
        )

        log(
            f"Resolved dataset counts: "
            f"{source_counts}"
        )

        available_filename_rows = (
            resolved_subset[
                resolved_subset[
                    "source_filename"
                ]
                .astype(str)
                .str.strip()
                .ne("")
            ]
        )

        if not available_filename_rows.empty:

            mismatch_mask = (
                available_filename_rows[
                    "source_filename_match"
                ]
                == False
            )

            filename_mismatch_count = int(
                mismatch_mask.sum()
            )

        else:

            filename_mismatch_count = 0

        log(
            "Resolved identity vs source_filename "
            "mismatches among available filenames: "
            f"{filename_mismatch_count}"
        )

    return {
        "total": total,
        "resolved": resolved_count,
        "unresolved": unresolved_count,
        "ambiguous": ambiguous_count,
        "overall_status": overall_status,
    }


# ============================================================
# SAVE RESOLUTION TABLES
# ============================================================

def save_resolution_tables(
    resolved: pd.DataFrame,
) -> None:

    write_dataframe(
        resolved,
        TABLE_DIR
        / "priority3_source_attribution.csv"
    )

    unresolved = resolved[
        resolved[
            "resolution_status"
        ]
        == "unresolved"
    ].copy()

    write_dataframe(
        unresolved,
        TABLE_DIR
        / "priority3_unresolved_source_attribution.csv"
    )

    ambiguous = resolved[
        resolved[
            "resolution_status"
        ]
        == "ambiguous"
    ].copy()

    write_dataframe(
        ambiguous,
        TABLE_DIR
        / "priority3_ambiguous_source_attribution.csv"
    )

    filename_mismatches = resolved[
        (
            resolved[
                "resolution_status"
            ]
            == "resolved"
        )
        &
        (
            resolved[
                "source_filename"
            ]
            .astype(str)
            .str.strip()
            .ne("")
        )
        &
        (
            resolved[
                "source_filename_match"
            ]
            == False
        )
    ].copy()

    write_dataframe(
        filename_mismatches,
        TABLE_DIR
        / "priority3_resolved_filename_mismatches.csv"
    )

    split_dataset = (
        resolved[
            resolved[
                "resolution_status"
            ]
            == "resolved"
        ]
        .groupby(
            [
                "split",
                "resolved_dataset",
            ]
        )
        .size()
        .reset_index(
            name="count"
        )
    )

    write_dataframe(
        split_dataset,
        TABLE_DIR
        / "priority3_split_by_source_dataset.csv"
    )

    class_dataset = (
        resolved[
            resolved[
                "resolution_status"
            ]
            == "resolved"
        ]
        .groupby(
            [
                "unified_class",
                "resolved_dataset",
            ]
        )
        .size()
        .reset_index(
            name="count"
        )
    )

    write_dataframe(
        class_dataset,
        TABLE_DIR
        / "priority3_class_by_source_dataset.csv"
    )

    log(
        "Source attribution tables saved."
    )


# ============================================================
# SHA-256 CONTENT AUDIT
# ============================================================

def build_sha256_inventory(
    dataset_name: str,
    dataset_root: Path,
) -> pd.DataFrame:

    audio_files = discover_audio_files(
        dataset_root
    )

    records = []

    total = len(
        audio_files
    )

    for index, audio_path in enumerate(
        audio_files,
        start=1,
    ):

        try:

            digest = sha256_file(
                audio_path
            )

            records.append(
                {
                    "dataset": dataset_name,
                    "source_path": str(
                        audio_path
                    ),
                    "source_filename": (
                        audio_path.name
                    ),
                    "file_size_bytes": (
                        audio_path.stat()
                        .st_size
                    ),
                    "sha256": digest,
                }
            )

        except Exception as exc:

            log(
                f"WARNING: SHA-256 failed for "
                f"{audio_path}: {exc}"
            )

        if index % 250 == 0:

            log(
                f"{dataset_name}: SHA-256 "
                f"{index}/{total} files..."
            )

    return pd.DataFrame(
        records
    )


def perform_sha256_cross_dataset_audit(
    fsc22_sha: pd.DataFrame,
    esc50_sha: pd.DataFrame,
) -> dict:

    combined = pd.concat(
        [
            fsc22_sha,
            esc50_sha,
        ],
        ignore_index=True
    )

    write_dataframe(
        combined,
        TABLE_DIR
        / "priority3_source_audio_hash_inventory.csv"
    )

    hash_groups = (
        combined
        .groupby("sha256")
        .agg(
            dataset_count=(
                "dataset",
                "nunique"
            ),
            file_count=(
                "sha256",
                "size"
            ),
            datasets=(
                "dataset",
                lambda values:
                "|".join(
                    sorted(
                        set(values)
                    )
                )
            ),
        )
        .reset_index()
    )

    cross_dataset_hashes = (
        hash_groups[
            hash_groups[
                "dataset_count"
            ] > 1
        ]
        .copy()
    )

    duplicate_hashes = (
        hash_groups[
            hash_groups[
                "file_count"
            ] > 1
        ]
        .copy()
    )

    write_dataframe(
        cross_dataset_hashes,
        TABLE_DIR
        / "priority3_cross_dataset_identical_sha256.csv"
    )

    write_dataframe(
        duplicate_hashes,
        TABLE_DIR
        / "priority3_all_duplicate_sha256_groups.csv"
    )

    cross_dataset_hash_set = set(
        cross_dataset_hashes[
            "sha256"
        ]
    )

    cross_dataset_files = combined[
        combined[
            "sha256"
        ].isin(
            cross_dataset_hash_set
        )
    ].copy()

    write_dataframe(
        cross_dataset_files,
        TABLE_DIR
        / "priority3_cross_dataset_identical_sha256_files.csv"
    )

    cross_dataset_group_count = len(
        cross_dataset_hashes
    )

    duplicate_group_count = len(
        duplicate_hashes
    )

    log(
        f"FSC22 audio files hashed: "
        f"{len(fsc22_sha)}"
    )

    log(
        f"ESC-50 audio files hashed: "
        f"{len(esc50_sha)}"
    )

    log(
        "All duplicate SHA-256 groups: "
        f"{duplicate_group_count}"
    )

    log(
        "Cross-dataset identical SHA-256 groups: "
        f"{cross_dataset_group_count}"
    )

    if cross_dataset_group_count == 0:

        log(
            "No byte-identical audio files were detected "
            "between FSC22 and ESC-50."
        )

    else:

        log(
            "WARNING: byte-identical audio exists across "
            "FSC22 and ESC-50."
        )

    return {
        "fsc22_audio_files_hashed": len(
            fsc22_sha
        ),
        "esc50_audio_files_hashed": len(
            esc50_sha
        ),
        "all_duplicate_sha256_groups": (
            duplicate_group_count
        ),
        "cross_dataset_identical_sha256_groups": (
            cross_dataset_group_count
        ),
    }


# ============================================================
# FILENAME COLLISION AUDIT
# ============================================================

def audit_cross_dataset_filename_collisions(
    fsc22_df: pd.DataFrame,
    esc50_df: pd.DataFrame,
) -> int:

    fsc_names = defaultdict(list)
    esc_names = defaultdict(list)

    for _, row in fsc22_df.iterrows():

        fsc_names[
            normalize_filename(
                row["source_filename"]
            )
        ].append(
            row["source_path"]
        )

    for _, row in esc50_df.iterrows():

        esc_names[
            normalize_filename(
                row["source_filename"]
            )
        ].append(
            row["source_path"]
        )

    common_names = (
        set(
            fsc_names.keys()
        )
        &
        set(
            esc_names.keys()
        )
    )

    collisions = []

    for filename in sorted(
        common_names
    ):

        if not filename:
            continue

        collisions.append(
            {
                "normalized_filename": filename,
                "fsc22_count": len(
                    fsc_names[filename]
                ),
                "esc50_count": len(
                    esc_names[filename]
                ),
                "fsc22_paths": "|".join(
                    fsc_names[filename]
                ),
                "esc50_paths": "|".join(
                    esc_names[filename]
                ),
            }
        )

    result = pd.DataFrame(
        collisions
    )

    write_dataframe(
        result,
        TABLE_DIR
        / "priority3_cross_dataset_filename_collisions.csv"
    )

    log(
        "Cross-dataset filename collisions: "
        f"{len(result)}"
    )

    return len(result)


# ============================================================
# VERIFICATION
# ============================================================

def build_verification_table(
    yamnet_embeddings: pd.DataFrame,
    resolution_summary: dict,
    sha_summary: dict,
    filename_collision_count: int,
    ast_baseline_result: dict,
    fsc22_root: Path,
    esc50_root: Path,
) -> pd.DataFrame:

    checks = []

    checks.append(
        {
            "check": "row_count",
            "expected": EXPECTED_TOTAL,
            "observed": len(yamnet_embeddings),
            "status": (
                "PASS"
                if len(yamnet_embeddings)
                == EXPECTED_TOTAL
                else "FAIL"
            ),
        }
    )

    checks.append(
        {
            "check": "unique_recording_ids",
            "expected": EXPECTED_TOTAL,
            "observed": (
                yamnet_embeddings[
                    "recording_id"
                ]
                .nunique()
            ),
            "status": (
                "PASS"
                if (
                    yamnet_embeddings[
                        "recording_id"
                    ]
                    .nunique()
                    == EXPECTED_TOTAL
                )
                else "FAIL"
            ),
        }
    )

    checks.append(
        {
            "check": "class_count",
            "expected": EXPECTED_CLASSES,
            "observed": (
                yamnet_embeddings[
                    "unified_class"
                ]
                .nunique()
            ),
            "status": (
                "PASS"
                if (
                    yamnet_embeddings[
                        "unified_class"
                    ]
                    .nunique()
                    == EXPECTED_CLASSES
                )
                else "FAIL"
            ),
        }
    )

    checks.append(
        {
            "check": "train_count",
            "expected": EXPECTED_TRAIN,
            "observed": int(
                (
                    yamnet_embeddings[
                        "split"
                    ]
                    == "train"
                ).sum()
            ),
            "status": (
                "PASS"
                if int(
                    (
                        yamnet_embeddings[
                            "split"
                        ]
                        == "train"
                    ).sum()
                )
                == EXPECTED_TRAIN
                else "FAIL"
            ),
        }
    )

    checks.append(
        {
            "check": "validation_count",
            "expected": EXPECTED_VALIDATION,
            "observed": int(
                (
                    yamnet_embeddings[
                        "split"
                    ]
                    == "validation"
                ).sum()
            ),
            "status": (
                "PASS"
                if int(
                    (
                        yamnet_embeddings[
                            "split"
                        ]
                        == "validation"
                    ).sum()
                )
                == EXPECTED_VALIDATION
                else "FAIL"
            ),
        }
    )

    checks.append(
        {
            "check": "test_count",
            "expected": EXPECTED_TEST,
            "observed": int(
                (
                    yamnet_embeddings[
                        "split"
                    ]
                    == "test"
                ).sum()
            ),
            "status": (
                "PASS"
                if int(
                    (
                        yamnet_embeddings[
                            "split"
                        ]
                        == "test"
                    ).sum()
                )
                == EXPECTED_TEST
                else "FAIL"
            ),
        }
    )

    checks.append(
        {
            "check": "fsc22_root_exists",
            "expected": True,
            "observed": fsc22_root.exists(),
            "status": (
                "PASS"
                if fsc22_root.exists()
                else "FAIL"
            ),
        }
    )

    checks.append(
        {
            "check": "esc50_root_exists",
            "expected": True,
            "observed": esc50_root.exists(),
            "status": (
                "PASS"
                if esc50_root.exists()
                else "FAIL"
            ),
        }
    )

    checks.append(
        {
            "check": "resolved_plus_unresolved_plus_ambiguous",
            "expected": EXPECTED_TOTAL,
            "observed": (
                resolution_summary[
                    "resolved"
                ]
                +
                resolution_summary[
                    "unresolved"
                ]
                +
                resolution_summary[
                    "ambiguous"
                ]
            ),
            "status": (
                "PASS"
                if (
                    resolution_summary[
                        "resolved"
                    ]
                    +
                    resolution_summary[
                        "unresolved"
                    ]
                    +
                    resolution_summary[
                        "ambiguous"
                    ]
                )
                == EXPECTED_TOTAL
                else "FAIL"
            ),
        }
    )

    checks.append(
        {
            "check": "complete_source_attribution",
            "expected": EXPECTED_TOTAL,
            "observed": (
                resolution_summary[
                    "resolved"
                ]
            ),
            "status": (
                "PASS"
                if (
                    resolution_summary[
                        "resolved"
                    ]
                    == EXPECTED_TOTAL
                )
                else "INCOMPLETE"
            ),
        }
    )

    checks.append(
        {
            "check": "cross_dataset_identical_sha256",
            "expected": 0,
            "observed": (
                sha_summary[
                    "cross_dataset_identical_sha256_groups"
                ]
            ),
            "status": (
                "PASS"
                if (
                    sha_summary[
                        "cross_dataset_identical_sha256_groups"
                    ]
                    == 0
                )
                else "FAIL"
            ),
        }
    )

    checks.append(
        {
            "check": "cross_dataset_filename_collisions",
            "expected": 0,
            "observed": filename_collision_count,
            "status": (
                "PASS"
                if filename_collision_count == 0
                else "WARNING"
            ),
        }
    )

    if (
        ast_baseline_result[
            "identity_matches_yamnet_embeddings"
        ]
        is True
    ):

        checks.append(
            {
                "check": "identity_population",
                "expected": True,
                "observed": True,
                "status": "PASS",
            }
        )

    elif (
        ast_baseline_result[
            "manifest_found"
        ]
    ):

        checks.append(
            {
                "check": "identity_population",
                "expected": True,
                "observed": (
                    ast_baseline_result[
                        "identity_matches_yamnet_embeddings"
                    ]
                ),
                "status": "WARNING",
            }
        )

    else:

        checks.append(
            {
                "check": "identity_population",
                "expected": True,
                "observed": "not checked",
                "status": "NOT_AVAILABLE",
            }
        )

    verification = pd.DataFrame(
        checks
    )

    write_dataframe(
        verification,
        CONFIG_DIR
        / "priority3_verification.csv"
    )

    return verification


# ============================================================
# REPORT
# ============================================================

def write_report(
    yamnet_embeddings: pd.DataFrame,
    resolution_summary: dict,
    sha_summary: dict,
    filename_collision_count: int,
    verification: pd.DataFrame,
    fsc22_root: Path,
    esc50_root: Path,
    ast_baseline_result: dict,
) -> None:

    report_path = (
        REPORT_DIR
        / "priority3_source_identity_resolution_report.txt"
    )

    lines = []

    lines.append(
        "Priority 3A - Exact Source Identity Resolution"
    )

    lines.append(
        "=" * 72
    )

    lines.append(
        f"Generated: {datetime.now().isoformat()}"
    )

    lines.append("")

    lines.append(
        "PURPOSE"
    )

    lines.append(
        "Resolve the frozen YAMNet Embeddings recording IDs to the "
        "original FSC22 or ESC-50 source audio files."
    )

    lines.append("")

    lines.append(
        "FROZEN DATASET PROTOCOL"
    )

    lines.append(
        f"Total recordings: {EXPECTED_TOTAL}"
    )

    lines.append(
        f"Train: {EXPECTED_TRAIN}"
    )

    lines.append(
        f"Validation: {EXPECTED_VALIDATION}"
    )

    lines.append(
        f"Test: {EXPECTED_TEST}"
    )

    lines.append(
        f"Classes: {EXPECTED_CLASSES}"
    )

    lines.append("")

    lines.append(
        "SOURCE ROOTS"
    )

    lines.append(
        f"FSC22: {fsc22_root}"
    )

    lines.append(
        f"ESC-50: {esc50_root}"
    )

    lines.append("")

    lines.append(
        "EXACT CACHE IDENTITY RULE"
    )

    lines.append(
        "SHA-1 of str(Path(audio_path).resolve()) encoded "
        "as UTF-8."
    )

    lines.append(
        "The resulting 40-character hexadecimal digest is "
        "matched against YAMNet Embeddings recording_id."
    )

    lines.append("")

    missing_source_filename_count = int(
        yamnet_embeddings[
            "source_filename"
        ]
        .isna()
        .sum()
    )

    lines.append(
        "YAMNet Embeddings SOURCE_FILENAME METADATA"
    )

    lines.append(
        f"Missing source_filename values: "
        f"{missing_source_filename_count}"
    )

    lines.append(
        "Missing source_filename values do not prevent "
        "exact recording_id-based source resolution."
    )

    lines.append("")

    lines.append(
        "SOURCE ATTRIBUTION"
    )

    lines.append(
        f"Resolved: "
        f"{resolution_summary['resolved']}"
    )

    lines.append(
        f"Unresolved: "
        f"{resolution_summary['unresolved']}"
    )

    lines.append(
        f"Ambiguous: "
        f"{resolution_summary['ambiguous']}"
    )

    lines.append(
        f"Overall status: "
        f"{resolution_summary['overall_status']}"
    )

    lines.append("")

    lines.append(
        "CROSS-DATASET CONTENT AUDIT"
    )

    lines.append(
        f"FSC22 audio files hashed: "
        f"{sha_summary['fsc22_audio_files_hashed']}"
    )

    lines.append(
        f"ESC-50 audio files hashed: "
        f"{sha_summary['esc50_audio_files_hashed']}"
    )

    lines.append(
        f"All duplicate SHA-256 groups: "
        f"{sha_summary['all_duplicate_sha256_groups']}"
    )

    lines.append(
        f"Cross-dataset identical SHA-256 groups: "
        f"{sha_summary['cross_dataset_identical_sha256_groups']}"
    )

    lines.append(
        f"Cross-dataset filename collisions: "
        f"{filename_collision_count}"
    )

    lines.append("")

    lines.append(
        "AST Baseline IDENTITY CHECK"
    )

    lines.append(
        f"Manifest found: "
        f"{ast_baseline_result['manifest_found']}"
    )

    lines.append(
        f"Rows: "
        f"{ast_baseline_result['rows']}"
    )

    lines.append(
        "Identity population matches YAMNet Embeddings: "
        f"{ast_baseline_result['identity_matches_yamnet_embeddings']}"
    )

    if ast_baseline_result[
        "error"
    ]:

        lines.append(
            f"Detail: "
            f"{ast_baseline_result['error']}"
        )

    lines.append("")

    lines.append(
        "VERIFICATION"
    )

    for _, row in verification.iterrows():

        lines.append(
            f"{row['status']}: "
            f"{row['check']} | "
            f"expected={row['expected']} | "
            f"observed={row['observed']}"
        )

    lines.append("")

    lines.append(
        "INTERPRETATION RULE"
    )

    lines.append(
        "No dataset membership is inferred for unresolved "
        "or ambiguous recordings."
    )

    lines.append(
        "No split is changed and no model-training artifact "
        "is modified by this analysis."
    )

    lines.append("")

    if (
        resolution_summary[
            "overall_status"
        ]
        == "complete"
    ):

        lines.append(
            "FINAL STATUS: COMPLETE SOURCE ATTRIBUTION "
            "ESTABLISHED."
        )

    else:

        lines.append(
            "FINAL STATUS: SOURCE ATTRIBUTION REMAINS "
            "INCOMPLETE."
        )

        lines.append(
            "Further source-identity investigation is required "
            "before making a definitive split-level "
            "cross-dataset leakage statement."
        )

    with report_path.open(
        "w",
        encoding="utf-8"
    ) as handle:

        handle.write(
            "\n".join(lines)
        )

    log(
        f"Report saved: {report_path}"
    )


# ============================================================
# CONFIGURATION SNAPSHOT
# ============================================================

def save_configuration(
    yamnet_embeddings_manifest_path: Path,
    fsc22_root: Path,
    esc50_root: Path,
    resolution_summary: dict,
    sha_summary: dict,
    filename_collision_count: int,
    ast_baseline_result: dict,
) -> None:

    config = {
        "analysis_name": (
            "Priority 3A - Exact Source Identity Resolution"
        ),
        "generated_at": (
            datetime.now().isoformat()
        ),
        "project_root": str(
            PROJECT_ROOT
        ),
        "yamnet_embeddings_manifest": str(
            yamnet_embeddings_manifest_path
        ),
        "fsc22_root": str(
            fsc22_root
        ),
        "esc50_root": str(
            esc50_root
        ),
        "frozen_protocol": {
            "total": EXPECTED_TOTAL,
            "train": EXPECTED_TRAIN,
            "validation": EXPECTED_VALIDATION,
            "test": EXPECTED_TEST,
            "classes": EXPECTED_CLASSES,
            "class_names": EXPECTED_CLASSES_LIST,
        },
        "identity_columns": {
            "recording_id": "required",
            "unified_class": "required",
            "split": "required",
            "source_filename": "optional",
        },
        "cache_identity": {
            "algorithm": "SHA-1",
            "input": (
                "str(Path(audio_path).resolve())."
                "encode('utf-8')"
            ),
            "identifier_length": 40,
        },
        "resolution_summary": (
            resolution_summary
        ),
        "sha256_content_audit": (
            sha_summary
        ),
        "cross_dataset_filename_collision_count": (
            filename_collision_count
        ),
        "identity_check": (
            ast_baseline_result
        ),
        "rules": [
            "No dataset membership guessing.",
            "No split modification.",
            "No feature extraction.",
            "No model training.",
            "No scaler fitting.",
            "No model selection.",
            "No test-set model decisions.",
        ],
    }

    write_json(
        config,
        CONFIG_DIR
        / "priority3_source_identity_resolution_config.json"
    )

    log(
        "Configuration snapshot saved."
    )


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    log("=" * 72)

    log(
        "Priority 3A - Exact Source Identity Resolution"
    )

    log("=" * 72)

    # --------------------------------------------------------
    # 1. Project root
    # --------------------------------------------------------

    ensure_exists(
        PROJECT_ROOT,
        "Project root"
    )

    log(
        f"Project root verified: "
        f"{PROJECT_ROOT}"
    )

    # --------------------------------------------------------
    # 2. YAMNet Embeddings manifest
    # --------------------------------------------------------

    yamnet_embeddings_manifest_path = (
        locate_first_existing(
            YAMNET_EMBEDDINGS_CANDIDATES,
            "YAMNet Embeddings manifest"
        )
    )

    # --------------------------------------------------------
    # 3. Dataset roots
    # --------------------------------------------------------

    fsc22_root = (
        locate_first_existing(
            FSC22_CANDIDATES,
            "FSC22 dataset root"
        )
    )

    esc50_root = (
        locate_first_existing(
            ESC50_CANDIDATES,
            "ESC-50 dataset root"
        )
    )

    # --------------------------------------------------------
    # 4. Load frozen YAMNet Embeddings
    # --------------------------------------------------------

    yamnet_embeddings = load_yamnet_embeddings_manifest(
        yamnet_embeddings_manifest_path
    )

    # --------------------------------------------------------
    # 5. AST Baseline identity check
    # --------------------------------------------------------

    ast_baseline_path = (
        locate_ast_baseline_manifest()
    )

    ast_baseline_result = (
        validate_ast_baseline_identity(
            yamnet_embeddings,
            ast_baseline_path
        )
    )

    # --------------------------------------------------------
    # 6. FSC22 identity index
    # --------------------------------------------------------

    log("")
    log(
        "Building FSC22 exact source identity index..."
    )

    (
        fsc22_df,
        fsc22_identity_index,
    ) = build_source_identity_index(
        "FSC22",
        fsc22_root
    )

    write_dataframe(
        fsc22_df,
        TABLE_DIR
        / "priority3_fsc22_source_identity_index.csv"
    )

    # --------------------------------------------------------
    # 7. ESC-50 identity index
    # --------------------------------------------------------

    log("")
    log(
        "Building ESC-50 exact source identity index..."
    )

    (
        esc50_df,
        esc50_identity_index,
    ) = build_source_identity_index(
        "ESC-50",
        esc50_root
    )

    write_dataframe(
        esc50_df,
        TABLE_DIR
        / "priority3_esc50_source_identity_index.csv"
    )

    # --------------------------------------------------------
    # 8. Resolve IDs
    # --------------------------------------------------------

    log("")

    resolved = resolve_frozen_recordings(
        yamnet_embeddings,
        fsc22_identity_index,
        esc50_identity_index,
    )

    # --------------------------------------------------------
    # 9. Validate
    # --------------------------------------------------------

    resolution_summary = (
        validate_resolution(
            resolved
        )
    )

    # --------------------------------------------------------
    # 10. Save attribution
    # --------------------------------------------------------

    save_resolution_tables(
        resolved
    )

    # --------------------------------------------------------
    # 11. Filename collision audit
    # --------------------------------------------------------

    log("")

    filename_collision_count = (
        audit_cross_dataset_filename_collisions(
            fsc22_df,
            esc50_df
        )
    )

    # --------------------------------------------------------
    # 12. FSC22 SHA-256
    # --------------------------------------------------------

    log("")

    log(
        "Starting FSC22 SHA-256 content audit..."
    )

    fsc22_sha = build_sha256_inventory(
        "FSC22",
        fsc22_root
    )

    # --------------------------------------------------------
    # 13. ESC-50 SHA-256
    # --------------------------------------------------------

    log("")

    log(
        "Starting ESC-50 SHA-256 content audit..."
    )

    esc50_sha = build_sha256_inventory(
        "ESC-50",
        esc50_root
    )

    # --------------------------------------------------------
    # 14. Cross-dataset content audit
    # --------------------------------------------------------

    log("")

    sha_summary = (
        perform_sha256_cross_dataset_audit(
            fsc22_sha,
            esc50_sha
        )
    )

    # --------------------------------------------------------
    # 15. Verification
    # --------------------------------------------------------

    verification = (
        build_verification_table(
            yamnet_embeddings=yamnet_embeddings,
            resolution_summary=resolution_summary,
            sha_summary=sha_summary,
            filename_collision_count=(
                filename_collision_count
            ),
            ast_baseline_result=ast_baseline_result,
            fsc22_root=fsc22_root,
            esc50_root=esc50_root,
        )
    )

    # --------------------------------------------------------
    # 16. Configuration
    # --------------------------------------------------------

    save_configuration(
        yamnet_embeddings_manifest_path=(
            yamnet_embeddings_manifest_path
        ),
        fsc22_root=fsc22_root,
        esc50_root=esc50_root,
        resolution_summary=(
            resolution_summary
        ),
        sha_summary=sha_summary,
        filename_collision_count=(
            filename_collision_count
        ),
        ast_baseline_result=ast_baseline_result,
    )

    # --------------------------------------------------------
    # 17. Report
    # --------------------------------------------------------

    write_report(
        yamnet_embeddings=yamnet_embeddings,
        resolution_summary=(
            resolution_summary
        ),
        sha_summary=sha_summary,
        filename_collision_count=(
            filename_collision_count
        ),
        verification=verification,
        fsc22_root=fsc22_root,
        esc50_root=esc50_root,
        ast_baseline_result=ast_baseline_result,
    )

    # --------------------------------------------------------
    # 18. Final status
    # --------------------------------------------------------

    log("")

    log("=" * 72)

    if (
        resolution_summary[
            "resolved"
        ]
        == EXPECTED_TOTAL
        and
        resolution_summary[
            "unresolved"
        ]
        == 0
        and
        resolution_summary[
            "ambiguous"
        ]
        == 0
    ):

        log(
            "FINAL STATUS: Priority 3A COMPLETE."
        )

        log(
            "All 1495 frozen recordings were attributed "
            "to exactly one source dataset."
        )

    else:

        log(
            "FINAL STATUS: Priority 3A COMPLETED DIAGNOSTICALLY."
        )

        log(
            "Complete source attribution was not established."
        )

        log(
            "No unresolved or ambiguous dataset membership "
            "was guessed."
        )

    log(
        f"Output directory: {OUTPUT_DIR}"
    )

    log("=" * 72)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except Exception:

        LOGGER.exception(
            "Priority 3A failed."
        )

        sys.exit(1)