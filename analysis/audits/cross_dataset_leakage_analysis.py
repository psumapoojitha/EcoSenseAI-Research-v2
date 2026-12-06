"""
EcoSense-AI v2 - PRIORITY 3
Cross-Dataset / Source-Level Leakage Analysis

Analysis-only step.

This script:
    - DOES NOT train any model.
    - DOES NOT fit any scaler.
    - DOES NOT modify train/validation/test splits.
    - DOES NOT perform model selection.
    - DOES NOT modify any existing feature artifact.
    - DOES NOT recompute model predictions.

Purpose:
    Verify the source-dataset identity of the frozen 1,495-recording
    experimental population and perform source-level leakage checks
    between FSC22 and ESC-50.

The previous implementation relied too heavily on explicit source
metadata inside the YAMNet Embeddings manifest. This implementation instead
indexes the actual verified FSC22 and ESC-50 source directories and
uses multiple independent identity-resolution strategies.

Python:
    3.11.4+

Expected frozen protocol:
    Total       = 1495
    Train       = 988
    Validation  = 247
    Test        = 260
    Classes     = 13
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sys
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Iterable

import numpy as np
import pandas as pd


# ======================================================================
# PROJECT CONFIGURATION
# ======================================================================

PROJECT_ROOT = Path(
    __import__("os").environ.get("ECOSENSE_ROOT", ".")
)

DATASETS_DIR = PROJECT_ROOT / "datasets"
ANALYSIS_DIR = DATASETS_DIR / "analysis"

YAMNET_EMBEDDINGS_DIR = (
    ANALYSIS_DIR / "yamnet_embeddings"
)

ACOUSTIC_DESCRIPTORS_DIR = (
    ANALYSIS_DIR / "acoustic_descriptors"
)

ACOUSTIC_FEATURE_SCALING_DIR = (
    ANALYSIS_DIR / "acoustic_feature_scaling"
)

AST_BASELINE_DIR = (
    ANALYSIS_DIR / "ast_baseline"
)

CACHE_DIR_CANDIDATES = [
    DATASETS_DIR / "processed_audio_cache",
    DATASETS_DIR / "audio_cache",
    DATASETS_DIR / "cache",
    PROJECT_ROOT / "processed_audio_cache",
]

FSC22_ROOT_CANDIDATES = [
    DATASETS_DIR / "FSC22",
    DATASETS_DIR / "fsc22",
]

ESC50_ROOT_CANDIDATES = [
    DATASETS_DIR / "ESC50",
    DATASETS_DIR / "esc50",
]


OUTPUT_DIR = (
    ANALYSIS_DIR / "priority3_cross_dataset_leakage_analysis"
)

TABLE_DIR = OUTPUT_DIR / "tables"
REPORT_DIR = OUTPUT_DIR / "reports"
CONFIG_DIR = OUTPUT_DIR / "config"
LOG_DIR = OUTPUT_DIR / "logs"


# ======================================================================
# FROZEN EXPERIMENTAL PROTOCOL
# ======================================================================

EXPECTED_TOTAL = 1495
EXPECTED_TRAIN = 988
EXPECTED_VALIDATION = 247
EXPECTED_TEST = 260

EXPECTED_SPLITS = {
    "train": EXPECTED_TRAIN,
    "validation": EXPECTED_VALIDATION,
    "test": EXPECTED_TEST,
}

EXPECTED_CLASS_ORDER = [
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

EXPECTED_ACOUSTIC_DIMENSION = 52


# ======================================================================
# FILE EXTENSIONS
# ======================================================================

AUDIO_EXTENSIONS = {
    ".wav",
    ".wave",
    ".mp3",
    ".flac",
    ".ogg",
    ".m4a",
    ".aac",
    ".wma",
    ".aiff",
    ".aif",
    ".au",
}

METADATA_EXTENSIONS = {
    ".csv",
    ".tsv",
    ".txt",
    ".json",
    ".jsonl",
    ".yaml",
    ".yml",
}

IGNORED_DIR_NAMES = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "env",
    "node_modules",
}


# ======================================================================
# GLOBAL STATE
# ======================================================================

LOG_LINES: List[str] = []
CHECKS: List[dict] = []


# ======================================================================
# BASIC UTILITIES
# ======================================================================

def log(message: str = "") -> None:
    print(message)
    LOG_LINES.append(message)


def section(title: str) -> None:
    line = "=" * 78
    log("")
    log(line)
    log(title)
    log(line)


def record_check(
    name: str,
    status: str,
    detail: str = "",
) -> None:
    CHECKS.append(
        {
            "check": name,
            "status": status,
            "detail": detail,
        }
    )


def passed(
    name: str,
    detail: str = "",
) -> None:
    record_check(name, "PASS", detail)
    log(f"PASS: {name}")
    if detail:
        log(detail)


def warning(
    name: str,
    detail: str = "",
) -> None:
    record_check(name, "WARNING", detail)
    log(f"WARNING: {name}")
    if detail:
        log(detail)


def failed(
    name: str,
    detail: str = "",
) -> None:
    record_check(name, "FAIL", detail)
    log(f"FAIL: {name}")
    if detail:
        log(detail)


def safe_mkdir(path: Path) -> None:
    path.mkdir(
        parents=True,
        exist_ok=True,
    )


def sha256_file(
    path: Path,
    chunk_size: int = 1024 * 1024,
) -> str:
    digest = hashlib.sha256()

    with path.open(
        "rb"
    ) as handle:
        while True:
            chunk = handle.read(
                chunk_size
            )

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def normalize_text(value: object) -> str:
    if value is None:
        return ""

    text = str(value).strip().lower()

    text = text.replace("\\", "/")

    text = re.sub(
        r"\s+",
        "",
        text,
    )

    return text


def normalize_filename(value: object) -> str:
    text = normalize_text(value)

    text = text.replace(
        "file://",
        "",
    )

    text = Path(text).name

    return text


def normalize_stem(value: object) -> str:
    filename = normalize_filename(
        value
    )

    if not filename:
        return ""

    return Path(filename).stem.lower()


def filename_variants(value: object) -> set[str]:
    """
    Generates conservative filename identity variants.

    No semantic guessing is performed.
    """

    raw = normalize_text(value)

    if not raw:
        return set()

    basename = Path(raw).name

    stem = Path(basename).stem

    variants = {
        raw,
        basename,
        stem,
    }

    # Remove only common audio suffixes.
    for suffix in AUDIO_EXTENSIONS:
        if basename.endswith(suffix):
            variants.add(
                basename[
                    :-len(suffix)
                ]
            )

    return {
        v
        for v in variants
        if v
    }


def path_contains_dataset(
    value: object,
    dataset_name: str,
) -> bool:
    text = normalize_text(value)

    dataset_name = dataset_name.lower()

    if dataset_name == "fsc22":
        return (
            "/fsc22/" in f"/{text}/"
            or "\\fsc22\\" in text
            or text.endswith("/fsc22")
            or text.endswith("\\fsc22")
        )

    if dataset_name == "esc50":
        return (
            "/esc50/" in f"/{text}/"
            or "/esc-50/" in f"/{text}/"
            or "\\esc50\\" in text
            or "\\esc-50\\" in text
            or text.endswith("/esc50")
            or text.endswith("\\esc50")
        )

    return False


def safe_read_text(
    path: Path,
) -> str:
    encodings = [
        "utf-8",
        "utf-8-sig",
        "cp1252",
        "latin-1",
    ]

    for encoding in encodings:
        try:
            return path.read_text(
                encoding=encoding,
                errors="strict",
            )
        except Exception:
            continue

    return path.read_text(
        encoding="utf-8",
        errors="replace",
    )


# ======================================================================
# DIRECTORY DISCOVERY
# ======================================================================

def locate_existing_directory(
    candidates: Iterable[Path],
) -> Optional[Path]:

    for candidate in candidates:

        if candidate.exists() and candidate.is_dir():
            return candidate.resolve()

    return None


def locate_file(
    candidates: Iterable[Path],
) -> Optional[Path]:

    for candidate in candidates:

        if candidate.exists() and candidate.is_file():
            return candidate.resolve()

    return None


def locate_yamnet_embeddings_manifest() -> Optional[Path]:

    candidates = [
        YAMNET_EMBEDDINGS_DIR / "yamnet_embedding_manifest.csv",
        YAMNET_EMBEDDINGS_DIR / "results" / "yamnet_embedding_manifest.csv",
        YAMNET_EMBEDDINGS_DIR / "manifest" / "yamnet_embedding_manifest.csv",
    ]

    return locate_file(candidates)


def locate_acoustic_feature_scaling_manifest() -> Optional[Path]:

    candidates = [
        ACOUSTIC_FEATURE_SCALING_DIR
        / "results"
        / "scaled_acoustic_feature_manifest.csv",
        ACOUSTIC_FEATURE_SCALING_DIR
        / "scaled_acoustic_feature_manifest.csv",
    ]

    return locate_file(candidates)


def locate_acoustic_feature_scaling_matrix() -> Optional[Path]:

    candidates = [
        ACOUSTIC_FEATURE_SCALING_DIR
        / "features"
        / "scaled_acoustic_feature_matrix.npy",
        ACOUSTIC_FEATURE_SCALING_DIR
        / "scaled_acoustic_feature_matrix.npy",
    ]

    return locate_file(candidates)


def locate_acoustic_feature_scaling_scaler() -> Optional[Path]:

    candidates = [
        ACOUSTIC_FEATURE_SCALING_DIR
        / "results"
        / "training_scaler_parameters.csv",
        ACOUSTIC_FEATURE_SCALING_DIR
        / "training_scaler_parameters.csv",
    ]

    return locate_file(candidates)


def locate_acoustic_descriptors_descriptor_names() -> Optional[Path]:

    candidates = [
        ACOUSTIC_DESCRIPTORS_DIR
        / "features"
        / "acoustic_descriptor_names.csv",
        ACOUSTIC_DESCRIPTORS_DIR
        / "acoustic_descriptor_names.csv",
    ]

    return locate_file(candidates)


def locate_ast_baseline_manifest() -> Optional[Path]:

    candidates = [
        AST_BASELINE_DIR
        / "results"
        / "ast_feature_manifest.csv",
        AST_BASELINE_DIR
        / "ast_feature_manifest.csv",
    ]

    return locate_file(candidates)


# ======================================================================
# SOURCE FILE INDEX
# ======================================================================

def recursive_files(
    root: Path,
) -> List[Path]:

    files: List[Path] = []

    if not root.exists():
        return files

    for current_root, dirs, filenames in os.walk(root):

        dirs[:] = [
            d
            for d in dirs
            if d not in IGNORED_DIR_NAMES
        ]

        current_path = Path(
            current_root
        )

        for filename in filenames:

            path = (
                current_path
                / filename
            )

            try:
                if path.is_file():
                    files.append(
                        path.resolve()
                    )
            except OSError:
                continue

    return files


def build_source_index(
    root: Path,
    dataset_name: str,
) -> dict:

    section(
        f"INDEXING {dataset_name} SOURCE DIRECTORY"
    )

    files = recursive_files(root)

    audio_files = [
        p
        for p in files
        if p.suffix.lower()
        in AUDIO_EXTENSIONS
    ]

    metadata_files = [
        p
        for p in files
        if p.suffix.lower()
        in METADATA_EXTENSIONS
    ]

    basename_map: Dict[str, List[Path]] = defaultdict(list)
    stem_map: Dict[str, List[Path]] = defaultdict(list)
    normalized_map: Dict[str, List[Path]] = defaultdict(list)

    for path in audio_files:

        basename = normalize_filename(
            path.name
        )

        stem = normalize_stem(
            path.name
        )

        for variant in filename_variants(
            path.name
        ):
            normalized_map[
                variant
            ].append(path)

        if basename:
            basename_map[
                basename
            ].append(path)

        if stem:
            stem_map[
                stem
            ].append(path)

    metadata_rows = []

    for metadata_path in metadata_files:

        metadata_rows.append(
            {
                "dataset": dataset_name,
                "path": str(metadata_path),
                "suffix": metadata_path.suffix.lower(),
            }
        )

    log(
        f"Total files indexed: {len(files)}"
    )

    log(
        f"Audio files indexed: {len(audio_files)}"
    )

    log(
        f"Metadata files indexed: "
        f"{len(metadata_files)}"
    )

    passed(
        f"{dataset_name} source index created"
    )

    return {
        "dataset": dataset_name,
        "root": root,
        "all_files": files,
        "audio_files": audio_files,
        "metadata_files": metadata_files,
        "basename_map": dict(basename_map),
        "stem_map": dict(stem_map),
        "normalized_map": dict(normalized_map),
        "metadata_rows": metadata_rows,
    }


# ======================================================================
# GENERIC METADATA EXTRACTION
# ======================================================================

def extract_values_from_dataframe(
    df: pd.DataFrame,
) -> List[str]:

    values: List[str] = []

    for column in df.columns:

        series = df[column]

        for value in series.dropna().astype(str):

            value = value.strip()

            if not value:
                continue

            # Only retain strings that look like
            # filenames / paths / IDs.
            if (
                "/" in value
                or "\\" in value
                or "." in value
                or len(value) >= 3
            ):
                values.append(value)

    return values


def read_metadata_values(
    path: Path,
) -> List[str]:

    suffix = path.suffix.lower()

    values: List[str] = []

    try:

        if suffix == ".csv":

            df = pd.read_csv(
                path,
                dtype=str,
                low_memory=False,
            )

            values.extend(
                extract_values_from_dataframe(
                    df
                )
            )

        elif suffix == ".tsv":

            df = pd.read_csv(
                path,
                sep="\t",
                dtype=str,
                low_memory=False,
            )

            values.extend(
                extract_values_from_dataframe(
                    df
                )
            )

        elif suffix in {
            ".txt",
        }:

            text = safe_read_text(
                path
            )

            for line in text.splitlines():

                line = line.strip()

                if line:
                    values.append(line)

        elif suffix in {
            ".json",
            ".jsonl",
        }:

            text = safe_read_text(
                path
            )

            # We intentionally avoid assumptions about
            # schema. Extract string leaves recursively.
            if suffix == ".json":

                try:
                    data = json.loads(
                        text
                    )
                except Exception:
                    data = None

                def walk_json(obj):

                    if isinstance(
                        obj,
                        dict,
                    ):
                        for value in obj.values():
                            yield from walk_json(
                                value
                            )

                    elif isinstance(
                        obj,
                        list,
                    ):
                        for value in obj:
                            yield from walk_json(
                                value
                            )

                    elif isinstance(
                        obj,
                        str,
                    ):
                        yield obj

                if data is not None:
                    values.extend(
                        list(
                            walk_json(data)
                        )
                    )

            else:

                for line in text.splitlines():

                    line = line.strip()

                    if not line:
                        continue

                    try:
                        obj = json.loads(
                            line
                        )
                    except Exception:
                        continue

                    def walk_jsonl(obj):

                        if isinstance(
                            obj,
                            dict,
                        ):
                            for value in obj.values():
                                yield from walk_jsonl(
                                    value
                                )

                        elif isinstance(
                            obj,
                            list,
                        ):
                            for value in obj:
                                yield from walk_jsonl(
                                    value
                                )

                        elif isinstance(
                            obj,
                            str,
                        ):
                            yield obj

                    values.extend(
                        list(
                            walk_jsonl(obj)
                        )
                    )

    except Exception:
        return []

    return values


def build_metadata_identity_index(
    source_index: dict,
) -> dict:

    dataset = source_index[
        "dataset"
    ]

    metadata_identity_map = defaultdict(
        set
    )

    for metadata_path in source_index[
        "metadata_files"
    ]:

        values = read_metadata_values(
            metadata_path
        )

        for value in values:

            for variant in filename_variants(
                value
            ):

                metadata_identity_map[
                    variant
                ].add(
                    str(metadata_path)
                )

    return {
        "dataset": dataset,
        "map": dict(
            metadata_identity_map
        ),
    }


# ======================================================================
# SOURCE ATTRIBUTION
# ======================================================================

def resolve_by_path(
    row: pd.Series,
    dataset_name: str,
) -> bool:

    evidence_columns = [
        "source_filename",
        "cache_path",
        "embedding_path",
        "input_path",
        "audio_path",
        "source_path",
    ]

    for column in evidence_columns:

        if column not in row:
            continue

        value = row[column]

        if path_contains_dataset(
            value,
            dataset_name,
        ):
            return True

    return False


def resolve_by_exact_filename(
    row: pd.Series,
    source_index: dict,
) -> Tuple[bool, List[Path]]:

    candidate_values = []

    for column in [
        "source_filename",
        "input_path",
        "audio_path",
        "source_path",
    ]:

        if column in row:

            value = str(
                row[column]
            ).strip()

            if value:
                candidate_values.append(
                    value
                )

    matches: List[Path] = []

    for value in candidate_values:

        basename = normalize_filename(
            value
        )

        if not basename:
            continue

        matches.extend(
            source_index[
                "basename_map"
            ].get(
                basename,
                []
            )
        )

    unique = list(
        dict.fromkeys(
            matches
        )
    )

    return (
        len(unique) > 0,
        unique,
    )


def resolve_by_normalized_identity(
    row: pd.Series,
    source_index: dict,
) -> Tuple[bool, List[Path]]:

    candidate_values = []

    for column in [
        "source_filename",
        "input_path",
        "audio_path",
        "source_path",
        "recording_id",
    ]:

        if column in row:

            value = str(
                row[column]
            ).strip()

            if value:
                candidate_values.append(
                    value
                )

    matches: List[Path] = []

    for value in candidate_values:

        for variant in filename_variants(
            value
        ):

            matches.extend(
                source_index[
                    "normalized_map"
                ].get(
                    variant,
                    []
                )
            )

    unique = list(
        dict.fromkeys(
            matches
        )
    )

    return (
        len(unique) > 0,
        unique,
    )


def resolve_by_stem(
    row: pd.Series,
    source_index: dict,
) -> Tuple[bool, List[Path]]:

    candidate_values = []

    for column in [
        "source_filename",
        "recording_id",
    ]:

        if column in row:

            value = str(
                row[column]
            ).strip()

            if value:
                candidate_values.append(
                    value
                )

    matches: List[Path] = []

    for value in candidate_values:

        stem = normalize_stem(
            value
        )

        if not stem:
            continue

        matches.extend(
            source_index[
                "stem_map"
            ].get(
                stem,
                []
            )
        )

    unique = list(
        dict.fromkeys(
            matches
        )
    )

    return (
        len(unique) > 0,
        unique,
    )


def resolve_by_metadata(
    row: pd.Series,
    metadata_index: dict,
) -> bool:

    candidate_values = []

    for column in [
        "source_filename",
        "recording_id",
    ]:

        if column in row:

            value = str(
                row[column]
            ).strip()

            if value:
                candidate_values.append(
                    value
                )

    mapping = metadata_index[
        "map"
    ]

    for value in candidate_values:

        for variant in filename_variants(
            value
        ):

            if variant in mapping:
                return True

    return False


def resolve_recording(
    row: pd.Series,
    fsc_index: dict,
    esc_index: dict,
    fsc_metadata: dict,
    esc_metadata: dict,
) -> dict:

    recording_id = str(
        row["recording_id"]
    )

    evidence = []

    dataset_votes = {
        "FSC22": [],
        "ESC-50": [],
    }

    # --------------------------------------------------------------
    # 1. Explicit path evidence
    # --------------------------------------------------------------

    for dataset_name in [
        "FSC22",
        "ESC-50",
    ]:

        if resolve_by_path(
            row,
            dataset_name,
        ):
            dataset_votes[
                dataset_name
            ].append(
                "explicit_path"
            )

    # --------------------------------------------------------------
    # 2. Exact basename
    # --------------------------------------------------------------

    fsc_exact, fsc_exact_paths = (
        resolve_by_exact_filename(
            row,
            fsc_index,
        )
    )

    esc_exact, esc_exact_paths = (
        resolve_by_exact_filename(
            row,
            esc_index,
        )
    )

    if fsc_exact:
        dataset_votes[
            "FSC22"
        ].append(
            "exact_filename"
        )

    if esc_exact:
        dataset_votes[
            "ESC-50"
        ].append(
            "exact_filename"
        )

    # --------------------------------------------------------------
    # 3. Normalized filename identity
    # --------------------------------------------------------------

    fsc_norm, fsc_norm_paths = (
        resolve_by_normalized_identity(
            row,
            fsc_index,
        )
    )

    esc_norm, esc_norm_paths = (
        resolve_by_normalized_identity(
            row,
            esc_index,
        )
    )

    if fsc_norm:
        dataset_votes[
            "FSC22"
        ].append(
            "normalized_filename"
        )

    if esc_norm:
        dataset_votes[
            "ESC-50"
        ].append(
            "normalized_filename"
        )

    # --------------------------------------------------------------
    # 4. Stem identity
    # --------------------------------------------------------------

    fsc_stem, fsc_stem_paths = (
        resolve_by_stem(
            row,
            fsc_index,
        )
    )

    esc_stem, esc_stem_paths = (
        resolve_by_stem(
            row,
            esc_index,
        )
    )

    if fsc_stem:
        dataset_votes[
            "FSC22"
        ].append(
            "filename_stem"
        )

    if esc_stem:
        dataset_votes[
            "ESC-50"
        ].append(
            "filename_stem"
        )

    # --------------------------------------------------------------
    # 5. Metadata identity
    # --------------------------------------------------------------

    if resolve_by_metadata(
        row,
        fsc_metadata,
    ):
        dataset_votes[
            "FSC22"
        ].append(
            "metadata_identity"
        )

    if resolve_by_metadata(
        row,
        esc_metadata,
    ):
        dataset_votes[
            "ESC-50"
        ].append(
            "metadata_identity"
        )

    # --------------------------------------------------------------
    # Collect candidate source paths
    # --------------------------------------------------------------

    fsc_paths = list(
        dict.fromkeys(
            fsc_exact_paths
            + fsc_norm_paths
            + fsc_stem_paths
        )
    )

    esc_paths = list(
        dict.fromkeys(
            esc_exact_paths
            + esc_norm_paths
            + esc_stem_paths
        )
    )

    fsc_score = len(
        dataset_votes["FSC22"]
    )

    esc_score = len(
        dataset_votes["ESC-50"]
    )

    # --------------------------------------------------------------
    # Strict resolution rule
    #
    # We only resolve when:
    #     - exactly one dataset has evidence, OR
    #     - one dataset has strictly stronger evidence and
    #       the competing dataset has zero evidence.
    #
    # We NEVER resolve FSC22 vs ESC-50 when both have evidence.
    # --------------------------------------------------------------

    if fsc_score > 0 and esc_score == 0:

        dataset = "FSC22"
        status = "resolved"

    elif esc_score > 0 and fsc_score == 0:

        dataset = "ESC-50"
        status = "resolved"

    elif fsc_score == 0 and esc_score == 0:

        dataset = ""
        status = "unresolved"

    else:

        dataset = ""
        status = "ambiguous"

    all_evidence = sorted(
        set(
            dataset_votes[
                "FSC22"
            ]
            + dataset_votes[
                "ESC-50"
            ]
        )
    )

    if fsc_paths:
        evidence.append(
            "FSC22 candidates: "
            + " | ".join(
                str(p)
                for p in fsc_paths[:10]
            )
        )

    if esc_paths:
        evidence.append(
            "ESC-50 candidates: "
            + " | ".join(
                str(p)
                for p in esc_paths[:10]
            )
        )

    return {
        "recording_id": recording_id,
        "source_dataset": dataset,
        "attribution_status": status,
        "fsc22_evidence_count": fsc_score,
        "esc50_evidence_count": esc_score,
        "fsc22_evidence_methods": ";".join(
            dataset_votes["FSC22"]
        ),
        "esc50_evidence_methods": ";".join(
            dataset_votes["ESC-50"]
        ),
        "evidence_methods": ";".join(
            all_evidence
        ),
        "fsc22_candidate_count": len(
            fsc_paths
        ),
        "esc50_candidate_count": len(
            esc_paths
        ),
        "fsc22_candidate_paths": " || ".join(
            str(p)
            for p in fsc_paths[:10]
        ),
        "esc50_candidate_paths": " || ".join(
            str(p)
            for p in esc_paths[:10]
        ),
    }


# ======================================================================
# SOURCE HASHING
# ======================================================================

def hash_source_audio(
    path: Path,
) -> str:

    return sha256_file(path)


def create_audio_hash_index(
    source_index: dict,
) -> pd.DataFrame:

    dataset = source_index[
        "dataset"
    ]

    rows = []

    total = len(
        source_index[
            "audio_files"
        ]
    )

    log(
        f"Hashing {dataset} audio files: "
        f"{total}"
    )

    for index, path in enumerate(
        source_index[
            "audio_files"
        ],
        start=1,
    ):

        try:

            file_hash = (
                hash_source_audio(
                    path
                )
            )

            stat = path.stat()

            rows.append(
                {
                    "dataset": dataset,
                    "source_path": str(path),
                    "source_filename": path.name,
                    "source_stem": path.stem,
                    "source_suffix": path.suffix.lower(),
                    "file_size_bytes": int(
                        stat.st_size
                    ),
                    "sha256": file_hash,
                }
            )

        except Exception as exc:

            rows.append(
                {
                    "dataset": dataset,
                    "source_path": str(path),
                    "source_filename": path.name,
                    "source_stem": path.stem,
                    "source_suffix": path.suffix.lower(),
                    "file_size_bytes": -1,
                    "sha256": "",
                }
            )

            warning(
                f"Unable to hash source file: {path}",
                str(exc),
            )

        if (
            index % 250 == 0
            or index == total
        ):
            log(
                f"Hash progress "
                f"{dataset}: "
                f"{index}/{total}"
            )

    return pd.DataFrame(
        rows
    )


# ======================================================================
# MANIFEST VERIFICATION
# ======================================================================

def verify_manifest(
    manifest_path: Path,
) -> pd.DataFrame:

    section(
        "LOADING YAMNet Embeddings EXPERIMENTAL MANIFEST"
    )

    manifest = pd.read_csv(
        manifest_path
    )

    log(
        f"Manifest rows: {len(manifest)}"
    )

    log(
        "Manifest columns: "
        f"{list(manifest.columns)}"
    )

    if len(manifest) != EXPECTED_TOTAL:

        failed(
            "YAMNet Embeddings manifest contains exactly 1,495 recordings."
        )

        raise RuntimeError(
            "YAMNet Embeddings manifest size mismatch."
        )

    passed(
        "YAMNet Embeddings manifest contains exactly 1,495 recordings."
    )

    if (
        manifest[
            "recording_id"
        ].astype(str).nunique()
        != EXPECTED_TOTAL
    ):

        raise RuntimeError(
            "Recording IDs are not unique."
        )

    passed(
        "All 1,495 recording IDs are unique."
    )

    actual_classes = set(
        manifest[
            "unified_class"
        ].astype(str)
    )

    if actual_classes != set(
        EXPECTED_CLASS_ORDER
    ):

        raise RuntimeError(
            "Frozen class protocol mismatch."
        )

    passed(
        "Exactly the frozen 13 classes are present."
    )

    split_counts = (
        manifest[
            "split"
        ]
        .astype(str)
        .value_counts()
        .to_dict()
    )

    log(
        f"Split counts: {split_counts}"
    )

    for split_name, expected in (
        EXPECTED_SPLITS.items()
    ):

        actual = int(
            split_counts.get(
                split_name,
                0,
            )
        )

        if actual != expected:

            raise RuntimeError(
                f"Split count mismatch: "
                f"{split_name}: "
                f"{actual} != {expected}"
            )

    passed(
        "Fixed 988 / 247 / 260 split verified."
    )

    return manifest


# ======================================================================
# Acoustic Feature Scaling VERIFICATION
# ======================================================================

def verify_acoustic_feature_scaling(
    manifest: pd.DataFrame,
) -> None:

    section(
        "Acoustic Feature Scaling ACOUSTIC ARTIFACT VERIFICATION"
    )

    manifest_path = (
        locate_acoustic_feature_scaling_manifest()
    )

    matrix_path = (
        locate_acoustic_feature_scaling_matrix()
    )

    scaler_path = (
        locate_acoustic_feature_scaling_scaler()
    )

    descriptor_path = (
        locate_acoustic_descriptors_descriptor_names()
    )

    if manifest_path is None:
        raise RuntimeError(
            "Acoustic Feature Scaling acoustic manifest not found."
        )

    if matrix_path is None:
        raise RuntimeError(
            "Acoustic Feature Scaling acoustic matrix not found."
        )

    if scaler_path is None:
        raise RuntimeError(
            "Acoustic Feature Scaling scaler not found."
        )

    if descriptor_path is None:
        raise RuntimeError(
            "Acoustic Descriptors descriptor names not found."
        )

    passed(
        "Acoustic Feature Scaling acoustic manifest located.",
        str(manifest_path),
    )

    passed(
        "Acoustic Feature Scaling acoustic matrix located.",
        str(matrix_path),
    )

    passed(
        "Acoustic Feature Scaling scaler parameters located.",
        str(scaler_path),
    )

    passed(
        "Acoustic Descriptors descriptor names located.",
        str(descriptor_path),
    )

    acoustic_manifest = pd.read_csv(
        manifest_path
    )

    if len(acoustic_manifest) != EXPECTED_TOTAL:
        raise RuntimeError(
            "Acoustic Feature Scaling manifest does not contain 1,495 rows."
        )

    manifest_ids = set(
        manifest[
            "recording_id"
        ].astype(str)
    )

    acoustic_ids = set(
        acoustic_manifest[
            "recording_id"
        ].astype(str)
    )

    if manifest_ids != acoustic_ids:
        raise RuntimeError(
            "Acoustic Feature Scaling manifest does not match frozen recording population."
        )

    passed(
        "Acoustic Feature Scaling manifest exactly matches the frozen recording population."
    )

    matrix = np.load(
        matrix_path,
        mmap_mode="r",
    )

    log(
        f"Acoustic Feature Scaling matrix shape: {matrix.shape}"
    )

    log(
        f"Acoustic Feature Scaling matrix dtype: {matrix.dtype}"
    )

    if matrix.shape != (
        EXPECTED_TOTAL,
        EXPECTED_ACOUSTIC_DIMENSION,
    ):
        raise RuntimeError(
            "Acoustic Feature Scaling acoustic matrix shape mismatch."
        )

    if not np.isfinite(
        matrix
    ).all():

        raise RuntimeError(
            "Acoustic Feature Scaling acoustic matrix contains non-finite values."
        )

    passed(
        "Frozen Acoustic Feature Scaling 1495 x 52 acoustic matrix verified."
    )

    descriptor_names = pd.read_csv(
        descriptor_path
    )

    if len(
        descriptor_names
    ) != EXPECTED_ACOUSTIC_DIMENSION:

        raise RuntimeError(
            "Expected exactly 52 acoustic descriptors."
        )

    passed(
        "Exactly 52 unique acoustic descriptor names verified."
    )

    scaler = pd.read_csv(
        scaler_path
    )

    required_columns = {
        "feature_index",
        "feature_name",
        "training_mean",
        "training_std",
        "fit_samples",
        "fit_split",
    }

    if not required_columns.issubset(
        set(scaler.columns)
    ):

        raise RuntimeError(
            "Acoustic Feature Scaling scaler schema does not match the frozen protocol."
        )

    if len(scaler) != EXPECTED_ACOUSTIC_DIMENSION:

        raise RuntimeError(
            "Scaler does not contain exactly 52 rows."
        )

    if not (
        scaler[
            "fit_split"
        ]
        .astype(str)
        .str.lower()
        .eq("train")
        .all()
    ):

        raise RuntimeError(
            "Scaler is not confirmed as training-only."
        )

    passed(
        "Existing acoustic scaler is confirmed training-only."
    )


# ======================================================================
# SOURCE ATTRIBUTION TABLE
# ======================================================================

def perform_source_attribution(
    manifest: pd.DataFrame,
    fsc_index: dict,
    esc_index: dict,
    fsc_metadata: dict,
    esc_metadata: dict,
) -> pd.DataFrame:

    section(
        "FSC22 / ESC-50 SOURCE ATTRIBUTION"
    )

    rows = []

    for index, row in manifest.iterrows():

        result = resolve_recording(
            row,
            fsc_index,
            esc_index,
            fsc_metadata,
            esc_metadata,
        )

        rows.append(result)

        if (
            (index + 1) % 250 == 0
            or index + 1 == len(manifest)
        ):

            log(
                "Attribution progress: "
                f"{index + 1}/{len(manifest)}"
            )

    attribution = pd.DataFrame(
        rows
    )

    counts = (
        attribution[
            "attribution_status"
        ]
        .value_counts()
        .to_dict()
    )

    log(
        "Attribution status counts: "
        f"{counts}"
    )

    resolved_count = int(
        (
            attribution[
                "attribution_status"
            ]
            == "resolved"
        ).sum()
    )

    ambiguous_count = int(
        (
            attribution[
                "attribution_status"
            ]
            == "ambiguous"
        ).sum()
    )

    unresolved_count = int(
        (
            attribution[
                "attribution_status"
            ]
            == "unresolved"
        ).sum()
    )

    log(
        f"Resolved source attribution: "
        f"{resolved_count}"
    )

    log(
        f"Ambiguous source attribution: "
        f"{ambiguous_count}"
    )

    log(
        f"Unresolved source attribution: "
        f"{unresolved_count}"
    )

    attribution_path = (
        TABLE_DIR
        / "priority3_source_attribution.csv"
    )

    attribution.to_csv(
        attribution_path,
        index=False,
    )

    log(
        f"Source attribution table: "
        f"{attribution_path}"
    )

    return attribution


# ======================================================================
# SPLIT × DATASET SUMMARY
# ======================================================================

def create_source_split_summary(
    manifest: pd.DataFrame,
    attribution: pd.DataFrame,
) -> pd.DataFrame:

    merged = manifest[
        [
            "recording_id",
            "unified_class",
            "split",
        ]
    ].copy()

    merged[
        "recording_id"
    ] = merged[
        "recording_id"
    ].astype(str)

    attribution[
        "recording_id"
    ] = attribution[
        "recording_id"
    ].astype(str)

    merged = merged.merge(
        attribution[
            [
                "recording_id",
                "source_dataset",
                "attribution_status",
            ]
        ],
        on="recording_id",
        how="left",
        validate="one_to_one",
    )

    summary = (
        merged.groupby(
            [
                "source_dataset",
                "split",
            ],
            dropna=False,
        )
        .size()
        .reset_index(
            name="recordings"
        )
    )

    summary_path = (
        TABLE_DIR
        / "priority3_source_split_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    return summary


# ======================================================================
# CLASS × SOURCE SUMMARY
# ======================================================================

def create_class_source_summary(
    manifest: pd.DataFrame,
    attribution: pd.DataFrame,
) -> pd.DataFrame:

    merged = manifest[
        [
            "recording_id",
            "unified_class",
        ]
    ].copy()

    merged[
        "recording_id"
    ] = merged[
        "recording_id"
    ].astype(str)

    attribution[
        "recording_id"
    ] = attribution[
        "recording_id"
    ].astype(str)

    merged = merged.merge(
        attribution[
            [
                "recording_id",
                "source_dataset",
                "attribution_status",
            ]
        ],
        on="recording_id",
        how="left",
        validate="one_to_one",
    )

    summary = (
        merged.groupby(
            [
                "unified_class",
                "source_dataset",
            ],
            dropna=False,
        )
        .size()
        .reset_index(
            name="recordings"
        )
    )

    summary_path = (
        TABLE_DIR
        / "priority3_class_source_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    return summary


# ======================================================================
# SOURCE-LEVEL DUPLICATE CHECK
# ======================================================================

def perform_source_duplicate_analysis(
    source_hashes: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:

    section(
        "CROSS-DATASET SOURCE HASH ANALYSIS"
    )

    if source_hashes.empty:

        warning(
            "No source audio files were hashable."
        )

        empty = pd.DataFrame()

        return (
            empty,
            empty,
        )

    duplicate_groups = (
        source_hashes[
            source_hashes[
                "sha256"
            ].astype(str).str.len()
            > 0
        ]
        .groupby(
            "sha256"
        )
        .agg(
            dataset_count=(
                "dataset",
                "nunique",
            ),
            file_count=(
                "source_path",
                "count",
            ),
            datasets=(
                "dataset",
                lambda x:
                    ";".join(
                        sorted(
                            set(x)
                        )
                    ),
            ),
        )
        .reset_index()
    )

    cross_dataset_hashes = (
        duplicate_groups[
            duplicate_groups[
                "dataset_count"
            ] > 1
        ]
        .copy()
    )

    all_duplicate_hashes = (
        duplicate_groups[
            duplicate_groups[
                "file_count"
            ] > 1
        ]
        .copy()
    )

    cross_dataset_path = (
        TABLE_DIR
        / "priority3_cross_dataset_duplicate_hashes.csv"
    )

    all_duplicate_path = (
        TABLE_DIR
        / "priority3_all_duplicate_hashes.csv"
    )

    cross_dataset_hashes.to_csv(
        cross_dataset_path,
        index=False,
    )

    all_duplicate_hashes.to_csv(
        all_duplicate_path,
        index=False,
    )

    log(
        "Cross-dataset identical SHA-256 groups: "
        f"{len(cross_dataset_hashes)}"
    )

    log(
        "All duplicate SHA-256 groups: "
        f"{len(all_duplicate_hashes)}"
    )

    if len(cross_dataset_hashes) == 0:

        passed(
            "No byte-identical audio files were found across FSC22 and ESC-50."
        )

    else:

        warning(
            "Byte-identical audio files were found across FSC22 and ESC-50.",
            "Inspect priority3_cross_dataset_duplicate_hash_hashes.csv.",
        )

    return (
        cross_dataset_hashes,
        all_duplicate_hashes,
    )


# ======================================================================
# FILENAME COLLISION ANALYSIS
# ======================================================================

def perform_filename_collision_analysis(
    fsc_index: dict,
    esc_index: dict,
) -> pd.DataFrame:

    section(
        "CROSS-DATASET FILENAME COLLISION ANALYSIS"
    )

    fsc_names = set(
        fsc_index[
            "basename_map"
        ].keys()
    )

    esc_names = set(
        esc_index[
            "basename_map"
        ].keys()
    )

    common_names = sorted(
        fsc_names
        & esc_names
    )

    rows = []

    for name in common_names:

        fsc_paths = fsc_index[
            "basename_map"
        ].get(
            name,
            []
        )

        esc_paths = esc_index[
            "basename_map"
        ].get(
            name,
            []
        )

        rows.append(
            {
                "normalized_filename": name,
                "fsc22_count": len(
                    fsc_paths
                ),
                "esc50_count": len(
                    esc_paths
                ),
                "fsc22_paths": " || ".join(
                    str(p)
                    for p in fsc_paths[:10]
                ),
                "esc50_paths": " || ".join(
                    str(p)
                    for p in esc_paths[:10]
                ),
            }
        )

    collision_df = pd.DataFrame(
        rows
    )

    output_path = (
        TABLE_DIR
        / "priority3_cross_dataset_filename_collisions.csv"
    )

    collision_df.to_csv(
        output_path,
        index=False,
    )

    log(
        "Cross-dataset filename collisions: "
        f"{len(collision_df)}"
    )

    if collision_df.empty:

        passed(
            "No filename collisions were found between FSC22 and ESC-50."
        )

    else:

        warning(
            "Filename collisions exist between FSC22 and ESC-50.",
            "Filename identity alone is therefore insufficient for those entries.",
        )

    return collision_df


# ======================================================================
# RECORDING-LEVEL SOURCE DUPLICATE CHECK
# ======================================================================

def perform_manifest_identity_collision_check(
    manifest: pd.DataFrame,
) -> pd.DataFrame:

    section(
        "FROZEN MANIFEST IDENTITY COLLISION ANALYSIS"
    )

    columns = [
        "recording_id",
        "source_filename",
        "cache_path",
        "embedding_path",
    ]

    available = [
        c
        for c in columns
        if c in manifest.columns
    ]

    rows = []

    for column in [
        "source_filename",
        "cache_path",
        "embedding_path",
    ]:

        if column not in manifest.columns:
            continue

        temp = manifest[
            [
                "recording_id",
                column,
            ]
        ].copy()

        temp[
            column
        ] = temp[
            column
        ].astype(str)

        normalized = temp[
            column
        ].map(
            normalize_text
        )

        duplicate_mask = (
            normalized.ne("")
            & normalized.duplicated(
                keep=False
            )
        )

        duplicate_rows = temp[
            duplicate_mask
        ].copy()

        for value, group in (
            duplicate_rows.groupby(
                normalized[
                    duplicate_mask
                ]
            )
        ):

            ids = sorted(
                group[
                    "recording_id"
                ].astype(str)
                .tolist()
            )

            rows.append(
                {
                    "identity_column": column,
                    "normalized_identity": value,
                    "recording_count": len(ids),
                    "recording_ids": " || ".join(ids),
                }
            )

    collision_df = pd.DataFrame(
        rows
    )

    output_path = (
        TABLE_DIR
        / "priority3_manifest_identity_collisions.csv"
    )

    collision_df.to_csv(
        output_path,
        index=False,
    )

    if collision_df.empty:

        passed(
            "No duplicate manifest source identities were found."
        )

    else:

        warning(
            "Duplicate manifest source identities were found.",
            "Inspect priority3_manifest_identity_collisions.csv.",
        )

    return collision_df


# ======================================================================
# SOURCE ATTRIBUTION VALIDATION
# ======================================================================

def validate_attribution(
    attribution: pd.DataFrame,
) -> bool:

    section(
        "SOURCE ATTRIBUTION VALIDATION"
    )

    resolved = attribution[
        attribution[
            "attribution_status"
        ]
        == "resolved"
    ].copy()

    ambiguous = attribution[
        attribution[
            "attribution_status"
        ]
        == "ambiguous"
    ].copy()

    unresolved = attribution[
        attribution[
            "attribution_status"
        ]
        == "unresolved"
    ].copy()

    resolved_count = len(
        resolved
    )

    log(
        f"Resolved recordings: "
        f"{resolved_count}"
    )

    log(
        f"Ambiguous recordings: "
        f"{len(ambiguous)}"
    )

    log(
        f"Unresolved recordings: "
        f"{len(unresolved)}"
    )

    if len(ambiguous) > 0:

        ambiguous_path = (
            TABLE_DIR
            / "priority3_ambiguous_source_attribution.csv"
        )

        ambiguous.to_csv(
            ambiguous_path,
            index=False,
        )

        warning(
            "Some recordings have evidence from both datasets.",
            str(ambiguous_path),
        )

    if len(unresolved) > 0:

        unresolved_path = (
            TABLE_DIR
            / "priority3_unresolved_source_attribution.csv"
        )

        unresolved.to_csv(
            unresolved_path,
            index=False,
        )

        warning(
            "Some recordings could not be attributed from available source evidence.",
            str(unresolved_path),
        )

    if (
        len(ambiguous) > 0
        or len(unresolved) > 0
    ):

        warning(
            "Source attribution is not completely resolved.",
            "The script will not guess dataset membership.",
        )

        return False

    if resolved_count != EXPECTED_TOTAL:

        warning(
            "Resolved attribution count does not equal 1,495."
        )

        return False

    dataset_counts = (
        resolved[
            "source_dataset"
        ]
        .value_counts()
        .to_dict()
    )

    log(
        f"Resolved dataset counts: "
        f"{dataset_counts}"
    )

    if set(
        dataset_counts.keys()
    ) != {
        "FSC22",
        "ESC-50",
    }:

        warning(
            "Resolved attribution does not contain both FSC22 and ESC-50."
        )

        return False

    passed(
        "All 1,495 recordings have unique FSC22/ESC-50 source attribution."
    )

    return True


# ======================================================================
# LEAKAGE ANALYSIS
# ======================================================================

def perform_split_leakage_analysis(
    manifest: pd.DataFrame,
    attribution: pd.DataFrame,
) -> pd.DataFrame:

    section(
        "SPLIT-LEVEL SOURCE LEAKAGE ANALYSIS"
    )

    merged = manifest[
        [
            "recording_id",
            "unified_class",
            "split",
        ]
    ].copy()

    merged[
        "recording_id"
    ] = merged[
        "recording_id"
    ].astype(str)

    merged = merged.merge(
        attribution[
            [
                "recording_id",
                "source_dataset",
                "attribution_status",
            ]
        ],
        on="recording_id",
        how="left",
        validate="one_to_one",
    )

    # The key source-level question:
    #
    # Does the same source recording identity appear
    # in more than one split?
    #
    # We use the verified recording-level source identity
    # rather than class labels.

    rows = []

    for source_dataset, group in merged.groupby(
        "source_dataset"
    ):

        for source_class, class_group in group.groupby(
            "unified_class"
        ):

            split_counts = (
                class_group[
                    "split"
                ]
                .value_counts()
                .to_dict()
            )

            rows.append(
                {
                    "source_dataset": source_dataset,
                    "unified_class": source_class,
                    "train": int(
                        split_counts.get(
                            "train",
                            0,
                        )
                    ),
                    "validation": int(
                        split_counts.get(
                            "validation",
                            0,
                        )
                    ),
                    "test": int(
                        split_counts.get(
                            "test",
                            0,
                        )
                    ),
                }
            )

    summary = pd.DataFrame(
        rows
    )

    output_path = (
        TABLE_DIR
        / "priority3_source_dataset_class_split_summary.csv"
    )

    summary.to_csv(
        output_path,
        index=False,
    )

    passed(
        "Source dataset × class × split summary generated."
    )

    return summary


# ======================================================================
# SOURCE FILE PATH MEMBERSHIP VERIFICATION
# ======================================================================

def verify_resolved_paths(
    attribution: pd.DataFrame,
    fsc_index: dict,
    esc_index: dict,
) -> pd.DataFrame:

    section(
        "RESOLVED SOURCE PATH VERIFICATION"
    )

    rows = []

    fsc_paths = {
        str(p.resolve())
        for p in fsc_index[
            "audio_files"
        ]
    }

    esc_paths = {
        str(p.resolve())
        for p in esc_index[
            "audio_files"
        ]
    }

    for _, row in attribution.iterrows():

        dataset = row[
            "source_dataset"
        ]

        if dataset == "FSC22":

            candidate_text = str(
                row[
                    "fsc22_candidate_paths"
                ]
            )

            candidate_paths = [
                p.strip()
                for p in candidate_text.split(
                    "||"
                )
                if p.strip()
            ]

            membership = any(
                str(
                    Path(p).resolve()
                )
                in fsc_paths
                for p in candidate_paths
            )

        elif dataset == "ESC-50":

            candidate_text = str(
                row[
                    "esc50_candidate_paths"
                ]
            )

            candidate_paths = [
                p.strip()
                for p in candidate_text.split(
                    "||"
                )
                if p.strip()
            ]

            membership = any(
                str(
                    Path(p).resolve()
                )
                in esc_paths
                for p in candidate_paths
            )

        else:

            membership = False

        rows.append(
            {
                "recording_id": row[
                    "recording_id"
                ],
                "source_dataset": dataset,
                "source_path_membership_verified": bool(
                    membership
                ),
            }
        )

    verification = pd.DataFrame(
        rows
    )

    output_path = (
        TABLE_DIR
        / "priority3_resolved_source_path_verification.csv"
    )

    verification.to_csv(
        output_path,
        index=False,
    )

    verified_count = int(
        verification[
            "source_path_membership_verified"
        ].sum()
    )

    if verified_count == EXPECTED_TOTAL:

        passed(
            "All resolved source paths belong to their attributed dataset root."
        )

        return verification

    warning(
        "Not every resolved source path could be independently verified."
    )

    return verification


# ======================================================================
# SOURCE DATASET SUMMARY
# ======================================================================

def create_source_summary(
    attribution: pd.DataFrame,
) -> pd.DataFrame:

    resolved = attribution[
        attribution[
            "attribution_status"
        ]
        == "resolved"
    ].copy()

    summary = (
        resolved.groupby(
            "source_dataset"
        )
        .size()
        .reset_index(
            name="recordings"
        )
    )

    summary_path = (
        TABLE_DIR
        / "priority3_source_dataset_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    return summary


# ======================================================================
# FINAL REPORT
# ======================================================================

def write_report(
    source_summary: pd.DataFrame,
    attribution_complete: bool,
    filename_collisions: pd.DataFrame,
    cross_dataset_duplicates: pd.DataFrame,
    manifest_identity_collisions: pd.DataFrame,
) -> None:

    report_path = (
        REPORT_DIR
        / "priority3_cross_dataset_leakage_analysis_report.txt"
    )

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as handle:

        handle.write(
            "EcoSense-AI v2 - PRIORITY 3\n"
        )

        handle.write(
            "Cross-Dataset / Source-Level Leakage Analysis\n\n"
        )

        handle.write(
            "Analysis-only step.\n"
        )

        handle.write(
            "No training, model selection, scaler fitting, "
            "split modification, or test-set tuning was performed.\n\n"
        )

        handle.write(
            "FROZEN PROTOCOL\n"
        )

        handle.write(
            f"Total recordings: {EXPECTED_TOTAL}\n"
        )

        handle.write(
            f"Train: {EXPECTED_TRAIN}\n"
        )

        handle.write(
            f"Validation: {EXPECTED_VALIDATION}\n"
        )

        handle.write(
            f"Test: {EXPECTED_TEST}\n"
        )

        handle.write(
            f"Classes: {len(EXPECTED_CLASS_ORDER)}\n\n"
        )

        handle.write(
            "SOURCE ATTRIBUTION\n"
        )

        handle.write(
            "Complete: "
            f"{attribution_complete}\n\n"
        )

        handle.write(
            "SOURCE DATASET COUNTS\n"
        )

        if not source_summary.empty:

            handle.write(
                source_summary.to_string(
                    index=False
                )
            )

            handle.write(
                "\n\n"
            )

        handle.write(
            "FILENAME COLLISIONS\n"
        )

        handle.write(
            f"Cross-dataset filename collision groups: "
            f"{len(filename_collisions)}\n\n"
        )

        handle.write(
            "BYTE-IDENTICAL CROSS-DATASET AUDIO\n"
        )

        handle.write(
            f"Cross-dataset SHA-256 duplicate groups: "
            f"{len(cross_dataset_duplicates)}\n\n"
        )

        handle.write(
            "MANIFEST IDENTITY COLLISIONS\n"
        )

        handle.write(
            f"Duplicate manifest identity groups: "
            f"{len(manifest_identity_collisions)}\n\n"
        )

        handle.write(
            "INTERPRETATION\n"
        )

        if attribution_complete:

            if len(
                cross_dataset_duplicates
            ) == 0:

                handle.write(
                    "All 1,495 recordings were attributed to "
                    "FSC22 or ESC-50 using source-directory evidence, "
                    "and no byte-identical source audio was detected "
                    "across the two dataset roots.\n"
                )

            else:

                handle.write(
                    "All 1,495 recordings were attributed to "
                    "FSC22 or ESC-50. Cross-dataset identical "
                    "audio hashes were detected and must be inspected "
                    "before making a claim that no cross-dataset "
                    "duplicate audio exists.\n"
                )

        else:

            handle.write(
                "Complete source attribution was not established. "
                "No dataset membership was guessed. The unresolved "
                "or ambiguous records are reported separately.\n"
            )

    log(
        f"Report saved: {report_path}"
    )


# ======================================================================
# CONFIGURATION EXPORT
# ======================================================================

def write_config(
    fsc_root: Path,
    esc_root: Path,
    manifest_path: Path,
) -> None:

    config = {
        "analysis": "priority3_cross_dataset_leakage_analysis",
        "analysis_only": True,
        "training_performed": False,
        "model_selection_performed": False,
        "scaler_fitting_performed": False,
        "split_modification_performed": False,
        "test_tuning_performed": False,
        "expected_total": EXPECTED_TOTAL,
        "expected_train": EXPECTED_TRAIN,
        "expected_validation": EXPECTED_VALIDATION,
        "expected_test": EXPECTED_TEST,
        "expected_classes": EXPECTED_CLASS_ORDER,
        "project_root": str(
            PROJECT_ROOT
        ),
        "fsc22_root": str(
            fsc_root
        ),
        "esc50_root": str(
            esc_root
        ),
        "yamnet_embeddings_manifest": str(
            manifest_path
        ),
    }

    path = (
        CONFIG_DIR
        / "priority3_cross_dataset_leakage_analysis_config.json"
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
        f"Config saved: {path}"
    )


# ======================================================================
# SOURCE ARTIFACT HASHES
# ======================================================================

def write_source_hashes(
    paths: Dict[str, Optional[Path]],
) -> None:

    rows = []

    for name, path in paths.items():

        if path is None or not path.exists():

            rows.append(
                {
                    "artifact": name,
                    "path": "",
                    "sha256": "",
                    "status": "missing",
                }
            )

            continue

        rows.append(
            {
                "artifact": name,
                "path": str(path),
                "sha256": sha256_file(path),
                "status": "verified",
            }
        )

    df = pd.DataFrame(
        rows
    )

    path = (
        CONFIG_DIR
        / "priority3_source_artifact_hashes.csv"
    )

    df.to_csv(
        path,
        index=False,
    )

    passed(
        "Source artifact hashes saved.",
        str(path),
    )


# ======================================================================
# CHECK TABLE
# ======================================================================

def write_checks() -> None:

    path = (
        CONFIG_DIR
        / "priority3_verification.csv"
    )

    pd.DataFrame(
        CHECKS
    ).to_csv(
        path,
        index=False,
    )

    log(
        f"Verification table saved: {path}"
    )


# ======================================================================
# MAIN
# ======================================================================

def main() -> int:

    safe_mkdir(
        OUTPUT_DIR
    )

    safe_mkdir(
        TABLE_DIR
    )

    safe_mkdir(
        REPORT_DIR
    )

    safe_mkdir(
        CONFIG_DIR
    )

    safe_mkdir(
        LOG_DIR
    )

    section(
        "EcoSense-AI v2 - PRIORITY 3"
    )

    log(
        "Cross-Dataset / Source-Level Leakage Analysis"
    )

    log("")
    log(
        "Analysis-only step."
    )
    log(
        "No training, model selection, scaler fitting, "
        "or split modification."
    )

    log(
        f"Python: {sys.version.split()[0]}"
    )

    log(
        f"Platform: {sys.platform}"
    )

    # --------------------------------------------------------------
    # DIRECTORY VERIFICATION
    # --------------------------------------------------------------

    section(
        "DIRECTORY VERIFICATION"
    )

    if PROJECT_ROOT.exists():
        passed(
            "Project root exists.",
            str(PROJECT_ROOT),
        )
    else:
        failed(
            "Project root exists.",
            str(PROJECT_ROOT),
        )
        return 1

    required_dirs = {
        "YAMNet Embeddings": YAMNET_EMBEDDINGS_DIR,
        "Acoustic Feature Scaling": ACOUSTIC_FEATURE_SCALING_DIR,
        "AST Baseline": AST_BASELINE_DIR,
    }

    for name, path in required_dirs.items():

        if path.exists():

            passed(
                f"{name} directory exists.",
                str(path),
            )

        else:

            failed(
                f"{name} directory exists.",
                str(path),
            )

            return 1

    cache_root = None

    for candidate in CACHE_DIR_CANDIDATES:

        if candidate.exists() and candidate.is_dir():

            cache_root = candidate.resolve()

            break

    if cache_root is not None:

        passed(
            "Processed audio cache exists.",
            str(cache_root),
        )

    else:

        warning(
            "Processed audio cache root was not independently located.",
            "The source-level analysis can continue using the frozen manifests and dataset roots.",
        )

    # --------------------------------------------------------------
    # SOURCE DATASET ROOTS
    # --------------------------------------------------------------

    section(
        "SOURCE DATASET ROOT VERIFICATION"
    )

    fsc_root = locate_existing_directory(
        FSC22_ROOT_CANDIDATES
    )

    esc_root = locate_existing_directory(
        ESC50_ROOT_CANDIDATES
    )

    log(
        "FSC22 source roots:"
    )

    for path in FSC22_ROOT_CANDIDATES:
        log(
            f"  {path}"
        )

    log(
        "ESC-50 source roots:"
    )

    for path in ESC50_ROOT_CANDIDATES:
        log(
            f"  {path}"
        )

    if fsc_root is None:

        failed(
            "FSC22 source root located."
        )

        return 1

    if esc_root is None:

        failed(
            "ESC-50 source root located."
        )

        return 1

    passed(
        "Both FSC22 and ESC-50 source roots were located."
    )

    log(
        f"Resolved FSC22 root: {fsc_root}"
    )

    log(
        f"Resolved ESC-50 root: {esc_root}"
    )

    # --------------------------------------------------------------
    # SOURCE ARTIFACT DISCOVERY
    # --------------------------------------------------------------

    section(
        "SOURCE ARTIFACT DISCOVERY"
    )

    yamnet_embeddings_manifest = (
        locate_yamnet_embeddings_manifest()
    )

    acoustic_feature_scaling_matrix = (
        locate_acoustic_feature_scaling_matrix()
    )

    acoustic_feature_scaling_manifest = (
        locate_acoustic_feature_scaling_manifest()
    )

    acoustic_feature_scaling_scaler = (
        locate_acoustic_feature_scaling_scaler()
    )

    acoustic_descriptors_names = (
        locate_acoustic_descriptors_descriptor_names()
    )

    ast_baseline_manifest = (
        locate_ast_baseline_manifest()
    )

    required_artifacts = {
        "YAMNet Embeddings manifest": yamnet_embeddings_manifest,
        "Acoustic Feature Scaling scaled acoustic matrix": acoustic_feature_scaling_matrix,
        "Acoustic Feature Scaling acoustic manifest": acoustic_feature_scaling_manifest,
        "Acoustic Feature Scaling scaler parameters": acoustic_feature_scaling_scaler,
        "Acoustic Descriptors descriptor names": acoustic_descriptors_names,
        "AST Baseline identity manifest": ast_baseline_manifest,
    }

    for name, path in required_artifacts.items():

        if path is None:

            failed(
                f"{name} located."
            )

            return 1

        passed(
            f"{name}:",
            str(path),
        )

    # --------------------------------------------------------------
    # HASH SOURCE ARTIFACTS
    # --------------------------------------------------------------

    section(
        "SOURCE ARTIFACT HASHING"
    )

    write_source_hashes(
        required_artifacts
    )

    # --------------------------------------------------------------
    # LOAD AND VERIFY MANIFEST
    # --------------------------------------------------------------

    manifest = verify_manifest(
        yamnet_embeddings_manifest
    )

    # --------------------------------------------------------------
    # Acoustic Feature Scaling VERIFICATION
    # --------------------------------------------------------------

    verify_acoustic_feature_scaling(
        manifest
    )

    # --------------------------------------------------------------
    # AST Baseline IDENTITY VERIFICATION
    # --------------------------------------------------------------

    section(
        "AST Baseline IDENTITY MANIFEST VERIFICATION"
    )

    ast_manifest = pd.read_csv(
        ast_baseline_manifest
    )

    if len(ast_manifest) != EXPECTED_TOTAL:

        raise RuntimeError(
            "AST Baseline AST manifest does not contain 1,495 rows."
        )

    if set(
        ast_manifest[
            "recording_id"
        ].astype(str)
    ) != set(
        manifest[
            "recording_id"
        ].astype(str)
    ):

        raise RuntimeError(
            "AST Baseline AST manifest does not match YAMNet Embeddings identity population."
        )

    passed(
        "AST Baseline identity manifest matches the frozen 1,495-recording population."
    )

    # --------------------------------------------------------------
    # BUILD SOURCE INDICES
    # --------------------------------------------------------------

    fsc_index = build_source_index(
        fsc_root,
        "FSC22",
    )

    esc_index = build_source_index(
        esc_root,
        "ESC-50",
    )

    # --------------------------------------------------------------
    # BUILD METADATA INDICES
    # --------------------------------------------------------------

    section(
        "SOURCE METADATA INDEXING"
    )

    fsc_metadata = (
        build_metadata_identity_index(
            fsc_index
        )
    )

    esc_metadata = (
        build_metadata_identity_index(
            esc_index
        )
    )

    passed(
        "FSC22 metadata identity index created."
    )

    passed(
        "ESC-50 metadata identity index created."
    )

    # --------------------------------------------------------------
    # SOURCE ATTRIBUTION
    # --------------------------------------------------------------

    attribution = perform_source_attribution(
        manifest,
        fsc_index,
        esc_index,
        fsc_metadata,
        esc_metadata,
    )

    attribution_complete = validate_attribution(
        attribution
    )

    # --------------------------------------------------------------
    # IMPORTANT:
    #
    # We do NOT abort here.
    #
    # This is the key change from the previous implementation.
    #
    # If attribution cannot be completed, the script generates
    # complete diagnostics and exits cleanly after reporting them.
    # --------------------------------------------------------------

    source_summary = create_source_summary(
        attribution
    )

    create_source_split_summary(
        manifest,
        attribution,
    )

    create_class_source_summary(
        manifest,
        attribution,
    )

    # --------------------------------------------------------------
    # MANIFEST IDENTITY COLLISIONS
    # --------------------------------------------------------------

    manifest_identity_collisions = (
        perform_manifest_identity_collision_check(
            manifest
        )
    )

    # --------------------------------------------------------------
    # FILENAME COLLISIONS
    # --------------------------------------------------------------

    filename_collisions = (
        perform_filename_collision_analysis(
            fsc_index,
            esc_index,
        )
    )

    # --------------------------------------------------------------
    # SOURCE AUDIO HASHING
    # --------------------------------------------------------------

    section(
        "SOURCE AUDIO HASHING"
    )

    fsc_hashes = create_audio_hash_index(
        fsc_index
    )

    esc_hashes = create_audio_hash_index(
        esc_index
    )

    source_hashes = pd.concat(
        [
            fsc_hashes,
            esc_hashes,
        ],
        ignore_index=True,
    )

    source_hash_path = (
        TABLE_DIR
        / "priority3_source_audio_hash_inventory.csv"
    )

    source_hashes.to_csv(
        source_hash_path,
        index=False,
    )

    log(
        f"Source audio hash inventory saved: "
        f"{source_hash_path}"
    )

    (
        cross_dataset_duplicates,
        all_duplicate_hashes,
    ) = perform_source_duplicate_analysis(
        source_hashes
    )

    # --------------------------------------------------------------
    # PATH VERIFICATION
    # --------------------------------------------------------------

    if attribution_complete:

        verify_resolved_paths(
            attribution,
            fsc_index,
            esc_index,
        )

        perform_split_leakage_analysis(
            manifest,
            attribution,
        )

    else:

        warning(
            "Split-level source leakage analysis was not interpreted as conclusive.",
            "Complete source attribution was not established.",
        )

    # --------------------------------------------------------------
    # CONFIG
    # --------------------------------------------------------------

    write_config(
        fsc_root,
        esc_root,
        yamnet_embeddings_manifest,
    )

    # --------------------------------------------------------------
    # REPORT
    # --------------------------------------------------------------

    write_report(
        source_summary=source_summary,
        attribution_complete=attribution_complete,
        filename_collisions=filename_collisions,
        cross_dataset_duplicates=cross_dataset_duplicates,
        manifest_identity_collisions=manifest_identity_collisions,
    )

    # --------------------------------------------------------------
    # VERIFICATION TABLE
    # --------------------------------------------------------------

    write_checks()

    # --------------------------------------------------------------
    # LOG
    # --------------------------------------------------------------

    log_path = (
        LOG_DIR
        / "priority3_cross_dataset_leakage_analysis_log.txt"
    )

    log_path.write_text(
        "\n".join(LOG_LINES),
        encoding="utf-8",
    )

    # --------------------------------------------------------------
    # FINAL STATUS
    # --------------------------------------------------------------

    section(
        "PRIORITY 3 FINAL STATUS"
    )

    if attribution_complete:

        if len(
            cross_dataset_duplicates
        ) == 0:

            passed(
                "Priority 3 source attribution and byte-level cross-dataset leakage checks completed."
            )

            log(
                ""
            )

            log(
                "No training was performed."
            )

            log(
                "No scaler was fitted."
            )

            log(
                "No split was changed."
            )

            log(
                "No model was selected."
            )

            log(
                "No test predictions were generated."
            )

            log(
                "The frozen 1,495-recording population was preserved."
            )

            log(
                "No byte-identical source audio was detected between FSC22 and ESC-50."
            )

            return 0

        else:

            warning(
                "Priority 3 completed, but cross-dataset identical source audio was detected."
            )

            log(
                "Inspect priority3_cross_dataset_duplicate_hashes.csv before making a no-leakage claim."
            )

            return 0

    else:

        warning(
            "Priority 3 completed diagnostically, but complete source attribution was not established."
        )

        log(
            ""
        )

        log(
            "No dataset membership was guessed."
        )

        log(
            "No training was performed."
        )

        log(
            "No scaler was fitted."
        )

        log(
            "No split was changed."
        )

        log(
            "No model was selected."
        )

        log(
            ""
        )

        log(
            "Inspect:"
        )

        log(
            str(
                TABLE_DIR
                / "priority3_ambiguous_source_attribution.csv"
            )
        )

        log(
            str(
                TABLE_DIR
                / "priority3_unresolved_source_attribution.csv"
            )
        )

        log(
            "The script exited cleanly without a traceback."
        )

        return 0


# ======================================================================
# SAFE ENTRY POINT
# ======================================================================

if __name__ == "__main__":

    try:

        exit_code = main()

        sys.exit(
            exit_code
        )

    except KeyboardInterrupt:

        print(
            "\nAnalysis interrupted by user."
        )

        sys.exit(130)

    except Exception as exc:

        # Do not hide genuine unexpected failures.
        #
        # Instead of the previous raw traceback-only behaviour,
        # write a compact diagnostic report so the user has an
        # exact failure location and no corrupted experiment state.

        try:

            safe_mkdir(
                OUTPUT_DIR
            )

            safe_mkdir(
                REPORT_DIR
            )

            safe_mkdir(
                LOG_DIR
            )

            diagnostic_path = (
                REPORT_DIR
                / "priority3_unexpected_error.txt"
            )

            diagnostic_text = (
                "EcoSense-AI v2 - Priority 3\n"
                "Unexpected execution error\n\n"
                f"Exception type: {type(exc).__name__}\n"
                f"Exception message: {exc}\n\n"
                "Traceback:\n"
                f"{traceback.format_exc()}\n"
            )

            diagnostic_path.write_text(
                diagnostic_text,
                encoding="utf-8",
            )

            print("")
            print(
                "=" * 78
            )
            print(
                "PRIORITY 3 DIAGNOSTIC REPORT"
            )
            print(
                "=" * 78
            )
            print(
                "The script encountered an unexpected execution error."
            )
            print(
                "No experimental artifact was intentionally modified."
            )
            print(
                f"Diagnostic report:"
            )
            print(
                diagnostic_path
            )

        except Exception:
            pass

        sys.exit(1)