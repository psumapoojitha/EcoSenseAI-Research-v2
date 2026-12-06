from __future__ import annotations

import hashlib
import json
import logging
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ============================================================
# PRIORITY 3C
# CANDIDATE NEAR-DUPLICATE REVIEW / ADJUDICATION
#
# PURPOSE:
#   Review the frozen candidates produced by Priority 3B.
#
# IMPORTANT:
#   This script does NOT:
#       - train a model
#       - fit a scaler
#       - fit a feature selector
#       - modify train/validation/test splits
#       - modify model selection
#       - modify test predictions
#       - claim that representation similarity proves duplication
#
# It only performs deterministic evidence aggregation and
# candidate adjudication from already-frozen artifacts.
# ============================================================


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(
    __import__("os").environ.get("ECOSENSE_ROOT", ".")
).resolve()

ANALYSIS_ROOT = PROJECT_ROOT / "datasets" / "analysis"

YAMNET_EMBEDDINGS_DIR = ANALYSIS_ROOT / "yamnet_embeddings"

PRIORITY3_DIR = (
    ANALYSIS_ROOT / "priority3_cross_dataset_leakage_analysis"
)

PRIORITY3B_DIR = (
    ANALYSIS_ROOT / "priority3_near_duplicate_audit"
)

OUTPUT_DIR = (
    ANALYSIS_ROOT / "priority3_near_duplicate_review"
)

TABLE_DIR = OUTPUT_DIR / "tables"
REPORT_DIR = OUTPUT_DIR / "reports"
CONFIG_DIR = OUTPUT_DIR / "config"
LOG_DIR = OUTPUT_DIR / "logs"


# ============================================================
# 2. INPUT ARTIFACTS
# ============================================================

YAMNET_EMBEDDINGS_MANIFEST = (
    YAMNET_EMBEDDINGS_DIR / "yamnet_embedding_manifest.csv"
)

PRIORITY3A_ATTRIBUTION = (
    PRIORITY3_DIR
    / "tables"
    / "priority3_source_attribution.csv"
)

PRIORITY3B_CROSS_DATASET = (
    PRIORITY3B_DIR
    / "tables"
    / "priority3_cross_dataset_near_duplicate_candidates.csv"
)

PRIORITY3B_CROSS_SPLIT = (
    PRIORITY3B_DIR
    / "tables"
    / "priority3_cross_split_near_duplicate_candidates.csv"
)

PRIORITY3B_SUMMARY = (
    PRIORITY3B_DIR
    / "tables"
    / "priority3_near_duplicate_summary.csv"
)

PRIORITY3B_VERIFICATION = (
    PRIORITY3B_DIR
    / "tables"
    / "priority3_verification.csv"
)


# ============================================================
# 3. EXPECTED FROZEN PROTOCOL
# ============================================================

EXPECTED_TOTAL = 1495
EXPECTED_TRAIN = 988
EXPECTED_VALIDATION = 247
EXPECTED_TEST = 260

EXPECTED_CLASSES = 13

EXPECTED_DATASET_COUNTS = {
    "FSC22": 975,
    "ESC-50": 520,
}

EXPECTED_CANDIDATES_CROSS_DATASET = 6
EXPECTED_CANDIDATES_CROSS_SPLIT = 32
EXPECTED_CANDIDATES_TOTAL = 38


# ============================================================
# 4. LOGGING
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "priority3_candidate_review_log.txt"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)

logger = logging.getLogger("priority3_candidate_review")


# ============================================================
# 5. HELPERS
# ============================================================

def log(message: str = "") -> None:
    logger.info(message)


def fail(message: str) -> None:
    logger.error("FAIL: %s", message)
    raise RuntimeError(message)


def passed(message: str) -> None:
    logger.info("PASS: %s", message)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def normalize_text(value) -> str:
    if pd.isna(value):
        return ""

    return str(value).strip()


def normalize_path(value) -> str:
    value = normalize_text(value)

    if not value:
        return ""

    try:
        return str(Path(value).resolve()).lower()
    except Exception:
        return value.lower()


def resolve_column(
    df: pd.DataFrame,
    candidates: List[str],
    required: bool = True,
) -> Optional[str]:
    normalized = {
        str(c).strip().lower(): c
        for c in df.columns
    }

    for candidate in candidates:
        key = candidate.strip().lower()

        if key in normalized:
            return normalized[key]

    if required:
        fail(
            "Could not resolve required column. "
            f"Candidates={candidates}; "
            f"Available={list(df.columns)}"
        )

    return None


def resolve_pair_column(
    df: pd.DataFrame,
    base_candidates: List[str],
    suffix_candidates: List[str],
) -> Optional[str]:
    normalized = {
        str(c).strip().lower(): c
        for c in df.columns
    }

    for base in base_candidates:
        for suffix in suffix_candidates:
            candidate = f"{base}_{suffix}".lower()

            if candidate in normalized:
                return normalized[candidate]

    return None


def find_column_containing(
    df: pd.DataFrame,
    required_terms: List[str],
) -> Optional[str]:
    for col in df.columns:
        name = str(col).lower()

        if all(term.lower() in name for term in required_terms):
            return col

    return None


def numeric_series(
    df: pd.DataFrame,
    column: Optional[str],
) -> pd.Series:
    if column is None:
        return pd.Series(
            np.nan,
            index=df.index,
            dtype=float,
        )

    return pd.to_numeric(
        df[column],
        errors="coerce",
    )


def canonical_recording_key(value) -> str:
    value = normalize_text(value)

    if not value:
        return ""

    return value


def canonical_dataset(value) -> str:
    value = normalize_text(value)

    lower = value.lower()

    if "fsc22" in lower:
        return "FSC22"

    if "esc" in lower:
        return "ESC-50"

    return value


def canonical_split(value) -> str:
    value = normalize_text(value).lower()

    if value in {"val", "valid", "validation"}:
        return "validation"

    if value == "train":
        return "train"

    if value == "test":
        return "test"

    return normalize_text(value)


def looks_like_same_filename(
    filename_a: str,
    filename_b: str,
) -> bool:
    a = normalize_text(filename_a).lower()
    b = normalize_text(filename_b).lower()

    if not a or not b:
        return False

    if a == b:
        return True

    # Compare normalized stems.
    stem_a = re.sub(
        r"[^a-z0-9]+",
        "",
        Path(a).stem.lower(),
    )

    stem_b = re.sub(
        r"[^a-z0-9]+",
        "",
        Path(b).stem.lower(),
    )

    if stem_a and stem_b and stem_a == stem_b:
        return True

    return False


def safe_float(value) -> float:
    try:
        value = float(value)

        if np.isfinite(value):
            return value

    except Exception:
        pass

    return np.nan


# ============================================================
# 6. START
# ============================================================

log("=" * 80)
log("PRIORITY 3C — CANDIDATE REVIEW / ADJUDICATION")
log("=" * 80)

log(f"Python: {sys.version}")
log(f"Project root: {PROJECT_ROOT}")
log(f"Output directory: {OUTPUT_DIR}")


# ============================================================
# 7. VERIFY PROJECT ROOT
# ============================================================

if not PROJECT_ROOT.exists():
    fail(f"Project root not found: {PROJECT_ROOT}")

passed("Project root exists.")


# ============================================================
# 8. VERIFY INPUT FILES
# ============================================================

required_inputs = {
    "YAMNet Embeddings manifest": YAMNET_EMBEDDINGS_MANIFEST,
    "Priority3A source attribution": PRIORITY3A_ATTRIBUTION,
    "Priority3B cross-dataset candidates": PRIORITY3B_CROSS_DATASET,
    "Priority3B cross-split candidates": PRIORITY3B_CROSS_SPLIT,
    "Priority3B summary": PRIORITY3B_SUMMARY,
    "Priority3B verification": PRIORITY3B_VERIFICATION,
}

for name, path in required_inputs.items():
    if not path.exists():
        fail(f"{name} not found: {path}")

    log(f"Located {name}: {path}")

passed("All required Priority 3C input artifacts located.")


# ============================================================
# 9. LOAD YAMNet Embeddings MANIFEST
# ============================================================

yamnet_embeddings = pd.read_csv(YAMNET_EMBEDDINGS_MANIFEST)

log(f"YAMNet Embeddings manifest rows: {len(yamnet_embeddings)}")

if len(yamnet_embeddings) != EXPECTED_TOTAL:
    fail(
        f"Expected {EXPECTED_TOTAL} YAMNet Embeddings recordings, "
        f"found {len(yamnet_embeddings)}."
    )

yamnet_embeddings_id_col = resolve_column(
    yamnet_embeddings,
    [
        "recording_id",
        "id",
        "sample_id",
        "audio_id",
    ],
)

yamnet_embeddings_split_col = resolve_column(
    yamnet_embeddings,
    [
        "split",
        "dataset_split",
    ],
)

yamnet_embeddings_class_col = resolve_column(
    yamnet_embeddings,
    [
        "unified_class",
        "class",
        "label",
        "target",
    ],
)

yamnet_embeddings_embedding_col = resolve_column(
    yamnet_embeddings,
    [
        "embedding_path",
        "feature_path",
        "path",
    ],
    required=False,
)

yamnet_embeddings_source_filename_col = resolve_column(
    yamnet_embeddings,
    [
        "source_filename",
        "filename",
        "audio_filename",
    ],
    required=False,
)

yamnet_embeddings_source_path_col = resolve_column(
    yamnet_embeddings,
    [
        "source_path",
        "audio_path",
        "filepath",
        "file_path",
    ],
    required=False,
)

yamnet_embeddings_ids = (
    yamnet_embeddings[yamnet_embeddings_id_col]
    .astype(str)
    .map(canonical_recording_key)
)

if yamnet_embeddings_ids.nunique() != EXPECTED_TOTAL:
    fail(
        "YAMNet Embeddings recording IDs are not unique."
    )

passed("YAMNet Embeddings recording identity is unique.")


# ============================================================
# 10. VERIFY FROZEN SPLIT
# ============================================================

split_counts = (
    yamnet_embeddings[yamnet_embeddings_split_col]
    .map(canonical_split)
    .value_counts()
    .to_dict()
)

expected_split_counts = {
    "train": EXPECTED_TRAIN,
    "validation": EXPECTED_VALIDATION,
    "test": EXPECTED_TEST,
}

for split_name, expected_count in expected_split_counts.items():

    actual_count = int(
        split_counts.get(split_name, 0)
    )

    if actual_count != expected_count:
        fail(
            f"Frozen split mismatch for {split_name}: "
            f"expected {expected_count}, "
            f"found {actual_count}."
        )

passed(
    "YAMNet Embeddings frozen split verified: "
    "988 train / 247 validation / 260 test."
)


# ============================================================
# 11. LOAD PRIORITY 3A ATTRIBUTION
# ============================================================

attr = pd.read_csv(PRIORITY3A_ATTRIBUTION)

attr_id_col = resolve_column(
    attr,
    [
        "recording_id",
        "id",
        "sample_id",
    ],
)

attr_dataset_col = resolve_column(
    attr,
    [
        "resolved_dataset",
        "source_dataset",
        "dataset",
    ],
)

attr_source_path_col = resolve_column(
    attr,
    [
        "resolved_source_path",
        "source_path",
        "audio_path",
    ],
    required=False,
)

attr_source_filename_col = resolve_column(
    attr,
    [
        "resolved_source_filename",
        "source_filename",
        "filename",
    ],
    required=False,
)

attr_status_col = resolve_column(
    attr,
    [
        "resolution_status",
        "status",
    ],
    required=False,
)

log(f"Priority3A attribution rows: {len(attr)}")

if len(attr) != EXPECTED_TOTAL:
    fail(
        "Priority3A attribution does not contain "
        f"{EXPECTED_TOTAL} rows."
    )

attr["resolved_dataset_canonical"] = (
    attr[attr_dataset_col]
    .map(canonical_dataset)
)

dataset_counts = (
    attr["resolved_dataset_canonical"]
    .value_counts()
    .to_dict()
)

for dataset_name, expected_count in EXPECTED_DATASET_COUNTS.items():

    actual = int(
        dataset_counts.get(dataset_name, 0)
    )

    if actual != expected_count:
        fail(
            f"Priority3A dataset count mismatch for "
            f"{dataset_name}: expected {expected_count}, "
            f"found {actual}."
        )

passed(
    "Priority3A source attribution counts verified: "
    "FSC22=975, ESC-50=520."
)


# ============================================================
# 12. BUILD FROZEN RECORDING METADATA
# ============================================================

yamnet_embeddings_meta = pd.DataFrame({
    "recording_id": yamnet_embeddings[yamnet_embeddings_id_col]
        .astype(str)
        .map(canonical_recording_key),

    "split": yamnet_embeddings[yamnet_embeddings_split_col]
        .map(canonical_split),

    "class": yamnet_embeddings[yamnet_embeddings_class_col]
        .astype(str)
        .str.strip(),
})

if yamnet_embeddings_source_filename_col:
    yamnet_embeddings_meta["source_filename"] = (
        yamnet_embeddings[yamnet_embeddings_source_filename_col]
        .astype(str)
        .str.strip()
    )
else:
    yamnet_embeddings_meta["source_filename"] = ""

if yamnet_embeddings_source_path_col:
    yamnet_embeddings_meta["source_path"] = (
        yamnet_embeddings[yamnet_embeddings_source_path_col]
        .astype(str)
        .str.strip()
    )
else:
    yamnet_embeddings_meta["source_path"] = ""


attr_meta = pd.DataFrame({
    "recording_id": attr[attr_id_col]
        .astype(str)
        .map(canonical_recording_key),

    "resolved_dataset": attr["resolved_dataset_canonical"],
})

if attr_source_filename_col:
    attr_meta["resolved_source_filename"] = (
        attr[attr_source_filename_col]
        .astype(str)
        .str.strip()
    )
else:
    attr_meta["resolved_source_filename"] = ""

if attr_source_path_col:
    attr_meta["resolved_source_path"] = (
        attr[attr_source_path_col]
        .astype(str)
        .str.strip()
    )
else:
    attr_meta["resolved_source_path"] = ""

if attr_status_col:
    attr_meta["resolution_status"] = (
        attr[attr_status_col]
        .astype(str)
        .str.strip()
    )
else:
    attr_meta["resolution_status"] = ""


record_meta = yamnet_embeddings_meta.merge(
    attr_meta,
    on="recording_id",
    how="left",
    validate="one_to_one",
)

if len(record_meta) != EXPECTED_TOTAL:
    fail(
        "Merged frozen recording metadata does not "
        "contain all 1495 recordings."
    )

if record_meta["resolved_dataset"].isna().any():
    fail(
        "Some YAMNet Embeddings recordings lack Priority3A "
        "dataset attribution."
    )

passed(
    "Frozen YAMNet Embeddings + Priority3A recording metadata aligned."
)


# ============================================================
# 13. LOAD PRIORITY 3B CANDIDATE TABLES
# ============================================================

cross_dataset = pd.read_csv(
    PRIORITY3B_CROSS_DATASET
)

cross_split = pd.read_csv(
    PRIORITY3B_CROSS_SPLIT
)

log(
    f"Priority3B cross-dataset candidate rows: "
    f"{len(cross_dataset)}"
)

log(
    f"Priority3B cross-split candidate rows: "
    f"{len(cross_split)}"
)

if len(cross_dataset) != EXPECTED_CANDIDATES_CROSS_DATASET:
    fail(
        "Unexpected number of cross-dataset candidates: "
        f"expected {EXPECTED_CANDIDATES_CROSS_DATASET}, "
        f"found {len(cross_dataset)}."
    )

if len(cross_split) != EXPECTED_CANDIDATES_CROSS_SPLIT:
    fail(
        "Unexpected number of cross-split candidates: "
        f"expected {EXPECTED_CANDIDATES_CROSS_SPLIT}, "
        f"found {len(cross_split)}."
    )

passed(
    "Priority3B candidate counts verified: "
    "6 cross-dataset + 32 cross-split."
)


# ============================================================
# 14. RESOLVE CANDIDATE ID COLUMNS
# ============================================================

def resolve_candidate_pair_columns(
    df: pd.DataFrame,
) -> Tuple[str, str]:

    # First try explicit/common names.
    left_candidates = [
        "recording_id_a",
        "recording_id_1",
        "id_a",
        "id_1",
        "query_recording_id",
        "source_recording_id",
        "recording_a",
        "recording_1",
    ]

    right_candidates = [
        "recording_id_b",
        "recording_id_2",
        "id_b",
        "id_2",
        "neighbor_recording_id",
        "target_recording_id",
        "candidate_recording_id",
        "recording_b",
        "recording_2",
    ]

    left = resolve_column(
        df,
        left_candidates,
        required=False,
    )

    right = resolve_column(
        df,
        right_candidates,
        required=False,
    )

    if left and right:
        return left, right

    # Try generic columns containing recording + number/side.
    recording_cols = [
        c for c in df.columns
        if "recording" in str(c).lower()
        or str(c).lower() in {"id_a", "id_b"}
    ]

    if len(recording_cols) >= 2:
        # Prefer columns with 1/a and 2/b semantics.
        def score(col: str, side: str) -> int:
            name = str(col).lower()

            score_value = 0

            if side == "left":
                if name.endswith("_a"):
                    score_value += 10
                if name.endswith("_1"):
                    score_value += 9
                if "query" in name:
                    score_value += 8
                if "source" in name:
                    score_value += 7

            else:
                if name.endswith("_b"):
                    score_value += 10
                if name.endswith("_2"):
                    score_value += 9
                if "neighbor" in name:
                    score_value += 8
                if "target" in name:
                    score_value += 7
                if "candidate" in name:
                    score_value += 6

            return score_value

        left = max(
            recording_cols,
            key=lambda c: score(c, "left"),
        )

        remaining = [
            c for c in recording_cols
            if c != left
        ]

        right = max(
            remaining,
            key=lambda c: score(c, "right"),
        )

        if left != right:
            return left, right

    fail(
        "Could not resolve the two recording-ID columns "
        f"from candidate table. Available columns: "
        f"{list(df.columns)}"
    )


cross_dataset_left, cross_dataset_right = (
    resolve_candidate_pair_columns(cross_dataset)
)

cross_split_left, cross_split_right = (
    resolve_candidate_pair_columns(cross_split)
)

log(
    "Cross-dataset candidate ID columns: "
    f"{cross_dataset_left}, {cross_dataset_right}"
)

log(
    "Cross-split candidate ID columns: "
    f"{cross_split_left}, {cross_split_right}"
)


# ============================================================
# 15. RESOLVE NUMERIC SIMILARITY COLUMNS
# ============================================================

def resolve_similarity_columns(
    df: pd.DataFrame,
) -> Dict[str, Optional[str]]:

    result = {
        "yamnet_similarity": None,
        "acoustic_similarity": None,
        "combined_similarity": None,
        "distance": None,
    }

    # Exact / common candidates first.
    result["yamnet_similarity"] = resolve_column(
        df,
        [
            "yamnet_cosine_similarity",
            "yamnet_similarity",
            "embedding_cosine_similarity",
            "cosine_similarity",
            "similarity",
        ],
        required=False,
    )

    result["acoustic_similarity"] = resolve_column(
        df,
        [
            "acoustic_cosine_similarity",
            "acoustic_similarity",
            "descriptor_cosine_similarity",
            "acoustic_feature_similarity",
        ],
        required=False,
    )

    result["combined_similarity"] = resolve_column(
        df,
        [
            "combined_similarity",
            "dual_representation_similarity",
            "mean_similarity",
            "joint_similarity",
        ],
        required=False,
    )

    result["distance"] = resolve_column(
        df,
        [
            "distance",
            "euclidean_distance",
            "feature_distance",
        ],
        required=False,
    )

    # Flexible fallbacks.
    if result["yamnet_similarity"] is None:
        result["yamnet_similarity"] = find_column_containing(
            df,
            ["yamnet", "similarity"],
        )

    if result["acoustic_similarity"] is None:
        result["acoustic_similarity"] = find_column_containing(
            df,
            ["acoustic", "similarity"],
        )

    if result["combined_similarity"] is None:
        result["combined_similarity"] = find_column_containing(
            df,
            ["combined", "similarity"],
        )

    if result["distance"] is None:
        result["distance"] = find_column_containing(
            df,
            ["distance"],
        )

    return result


cross_dataset_similarity_cols = (
    resolve_similarity_columns(cross_dataset)
)

cross_split_similarity_cols = (
    resolve_similarity_columns(cross_split)
)

log(
    "Cross-dataset similarity columns: "
    f"{cross_dataset_similarity_cols}"
)

log(
    "Cross-split similarity columns: "
    f"{cross_split_similarity_cols}"
)


# ============================================================
# 16. LOAD CANDIDATE SOURCE METADATA
# ============================================================

record_lookup = (
    record_meta
    .set_index("recording_id")
    .to_dict(orient="index")
)


# ============================================================
# 17. BUILD ONE CANDIDATE REVIEW TABLE
# ============================================================

def build_review_table(
    df: pd.DataFrame,
    pair_type: str,
    left_col: str,
    right_col: str,
    similarity_cols: Dict[str, Optional[str]],
) -> pd.DataFrame:

    rows = []

    for _, candidate in df.iterrows():

        left_id = canonical_recording_key(
            candidate[left_col]
        )

        right_id = canonical_recording_key(
            candidate[right_col]
        )

        left_meta = record_lookup.get(left_id, {})
        right_meta = record_lookup.get(right_id, {})

        left_exists = bool(left_meta)
        right_exists = bool(right_meta)

        left_dataset = (
            left_meta.get("resolved_dataset", "")
        )

        right_dataset = (
            right_meta.get("resolved_dataset", "")
        )

        left_split = (
            left_meta.get("split", "")
        )

        right_split = (
            right_meta.get("split", "")
        )

        left_class = (
            left_meta.get("class", "")
        )

        right_class = (
            right_meta.get("class", "")
        )

        left_filename = (
            left_meta.get(
                "resolved_source_filename",
                "",
            )
        )

        right_filename = (
            right_meta.get(
                "resolved_source_filename",
                "",
            )
        )

        left_path = (
            left_meta.get(
                "resolved_source_path",
                "",
            )
        )

        right_path = (
            right_meta.get(
                "resolved_source_path",
                "",
            )
        )

        same_dataset = (
            left_dataset != ""
            and left_dataset == right_dataset
        )

        same_split = (
            left_split != ""
            and left_split == right_split
        )

        same_class = (
            left_class != ""
            and left_class == right_class
        )

        filename_match = looks_like_same_filename(
            left_filename,
            right_filename,
        )

        yamnet_similarity = safe_float(
            candidate.get(
                similarity_cols["yamnet_similarity"],
                np.nan,
            )
        ) if similarity_cols["yamnet_similarity"] else np.nan

        acoustic_similarity = safe_float(
            candidate.get(
                similarity_cols["acoustic_similarity"],
                np.nan,
            )
        ) if similarity_cols["acoustic_similarity"] else np.nan

        combined_similarity = safe_float(
            candidate.get(
                similarity_cols["combined_similarity"],
                np.nan,
            )
        ) if similarity_cols["combined_similarity"] else np.nan

        distance = safe_float(
            candidate.get(
                similarity_cols["distance"],
                np.nan,
            )
        ) if similarity_cols["distance"] else np.nan

        # ----------------------------------------------------
        # IMPORTANT:
        # Similarity alone is NOT treated as proof of duplication.
        # ----------------------------------------------------

        evidence_flags = []

        if same_class:
            evidence_flags.append("same_class")

        if filename_match:
            evidence_flags.append(
                "same_or_normalized_source_filename"
            )

        if (
            np.isfinite(yamnet_similarity)
            and yamnet_similarity >= 0.99
        ):
            evidence_flags.append(
                "very_high_yamnet_similarity"
            )

        if (
            np.isfinite(acoustic_similarity)
            and acoustic_similarity >= 0.99
        ):
            evidence_flags.append(
                "very_high_acoustic_similarity"
            )

        if (
            np.isfinite(combined_similarity)
            and combined_similarity >= 0.99
        ):
            evidence_flags.append(
                "very_high_combined_similarity"
            )

        # ----------------------------------------------------
        # Deterministic adjudication.
        #
        # Only exact identity evidence can be automatically
        # classified as confirmed duplicate.
        # ----------------------------------------------------

        if not left_exists or not right_exists:

            adjudication = (
                "REVIEW_REQUIRED_MISSING_RECORD"
            )

            confidence = "insufficient"

            rationale = (
                "One or both candidate recording IDs could "
                "not be resolved against the frozen YAMNet Embeddings "
                "manifest."
            )

        elif left_id == right_id:

            adjudication = "CONFIRMED_SAME_RECORDING"

            confidence = "high"

            rationale = (
                "Both candidate sides resolve to the same "
                "frozen recording ID."
            )

        elif left_path and right_path:
            left_norm_path = normalize_path(left_path)
            right_norm_path = normalize_path(right_path)

            if (
                left_norm_path
                and right_norm_path
                and left_norm_path == right_norm_path
            ):

                adjudication = (
                    "CONFIRMED_SAME_SOURCE_PATH"
                )

                confidence = "high"

                rationale = (
                    "Both candidate sides resolve to the "
                    "same source audio path."
                )

            elif (
                left_dataset != right_dataset
                and filename_match
            ):

                adjudication = (
                    "REVIEW_REQUIRED_POSSIBLE_SOURCE_REUSE"
                )

                confidence = "medium"

                rationale = (
                    "Different datasets have the same or "
                    "normalized source filename. This is "
                    "evidence requiring source-level inspection, "
                    "not proof of duplicate audio."
                )

            elif (
                pair_type == "cross_split"
                and left_split != right_split
                and filename_match
            ):

                adjudication = (
                    "REVIEW_REQUIRED_POSSIBLE_SPLIT_REUSE"
                )

                confidence = "medium"

                rationale = (
                    "Different frozen splits contain recordings "
                    "with the same or normalized source filename. "
                    "This requires source/audio inspection."
                )

            elif (
                np.isfinite(yamnet_similarity)
                or np.isfinite(acoustic_similarity)
                or np.isfinite(combined_similarity)
            ):

                adjudication = (
                    "REVIEW_REQUIRED_ACOUSTIC_SIMILARITY"
                )

                confidence = "low_to_medium"

                rationale = (
                    "The candidate was selected by the frozen "
                    "representation-level screening procedure. "
                    "Representation similarity does not establish "
                    "that the recordings are duplicates."
                )

            else:

                adjudication = (
                    "REVIEW_REQUIRED_INSUFFICIENT_EVIDENCE"
                )

                confidence = "insufficient"

                rationale = (
                    "The candidate does not contain enough "
                    "metadata evidence for automatic adjudication."
                )

        else:

            adjudication = (
                "REVIEW_REQUIRED_INSUFFICIENT_EVIDENCE"
            )

            confidence = "insufficient"

            rationale = (
                "Source paths are unavailable, so automatic "
                "source identity adjudication is not possible."
            )

        rows.append({
            "candidate_type": pair_type,

            "recording_id_a": left_id,
            "recording_id_b": right_id,

            "dataset_a": left_dataset,
            "dataset_b": right_dataset,

            "split_a": left_split,
            "split_b": right_split,

            "class_a": left_class,
            "class_b": right_class,

            "source_filename_a": left_filename,
            "source_filename_b": right_filename,

            "source_path_a": left_path,
            "source_path_b": right_path,

            "same_dataset": same_dataset,
            "same_split": same_split,
            "same_class": same_class,
            "filename_match": filename_match,

            "yamnet_similarity": yamnet_similarity,
            "acoustic_similarity": acoustic_similarity,
            "combined_similarity": combined_similarity,
            "distance": distance,

            "evidence_flags": ";".join(
                evidence_flags
            ),

            "adjudication": adjudication,
            "confidence": confidence,
            "rationale": rationale,
        })

    return pd.DataFrame(rows)


cross_dataset_review = build_review_table(
    cross_dataset,
    "cross_dataset",
    cross_dataset_left,
    cross_dataset_right,
    cross_dataset_similarity_cols,
)

cross_split_review = build_review_table(
    cross_split,
    "cross_split",
    cross_split_left,
    cross_split_right,
    cross_split_similarity_cols,
)


# ============================================================
# 18. COMBINE ALL CANDIDATES
# ============================================================

all_review = pd.concat(
    [
        cross_dataset_review,
        cross_split_review,
    ],
    ignore_index=True,
)


if len(all_review) != EXPECTED_CANDIDATES_TOTAL:
    fail(
        f"Expected {EXPECTED_CANDIDATES_TOTAL} total candidates, "
        f"found {len(all_review)}."
    )

passed(
    "All 38 Priority3B candidates were resolved into "
    "the Priority3C review table."
)


# ============================================================
# 19. DUPLICATE CANDIDATE KEY
# ============================================================

def pair_key(row) -> str:
    a = row["recording_id_a"]
    b = row["recording_id_b"]

    return "||".join(
        sorted([str(a), str(b)])
    )


all_review["candidate_pair_key"] = (
    all_review.apply(
        pair_key,
        axis=1,
    )
)

if (
    all_review["candidate_pair_key"]
    .duplicated()
    .any()
):
    fail(
        "Duplicate candidate pairs detected in combined "
        "Priority3C review."
    )

passed("All candidate pairs are unique.")


# ============================================================
# 20. AUTOMATIC ADJUDICATION SUMMARY
# ============================================================

adjudication_counts = (
    all_review["adjudication"]
    .value_counts()
    .rename_axis("adjudication")
    .reset_index(name="candidate_count")
)

confidence_counts = (
    all_review["confidence"]
    .value_counts()
    .rename_axis("confidence")
    .reset_index(name="candidate_count")
)


# ============================================================
# 21. CROSS-DATASET SUMMARY
# ============================================================

cross_dataset_summary = (
    cross_dataset_review[
        [
            "adjudication",
            "confidence",
        ]
    ]
    .value_counts()
    .reset_index(name="candidate_count")
)

cross_dataset_summary.insert(
    0,
    "candidate_type",
    "cross_dataset",
)


# ============================================================
# 22. CROSS-SPLIT SUMMARY
# ============================================================

cross_split_summary = (
    cross_split_review[
        [
            "adjudication",
            "confidence",
        ]
    ]
    .value_counts()
    .reset_index(name="candidate_count")
)

cross_split_summary.insert(
    0,
    "candidate_type",
    "cross_split",
)


# ============================================================
# 23. HIGH-PRIORITY REVIEW QUEUE
# ============================================================

review_queue = all_review.copy()

priority_map = {
    "CONFIRMED_SAME_RECORDING": 1,
    "CONFIRMED_SAME_SOURCE_PATH": 1,

    "REVIEW_REQUIRED_POSSIBLE_SOURCE_REUSE": 2,
    "REVIEW_REQUIRED_POSSIBLE_SPLIT_REUSE": 2,

    "REVIEW_REQUIRED_ACOUSTIC_SIMILARITY": 3,

    "REVIEW_REQUIRED_INSUFFICIENT_EVIDENCE": 4,
    "REVIEW_REQUIRED_MISSING_RECORD": 5,
}

review_queue["review_priority"] = (
    review_queue["adjudication"]
    .map(priority_map)
    .fillna(9)
    .astype(int)
)

review_queue = review_queue.sort_values(
    by=[
        "review_priority",
        "candidate_type",
        "combined_similarity",
        "yamnet_similarity",
    ],
    ascending=[
        True,
        True,
        False,
        False,
    ],
    na_position="last",
).reset_index(drop=True)


# ============================================================
# 24. SOURCE-LEVEL REVIEW TABLE
# ============================================================

source_review_columns = [
    "candidate_type",
    "recording_id_a",
    "recording_id_b",
    "dataset_a",
    "dataset_b",
    "split_a",
    "split_b",
    "class_a",
    "class_b",
    "source_filename_a",
    "source_filename_b",
    "filename_match",
    "yamnet_similarity",
    "acoustic_similarity",
    "combined_similarity",
    "adjudication",
    "confidence",
    "review_priority",
    "rationale",
]

source_review = review_queue[
    source_review_columns
].copy()


# ============================================================
# 25. SAVE TABLES
# ============================================================

ALL_REVIEW_FILE = (
    TABLE_DIR
    / "priority3_candidate_review.csv"
)

CROSS_DATASET_FILE = (
    TABLE_DIR
    / "priority3_cross_dataset_review.csv"
)

CROSS_SPLIT_FILE = (
    TABLE_DIR
    / "priority3_cross_split_review.csv"
)

QUEUE_FILE = (
    TABLE_DIR
    / "priority3_candidate_review_queue.csv"
)

ADJUDICATION_FILE = (
    TABLE_DIR
    / "priority3_adjudication_summary.csv"
)

CONFIDENCE_FILE = (
    TABLE_DIR
    / "priority3_confidence_summary.csv"
)

all_review.to_csv(
    ALL_REVIEW_FILE,
    index=False,
)

cross_dataset_review.to_csv(
    CROSS_DATASET_FILE,
    index=False,
)

cross_split_review.to_csv(
    CROSS_SPLIT_FILE,
    index=False,
)

review_queue.to_csv(
    QUEUE_FILE,
    index=False,
)

adjudication_counts.to_csv(
    ADJUDICATION_FILE,
    index=False,
)

confidence_counts.to_csv(
    CONFIDENCE_FILE,
    index=False,
)

log(
    f"Saved candidate review: {ALL_REVIEW_FILE}"
)

log(
    f"Saved cross-dataset review: {CROSS_DATASET_FILE}"
)

log(
    f"Saved cross-split review: {CROSS_SPLIT_FILE}"
)

log(
    f"Saved review queue: {QUEUE_FILE}"
)


# ============================================================
# 26. VERIFY TABLES
# ============================================================

if len(pd.read_csv(ALL_REVIEW_FILE)) != 38:
    fail(
        "Saved combined candidate review does not contain 38 rows."
    )

if len(pd.read_csv(CROSS_DATASET_FILE)) != 6:
    fail(
        "Saved cross-dataset review does not contain 6 rows."
    )

if len(pd.read_csv(CROSS_SPLIT_FILE)) != 32:
    fail(
        "Saved cross-split review does not contain 32 rows."
    )

passed(
    "Saved candidate review tables verified: "
    "38 total / 6 cross-dataset / 32 cross-split."
)


# ============================================================
# 27. BUILD VERIFICATION TABLE
# ============================================================

verification_rows = []


def verification(
    check_name: str,
    status: str,
    details: str,
) -> None:

    verification_rows.append({
        "check_name": check_name,
        "status": status,
        "details": details,
    })


verification(
    "project_root_exists",
    "PASS",
    str(PROJECT_ROOT),
)

verification(
    "manifest_rows",
    "PASS" if len(yamnet_embeddings) == 1495 else "FAIL",
    f"rows={len(yamnet_embeddings)}",
)

verification(
    "unique_recording_ids",
    "PASS"
    if yamnet_embeddings_ids.nunique() == 1495
    else "FAIL",
    f"unique_ids={yamnet_embeddings_ids.nunique()}",
)

verification(
    "frozen_split_train",
    "PASS"
    if split_counts.get("train", 0) == 988
    else "FAIL",
    f"count={split_counts.get('train', 0)}",
)

verification(
    "frozen_split_validation",
    "PASS"
    if split_counts.get("validation", 0) == 247
    else "FAIL",
    f"count={split_counts.get('validation', 0)}",
)

verification(
    "frozen_split_test",
    "PASS"
    if split_counts.get("test", 0) == 260
    else "FAIL",
    f"count={split_counts.get('test', 0)}",
)

verification(
    "priority3a_dataset_fsc22",
    "PASS"
    if dataset_counts.get("FSC22", 0) == 975
    else "FAIL",
    f"count={dataset_counts.get('FSC22', 0)}",
)

verification(
    "priority3a_dataset_esc50",
    "PASS"
    if dataset_counts.get("ESC-50", 0) == 520
    else "FAIL",
    f"count={dataset_counts.get('ESC-50', 0)}",
)

verification(
    "cross_dataset_candidate_count",
    "PASS"
    if len(cross_dataset_review) == 6
    else "FAIL",
    f"count={len(cross_dataset_review)}",
)

verification(
    "cross_split_candidate_count",
    "PASS"
    if len(cross_split_review) == 32
    else "FAIL",
    f"count={len(cross_split_review)}",
)

verification(
    "total_candidate_count",
    "PASS"
    if len(all_review) == 38
    else "FAIL",
    f"count={len(all_review)}",
)

verification(
    "candidate_pair_uniqueness",
    "PASS"
    if not all_review["candidate_pair_key"].duplicated().any()
    else "FAIL",
    "candidate pair keys are unique",
)


# ============================================================
# 28. IMPORTANT LEAKAGE INTERPRETATION CHECK
# ============================================================

confirmed_count = int(
    all_review["adjudication"]
    .isin(
        [
            "CONFIRMED_SAME_RECORDING",
            "CONFIRMED_SAME_SOURCE_PATH",
        ]
    )
    .sum()
)

verification(
    "automatically_confirmed_duplicate_count",
    "PASS",
    (
        f"confirmed={confirmed_count}; "
        "confirmation requires exact recording/source identity, "
        "not representation similarity"
    ),
)

VERIFICATION_FILE = (
    TABLE_DIR
    / "priority3_candidate_review_verification.csv"
)

verification_df = pd.DataFrame(
    verification_rows
)

verification_df.to_csv(
    VERIFICATION_FILE,
    index=False,
)

if (
    verification_df["status"]
    .eq("FAIL")
    .any()
):
    fail(
        "One or more Priority3C verification checks failed."
    )

passed(
    "Priority3C verification table contains no failures."
)


# ============================================================
# 29. BUILD CONFIGURATION
# ============================================================

config = {
    "step": "Priority 3C",
    "name": "Candidate near-duplicate review / adjudication",
    "project_root": str(PROJECT_ROOT),

    "frozen_protocol": {
        "total_recordings": EXPECTED_TOTAL,
        "train": EXPECTED_TRAIN,
        "validation": EXPECTED_VALIDATION,
        "test": EXPECTED_TEST,
        "classes": EXPECTED_CLASSES,
        "dataset_counts": EXPECTED_DATASET_COUNTS,
    },

    "candidate_counts": {
        "cross_dataset": len(cross_dataset_review),
        "cross_split": len(cross_split_review),
        "total": len(all_review),
    },

    "confirmed_identity_count": confirmed_count,

    "important_interpretation": (
        "Representation-level similarity is screening evidence "
        "and is not treated as proof of duplicate recording identity."
    ),

    "no_training": True,
    "no_model_selection": True,
    "no_split_modification": True,
    "no_test_recomputation": True,
    "no_scaler_refit": True,
}

CONFIG_FILE = (
    CONFIG_DIR
    / "priority3_candidate_review_config.json"
)

with CONFIG_FILE.open(
    "w",
    encoding="utf-8",
) as f:
    json.dump(
        config,
        f,
        indent=2,
    )

log(
    f"Saved configuration: {CONFIG_FILE}"
)


# ============================================================
# 30. BUILD REPORT
# ============================================================

report_lines = []

report_lines.append(
    "PRIORITY 3C — CANDIDATE NEAR-DUPLICATE REVIEW"
)

report_lines.append(
    "=" * 70
)

report_lines.append("")

report_lines.append(
    "Purpose:"
)

report_lines.append(
    "Review the frozen candidate pairs produced by Priority 3B "
    "without changing the dataset split, model, training, or "
    "held-out test evaluation."
)

report_lines.append("")

report_lines.append(
    "Frozen protocol:"
)

report_lines.append(
    f"Total recordings: {EXPECTED_TOTAL}"
)

report_lines.append(
    f"Train: {EXPECTED_TRAIN}"
)

report_lines.append(
    f"Validation: {EXPECTED_VALIDATION}"
)

report_lines.append(
    f"Test: {EXPECTED_TEST}"
)

report_lines.append("")

report_lines.append(
    "Candidate counts:"
)

report_lines.append(
    f"Cross-dataset candidates: "
    f"{len(cross_dataset_review)}"
)

report_lines.append(
    f"Cross-split candidates: "
    f"{len(cross_split_review)}"
)

report_lines.append(
    f"Total candidates: "
    f"{len(all_review)}"
)

report_lines.append("")

report_lines.append(
    "Automatic adjudication:"
)

for _, row in adjudication_counts.iterrows():

    report_lines.append(
        f"{row['adjudication']}: "
        f"{int(row['candidate_count'])}"
    )

report_lines.append("")

report_lines.append(
    "Interpretation rule:"
)

report_lines.append(
    "Similarity in YAMNet embeddings or acoustic descriptors "
    "is treated only as screening evidence. It is not treated "
    "as proof that two recordings are the same source recording."
)

report_lines.append("")

report_lines.append(
    f"Automatically confirmed identity cases: "
    f"{confirmed_count}"
)

report_lines.append("")

report_lines.append(
    "Cross-dataset candidate details:"
)

for _, row in cross_dataset_review.iterrows():

    report_lines.append(
        f"- {row['recording_id_a']} "
        f"({row['dataset_a']}, {row['class_a']}) "
        f"<-> "
        f"{row['recording_id_b']} "
        f"({row['dataset_b']}, {row['class_b']})"
    )

    report_lines.append(
        f"  adjudication={row['adjudication']}; "
        f"confidence={row['confidence']}"
    )

    report_lines.append(
        f"  YAMNet similarity="
        f"{row['yamnet_similarity']}"
    )

    report_lines.append(
        f"  acoustic similarity="
        f"{row['acoustic_similarity']}"
    )

    report_lines.append(
        f"  combined similarity="
        f"{row['combined_similarity']}"
    )

report_lines.append("")

report_lines.append(
    "Cross-split candidate details:"
)

for _, row in cross_split_review.iterrows():

    report_lines.append(
        f"- {row['recording_id_a']} "
        f"({row['split_a']}, {row['class_a']}) "
        f"<-> "
        f"{row['recording_id_b']} "
        f"({row['split_b']}, {row['class_b']})"
    )

    report_lines.append(
        f"  adjudication={row['adjudication']}; "
        f"confidence={row['confidence']}"
    )

    report_lines.append(
        f"  YAMNet similarity="
        f"{row['yamnet_similarity']}"
    )

    report_lines.append(
        f"  acoustic similarity="
        f"{row['acoustic_similarity']}"
    )

    report_lines.append(
        f"  combined similarity="
        f"{row['combined_similarity']}"
    )

report_lines.append("")

report_lines.append(
    "Conclusion:"
)

if confirmed_count == 0:

    report_lines.append(
        "No candidate was automatically confirmed as the same "
        "recording or the same source path using the available "
        "frozen metadata."
    )

    report_lines.append(
        "The candidates remain screening candidates and should "
        "not be described as confirmed leakage."
    )

else:

    report_lines.append(
        f"{confirmed_count} candidate(s) were automatically "
        "confirmed using exact recording/source identity evidence "
        "and require protocol review before final manuscript claims."
    )

report_lines.append("")

report_lines.append(
    "Priority 3C status:"
)

report_lines.append(
    "COMPLETE — candidate evidence aggregation and "
    "deterministic adjudication completed."
)

report_lines.append(
    "Human/audio inspection remains required for candidates "
    "classified as review-required."
)

REPORT_FILE = (
    REPORT_DIR
    / "priority3_candidate_review_report.txt"
)

REPORT_FILE.write_text(
    "\n".join(report_lines),
    encoding="utf-8",
)

log(
    f"Saved report: {REPORT_FILE}"
)


# ============================================================
# 31. FINAL SUMMARY
# ============================================================

log("")
log("=" * 80)
log("PRIORITY 3C FINAL SUMMARY")
log("=" * 80)

log(
    f"Cross-dataset candidates reviewed: "
    f"{len(cross_dataset_review)}"
)

log(
    f"Cross-split candidates reviewed: "
    f"{len(cross_split_review)}"
)

log(
    f"Total candidates reviewed: "
    f"{len(all_review)}"
)

log(
    f"Automatically confirmed identity cases: "
    f"{confirmed_count}"
)

log(
    "Representation similarity was NOT treated as proof "
    "of duplicate recordings."
)

log(
    f"Review table: {ALL_REVIEW_FILE}"
)

log(
    f"Report: {REPORT_FILE}"
)

log(
    f"Verification: {VERIFICATION_FILE}"
)

passed(
    "PRIORITY 3C COMPLETED."
)

log("=" * 80)