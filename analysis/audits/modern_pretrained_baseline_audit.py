from pathlib import Path
import json
import hashlib
import platform
import sys
from datetime import datetime

import numpy as np
import pandas as pd


# =============================================================================
# PRIORITY 4A
# Modern Pretrained Baseline Feasibility & Protocol Audit
#
# PURPOSE
# -------
# Audit whether modern pretrained audio models can be evaluated under the
# frozen EcoSense-AI v2 experimental protocol.
#
# THIS SCRIPT DOES NOT:
#   - train any model
#   - run new test inference
#   - modify frozen experiment artifacts
#   - tune hyperparameters
#   - select a new model
#   - change the frozen 13-class split
#
# MODELS AUDITED:
#   - BEATs
#   - HTS-AT
#   - PaSST
#   - CLAP
#
# The audit records feasibility and protocol requirements only.
# =============================================================================


# =============================================================================
# PATHS
# =============================================================================

PROJECT_ROOT = Path(
    __import__("os").environ.get("ECOSENSE_ROOT", ".")
).resolve()

ANALYSIS_ROOT = PROJECT_ROOT / "datasets" / "analysis"

AST_BASELINE_DIR = (
    ANALYSIS_ROOT
    / "ast_baseline"
).resolve()

OUTPUT_DIR = (
    ANALYSIS_ROOT
    / "priority4_modern_pretrained_baseline_audit"
).resolve()

TABLE_DIR = OUTPUT_DIR / "tables"
CONFIG_DIR = OUTPUT_DIR / "config"
REPORT_DIR = OUTPUT_DIR / "reports"
LOG_DIR = OUTPUT_DIR / "logs"


# =============================================================================
# FROZEN EXPERIMENT PROTOCOL
# =============================================================================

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

EXPECTED_NUM_CLASSES = 13

EXPECTED_TOTAL = 1495
EXPECTED_TRAIN = 988
EXPECTED_VALIDATION = 247
EXPECTED_TEST = 260

EXPECTED_FEATURE_DIM_AST = 768

AST_CHECKPOINT = "MIT/ast-finetuned-audioset-10-10-0.4593"


# =============================================================================
# MODERN MODEL CANDIDATES
# =============================================================================

MODEL_CANDIDATES = [
    {
        "model": "BEATs",
        "family": "self-supervised pretrained audio representation",
        "role": "modern pretrained representation baseline",
        "evaluation_mode": "feature extraction + frozen representation + train-only classifier",
        "required_training": "classifier only",
        "test_policy": "single final held-out evaluation after validation decisions are frozen",
        "paired_prediction_requirement": True,
        "priority": "primary candidate",
    },
    {
        "model": "HTS-AT",
        "family": "hierarchical token-semantic audio transformer",
        "role": "modern pretrained audio representation baseline",
        "evaluation_mode": "feature extraction + frozen representation + train-only classifier",
        "required_training": "classifier only",
        "test_policy": "single final held-out evaluation after validation decisions are frozen",
        "paired_prediction_requirement": True,
        "priority": "secondary candidate",
    },
    {
        "model": "PaSST",
        "family": "patchout spectrogram transformer",
        "role": "modern pretrained transformer baseline",
        "evaluation_mode": "feature extraction + frozen representation + train-only classifier",
        "required_training": "classifier only",
        "test_policy": "single final held-out evaluation after validation decisions are frozen",
        "paired_prediction_requirement": True,
        "priority": "optional candidate",
    },
    {
        "model": "CLAP",
        "family": "contrastive language-audio pretrained model",
        "role": "complementary audio-text pretrained baseline",
        "evaluation_mode": "representation baseline or explicitly documented zero-shot audio-text evaluation",
        "required_training": "depends on evaluation mode",
        "test_policy": "single final held-out evaluation after validation decisions are frozen",
        "paired_prediction_requirement": True,
        "priority": "complementary candidate",
    },
]


# =============================================================================
# LOGGING
# =============================================================================

LOG_LINES = []


def log(message: str = "") -> None:
    print(message)
    LOG_LINES.append(message)


def passed(message: str) -> None:
    log(f"PASS: {message}")


def failed(message: str) -> None:
    log(f"FAIL: {message}")


def warning(message: str) -> None:
    log(f"WARNING: {message}")


# =============================================================================
# HELPERS
# =============================================================================

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)

            if not chunk:
                break

            h.update(chunk)

    return h.hexdigest()


def find_files_recursive(
    root: Path,
    required_terms=None,
    extensions=None,
):
    required_terms = required_terms or []
    extensions = extensions or set()

    matches = []

    if not root.exists():
        return matches

    for path in root.rglob("*"):
        if not path.is_file():
            continue

        if extensions and path.suffix.lower() not in extensions:
            continue

        text = str(path).lower()

        if all(term.lower() in text for term in required_terms):
            matches.append(path)

    return sorted(
        set(matches),
        key=lambda p: str(p).lower(),
    )


def choose_single_candidate(
    candidates,
    description,
):
    if len(candidates) == 0:
        raise RuntimeError(
            f"Could not locate required {description}."
        )

    if len(candidates) > 1:
        log(
            f"Multiple {description} candidates found:"
        )

        for path in candidates:
            log(f"  {path}")

        raise RuntimeError(
            f"Ambiguous {description}: "
            f"{len(candidates)} candidates found."
        )

    return candidates[0]


def resolve_column(
    df,
    aliases,
    description,
):
    lower_map = {
        str(col).strip().lower(): col
        for col in df.columns
    }

    for alias in aliases:
        key = alias.strip().lower()

        if key in lower_map:
            return lower_map[key]

    raise RuntimeError(
        f"Could not resolve {description}. "
        f"Available columns: {list(df.columns)}"
    )


def write_csv(df, path: Path) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        path,
        index=False,
    )


def write_text(text: str, path: Path) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        text,
        encoding="utf-8",
    )


# =============================================================================
# START
# =============================================================================

log("=" * 80)
log("PRIORITY 4A")
log("MODERN PRETRAINED BASELINE FEASIBILITY & PROTOCOL AUDIT")
log("=" * 80)
log()

log(f"Project root: {PROJECT_ROOT}")
log(f"Analysis root: {ANALYSIS_ROOT}")
log(f"Exact AST Baseline directory: {AST_BASELINE_DIR}")
log(f"Output directory: {OUTPUT_DIR}")
log()

if not PROJECT_ROOT.exists():
    raise RuntimeError(
        f"Project root does not exist: {PROJECT_ROOT}"
    )

if not ANALYSIS_ROOT.exists():
    raise RuntimeError(
        f"Analysis root does not exist: {ANALYSIS_ROOT}"
    )

if not AST_BASELINE_DIR.exists():
    raise RuntimeError(
        f"Frozen AST Baseline directory does not exist: {AST_BASELINE_DIR}"
    )

passed("Project root exists.")
passed("Analysis root exists.")
passed("Frozen AST Baseline directory exists.")
log()


# =============================================================================
# CREATE OUTPUT DIRECTORIES
# =============================================================================

for directory in [
    OUTPUT_DIR,
    TABLE_DIR,
    CONFIG_DIR,
    REPORT_DIR,
    LOG_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )


# =============================================================================
# LOCATE AST Baseline ARTIFACTS
# =============================================================================

log("=" * 80)
log("LOCATING FROZEN AST Baseline AST ARTIFACTS")
log("=" * 80)
log()

csv_candidates = list(
    AST_BASELINE_DIR.rglob("*.csv")
)

json_candidates = list(
    AST_BASELINE_DIR.rglob("*.json")
)

npy_candidates = list(
    AST_BASELINE_DIR.rglob("*.npy")
)

log(f"CSV files found: {len(csv_candidates)}")
log(f"JSON files found: {len(json_candidates)}")
log(f"NPY files found: {len(npy_candidates)}")
log()


# =============================================================================
# IDENTIFY MANIFEST
# =============================================================================

manifest_candidates = []

for path in csv_candidates:
    name = path.name.lower()

    if "manifest" in name:
        manifest_candidates.append(path)

if len(manifest_candidates) == 0:
    # Fallback: inspect CSV headers.
    for path in csv_candidates:
        try:
            df_probe = pd.read_csv(
                path,
                nrows=5,
            )
        except Exception:
            continue

        columns = {
            str(c).lower()
            for c in df_probe.columns
        }

        has_recording = any(
            key in columns
            for key in [
                "recording_id",
                "id",
            ]
        )

        has_split = any(
            key in columns
            for key in [
                "split",
                "dataset_split",
            ]
        )

        has_class = any(
            key in columns
            for key in [
                "unified_class",
                "class",
                "label",
            ]
        )

        if has_recording and has_split and has_class:
            manifest_candidates.append(path)


manifest_path = choose_single_candidate(
    manifest_candidates,
    "AST Baseline AST manifest",
)

log(f"AST manifest: {manifest_path}")
passed("Frozen AST Baseline AST manifest located.")
log()


# =============================================================================
# IDENTIFY CONFIG
# =============================================================================

config_candidates = []

for path in json_candidates:
    name = path.name.lower()

    if (
        "config" in name
        or "ast" in name
        or "ast_baseline" in name
    ):
        config_candidates.append(path)

if len(config_candidates) == 0:
    warning(
        "No obvious AST Baseline AST config filename was found. "
        "The audit will continue using the manifest and frozen protocol."
    )
    config_path = None
elif len(config_candidates) == 1:
    config_path = config_candidates[0]
else:
    # Prefer filenames containing both ast and config.
    preferred = [
        p
        for p in config_candidates
        if "ast" in p.name.lower()
        and "config" in p.name.lower()
    ]

    if len(preferred) == 1:
        config_path = preferred[0]
    else:
        warning(
            f"Multiple AST/config JSON files found ({len(config_candidates)}). "
            "No single config file will be assumed."
        )
        config_path = None

if config_path is not None:
    log(f"AST config: {config_path}")
    passed("Frozen AST Baseline AST config located.")
else:
    warning(
        "AST Baseline AST config not uniquely resolved; "
        "this does not invalidate the protocol audit."
    )

log()


# =============================================================================
# READ MANIFEST
# =============================================================================

manifest = pd.read_csv(
    manifest_path
)

log("=" * 80)
log("FROZEN AST Baseline MANIFEST VERIFICATION")
log("=" * 80)
log()

recording_col = resolve_column(
    manifest,
    [
        "recording_id",
        "id",
    ],
    "recording ID column",
)

split_col = resolve_column(
    manifest,
    [
        "split",
        "dataset_split",
    ],
    "split column",
)

class_col = resolve_column(
    manifest,
    [
        "unified_class",
        "class",
        "label",
    ],
    "class column",
)


log(
    f"Recording column: {recording_col}"
)

log(
    f"Split column: {split_col}"
)

log(
    f"Class column: {class_col}"
)

log()

# -------------------------------------------------------------------------
# Recording uniqueness
# -------------------------------------------------------------------------

unique_recordings = manifest[
    recording_col
].astype(str).nunique()

total_rows = len(manifest)

log(f"Manifest rows: {total_rows}")
log(f"Unique recording IDs: {unique_recordings}")

if total_rows == EXPECTED_TOTAL:
    passed(
        f"Manifest contains exactly {EXPECTED_TOTAL} recordings."
    )
else:
    failed(
        f"Expected {EXPECTED_TOTAL} recordings, "
        f"found {total_rows}."
    )
    raise RuntimeError(
        "Frozen AST Baseline manifest row count mismatch."
    )

if unique_recordings == EXPECTED_TOTAL:
    passed("Recording IDs are unique.")
else:
    failed(
        "Recording IDs are not unique."
    )
    raise RuntimeError(
        "Frozen AST Baseline recording identity is not unique."
    )


# =============================================================================
# SPLIT VERIFICATION
# =============================================================================

split_counts = (
    manifest[split_col]
    .astype(str)
    .str.lower()
    .value_counts()
)

log()
log("Split counts:")
for split_name, count in split_counts.items():
    log(f"  {split_name}: {count}")

expected_split_aliases = {
    "train": EXPECTED_TRAIN,
    "validation": EXPECTED_VALIDATION,
    "test": EXPECTED_TEST,
}

normalized_split_counts = {}

for key, value in split_counts.items():
    normalized_split_counts[str(key).lower()] = int(value)

for expected_name, expected_count in expected_split_aliases.items():

    if expected_name in normalized_split_counts:
        actual = normalized_split_counts[expected_name]

    elif expected_name == "validation":
        alternatives = [
            "val",
            "valid",
        ]

        actual = None

        for alt in alternatives:
            if alt in normalized_split_counts:
                actual = normalized_split_counts[alt]
                break

        if actual is None:
            failed(
                "Validation split could not be resolved."
            )
            raise RuntimeError(
                "Validation split missing."
            )

    else:
        actual = None

        if expected_name in normalized_split_counts:
            actual = normalized_split_counts[expected_name]

        if actual is None:
            failed(
                f"{expected_name} split could not be resolved."
            )
            raise RuntimeError(
                f"{expected_name} split missing."
            )

    if actual == expected_count:
        passed(
            f"{expected_name} split contains {expected_count} recordings."
        )
    else:
        failed(
            f"{expected_name} split expected {expected_count}, "
            f"found {actual}."
        )
        raise RuntimeError(
            "Frozen split mismatch."
        )


# =============================================================================
# CLASS VERIFICATION
# =============================================================================

classes = sorted(
    manifest[class_col]
    .astype(str)
    .str.strip()
    .unique()
)

log()
log(f"Unique classes: {len(classes)}")
log()

for class_name in classes:
    log(f"  {class_name}")

if len(classes) != EXPECTED_NUM_CLASSES:
    failed(
        f"Expected {EXPECTED_NUM_CLASSES} classes, "
        f"found {len(classes)}."
    )
    raise RuntimeError(
        "Frozen class count mismatch."
    )

if set(classes) != set(EXPECTED_CLASSES):
    failed(
        "Frozen class list does not match the expected "
        "13-class protocol."
    )

    missing = sorted(
        set(EXPECTED_CLASSES) - set(classes)
    )

    unexpected = sorted(
        set(classes) - set(EXPECTED_CLASSES)
    )

    log(f"Missing classes: {missing}")
    log(f"Unexpected classes: {unexpected}")

    raise RuntimeError(
        "Frozen class protocol mismatch."
    )

passed(
    "Frozen 13-class protocol verified exactly."
)


# =============================================================================
# AST Baseline FEATURE ARTIFACT DISCOVERY
# =============================================================================

log()
log("=" * 80)
log("AST Baseline AST FEATURE ARTIFACT DISCOVERY")
log("=" * 80)
log()

feature_candidates = []

for path in npy_candidates:

    name = path.name.lower()

    if (
        "feature" in name
        or "embedding" in name
        or "ast" in name
        or "hidden" in name
    ):
        feature_candidates.append(path)

log(
    f"Potential AST feature/embedding files: "
    f"{len(feature_candidates)}"
)

for path in feature_candidates:
    log(f"  {path}")

log()


# =============================================================================
# FEATURE DIMENSION DISCOVERY
# =============================================================================

feature_shapes = []

for path in feature_candidates:

    try:
        arr = np.load(
            path,
            mmap_mode="r",
            allow_pickle=False,
        )

        feature_shapes.append(
            {
                "path": str(path),
                "shape": str(arr.shape),
                "dtype": str(arr.dtype),
                "ndim": int(arr.ndim),
            }
        )

    except Exception:
        continue


if feature_shapes:

    feature_shape_df = pd.DataFrame(
        feature_shapes
    )

    write_csv(
        feature_shape_df,
        TABLE_DIR / "priority4_ast_baseline_feature_inventory.csv",
    )

    log(
        "Feature inventory saved:"
    )

    log(
        str(
            TABLE_DIR
            / "priority4_ast_baseline_feature_inventory.csv"
        )
    )

else:

    warning(
        "No directly loadable AST NPY feature artifact "
        "was resolved from AST Baseline."
    )


# =============================================================================
# AST CHECKPOINT AUDIT
# =============================================================================

log()
log("=" * 80)
log("FROZEN AST CHECKPOINT AUDIT")
log("=" * 80)
log()

ast_checkpoint_found = False

if config_path is not None:

    try:
        config_data = json.loads(
            config_path.read_text(
                encoding="utf-8"
            )
        )

        config_text = json.dumps(
            config_data
        ).lower()

        if (
            "mit/ast-finetuned-audioset-10-10-0.4593".lower()
            in config_text
        ):
            ast_checkpoint_found = True
            passed(
                "Frozen AST checkpoint "
                "MIT/ast-finetuned-audioset-10-10-0.4593 "
                "is recorded in AST Baseline configuration."
            )

    except Exception as exc:
        warning(
            f"Could not parse AST config: {exc}"
        )

if not ast_checkpoint_found:
    warning(
        "Frozen AST checkpoint was not confirmed directly "
        "from the resolved config file."
    )


# =============================================================================
# PRIORITY 4 PROTOCOL
# =============================================================================

log()
log("=" * 80)
log("MODERN PRETRAINED BASELINE PROTOCOL")
log("=" * 80)
log()

protocol_rows = []

for candidate in MODEL_CANDIDATES:

    row = {
        "model": candidate["model"],
        "family": candidate["family"],
        "role": candidate["role"],
        "evaluation_mode": candidate["evaluation_mode"],
        "required_training": candidate["required_training"],
        "test_policy": candidate["test_policy"],
        "paired_prediction_requirement": candidate[
            "paired_prediction_requirement"
        ],
        "priority": candidate["priority"],
        "dataset": "FSC22 + ESC-50 only",
        "num_classes": EXPECTED_NUM_CLASSES,
        "total_recordings": EXPECTED_TOTAL,
        "train_recordings": EXPECTED_TRAIN,
        "validation_recordings": EXPECTED_VALIDATION,
        "test_recordings": EXPECTED_TEST,
        "test_used_for_model_selection": False,
        "train_only_preprocessing": True,
        "train_only_classifier_fitting": True,
        "final_test_once": True,
    }

    protocol_rows.append(row)

protocol_df = pd.DataFrame(
    protocol_rows
)

protocol_path = (
    TABLE_DIR
    / "priority4_modern_pretrained_protocol.csv"
)

write_csv(
    protocol_df,
    protocol_path,
)

passed(
    "Modern pretrained baseline protocol table saved."
)

log(
    f"Output: {protocol_path}"
)


# =============================================================================
# FAIR COMPARISON REQUIREMENTS
# =============================================================================

fairness_rows = [

    {
        "requirement": "Dataset",
        "frozen_requirement": "FSC22 + ESC-50 only",
        "status": "required",
    },

    {
        "requirement": "Common classes",
        "frozen_requirement": "13-class protocol",
        "status": "required",
    },

    {
        "requirement": "Total recordings",
        "frozen_requirement": "1495",
        "status": "required",
    },

    {
        "requirement": "Training split",
        "frozen_requirement": "988",
        "status": "required",
    },

    {
        "requirement": "Validation split",
        "frozen_requirement": "247",
        "status": "required",
    },

    {
        "requirement": "Test split",
        "frozen_requirement": "260",
        "status": "required",
    },

    {
        "requirement": "Test isolation",
        "frozen_requirement": "No test use during training/model selection",
        "status": "required",
    },

    {
        "requirement": "Learned preprocessing",
        "frozen_requirement": "Fit on training split only",
        "status": "required",
    },

    {
        "requirement": "Classifier fitting",
        "frozen_requirement": "Training split only",
        "status": "required",
    },

    {
        "requirement": "Model selection",
        "frozen_requirement": "Validation split only",
        "status": "required",
    },

    {
        "requirement": "Final evaluation",
        "frozen_requirement": "Single held-out test evaluation",
        "status": "required",
    },

    {
        "requirement": "Per-recording predictions",
        "frozen_requirement": "Required for paired statistical comparison",
        "status": "required",
    },

    {
        "requirement": "UrbanSound8K",
        "frozen_requirement": "Not used",
        "status": "required",
    },
]

fairness_df = pd.DataFrame(
    fairness_rows
)

fairness_path = (
    TABLE_DIR
    / "priority4_fair_comparison_requirements.csv"
)

write_csv(
    fairness_df,
    fairness_path,
)

passed(
    "Fair-comparison requirements saved."
)

log(
    f"Output: {fairness_path}"
)


# =============================================================================
# MODEL FEASIBILITY MATRIX
# =============================================================================

feasibility_rows = [

    {
        "model": "BEATs",
        "pretrained_audio_representation": True,
        "modern_transformer_or_ssl": True,
        "same_13_class_protocol_possible": True,
        "frozen_representation_evaluation_possible": True,
        "train_only_classifier_possible": True,
        "per_recording_predictions_required": True,
        "implementation_status": "requires environment/checkpoint verification before training",
    },

    {
        "model": "HTS-AT",
        "pretrained_audio_representation": True,
        "modern_transformer_or_ssl": True,
        "same_13_class_protocol_possible": True,
        "frozen_representation_evaluation_possible": True,
        "train_only_classifier_possible": True,
        "per_recording_predictions_required": True,
        "implementation_status": "requires environment/checkpoint verification before training",
    },

    {
        "model": "PaSST",
        "pretrained_audio_representation": True,
        "modern_transformer_or_ssl": True,
        "same_13_class_protocol_possible": True,
        "frozen_representation_evaluation_possible": True,
        "train_only_classifier_possible": True,
        "per_recording_predictions_required": True,
        "implementation_status": "requires environment/checkpoint verification before training",
    },

    {
        "model": "CLAP",
        "pretrained_audio_representation": True,
        "modern_transformer_or_ssl": True,
        "same_13_class_protocol_possible": True,
        "frozen_representation_evaluation_possible": True,
        "train_only_classifier_possible": True,
        "per_recording_predictions_required": True,
        "implementation_status": "requires explicit choice between classifier-based and zero-shot protocol",
    },
]

feasibility_df = pd.DataFrame(
    feasibility_rows
)

feasibility_path = (
    TABLE_DIR
    / "priority4_model_feasibility_matrix.csv"
)

write_csv(
    feasibility_df,
    feasibility_path,
)

passed(
    "Modern pretrained model feasibility matrix saved."
)


# =============================================================================
# CURRENT FROZEN BASELINE CONTEXT
# =============================================================================

baseline_context = pd.DataFrame(
    [
        {
            "model": "YAMNet",
            "test_accuracy": 0.884615,
            "test_macro_f1": 0.885075,
            "status": "frozen baseline",
        },
        {
            "model": "AST",
            "test_accuracy": 0.953846,
            "test_macro_f1": 0.953862,
            "status": "frozen strongest baseline",
        },
        {
            "model": "YAMNet + AST static fusion",
            "test_accuracy": 0.946154,
            "test_macro_f1": 0.946051,
            "status": "frozen fusion baseline",
        },
        {
            "model": "ATAF-NET v1",
            "test_accuracy": 0.938462,
            "test_macro_f1": 0.938406,
            "status": "frozen model",
        },
        {
            "model": "ATAF-NET Final (No Temporal Interaction)",
            "test_accuracy": 0.938462,
            "test_macro_f1": 0.938291,
            "status": "frozen final model",
        },
    ]
)

baseline_context_path = (
    TABLE_DIR
    / "priority4_frozen_baseline_context.csv"
)

write_csv(
    baseline_context,
    baseline_context_path,
)

passed(
    "Frozen baseline context table saved."
)


# =============================================================================
# SOURCE HASH INVENTORY
# =============================================================================

log()
log("=" * 80)
log("SOURCE ARTIFACT HASHING")
log("=" * 80)
log()

source_paths = [
    manifest_path,
]

if config_path is not None:
    source_paths.append(
        config_path
    )

for path in feature_candidates:
    source_paths.append(path)

source_paths = sorted(
    set(source_paths),
    key=lambda p: str(p).lower(),
)

hash_rows = []

for path in source_paths:

    try:
        digest = sha256_file(path)

        hash_rows.append(
            {
                "path": str(path),
                "sha256": digest,
                "size_bytes": path.stat().st_size,
            }
        )

    except Exception as exc:

        warning(
            f"Could not hash {path}: {exc}"
        )

hash_df = pd.DataFrame(
    hash_rows
)

hash_path = (
    CONFIG_DIR
    / "priority4_source_artifact_hashes.csv"
)

write_csv(
    hash_df,
    hash_path,
)

passed(
    "Source artifact hashes saved."
)


# =============================================================================
# AUDIT CONFIGURATION
# =============================================================================

audit_config = {
    "audit": "Priority 4A",
    "audit_name": "Modern Pretrained Baseline Feasibility & Protocol Audit",
    "timestamp": datetime.now().isoformat(),
    "project_root": str(PROJECT_ROOT),
    "analysis_root": str(ANALYSIS_ROOT),
    "ast_baseline_directory": str(AST_BASELINE_DIR),
    "output_directory": str(OUTPUT_DIR),

    "frozen_protocol": {
        "datasets": [
            "FSC22",
            "ESC-50",
        ],
        "excluded_dataset": "UrbanSound8K",
        "num_classes": EXPECTED_NUM_CLASSES,
        "classes": EXPECTED_CLASSES,
        "total_recordings": EXPECTED_TOTAL,
        "train": EXPECTED_TRAIN,
        "validation": EXPECTED_VALIDATION,
        "test": EXPECTED_TEST,
        "test_used_for_model_selection": False,
        "learned_preprocessing_training_only": True,
        "classifier_training_only": True,
        "final_test_once": True,
    },

    "frozen_ast": {
        "checkpoint": AST_CHECKPOINT,
        "feature_dimension": EXPECTED_FEATURE_DIM_AST,
        "ast_baseline_manifest": str(manifest_path),
        "config": (
            str(config_path)
            if config_path is not None
            else None
        ),
    },

    "candidate_models": MODEL_CANDIDATES,

    "audit_only": True,
    "new_training": False,
    "new_test_inference": False,
    "new_model_selection": False,
    "test_recomputed": False,
}

config_path_out = (
    CONFIG_DIR
    / "priority4_modern_pretrained_baseline_audit_config.json"
)

config_path_out.write_text(
    json.dumps(
        audit_config,
        indent=2,
    ),
    encoding="utf-8",
)

passed(
    "Audit configuration saved."
)


# =============================================================================
# REPORT
# =============================================================================

report_lines = []

report_lines.append(
    "PRIORITY 4A — MODERN PRETRAINED BASELINE "
    "FEASIBILITY & PROTOCOL AUDIT"
)

report_lines.append("=" * 80)
report_lines.append("")

report_lines.append(
    "Purpose:"
)

report_lines.append(
    "This audit evaluates whether modern pretrained audio "
    "representations can be incorporated into the frozen "
    "EcoSense-AI v2 experimental protocol."
)

report_lines.append("")

report_lines.append(
    "The audit does not train models, perform new test inference, "
    "change the frozen split, tune hyperparameters, or select "
    "a new final model."
)

report_lines.append("")

report_lines.append(
    "Frozen dataset protocol:"
)

report_lines.append(
    "FSC22 + ESC-50 only."
)

report_lines.append(
    "UrbanSound8K is excluded."
)

report_lines.append(
    "13 common classes."
)

report_lines.append(
    "1495 total recordings."
)

report_lines.append(
    "988 training / 247 validation / 260 test."
)

report_lines.append(
    "Test data remain isolated from training and model selection."
)

report_lines.append("")

report_lines.append(
    "Frozen AST Baseline AST baseline:"
)

report_lines.append(
    f"Checkpoint: {AST_CHECKPOINT}"
)

report_lines.append(
    f"Feature dimensionality: {EXPECTED_FEATURE_DIM_AST}"
)

report_lines.append(
    "Test accuracy: 0.953846"
)

report_lines.append(
    "Test macro-F1: 0.953862"
)

report_lines.append("")

report_lines.append(
    "Modern pretrained candidates:"
)

for candidate in MODEL_CANDIDATES:

    report_lines.append(
        f"- {candidate['model']}: "
        f"{candidate['role']}; "
        f"priority={candidate['priority']}"
    )

report_lines.append("")

report_lines.append(
    "Fair-comparison requirements:"
)

report_lines.append(
    "- Same 1495 recordings."
)

report_lines.append(
    "- Same 13-class protocol."
)

report_lines.append(
    "- Same 988/247/260 split."
)

report_lines.append(
    "- Learned preprocessing fit on training data only."
)

report_lines.append(
    "- Classifier fitted on training data only."
)

report_lines.append(
    "- Model selection based on validation data only."
)

report_lines.append(
    "- One final held-out test evaluation."
)

report_lines.append(
    "- Per-recording predictions required for paired "
    "statistical comparison."
)

report_lines.append("")

report_lines.append(
    "Important publication rule:"
)

report_lines.append(
    "Published benchmark numbers from other datasets or "
    "different protocols must not be treated as directly "
    "comparable test results. A modern pretrained baseline "
    "should only enter the main quantitative comparison after "
    "being evaluated under the same frozen protocol."
)

report_lines.append("")

report_lines.append(
    "Priority 4A status:"
)

report_lines.append(
    "COMPLETE — feasibility and protocol audit only."
)

report_lines.append(
    "No new training or held-out test evaluation was performed."
)

report_lines.append("")

report_text = "\n".join(
    report_lines
)

report_path = (
    REPORT_DIR
    / "priority4_modern_pretrained_baseline_audit_report.txt"
)

write_text(
    report_text,
    report_path,
)


# =============================================================================
# LOG
# =============================================================================

log()
log("=" * 80)
log("PRIORITY 4A COMPLETE")
log("=" * 80)
log()

log(
    "No model was trained."
)

log(
    "No new held-out test inference was performed."
)

log(
    "No frozen result was modified."
)

log(
    "No model-selection decision was changed."
)

log()

log(
    f"Output directory: {OUTPUT_DIR}"
)

log()

log(
    "Key outputs:"
)

log(
    f"  {protocol_path}"
)

log(
    f"  {fairness_path}"
)

log(
    f"  {feasibility_path}"
)

log(
    f"  {baseline_context_path}"
)

log(
    f"  {hash_path}"
)

log(
    f"  {config_path_out}"
)

log(
    f"  {report_path}"
)

log()

log(
    "Next step, only after this audit is verified:"
)

log(
    "Priority 4B — select and verify the first modern "
    "pretrained baseline implementation."
)

log()

log("=" * 80)
log("DONE")
log("=" * 80)


log_path = (
    LOG_DIR
    / "priority4_modern_pretrained_baseline_audit_log.txt"
)

write_text(
    "\n".join(LOG_LINES),
    log_path,
)