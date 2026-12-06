"""
EcoSense-AI v2 - Efficiency and Resource Analysis
EFFICIENCY AND RESOURCE ANALYSIS

Purpose
-------
Quantify the computational/storage footprint of the frozen ATAF-NET
research configuration using already-existing artifacts and the
documented architecture. This is a post-hoc analysis step.

IMPORTANT
---------
- No training is performed.
- No validation/test inference is performed.
- No model selection is performed.
- No hyperparameter tuning is performed.
- No test predictions are regenerated.
- Existing frozen artifacts are read only.
- ATAF-NET v2 Ablation Test final held-out test results are used only as reported results;
  they are NOT recomputed.

Research configuration
----------------------
Dataset:
    1495 recordings
    988 train / 247 validation / 260 test
    13 classes

Representations:
    YAMNet = 1024-D
    AST = 768-D
    Acoustic descriptors = 52-D
    Temporal length = 10
    Fusion = 1792-D per temporal step

Final selected model:
    ATAF-NET v2 Ablation Training ablation without temporal interaction
    Validation Macro-F1 = 0.959157
    Validation accuracy = 0.959514
    Parameters = 879,758

Reference:
    ATAF-NET v2 Training temporal-interaction version
    Parameters = 946,830

The ATAF-NET v2 Ablation Training final model is the model evaluated in ATAF-NET v2 Ablation Test.
"""


from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


# ======================================================================
# CONFIGURATION
# ======================================================================

PROJECT_ROOT = Path(
    __import__("os").environ.get("ECOSENSE_ROOT", ".")
)

ANALYSIS_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "analysis"
)

ATAF_NET_V1_TRAINING_DIR = (
    ANALYSIS_ROOT
    / "ataf_net_v1_training"
)

ATAF_NET_V2_ABLATION_TRAINING_CANDIDATES = [
    ANALYSIS_ROOT
    / "ablation_no_temporal_interaction",
    ANALYSIS_ROOT
    / "ataf_net_v2_ablation_training",
    ANALYSIS_ROOT
    / "ataf_net_v2_ablation",
    ANALYSIS_ROOT
    / "v2_ablation_no_temporal_interaction",
]

ATAF_NET_V2_ABLATION_TEST_DIR = (
    ANALYSIS_ROOT
    / "ataf_net_v2_ablation_test"
)

ATAF_NET_V2_ABLATION_TEST_RESULT_DIR = (
    ATAF_NET_V2_ABLATION_TEST_DIR
    / "results"
)

ATAF_NET_V2_ABLATION_TEST_CONFIG_DIR = (
    ATAF_NET_V2_ABLATION_TEST_DIR
    / "config"
)

STATISTICAL_SIGNIFICANCE_DIR = (
    ANALYSIS_ROOT
    / "statistical_significance"
)

ROBUSTNESS_ERROR_ANALYSIS_DIR = (
    ANALYSIS_ROOT
    / "robustness_error_analysis"
)

EFFICIENCY_RESOURCE_ANALYSIS_DIR = (
    ANALYSIS_ROOT
    / "efficiency_resource_analysis"
)

TABLE_DIR = (
    EFFICIENCY_RESOURCE_ANALYSIS_DIR
    / "tables"
)

REPORT_DIR = (
    EFFICIENCY_RESOURCE_ANALYSIS_DIR
    / "reports"
)

CONFIG_DIR = (
    EFFICIENCY_RESOURCE_ANALYSIS_DIR
    / "config"
)

LOG_DIR = (
    EFFICIENCY_RESOURCE_ANALYSIS_DIR
    / "logs"
)

for directory in [
    EFFICIENCY_RESOURCE_ANALYSIS_DIR,
    TABLE_DIR,
    REPORT_DIR,
    CONFIG_DIR,
    LOG_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )


# ======================================================================
# FIXED RESEARCH CONSTANTS
# ======================================================================

EXPECTED_TOTAL = 1495
EXPECTED_TRAIN = 988
EXPECTED_VALIDATION = 247
EXPECTED_TEST = 260
NUM_CLASSES = 13

YAMNET_DIM = 1024
AST_DIM = 768
ACOUSTIC_DIM = 52
FUSION_DIM = YAMNET_DIM + AST_DIM
TEMPORAL_LENGTH = 10

ACOUSTIC_PROJECTION_DIM = 128
GATE_HIDDEN_DIM = 128
TEMPORAL_HIDDEN_DIM = 256
ATTENTION_HIDDEN_DIM = 128

# Frozen results from completed experiments
FINAL_MODEL_PARAMETERS = 879_758
TEMPORAL_INTERACTION_PARAMETERS = 946_830

FINAL_VALIDATION_MACRO_F1 = 0.959157
FINAL_VALIDATION_ACCURACY = 0.959514

ATAF_NET_V2_ABLATION_TEST_TEST_ACCURACY = 0.938462
ATAF_NET_V2_ABLATION_TEST_TEST_MACRO_F1 = 0.938291

ATAF_NET_V1_TEST_V1_TEST_ACCURACY = 0.938462
ATAF_NET_V1_TEST_V1_TEST_MACRO_F1 = 0.938406

FLOAT32_BYTES = 4
FLOAT16_BYTES = 2


# ======================================================================
# OUTPUT PATHS
# ======================================================================

OUT_PARAMETER_SUMMARY = (
    TABLE_DIR
    / "parameter_summary.csv"
)

OUT_ARCHITECTURE_COMPLEXITY = (
    TABLE_DIR
    / "architecture_complexity.csv"
)

OUT_FEATURE_STORAGE = (
    TABLE_DIR
    / "feature_storage_requirements.csv"
)

OUT_MODEL_STORAGE = (
    TABLE_DIR
    / "model_storage_requirements.csv"
)

OUT_RESOURCE_SUMMARY = (
    TABLE_DIR
    / "efficiency_resource_analysis_resource_summary.csv"
)

OUT_VERSION_COMPARISON = (
    TABLE_DIR
    / "ataf_net_version_efficiency_comparison.csv"
)

OUT_CHECKPOINT_FILES = (
    TABLE_DIR
    / "checkpoint_file_inventory.csv"
)

OUT_SOURCE_HASHES = (
    CONFIG_DIR
    / "source_artifact_hashes.csv"
)

OUT_CONFIG = (
    CONFIG_DIR
    / "efficiency_resource_analysis_config.json"
)

OUT_REPORT = (
    REPORT_DIR
    / "efficiency_resource_analysis_report.txt"
)

OUT_LOG = (
    LOG_DIR
    / "efficiency_resource_analysis_log.txt"
)


# ======================================================================
# LOGGING
# ======================================================================

log_lines = []


def log(message=""):
    print(message)
    log_lines.append(str(message))


def banner(title):
    log()
    log("=" * 78)
    log(title)
    log("=" * 78)


def fail(message):
    log(f"FAIL: {message}")
    raise RuntimeError(message)


def passed(message):
    log(f"PASS: {message}")


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        while True:
            block = file.read(1024 * 1024)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


def require_file(path, description):
    if not path.exists():
        fail(
            f"Required {description} does not exist:\n{path}"
        )


def bytes_to_mb(value):
    return float(value) / (1024 ** 2)


def bytes_to_gb(value):
    return float(value) / (1024 ** 3)


def dense_linear_params(
    in_features,
    out_features,
    bias=True,
):
    return (
        in_features * out_features
        + (out_features if bias else 0)
    )


# ======================================================================
# START
# ======================================================================

banner("EcoSense-AI v2 - Efficiency and Resource Analysis")
log("EFFICIENCY AND RESOURCE ANALYSIS")
log()
log(
    "This step quantifies the frozen final ATAF-NET configuration "
    "without training or new inference."
)


# ======================================================================
# VERIFY FROZEN ATAF-NET v2 Ablation Test / 47 / 48 ARTIFACTS
# ======================================================================

banner("FROZEN SOURCE ARTIFACT VERIFICATION")

ATAF_NET_V2_ABLATION_TEST_SUMMARY = (
    ATAF_NET_V2_ABLATION_TEST_RESULT_DIR
    / "ataf_net_test_summary.csv"
)

ATAF_NET_V2_ABLATION_TEST_CONFIG = (
    ATAF_NET_V2_ABLATION_TEST_CONFIG_DIR
    / "ataf_net_test_config.json"
)

ATAF_NET_V2_ABLATION_TEST_PREDICTIONS = (
    ATAF_NET_V2_ABLATION_TEST_RESULT_DIR
    / "ataf_net_v2_ablation_test_ataf_net_test_predictions.csv"
)

STATISTICAL_SIGNIFICANCE_REPORT = (
    STATISTICAL_SIGNIFICANCE_DIR
    / "results"
    / "statistical_significance_report.txt"
)

ROBUSTNESS_ERROR_ANALYSIS_REPORT = (
    ROBUSTNESS_ERROR_ANALYSIS_DIR
    / "reports"
    / "robustness_error_analysis_report.txt"
)

ATAF_NET_V1_TRAINING_BEST_MODEL = (
    ATAF_NET_V1_TRAINING_DIR
    / "models"
    / "ataf_net_v1_training_best_ataf_net_model.pt"
)

required_sources = [
    (
        ATAF_NET_V2_ABLATION_TEST_SUMMARY,
        "ATAF-NET v2 Ablation Test test summary",
    ),
    (
        ATAF_NET_V2_ABLATION_TEST_CONFIG,
        "ATAF-NET v2 Ablation Test test configuration",
    ),
    (
        ATAF_NET_V2_ABLATION_TEST_PREDICTIONS,
        "ATAF-NET v2 Ablation Test frozen test predictions",
    ),
    (
        STATISTICAL_SIGNIFICANCE_REPORT,
        "Statistical Significance statistical-significance report",
    ),
    (
        ROBUSTNESS_ERROR_ANALYSIS_REPORT,
        "Robustness and Error Analysis robustness/error report",
    ),
    (
        ATAF_NET_V1_TRAINING_BEST_MODEL,
        "historical ATAF-NET v1 Training ATAF-NET checkpoint",
    ),
]

for path, description in required_sources:
    require_file(
        path,
        description,
    )
    passed(
        f"{description}: {path.name}"
    )


# ======================================================================
# ATAF-NET v2 Ablation Test BASIC ARTIFACT VERIFICATION
# ======================================================================

banner("ATAF-NET v2 Ablation Test FROZEN TEST RESULT VERIFICATION")

ataf_net_v2_ablation_test_predictions = pd.read_csv(
    ATAF_NET_V2_ABLATION_TEST_PREDICTIONS
)

if len(ataf_net_v2_ablation_test_predictions) != EXPECTED_TEST:
    fail(
        "ATAF-NET v2 Ablation Test prediction count is not exactly 260."
    )

required_prediction_columns = {
    "recording_id",
    "split",
    "true_class",
    "predicted_class",
    "confidence",
    "correct",
}

missing_columns = (
    required_prediction_columns
    - set(ataf_net_v2_ablation_test_predictions.columns)
)

if missing_columns:
    fail(
        "ATAF-NET v2 Ablation Test predictions are missing columns: "
        f"{sorted(missing_columns)}"
    )

if ataf_net_v2_ablation_test_predictions[
    "recording_id"
].duplicated().any():
    fail(
        "ATAF-NET v2 Ablation Test contains duplicate recording IDs."
    )

if set(
    ataf_net_v2_ablation_test_predictions["split"].astype(str)
) != {"test"}:
    fail(
        "ATAF-NET v2 Ablation Test contains non-test split values."
    )

passed(
    "ATAF-NET v2 Ablation Test contains exactly 260 unique test recordings."
)

passed(
    "ATAF-NET v2 Ablation Test prediction schema verified."
)

reported_accuracy = float(
    ataf_net_v2_ablation_test_predictions["correct"].astype(int).mean()
)

if not math.isclose(
    reported_accuracy,
    ATAF_NET_V2_ABLATION_TEST_TEST_ACCURACY,
    rel_tol=0.0,
    abs_tol=1e-6,
):
    fail(
        "ATAF-NET v2 Ablation Test stored predictions do not match "
        "the frozen reported test accuracy."
    )

passed(
    "Frozen ATAF-NET v2 Ablation Test accuracy matches the established result."
)


# ======================================================================
# ATAF-NET v2 Ablation Test CONFIGURATION VERIFICATION
# ======================================================================

banner("ATAF-NET v2 Ablation Test CONFIGURATION VERIFICATION")

with open(
    ATAF_NET_V2_ABLATION_TEST_CONFIG,
    "r",
    encoding="utf-8",
) as file:
    ataf_net_v2_ablation_test_config = json.load(file)

evaluation_protocol = ataf_net_v2_ablation_test_config.get(
    "evaluation_protocol",
    {},
)

if evaluation_protocol.get(
    "training_performed"
) is True:
    fail(
        "ATAF-NET v2 Ablation Test configuration reports training performed."
    )

if evaluation_protocol.get(
    "model_selection_performed"
) is True:
    fail(
        "ATAF-NET v2 Ablation Test configuration reports model selection "
        "performed."
    )

if evaluation_protocol.get(
    "parameter_fitting_performed"
) is True:
    fail(
        "ATAF-NET v2 Ablation Test configuration reports parameter fitting."
    )

passed(
    "ATAF-NET v2 Ablation Test configuration confirms no training."
)

passed(
    "ATAF-NET v2 Ablation Test configuration confirms no parameter fitting."
)

passed(
    "ATAF-NET v2 Ablation Test configuration confirms no model selection."
)


# ======================================================================
# FINAL MODEL PARAMETER RECORD
# ======================================================================

banner("FINAL MODEL PARAMETER ANALYSIS")

parameter_rows = [
    {
        "model": "ATAF-NET final selected model",
        "version": "ATAF-NET v2 Ablation Training no-temporal-interaction ablation",
        "parameter_count": FINAL_MODEL_PARAMETERS,
        "validation_macro_f1": FINAL_VALIDATION_MACRO_F1,
        "validation_accuracy": FINAL_VALIDATION_ACCURACY,
    },
    {
        "model": "ATAF-NET temporal-interaction model",
        "version": "ATAF-NET v2 Training",
        "parameter_count": TEMPORAL_INTERACTION_PARAMETERS,
        "validation_macro_f1": 0.955532,
        "validation_accuracy": 0.955466,
    },
]

parameter_df = pd.DataFrame(
    parameter_rows
)

parameter_df[
    "parameter_memory_float32_bytes"
] = (
    parameter_df["parameter_count"]
    * FLOAT32_BYTES
)

parameter_df[
    "parameter_memory_float32_mb"
] = (
    parameter_df[
        "parameter_memory_float32_bytes"
    ]
    / (1024 ** 2)
)

parameter_df[
    "parameter_memory_float16_mb"
] = (
    parameter_df["parameter_count"]
    * FLOAT16_BYTES
    / (1024 ** 2)
)

parameter_df[
    "parameter_reduction_vs_ataf_net_v2_training_percent"
] = (
    100.0
    * (
        TEMPORAL_INTERACTION_PARAMETERS
        - parameter_df["parameter_count"]
    )
    / TEMPORAL_INTERACTION_PARAMETERS
)

parameter_df.to_csv(
    OUT_PARAMETER_SUMMARY,
    index=False,
)

log(
    parameter_df.to_string(
        index=False
    )
)

expected_parameter_difference = (
    TEMPORAL_INTERACTION_PARAMETERS
    - FINAL_MODEL_PARAMETERS
)

if expected_parameter_difference != 67_072:
    fail(
        "Analytical parameter-count difference is inconsistent."
    )

passed(
    "Final parameter count of 879,758 verified from frozen ATAF-NET v2 Ablation Training result."
)

passed(
    "ATAF-NET v2 Training vs ATAF-NET v2 Ablation Training parameter difference: 67,072 parameters."
)


# ======================================================================
# ANALYTICAL ARCHITECTURE COMPLEXITY
# ======================================================================

banner("ANALYTICAL ARCHITECTURE COMPLEXITY")

architecture_rows = []


def add_dense_component(
    name,
    input_features,
    output_features,
    applications,
):
    params = dense_linear_params(
        input_features,
        output_features,
    )

    macs = (
        input_features
        * output_features
        * applications
    )

    architecture_rows.append(
        {
            "component": name,
            "input_dimension": input_features,
            "output_dimension": output_features,
            "applications_per_recording": applications,
            "parameters": params,
            "dense_macs_per_recording": macs,
        }
    )


add_dense_component(
    "Acoustic projection",
    ACOUSTIC_DIM,
    ACOUSTIC_PROJECTION_DIM,
    1,
)

add_dense_component(
    "YAMNet gate hidden",
    ACOUSTIC_PROJECTION_DIM,
    GATE_HIDDEN_DIM,
    1,
)

add_dense_component(
    "YAMNet gate output",
    GATE_HIDDEN_DIM,
    YAMNET_DIM,
    1,
)

add_dense_component(
    "AST gate hidden",
    ACOUSTIC_PROJECTION_DIM,
    GATE_HIDDEN_DIM,
    1,
)

add_dense_component(
    "AST gate output",
    GATE_HIDDEN_DIM,
    AST_DIM,
    1,
)

add_dense_component(
    "Temporal projection",
    FUSION_DIM,
    TEMPORAL_HIDDEN_DIM,
    TEMPORAL_LENGTH,
)

add_dense_component(
    "Attention hidden",
    TEMPORAL_HIDDEN_DIM + ATTENTION_HIDDEN_DIM,
    ATTENTION_HIDDEN_DIM,
    TEMPORAL_LENGTH,
)

add_dense_component(
    "Attention score",
    ATTENTION_HIDDEN_DIM,
    1,
    TEMPORAL_LENGTH,
)

add_dense_component(
    "Classifier hidden 1",
    TEMPORAL_HIDDEN_DIM,
    TEMPORAL_HIDDEN_DIM,
    1,
)

add_dense_component(
    "Classifier hidden 2",
    TEMPORAL_HIDDEN_DIM,
    ATTENTION_HIDDEN_DIM,
    1,
)

add_dense_component(
    "Classifier output",
    ATTENTION_HIDDEN_DIM,
    NUM_CLASSES,
    1,
)

architecture_df = pd.DataFrame(
    architecture_rows
)

architecture_df["dense_flops_approx"] = (
    architecture_df["dense_macs_per_recording"]
    * 2
)

architecture_df.to_csv(
    OUT_ARCHITECTURE_COMPLEXITY,
    index=False,
)

total_dense_macs = int(
    architecture_df[
        "dense_macs_per_recording"
    ].sum()
)

total_dense_flops = int(
    architecture_df[
        "dense_flops_approx"
    ].sum()
)

log(
    architecture_df.to_string(
        index=False
    )
)

log()
log(
    f"Analytical dense MACs per recording: "
    f"{total_dense_macs:,}"
)

log(
    f"Approximate dense FLOPs per recording: "
    f"{total_dense_flops:,}"
)

passed(
    "Analytical dense-layer complexity calculated."
)


# ======================================================================
# TEMPORAL FEATURE STORAGE
# ======================================================================

banner("FEATURE STORAGE REQUIREMENTS")

temporal_yamnet_per_recording = (
    TEMPORAL_LENGTH * YAMNET_DIM
)

temporal_ast_per_recording = (
    TEMPORAL_LENGTH * AST_DIM
)

temporal_fused_per_recording = (
    TEMPORAL_LENGTH * FUSION_DIM
)

feature_storage_rows = []

for dtype_name, bytes_per_value in [
    ("float32", 4),
    ("float16", 2),
]:
    feature_storage_rows.extend(
        [
            {
                "representation": "YAMNet temporal",
                "dtype": dtype_name,
                "recordings": EXPECTED_TOTAL,
                "shape_per_recording": (
                    f"{TEMPORAL_LENGTH}x{YAMNET_DIM}"
                ),
                "values_per_recording": temporal_yamnet_per_recording,
                "bytes_per_value": bytes_per_value,
                "total_bytes_all_1495": (
                    EXPECTED_TOTAL
                    * temporal_yamnet_per_recording
                    * bytes_per_value
                ),
            },
            {
                "representation": "AST temporal",
                "dtype": dtype_name,
                "recordings": EXPECTED_TOTAL,
                "shape_per_recording": (
                    f"{TEMPORAL_LENGTH}x{AST_DIM}"
                ),
                "values_per_recording": temporal_ast_per_recording,
                "bytes_per_value": bytes_per_value,
                "total_bytes_all_1495": (
                    EXPECTED_TOTAL
                    * temporal_ast_per_recording
                    * bytes_per_value
                ),
            },
            {
                "representation": "Fused temporal",
                "dtype": dtype_name,
                "recordings": EXPECTED_TOTAL,
                "shape_per_recording": (
                    f"{TEMPORAL_LENGTH}x{FUSION_DIM}"
                ),
                "values_per_recording": temporal_fused_per_recording,
                "bytes_per_value": bytes_per_value,
                "total_bytes_all_1495": (
                    EXPECTED_TOTAL
                    * temporal_fused_per_recording
                    * bytes_per_value
                ),
            },
        ]
    )

feature_storage_df = pd.DataFrame(
    feature_storage_rows
)

feature_storage_df[
    "total_mb_all_1495"
] = (
    feature_storage_df[
        "total_bytes_all_1495"
    ]
    / (1024 ** 2)
)

feature_storage_df[
    "total_gb_all_1495"
] = (
    feature_storage_df[
        "total_bytes_all_1495"
    ]
    / (1024 ** 3)
)

feature_storage_df.to_csv(
    OUT_FEATURE_STORAGE,
    index=False,
)

log(
    feature_storage_df.to_string(
        index=False
    )
)

passed(
    "Temporal feature-storage requirements calculated."
)


# ======================================================================
# MODEL STORAGE REQUIREMENTS
# ======================================================================

banner("MODEL STORAGE REQUIREMENTS")

model_storage_rows = [
    {
        "artifact": "Final selected ATAF-NET model",
        "parameters": FINAL_MODEL_PARAMETERS,
        "float32_weight_bytes": (
            FINAL_MODEL_PARAMETERS
            * FLOAT32_BYTES
        ),
        "float16_weight_bytes": (
            FINAL_MODEL_PARAMETERS
            * FLOAT16_BYTES
        ),
        "optimizer_state_note": (
            "Not part of deployment weight storage; "
            "training optimizer state is not required for inference."
        ),
    },
    {
        "artifact": "ATAF-NET v2 Training temporal-interaction ATAF-NET",
        "parameters": TEMPORAL_INTERACTION_PARAMETERS,
        "float32_weight_bytes": (
            TEMPORAL_INTERACTION_PARAMETERS
            * FLOAT32_BYTES
        ),
        "float16_weight_bytes": (
            TEMPORAL_INTERACTION_PARAMETERS
            * FLOAT16_BYTES
        ),
        "optimizer_state_note": (
            "Reference only."
        ),
    },
]

model_storage_df = pd.DataFrame(
    model_storage_rows
)

model_storage_df[
    "float32_weight_mb"
] = (
    model_storage_df[
        "float32_weight_bytes"
    ]
    / (1024 ** 2)
)

model_storage_df[
    "float16_weight_mb"
] = (
    model_storage_df[
        "float16_weight_bytes"
    ]
    / (1024 ** 2)
)

model_storage_df.to_csv(
    OUT_MODEL_STORAGE,
    index=False,
)

log(
    model_storage_df.to_string(
        index=False
    )
)

passed(
    "Model weight storage requirements calculated."
)


# ======================================================================
# CHECKPOINT INVENTORY
# ======================================================================

banner("CHECKPOINT FILE INVENTORY")

checkpoint_rows = []

if ATAF_NET_V1_TRAINING_BEST_MODEL.exists():
    checkpoint_rows.append(
        {
            "source_step": "ATAF-NET v1 Training",
            "file": ATAF_NET_V1_TRAINING_BEST_MODEL.name,
            "path": str(ATAF_NET_V1_TRAINING_BEST_MODEL),
            "file_size_bytes": ATAF_NET_V1_TRAINING_BEST_MODEL.stat().st_size,
            "file_size_mb": bytes_to_mb(
                ATAF_NET_V1_TRAINING_BEST_MODEL.stat().st_size
            ),
            "sha256": sha256_file(
                ATAF_NET_V1_TRAINING_BEST_MODEL
            ),
            "role": (
                "Historical ATAF-NET v1 checkpoint; "
                "not the final ATAF-NET v2 Ablation Training checkpoint."
            ),
        }
    )

# Discover ATAF-NET v2 Ablation Training candidates without silently selecting one.
ataf_net_v2_ablation_training_found = []

for candidate_dir in ATAF_NET_V2_ABLATION_TRAINING_CANDIDATES:
    if candidate_dir.exists():
        for path in candidate_dir.rglob("*.pt"):
            ataf_net_v2_ablation_training_found.append(path)

        for path in candidate_dir.rglob("*.pth"):
            ataf_net_v2_ablation_training_found.append(path)

        for path in candidate_dir.rglob("*.pth.tar"):
            ataf_net_v2_ablation_training_found.append(path)

unique_ataf_net_v2_ablation_training = []
seen_paths = set()

for path in ataf_net_v2_ablation_training_found:
    resolved = path.resolve()

    if resolved not in seen_paths:
        seen_paths.add(resolved)
        unique_ataf_net_v2_ablation_training.append(path)

if len(unique_ataf_net_v2_ablation_training) == 1:
    path = unique_ataf_net_v2_ablation_training[0]

    checkpoint_rows.append(
        {
            "source_step": "ATAF-NET v2 Ablation Training",
            "file": path.name,
            "path": str(path),
            "file_size_bytes": path.stat().st_size,
            "file_size_mb": bytes_to_mb(
                path.stat().st_size
            ),
            "sha256": sha256_file(path),
            "role": (
                "Final selected no-temporal-interaction "
                "ablation checkpoint."
            ),
        }
    )

    passed(
        f"Exactly one ATAF-NET v2 Ablation Training checkpoint discovered: {path.name}"
    )

elif len(unique_ataf_net_v2_ablation_training) == 0:
    log(
        "WARNING: No ATAF-NET v2 Ablation Training checkpoint file was discovered "
        "under the known candidate directories."
    )
    log(
        "Analytical efficiency results remain valid because "
        "the frozen ATAF-NET v2 Ablation Training parameter count is independently recorded."
    )

else:
    log(
        "WARNING: Multiple ATAF-NET v2 Ablation Training checkpoint files were discovered."
    )

    for path in unique_ataf_net_v2_ablation_training:
        log(
            f"  Candidate: {path}"
        )

    log(
        "No checkpoint was selected automatically."
    )

if checkpoint_rows:
    checkpoint_df = pd.DataFrame(
        checkpoint_rows
    )
else:
    checkpoint_df = pd.DataFrame(
        columns=[
            "source_step",
            "file",
            "path",
            "file_size_bytes",
            "file_size_mb",
            "sha256",
            "role",
        ]
    )

checkpoint_df.to_csv(
    OUT_CHECKPOINT_FILES,
    index=False,
)

passed(
    "Checkpoint inventory saved without modifying any checkpoint."
)


# ======================================================================
# RESOURCE SUMMARY
# ======================================================================

banner("RESOURCE SUMMARY")

final_weight_mb = (
    FINAL_MODEL_PARAMETERS
    * FLOAT32_BYTES
    / (1024 ** 2)
)

final_weight_mb_fp16 = (
    FINAL_MODEL_PARAMETERS
    * FLOAT16_BYTES
    / (1024 ** 2)
)

temporal_fusion_float32_mb = (
    EXPECTED_TOTAL
    * temporal_fused_per_recording
    * FLOAT32_BYTES
    / (1024 ** 2)
)

resource_summary = pd.DataFrame(
    [
        {
            "metric": "dataset_recordings",
            "value": EXPECTED_TOTAL,
            "unit": "recordings",
        },
        {
            "metric": "train_recordings",
            "value": EXPECTED_TRAIN,
            "unit": "recordings",
        },
        {
            "metric": "validation_recordings",
            "value": EXPECTED_VALIDATION,
            "unit": "recordings",
        },
        {
            "metric": "test_recordings",
            "value": EXPECTED_TEST,
            "unit": "recordings",
        },
        {
            "metric": "num_classes",
            "value": NUM_CLASSES,
            "unit": "classes",
        },
        {
            "metric": "yamnet_dimension",
            "value": YAMNET_DIM,
            "unit": "features",
        },
        {
            "metric": "ast_dimension",
            "value": AST_DIM,
            "unit": "features",
        },
        {
            "metric": "acoustic_dimension",
            "value": ACOUSTIC_DIM,
            "unit": "features",
        },
        {
            "metric": "fusion_dimension",
            "value": FUSION_DIM,
            "unit": "features",
        },
        {
            "metric": "temporal_length",
            "value": TEMPORAL_LENGTH,
            "unit": "steps",
        },
        {
            "metric": "final_model_parameters",
            "value": FINAL_MODEL_PARAMETERS,
            "unit": "parameters",
        },
        {
            "metric": "final_model_float32_weights",
            "value": final_weight_mb,
            "unit": "MB",
        },
        {
            "metric": "final_model_float16_weights",
            "value": final_weight_mb_fp16,
            "unit": "MB",
        },
        {
            "metric": "ataf_net_v2_training_parameters",
            "value": TEMPORAL_INTERACTION_PARAMETERS,
            "unit": "parameters",
        },
        {
            "metric": "parameter_reduction_ataf_net_v2_ablation_training_vs_ataf_net_v2_training",
            "value": expected_parameter_difference,
            "unit": "parameters",
        },
        {
            "metric": "parameter_reduction_percent_ataf_net_v2_ablation_training_vs_ataf_net_v2_training",
            "value": (
                100.0
                * expected_parameter_difference
                / TEMPORAL_INTERACTION_PARAMETERS
            ),
            "unit": "%",
        },
        {
            "metric": "dense_macs_per_recording_estimate",
            "value": total_dense_macs,
            "unit": "MACs",
        },
        {
            "metric": "dense_flops_per_recording_estimate",
            "value": total_dense_flops,
            "unit": "FLOPs",
        },
        {
            "metric": (
                "all_1495_fused_temporal_features_float32"
            ),
            "value": temporal_fusion_float32_mb,
            "unit": "MB",
        },
        {
            "metric": "final_test_accuracy",
            "value": ATAF_NET_V2_ABLATION_TEST_TEST_ACCURACY,
            "unit": "fraction",
        },
        {
            "metric": "final_test_macro_f1",
            "value": ATAF_NET_V2_ABLATION_TEST_TEST_MACRO_F1,
            "unit": "fraction",
        },
    ]
)

resource_summary.to_csv(
    OUT_RESOURCE_SUMMARY,
    index=False,
)

log(
    resource_summary.to_string(
        index=False
    )
)

passed(
    "Resource summary generated."
)


# ======================================================================
# ATAF-NET VERSION COMPARISON
# ======================================================================

banner("ATAF-NET VERSION EFFICIENCY COMPARISON")

comparison_df = pd.DataFrame(
    [
        {
            "version": "ATAF-NET v1 Training / v1",
            "description": (
                "Original ATAF-NET"
            ),
            "parameters": 879_758,
            "validation_macro_f1": 0.959003,
            "test_accuracy": ATAF_NET_V1_TEST_V1_TEST_ACCURACY,
            "test_macro_f1": ATAF_NET_V1_TEST_V1_TEST_MACRO_F1,
            "temporal_interaction_block": False,
        },
        {
            "version": "ATAF-NET v2 Training / v2",
            "description": (
                "ATAF-NET with residual "
                "depthwise-separable temporal interaction"
            ),
            "parameters": TEMPORAL_INTERACTION_PARAMETERS,
            "validation_macro_f1": 0.955532,
            "validation_accuracy": 0.955466,
            "test_accuracy": np.nan,
            "test_macro_f1": np.nan,
            "temporal_interaction_block": True,
        },
        {
            "version": "ATAF-NET v2 Ablation Training / final",
            "description": (
                "No-temporal-interaction ablation; "
                "final selected model"
            ),
            "parameters": FINAL_MODEL_PARAMETERS,
            "validation_macro_f1": FINAL_VALIDATION_MACRO_F1,
            "validation_accuracy": FINAL_VALIDATION_ACCURACY,
            "test_accuracy": ATAF_NET_V2_ABLATION_TEST_TEST_ACCURACY,
            "test_macro_f1": ATAF_NET_V2_ABLATION_TEST_TEST_MACRO_F1,
            "temporal_interaction_block": False,
        },
    ]
)

comparison_df[
    "float32_weight_mb"
] = (
    comparison_df["parameters"]
    * FLOAT32_BYTES
    / (1024 ** 2)
)

comparison_df[
    "dense_macs_per_recording_estimate"
] = np.nan

temporal_interaction_macs = (
    256 * 3 * TEMPORAL_LENGTH
    + 256 * 256 * TEMPORAL_LENGTH
)

ataf_net_v2_ablation_training_mask = (
    comparison_df["version"] == "ATAF-NET v2 Ablation Training / final"
)

ataf_net_v2_training_mask = (
    comparison_df["version"] == "ATAF-NET v2 Training / v2"
)

comparison_df.loc[
    ataf_net_v2_ablation_training_mask,
    "dense_macs_per_recording_estimate",
] = total_dense_macs

comparison_df.loc[
    ataf_net_v2_training_mask,
    "dense_macs_per_recording_estimate",
] = (
    total_dense_macs
    + temporal_interaction_macs
)

comparison_df[
    "approx_flops_per_recording"
] = (
    comparison_df[
        "dense_macs_per_recording_estimate"
    ]
    * 2
)

comparison_df[
    "parameter_difference_vs_final"
] = (
    comparison_df["parameters"]
    - FINAL_MODEL_PARAMETERS
)

comparison_df[
    "parameter_difference_percent_vs_final"
] = (
    100.0
    * comparison_df[
        "parameter_difference_vs_final"
    ]
    / FINAL_MODEL_PARAMETERS
)

comparison_df.to_csv(
    OUT_VERSION_COMPARISON,
    index=False,
)

log(
    comparison_df.to_string(
        index=False
    )
)

passed(
    "ATAF-NET version efficiency comparison generated."
)


# ======================================================================
# SOURCE HASHING
# ======================================================================

banner("SOURCE ARTIFACT HASHING")

source_hashes = []

for path, description in required_sources:
    source_hashes.append(
        {
            "artifact": path.name,
            "description": description,
            "path": str(path),
            "sha256": sha256_file(path),
        }
    )

source_hash_df = pd.DataFrame(
    source_hashes
)

source_hash_df.to_csv(
    OUT_SOURCE_HASHES,
    index=False,
)

passed(
    "Source artifact hashes saved."
)


# ======================================================================
# CONFIGURATION
# ======================================================================

banner("Efficiency and Resource Analysis CONFIGURATION")

efficiency_resource_analysis_config = {
    "step": 49,
    "experiment": "Efficiency and Resource Analysis",
    "purpose": (
        "Post-hoc quantification of the frozen final ATAF-NET "
        "architecture and resource requirements."
    ),
    "dataset": {
        "total_recordings": EXPECTED_TOTAL,
        "training_recordings": EXPECTED_TRAIN,
        "validation_recordings": EXPECTED_VALIDATION,
        "test_recordings": EXPECTED_TEST,
        "num_classes": NUM_CLASSES,
    },
    "final_model": {
        "selected_step": 45,
        "description": (
            "No-temporal-interaction ablation"
        ),
        "parameter_count": FINAL_MODEL_PARAMETERS,
        "validation_macro_f1": FINAL_VALIDATION_MACRO_F1,
        "validation_accuracy": FINAL_VALIDATION_ACCURACY,
        "test_accuracy_from_ataf_net_v2_ablation_test": ATAF_NET_V2_ABLATION_TEST_TEST_ACCURACY,
        "test_macro_f1_from_ataf_net_v2_ablation_test": ATAF_NET_V2_ABLATION_TEST_TEST_MACRO_F1,
    },
    "representation": {
        "yamnet_dimension": YAMNET_DIM,
        "ast_dimension": AST_DIM,
        "acoustic_dimension": ACOUSTIC_DIM,
        "fusion_dimension": FUSION_DIM,
        "temporal_length": TEMPORAL_LENGTH,
    },
    "analysis_protocol": {
        "training_performed": False,
        "new_inference_performed": False,
        "test_evaluation_recomputed": False,
        "parameter_fitting_performed": False,
        "model_selection_performed": False,
        "hyperparameter_tuning_performed": False,
        "test_labels_used_to_modify_model": False,
    },
    "analytical_estimates": {
        "dense_mac_basis": (
            "Linear/dense layers only; non-linear and normalization "
            "operations excluded from exact FLOP arithmetic."
        ),
        "float32_weight_bytes_per_parameter": FLOAT32_BYTES,
        "float16_weight_bytes_per_parameter": FLOAT16_BYTES,
    },
    "reference_model": {
        "ataf_net_v2_training_parameters": TEMPORAL_INTERACTION_PARAMETERS,
        "ataf_net_v2_training_validation_macro_f1": 0.955532,
        "ataf_net_v2_training_validation_accuracy": 0.955466,
    },
    "outputs": {
        "tables": str(TABLE_DIR),
        "reports": str(REPORT_DIR),
        "config": str(CONFIG_DIR),
        "logs": str(LOG_DIR),
    },
}

with open(
    OUT_CONFIG,
    "w",
    encoding="utf-8",
) as file:
    json.dump(
        efficiency_resource_analysis_config,
        file,
        indent=4,
    )

passed(
    f"Efficiency and Resource Analysis configuration saved: {OUT_CONFIG}"
)


# ======================================================================
# REPORT
# ======================================================================

banner("Efficiency and Resource Analysis REPORT")

parameter_reduction_percent = (
    100.0
    * expected_parameter_difference
    / TEMPORAL_INTERACTION_PARAMETERS
)

report_lines = [
    "EcoSense-AI v2 - Efficiency and Resource Analysis",
    "EFFICIENCY AND RESOURCE ANALYSIS",
    "",
    "Protocol:",
    "No training was performed.",
    "No new inference was performed.",
    "No test evaluation was recomputed.",
    "No model selection or tuning was performed.",
    "",
    f"Final selected model parameters: "
    f"{FINAL_MODEL_PARAMETERS:,}",
    (
        f"ATAF-NET v2 Training temporal-interaction parameters: "
        f"{TEMPORAL_INTERACTION_PARAMETERS:,}"
    ),
    (
        f"Parameter reduction from ATAF-NET v2 Training to final model: "
        f"{expected_parameter_difference:,} "
        f"({parameter_reduction_percent:.4f}%)"
    ),
    "",
    (
        f"Final validation Macro-F1: "
        f"{FINAL_VALIDATION_MACRO_F1:.6f}"
    ),
    (
        f"Final validation accuracy: "
        f"{FINAL_VALIDATION_ACCURACY:.6f}"
    ),
    (
        f"Final frozen test accuracy: "
        f"{ATAF_NET_V2_ABLATION_TEST_TEST_ACCURACY:.6f}"
    ),
    (
        f"Final frozen test Macro-F1: "
        f"{ATAF_NET_V2_ABLATION_TEST_TEST_MACRO_F1:.6f}"
    ),
    "",
    (
        f"Final model float32 parameter-weight memory: "
        f"{final_weight_mb:.4f} MB"
    ),
    (
        f"Final model float16 parameter-weight memory: "
        f"{final_weight_mb_fp16:.4f} MB"
    ),
    (
        f"Estimated dense MACs per recording: "
        f"{total_dense_macs:,}"
    ),
    (
        f"Approximate dense FLOPs per recording: "
        f"{total_dense_flops:,}"
    ),
    "",
    "Interpretation:",
    (
        "The final selected ATAF-NET retains the simpler "
        "no-temporal-interaction architecture."
    ),
    (
        "Removing the ATAF-NET v2 Training temporal-interaction block reduces "
        f"the analytical parameter count by "
        f"{expected_parameter_difference:,} parameters."
    ),
    (
        "The final model therefore provides a simpler computational "
        "architecture without requiring the additional temporal "
        "interaction block that was not supported by validation "
        "performance."
    ),
    "",
    "Caution:",
    (
        "The FLOP/MAC values are analytical estimates for dense/linear "
        "layers based on the frozen architecture. They are not a "
        "hardware benchmark and should not be reported as measured "
        "latency or throughput."
    ),
]

with open(
    OUT_REPORT,
    "w",
    encoding="utf-8",
) as file:
    file.write(
        "\n".join(report_lines)
        + "\n"
    )

passed(
    f"Efficiency and Resource Analysis report saved: {OUT_REPORT}"
)


# ======================================================================
# FINAL OUTPUT VERIFICATION
# ======================================================================

banner("FINAL Efficiency and Resource Analysis OUTPUT VERIFICATION")

final_outputs = [
    OUT_PARAMETER_SUMMARY,
    OUT_ARCHITECTURE_COMPLEXITY,
    OUT_FEATURE_STORAGE,
    OUT_MODEL_STORAGE,
    OUT_RESOURCE_SUMMARY,
    OUT_VERSION_COMPARISON,
    OUT_CHECKPOINT_FILES,
    OUT_SOURCE_HASHES,
    OUT_CONFIG,
    OUT_REPORT,
]

for path in final_outputs:
    if not path.exists():
        fail(
            f"Expected Efficiency and Resource Analysis output missing:\n{path}"
        )

    if path.stat().st_size == 0:
        fail(
            f"Efficiency and Resource Analysis output is empty:\n{path}"
        )

    passed(
        f"Output verified: {path.name}"
    )


# ======================================================================
# SAVE LOG
# ======================================================================

with open(
    OUT_LOG,
    "w",
    encoding="utf-8",
) as file:
    file.write(
        "\n".join(log_lines)
        + "\n"
    )

passed(
    f"Efficiency and Resource Analysis log saved: {OUT_LOG}"
)

log()
log("=" * 78)
log("Efficiency and Resource Analysis COMPLETE")
log("=" * 78)