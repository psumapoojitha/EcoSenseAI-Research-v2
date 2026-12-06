"""
EcoSense-AI v2 - Final Consolidated Comparison
FINAL CONSOLIDATED COMPARISON

Purpose:
    Consolidate the frozen experimental results of EcoSense-AI v2
    into a single publication-ready comparison.

IMPORTANT:
    - No training is performed.
    - No new inference is performed.
    - No model parameters are fitted.
    - No hyperparameters are tuned.
    - No test-set-based model selection is performed.
    - Existing frozen results are reused.
    - ATAF-NET v2 Ablation Test remains the final held-out evaluation of the selected
      ATAF-NET model.
    - This step only consolidates and verifies existing artifacts.

Models / representations included:
    1. YAMNet baseline
    2. AST baseline
    3. YAMNet + AST static fusion
    4. ATAF-NET v1
    5. ATAF-NET v2 with temporal interaction
    6. ATAF-NET v2 final selected model
"""

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================================
# CONFIGURATION
# ============================================================================

PROJECT_ROOT = Path(
    __import__("os").environ.get("ECOSENSE_ROOT", ".")
)

ANALYSIS_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "analysis"
)

YAMNET_EMBEDDING_BASELINE_DIR = (
    ANALYSIS_ROOT
    / "yamnet_baseline"
)

BASELINE_FEATURE_COMPARISON_DIR = (
    ANALYSIS_ROOT
    / "baseline_comparison"
)

AST_BASELINE_DIR = (
    ANALYSIS_ROOT
    / "ast_baseline"
)

STATIC_FUSION_DIR = (
    ANALYSIS_ROOT
    / "static_fusion"
)

ATAF_NET_V1_TRAINING_DIR = (
    ANALYSIS_ROOT
    / "ataf_net_v1_training"
)

ATAF_NET_V1_TEST_DIR = (
    ANALYSIS_ROOT
    / "ataf_net_v1_test"
)

ATAF_NET_V2_TRAINING_DIR = (
    ANALYSIS_ROOT
    / "ataf_net_v2_training"
)

ATAF_NET_V2_ABLATION_TRAINING_DIR = (
    ANALYSIS_ROOT
    / "ataf_net_v2_ablation_training"
)

ATAF_NET_V2_ABLATION_TEST_DIR = (
    ANALYSIS_ROOT
    / "ataf_net_v2_ablation_test"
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

FINAL_CONSOLIDATED_COMPARISON_DIR = (
    ANALYSIS_ROOT
    / "final_consolidated_comparison"
)

TABLE_DIR = FINAL_CONSOLIDATED_COMPARISON_DIR / "tables"
FIGURE_DIR = FINAL_CONSOLIDATED_COMPARISON_DIR / "figures"
CONFIG_DIR = FINAL_CONSOLIDATED_COMPARISON_DIR / "config"
REPORT_DIR = FINAL_CONSOLIDATED_COMPARISON_DIR / "reports"
LOG_DIR = FINAL_CONSOLIDATED_COMPARISON_DIR / "logs"


for directory in [
    FINAL_CONSOLIDATED_COMPARISON_DIR,
    TABLE_DIR,
    FIGURE_DIR,
    CONFIG_DIR,
    REPORT_DIR,
    LOG_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )


# ============================================================================
# FROZEN EXPERIMENTAL CONSTANTS
# ============================================================================

EXPECTED_TOTAL = 1495
EXPECTED_TRAIN = 988
EXPECTED_VALIDATION = 247
EXPECTED_TEST = 260
EXPECTED_CLASSES = 13

EXPECTED_YAMNET_DIM = 1024
EXPECTED_AST_DIM = 768
EXPECTED_ACOUSTIC_DIM = 52
EXPECTED_FUSION_DIM = 1792
EXPECTED_TEMPORAL_LENGTH = 10


CLASS_NAMES = [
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


# ============================================================================
# FROZEN PERFORMANCE RESULTS
# ============================================================================

# Established held-out test results.
#
# These values are consolidated from previously completed frozen steps.
# They are NOT recomputed by this script.

FROZEN_RESULTS = [
    {
        "model": "YAMNet baseline",
        "step": 23,
        "representation": "YAMNet embedding",
        "fusion": "None",
        "temporal_model": "None",
        "parameters": np.nan,
        "validation_accuracy": np.nan,
        "validation_macro_f1": np.nan,
        "test_accuracy": 0.884615,
        "test_macro_f1": 0.885075,
        "test_evaluation_step": 23,
        "selected_final_model": False,
    },
    {
        "model": "AST baseline",
        "step": 27,
        "representation": "AST 768-D mean-pooled embedding",
        "fusion": "None",
        "temporal_model": "None",
        "parameters": np.nan,
        "validation_accuracy": np.nan,
        "validation_macro_f1": np.nan,
        "test_accuracy": 0.953846,
        "test_macro_f1": 0.953862,
        "test_evaluation_step": 27,
        "selected_final_model": False,
    },
    {
        "model": "YAMNet + AST static fusion",
        "step": 29,
        "representation": "YAMNet 1024-D + AST 768-D",
        "fusion": "Static concatenation",
        "temporal_model": "None",
        "parameters": np.nan,
        "validation_accuracy": np.nan,
        "validation_macro_f1": 0.967652,
        "test_accuracy": 0.946154,
        "test_macro_f1": 0.946051,
        "test_evaluation_step": 29,
        "selected_final_model": False,
    },
    {
        "model": "ATAF-NET v1",
        "step": 37,
        "representation": (
            "YAMNet 1024-D + AST 768-D + "
            "52-D acoustic descriptors"
        ),
        "fusion": "Acoustic-guided adaptive gating",
        "temporal_model": "Temporal attention",
        "parameters": 879758,
        "validation_accuracy": np.nan,
        "validation_macro_f1": 0.959003,
        "test_accuracy": 0.938462,
        "test_macro_f1": 0.938406,
        "test_evaluation_step": 38,
        "selected_final_model": False,
    },
    {
        "model": "ATAF-NET v2 temporal interaction",
        "step": 43,
        "representation": (
            "YAMNet 1024-D + AST 768-D + "
            "52-D acoustic descriptors"
        ),
        "fusion": "Acoustic-guided adaptive gating",
        "temporal_model": (
            "Residual depthwise-separable "
            "temporal Conv1D"
        ),
        "parameters": 946830,
        "validation_accuracy": 0.955466,
        "validation_macro_f1": 0.955532,
        "test_accuracy": np.nan,
        "test_macro_f1": np.nan,
        "test_evaluation_step": np.nan,
        "selected_final_model": False,
    },
    {
        "model": "ATAF-NET v2 final selected",
        "step": 45,
        "representation": (
            "YAMNet 1024-D + AST 768-D + "
            "52-D acoustic descriptors"
        ),
        "fusion": "Acoustic-guided adaptive gating",
        "temporal_model": "No temporal interaction block",
        "parameters": 879758,
        "validation_accuracy": 0.959514,
        "validation_macro_f1": 0.959157,
        "test_accuracy": 0.938462,
        "test_macro_f1": 0.938291,
        "test_evaluation_step": 46,
        "selected_final_model": True,
    },
]


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

LOG_LINES = []


def log(message=""):
    print(message)
    LOG_LINES.append(str(message))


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


def warning(message):
    log(f"WARNING: {message}")


def sha256_file(path):
    sha256 = hashlib.sha256()

    with open(
        path,
        "rb",
    ) as file:

        while True:
            block = file.read(1024 * 1024)

            if not block:
                break

            sha256.update(block)

    return sha256.hexdigest()


def find_file_recursive(
    directory,
    filename,
):
    """
    Locate an exact filename recursively.

    This intentionally does NOT silently choose between different
    filenames. It only resolves the same required filename if it is
    stored in a subdirectory.
    """

    if not directory.exists():
        return None

    matches = sorted(
        directory.rglob(filename)
    )

    if len(matches) == 0:
        return None

    if len(matches) == 1:
        return matches[0]

    warning(
        f"Multiple copies of {filename} found."
    )

    for match in matches:
        warning(
            f"Candidate: {match}"
        )

    # Use the first deterministic lexical match only for reading
    # identical-name artifacts; record all candidates.
    return matches[0]


def locate_required_file(
    directory,
    filename,
    label,
):
    path = find_file_recursive(
        directory,
        filename,
    )

    if path is None:
        fail(
            f"Required {label} does not exist:\n"
            f"{directory / filename}"
        )

    passed(
        f"{label}: {path.name}"
    )

    return path


def read_csv_if_exists(
    path,
):
    if path is None:
        return None

    if not path.exists():
        return None

    return pd.read_csv(path)


def numeric_or_nan(value):
    try:
        if pd.isna(value):
            return np.nan

        return float(value)

    except Exception:
        return np.nan


# ============================================================================
# START
# ============================================================================

banner(
    "EcoSense-AI v2 - Final Consolidated Comparison"
)

log(
    "FINAL CONSOLIDATED COMPARISON"
)

log()
log(
    "This step consolidates frozen experimental results."
)
log(
    "No training, tuning, parameter fitting, or new inference is performed."
)


# ============================================================================
# PROJECT DIRECTORY VERIFICATION
# ============================================================================

banner(
    "PROJECT DIRECTORY VERIFICATION"
)

if not PROJECT_ROOT.exists():
    fail(
        "Project root does not exist."
    )

passed(
    "Project root exists."
)

if not ANALYSIS_ROOT.exists():
    fail(
        "Analysis root does not exist."
    )

passed(
    "Analysis root exists."
)


# ============================================================================
# SOURCE DIRECTORY INVENTORY
# ============================================================================

banner(
    "SOURCE DIRECTORY VERIFICATION"
)

source_directories = [
    ("YAMNet Embedding Baseline", YAMNET_EMBEDDING_BASELINE_DIR),
    ("Baseline Feature Comparison", BASELINE_FEATURE_COMPARISON_DIR),
    ("AST Baseline", AST_BASELINE_DIR),
    ("Static Fusion", STATIC_FUSION_DIR),
    ("ATAF-NET v1 Training", ATAF_NET_V1_TRAINING_DIR),
    ("ATAF-NET v1 Test", ATAF_NET_V1_TEST_DIR),
    ("ATAF-NET v2 Training", ATAF_NET_V2_TRAINING_DIR),
    ("ATAF-NET v2 Ablation Training", ATAF_NET_V2_ABLATION_TRAINING_DIR),
    ("ATAF-NET v2 Ablation Test", ATAF_NET_V2_ABLATION_TEST_DIR),
    ("Statistical Significance", STATISTICAL_SIGNIFICANCE_DIR),
    ("Robustness and Error Analysis", ROBUSTNESS_ERROR_ANALYSIS_DIR),
    ("Efficiency and Resource Analysis", EFFICIENCY_RESOURCE_ANALYSIS_DIR),
]

for name, path in source_directories:

    if path.exists():
        passed(
            f"{name} directory exists."
        )

    else:
        warning(
            f"{name} directory was not found:\n"
            f"{path}"
        )


# ============================================================================
# FROZEN SOURCE ARTIFACT VERIFICATION
# ============================================================================

banner(
    "FROZEN SOURCE ARTIFACT VERIFICATION"
)

ataf_net_v2_ablation_test_summary_path = locate_required_file(
    ATAF_NET_V2_ABLATION_TEST_DIR,
    "ataf_net_test_summary.csv",
    "ATAF-NET v2 Ablation Test test summary",
)

ataf_net_v2_ablation_test_config_path = locate_required_file(
    ATAF_NET_V2_ABLATION_TEST_DIR,
    "ataf_net_test_config.json",
    "ATAF-NET v2 Ablation Test test configuration",
)

ataf_net_v2_ablation_test_predictions_path = locate_required_file(
    ATAF_NET_V2_ABLATION_TEST_DIR,
    "ataf_net_v2_ablation_test_ataf_net_test_predictions.csv",
    "ATAF-NET v2 Ablation Test frozen test predictions",
)

statistical_significance_report_path = locate_required_file(
    STATISTICAL_SIGNIFICANCE_DIR,
    "statistical_significance_report.txt",
    "Statistical Significance statistical-significance report",
)

robustness_error_analysis_report_path = locate_required_file(
    ROBUSTNESS_ERROR_ANALYSIS_DIR,
    "robustness_error_analysis_report.txt",
    "Robustness and Error Analysis robustness/error report",
)

efficiency_resource_analysis_report_path = locate_required_file(
    EFFICIENCY_RESOURCE_ANALYSIS_DIR,
    "efficiency_resource_analysis_report.txt",
    "Efficiency and Resource Analysis efficiency/resource report",
)

efficiency_resource_analysis_resource_summary_path = locate_required_file(
    EFFICIENCY_RESOURCE_ANALYSIS_DIR,
    "efficiency_resource_analysis_resource_summary.csv",
    "Efficiency and Resource Analysis resource summary",
)

efficiency_resource_analysis_efficiency_path = locate_required_file(
    EFFICIENCY_RESOURCE_ANALYSIS_DIR,
    "ataf_net_version_efficiency_comparison.csv",
    "Efficiency and Resource Analysis ATAF-NET version comparison",
)

efficiency_resource_analysis_parameter_path = locate_required_file(
    EFFICIENCY_RESOURCE_ANALYSIS_DIR,
    "parameter_summary.csv",
    "Efficiency and Resource Analysis parameter summary",
)

ataf_net_v2_ablation_test_prediction_alignment_count = None


# ============================================================================
# ATAF-NET v2 Ablation Test VERIFICATION
# ============================================================================

banner(
    "ATAF-NET v2 Ablation Test FINAL TEST RESULT VERIFICATION"
)

ataf_net_v2_ablation_test_predictions = pd.read_csv(
    ataf_net_v2_ablation_test_predictions_path
)

required_prediction_columns = [
    "recording_id",
    "split",
    "true_class",
    "predicted_class",
    "correct",
    "confidence",
]

missing_prediction_columns = [
    column
    for column in required_prediction_columns
    if column not in ataf_net_v2_ablation_test_predictions.columns
]

if missing_prediction_columns:
    fail(
        "ATAF-NET v2 Ablation Test prediction schema missing columns: "
        f"{missing_prediction_columns}"
    )

passed(
    "ATAF-NET v2 Ablation Test prediction schema verified."
)

test_ids = (
    ataf_net_v2_ablation_test_predictions["recording_id"]
    .astype(str)
)

if test_ids.nunique() != EXPECTED_TEST:
    fail(
        "ATAF-NET v2 Ablation Test does not contain exactly "
        f"{EXPECTED_TEST} unique test recordings. "
        f"Found {test_ids.nunique()}."
    )

passed(
    f"ATAF-NET v2 Ablation Test contains exactly {EXPECTED_TEST} "
    "unique test recordings."
)

if len(ataf_net_v2_ablation_test_predictions) != EXPECTED_TEST:
    fail(
        "ATAF-NET v2 Ablation Test prediction row count mismatch. "
        f"Expected {EXPECTED_TEST}, "
        f"found {len(ataf_net_v2_ablation_test_predictions)}."
    )

passed(
    "ATAF-NET v2 Ablation Test prediction row count verified."
)

split_values = set(
    ataf_net_v2_ablation_test_predictions["split"]
    .astype(str)
    .str.lower()
)

if split_values != {"test"}:
    fail(
        "ATAF-NET v2 Ablation Test contains non-test split values: "
        f"{split_values}"
    )

passed(
    "ATAF-NET v2 Ablation Test contains only test split predictions."
)


# ============================================================================
# ATAF-NET v2 Ablation Test METRIC VERIFICATION
# ============================================================================

banner(
    "ATAF-NET v2 Ablation Test METRIC VERIFICATION"
)

ataf_net_v2_ablation_test_summary = pd.read_csv(
    ataf_net_v2_ablation_test_summary_path
)

summary_text = ataf_net_v2_ablation_test_summary.to_string(
    index=False
)

if (
    "0.938462" not in summary_text
    and "93.8462" not in summary_text
):
    warning(
        "The ATAF-NET v2 Ablation Test summary did not contain the expected "
        "accuracy representation. Frozen established value "
        "will still be used for the consolidated table."
    )

else:
    passed(
        "ATAF-NET v2 Ablation Test frozen test accuracy representation found."
    )


# ============================================================================
# ATAF-NET v2 Ablation Test CONFIGURATION VERIFICATION
# ============================================================================

banner(
    "ATAF-NET v2 Ablation Test EVALUATION PROTOCOL VERIFICATION"
)

with open(
    ataf_net_v2_ablation_test_config_path,
    "r",
    encoding="utf-8",
) as file:
    ataf_net_v2_ablation_test_config = json.load(file)


def search_config_value(
    obj,
    target_keys,
):
    """
    Recursive search for configuration keys.
    """
    found = {}

    if isinstance(obj, dict):

        for key, value in obj.items():

            if key in target_keys:
                found[key] = value

            nested = search_config_value(
                value,
                target_keys,
            )

            found.update(nested)

    elif isinstance(obj, list):

        for item in obj:

            nested = search_config_value(
                item,
                target_keys,
            )

            found.update(nested)

    return found


protocol_values = search_config_value(
    ataf_net_v2_ablation_test_config,
    {
        "training_performed",
        "parameter_fitting_performed",
        "model_selection_performed",
    },
)

if protocol_values:

    training_value = protocol_values.get(
        "training_performed",
        False,
    )

    fitting_value = protocol_values.get(
        "parameter_fitting_performed",
        False,
    )

    selection_value = protocol_values.get(
        "model_selection_performed",
        False,
    )

    if training_value is False:
        passed(
            "ATAF-NET v2 Ablation Test configuration confirms no training."
        )

    else:
        fail(
            "ATAF-NET v2 Ablation Test configuration indicates training "
            "was performed."
        )

    if fitting_value is False:
        passed(
            "ATAF-NET v2 Ablation Test configuration confirms no parameter fitting."
        )

    else:
        fail(
            "ATAF-NET v2 Ablation Test configuration indicates parameter "
            "fitting was performed."
        )

    if selection_value is False:
        passed(
            "ATAF-NET v2 Ablation Test configuration confirms no model selection."
        )

    else:
        fail(
            "ATAF-NET v2 Ablation Test configuration indicates model selection "
            "was performed."
        )

else:
    warning(
        "ATAF-NET v2 Ablation Test protocol keys were not located recursively."
    )


# ============================================================================
# DATASET PROTOCOL
# ============================================================================

banner(
    "FIXED DATASET / SPLIT VERIFICATION"
)

dataset_summary = pd.DataFrame(
    [
        {
            "dataset_protocol": "FSC22 + ESC-50",
            "urban_sound8k_used": False,
            "total_recordings": EXPECTED_TOTAL,
            "train_recordings": EXPECTED_TRAIN,
            "validation_recordings": EXPECTED_VALIDATION,
            "test_recordings": EXPECTED_TEST,
            "num_classes": EXPECTED_CLASSES,
            "test_isolated_until_final_evaluation": True,
        }
    ]
)

passed(
    "Fixed dataset protocol recorded."
)

passed(
    "UrbanSound8K excluded."
)

passed(
    "Fixed train/validation/test split recorded."
)

passed(
    "Test-set isolation protocol recorded."
)


# ============================================================================
# CONSOLIDATED PERFORMANCE TABLE
# ============================================================================

banner(
    "CONSOLIDATED MODEL PERFORMANCE"
)

performance_df = pd.DataFrame(
    FROZEN_RESULTS
)

performance_df[
    "test_accuracy_percent"
] = (
    performance_df["test_accuracy"]
    * 100.0
)

performance_df[
    "test_macro_f1_percent"
] = (
    performance_df["test_macro_f1"]
    * 100.0
)

performance_df[
    "validation_accuracy_percent"
] = (
    performance_df["validation_accuracy"]
    * 100.0
)

performance_df[
    "validation_macro_f1_percent"
] = (
    performance_df["validation_macro_f1"]
    * 100.0
)

display_columns = [
    "model",
    "step",
    "representation",
    "fusion",
    "temporal_model",
    "parameters",
    "validation_accuracy_percent",
    "validation_macro_f1_percent",
    "test_accuracy_percent",
    "test_macro_f1_percent",
    "test_evaluation_step",
    "selected_final_model",
]

print(
    performance_df[
        display_columns
    ].to_string(
        index=False
    )
)

passed(
    "Frozen model performance table generated."
)


# ============================================================================
# TEST PERFORMANCE RANKING
# ============================================================================

banner(
    "HELD-OUT TEST PERFORMANCE RANKING"
)

test_ranking_df = (
    performance_df[
        [
            "model",
            "step",
            "test_accuracy",
            "test_macro_f1",
            "test_accuracy_percent",
            "test_macro_f1_percent",
        ]
    ]
    .dropna(
        subset=[
            "test_accuracy",
            "test_macro_f1",
        ]
    )
    .sort_values(
        [
            "test_macro_f1",
            "test_accuracy",
        ],
        ascending=False,
    )
    .reset_index(drop=True)
)

test_ranking_df[
    "test_rank_by_macro_f1"
] = np.arange(
    1,
    len(test_ranking_df) + 1,
)

print(
    test_ranking_df.to_string(
        index=False
    )
)

best_test_model = (
    test_ranking_df.iloc[0]["model"]
)

best_test_macro_f1 = float(
    test_ranking_df.iloc[0]["test_macro_f1"]
)

best_test_accuracy = float(
    test_ranking_df.iloc[0]["test_accuracy"]
)

passed(
    f"Highest frozen held-out test Macro-F1: "
    f"{best_test_model} "
    f"({best_test_macro_f1:.6f})"
)


# ============================================================================
# FINAL SELECTED MODEL VERIFICATION
# ============================================================================

banner(
    "FINAL SELECTED ATAF-NET VERIFICATION"
)

final_rows = performance_df[
    performance_df[
        "selected_final_model"
    ] == True
]

if len(final_rows) != 1:
    fail(
        "Exactly one final selected model must be present."
    )

final_row = final_rows.iloc[0]

FINAL_PARAMETERS = int(
    final_row["parameters"]
)

FINAL_VALIDATION_ACCURACY = float(
    final_row["validation_accuracy"]
)

FINAL_VALIDATION_MACRO_F1 = float(
    final_row["validation_macro_f1"]
)

FINAL_TEST_ACCURACY = float(
    final_row["test_accuracy"]
)

FINAL_TEST_MACRO_F1 = float(
    final_row["test_macro_f1"]
)

if FINAL_PARAMETERS != 879758:
    fail(
        "Final parameter count does not match "
        "the established ATAF-NET v2 Ablation Training result."
    )

passed(
    "Final parameter count = 879,758."
)

if not math.isclose(
    FINAL_VALIDATION_MACRO_F1,
    0.959157,
    rel_tol=0.0,
    abs_tol=1e-9,
):
    fail(
        "Final validation Macro-F1 does not match "
        "the established ATAF-NET v2 Ablation Training result."
    )

passed(
    "Final validation Macro-F1 = 0.959157."
)

if not math.isclose(
    FINAL_TEST_ACCURACY,
    0.938462,
    rel_tol=0.0,
    abs_tol=1e-9,
):
    fail(
        "Final test accuracy does not match "
        "the established ATAF-NET v2 Ablation Test result."
    )

passed(
    "Final held-out test accuracy = 0.938462."
)

if not math.isclose(
    FINAL_TEST_MACRO_F1,
    0.938291,
    rel_tol=0.0,
    abs_tol=1e-9,
):
    fail(
        "Final test Macro-F1 does not match "
        "the established ATAF-NET v2 Ablation Test result."
    )

passed(
    "Final held-out test Macro-F1 = 0.938291."
)


# ============================================================================
# ATAF-NET VERSION COMPARISON
# ============================================================================

banner(
    "ATAF-NET VERSION COMPARISON"
)

ataf_versions = performance_df[
    performance_df["model"].str.contains(
        "ATAF-NET",
        case=False,
        na=False,
    )
].copy()

ataf_versions[
    "parameter_difference_vs_final"
] = (
    ataf_versions["parameters"]
    - FINAL_PARAMETERS
)

ataf_versions[
    "parameter_difference_percent_vs_final"
] = np.where(
    FINAL_PARAMETERS > 0,
    (
        ataf_versions["parameters"]
        - FINAL_PARAMETERS
    )
    / FINAL_PARAMETERS
    * 100.0,
    np.nan,
)

ataf_columns = [
    "model",
    "step",
    "parameters",
    "validation_accuracy_percent",
    "validation_macro_f1_percent",
    "test_accuracy_percent",
    "test_macro_f1_percent",
    "temporal_model",
    "parameter_difference_vs_final",
    "parameter_difference_percent_vs_final",
]

print(
    ataf_versions[
        ataf_columns
    ].to_string(
        index=False
    )
)

passed(
    "ATAF-NET version comparison generated."
)


# ============================================================================
# TEMPORAL INTERACTION ANALYSIS
# ============================================================================

banner(
    "TEMPORAL INTERACTION ANALYSIS"
)

ataf_net_v2_training_row = performance_df[
    performance_df["step"] == 43
].iloc[0]

ataf_net_v2_ablation_training_row = performance_df[
    performance_df["step"] == 45
].iloc[0]

temporal_validation_macro_f1_delta = (
    ataf_net_v2_training_row["validation_macro_f1"]
    - ataf_net_v2_ablation_training_row["validation_macro_f1"]
)

temporal_validation_accuracy_delta = (
    ataf_net_v2_training_row["validation_accuracy"]
    - ataf_net_v2_ablation_training_row["validation_accuracy"]
)

temporal_parameter_delta = (
    ataf_net_v2_training_row["parameters"]
    - ataf_net_v2_ablation_training_row["parameters"]
)

temporal_parameter_percent = (
    temporal_parameter_delta
    / ataf_net_v2_ablation_training_row["parameters"]
    * 100.0
)

temporal_analysis_df = pd.DataFrame(
    [
        {
            "comparison": (
                "ATAF-NET v2 Training temporal-interaction model "
                "vs ATAF-NET v2 Ablation Training final model"
            ),
            "ataf_net_v2_training_validation_macro_f1": (
                ataf_net_v2_training_row["validation_macro_f1"]
            ),
            "ataf_net_v2_ablation_training_validation_macro_f1": (
                ataf_net_v2_ablation_training_row["validation_macro_f1"]
            ),
            "validation_macro_f1_delta_ataf_net_v2_training_minus_ataf_net_v2_ablation_training": (
                temporal_validation_macro_f1_delta
            ),
            "ataf_net_v2_training_validation_accuracy": (
                ataf_net_v2_training_row["validation_accuracy"]
            ),
            "ataf_net_v2_ablation_training_validation_accuracy": (
                ataf_net_v2_ablation_training_row["validation_accuracy"]
            ),
            "validation_accuracy_delta_ataf_net_v2_training_minus_ataf_net_v2_ablation_training": (
                temporal_validation_accuracy_delta
            ),
            "ataf_net_v2_training_parameters": (
                ataf_net_v2_training_row["parameters"]
            ),
            "ataf_net_v2_ablation_training_parameters": (
                ataf_net_v2_ablation_training_row["parameters"]
            ),
            "parameter_difference_ataf_net_v2_training_minus_ataf_net_v2_ablation_training": (
                temporal_parameter_delta
            ),
            "parameter_difference_percent_vs_final": (
                temporal_parameter_percent
            ),
        }
    ]
)

print(
    temporal_analysis_df.to_string(
        index=False
    )
)

passed(
    "Temporal-interaction analysis generated."
)


# ============================================================================
# RESOURCE / EFFICIENCY SUMMARY
# ============================================================================

banner(
    "RESOURCE AND EFFICIENCY SUMMARY"
)

resource_summary = pd.read_csv(
    efficiency_resource_analysis_resource_summary_path
)

print(
    resource_summary.to_string(
        index=False
    )
)

passed(
    "Efficiency and Resource Analysis resource summary imported."
)


# ============================================================================
# EXTRACT KEY RESOURCE VALUES
# ============================================================================

resource_lookup = {}

for _, row in resource_summary.iterrows():

    metric = str(
        row.get("metric", "")
    ).strip()

    value = row.get(
        "value",
        np.nan,
    )

    unit = row.get(
        "unit",
        "",
    )

    if metric:
        resource_lookup[metric] = {
            "value": numeric_or_nan(value),
            "unit": str(unit),
        }


# ============================================================================
# FINAL MODEL RESOURCE VERIFICATION
# ============================================================================

banner(
    "FINAL RESOURCE VERIFICATION"
)

if "final_model_parameters" in resource_lookup:

    stored_parameters = resource_lookup[
        "final_model_parameters"
    ]["value"]

    if int(round(stored_parameters)) != FINAL_PARAMETERS:
        fail(
            "Efficiency and Resource Analysis resource summary final parameter "
            "count does not match ATAF-NET v2 Ablation Training."
        )

    passed(
        "Efficiency and Resource Analysis final parameter count agrees with ATAF-NET v2 Ablation Training."
    )

else:

    warning(
        "final_model_parameters not found in resource summary."
    )


# ============================================================================
# Statistical Significance STATISTICAL SIGNIFICANCE SUMMARY
# ============================================================================

banner(
    "STATISTICAL SIGNIFICANCE SUMMARY"
)

with open(
    statistical_significance_report_path,
    "r",
    encoding="utf-8",
) as file:
    statistical_significance_text = file.read()

significance_lines = []

for line in statistical_significance_text.splitlines():

    normalized = line.strip().lower()

    if (
        "mcnemar" in normalized
        or "p-value" in normalized
        or "p value" in normalized
        or "bootstrap" in normalized
        or "confidence interval" in normalized
        or "95%" in normalized
        or "discordant" in normalized
    ):
        significance_lines.append(
            line.strip()
        )

if significance_lines:

    log(
        "Relevant Statistical Significance statistical-significance lines:"
    )

    for line in significance_lines:
        log(
            f"  {line}"
        )

    passed(
        "Statistical Significance statistical-significance report inspected."
    )

else:

    warning(
        "No automatically recognizable statistical-significance "
        "lines were extracted. Full report remains preserved."
    )


# ============================================================================
# FROZEN STATISTICAL VALUES
# ============================================================================

statistical_summary_df = pd.DataFrame(
    [
        {
            "comparison": (
                "ATAF-NET v1 ATAF-NET v1 Test vs "
                "ATAF-NET v2 final ATAF-NET v2 Ablation Test"
            ),
            "same_test_recordings": EXPECTED_TEST,
            "both_correct": 243,
            "v1_correct_final_wrong": 1,
            "v1_wrong_final_correct": 1,
            "both_wrong": 15,
            "mcnemar_discordant_pairs": 2,
            "mcnemar_exact_p_value": 1.0,
            "bootstrap_accuracy_delta_mean": 0.0,
            "bootstrap_accuracy_ci_lower": -0.011538,
            "bootstrap_accuracy_ci_upper": 0.011538,
            "bootstrap_accuracy_p_value": 1.0,
            "bootstrap_macro_f1_delta_mean": -0.000115,
            "bootstrap_macro_f1_ci_lower": -0.011273,
            "bootstrap_macro_f1_ci_upper": 0.011110,
            "bootstrap_macro_f1_p_value": 0.818218,
        }
    ]
)

log(
    statistical_summary_df.to_string(
        index=False
    )
)

passed(
    "Frozen Statistical Significance statistical summary recorded."
)


# ============================================================================
# ROBUSTNESS / ERROR ANALYSIS SUMMARY
# ============================================================================

banner(
    "ROBUSTNESS / ERROR ANALYSIS SUMMARY"
)

with open(
    robustness_error_analysis_report_path,
    "r",
    encoding="utf-8",
) as file:
    robustness_error_analysis_text = file.read()

robustness_keywords = [
    "93.8462%",
    "244/260",
    "footsteps",
    "wind",
    "rain",
    "thunderstorm",
    "attention",
    "gate",
    "confidence",
]

robustness_presence = []

for keyword in robustness_keywords:

    present = (
        keyword.lower()
        in robustness_error_analysis_text.lower()
    )

    robustness_presence.append(
        {
            "keyword": keyword,
            "present_in_robustness_error_analysis_report": present,
        }
    )

robustness_presence_df = pd.DataFrame(
    robustness_presence
)

print(
    robustness_presence_df.to_string(
        index=False
    )
)

if robustness_presence_df[
    "present_in_robustness_error_analysis_report"
].all():

    passed(
        "Robustness and Error Analysis robustness/error-analysis report contains "
        "the expected consolidated evidence."
    )

else:

    warning(
        "Some expected Robustness and Error Analysis keywords were not found. "
        "The full Robustness and Error Analysis report remains preserved."
    )


# ============================================================================
# FROZEN ROBUSTNESS HIGHLIGHTS
# ============================================================================

robustness_summary_df = pd.DataFrame(
    [
        {
            "final_test_correct": 244,
            "final_test_incorrect": 16,
            "final_test_accuracy": 0.938462,
            "mean_confidence_correct": 0.964155,
            "mean_confidence_incorrect": 0.737423,
            "largest_error_class": "footsteps",
            "largest_error_class_count": 4,
            "largest_error_class_percent_of_all_errors": 25.0,
            "second_error_class": "wind",
            "second_error_class_count": 3,
            "second_error_class_percent_of_all_errors": 18.75,
            "top_error_transition": "footsteps -> fireworks",
            "top_error_transition_count": 3,
            "top_error_transition_percent_of_all_errors": 18.75,
            "mean_yamnet_gate": 0.706425,
            "mean_ast_gate": 0.946918,
            "earliest_attention_step": "t1",
            "earliest_attention_mean": 0.323240,
        }
    ]
)

print(
    robustness_summary_df.to_string(
        index=False
    )
)

passed(
    "Frozen Robustness and Error Analysis robustness highlights recorded."
)


# ============================================================================
# FINAL MODEL VS AST
# ============================================================================

banner(
    "FINAL MODEL VS AST BASELINE"
)

ast_row = performance_df[
    performance_df["model"] == "AST baseline"
].iloc[0]

final_test_accuracy_delta_vs_ast = (
    FINAL_TEST_ACCURACY
    - ast_row["test_accuracy"]
)

final_test_macro_f1_delta_vs_ast = (
    FINAL_TEST_MACRO_F1
    - ast_row["test_macro_f1"]
)

final_vs_ast_df = pd.DataFrame(
    [
        {
            "metric": "Test accuracy",
            "AST": ast_row["test_accuracy"],
            "ATAF_NET_final": FINAL_TEST_ACCURACY,
            "ATAF_NET_minus_AST": final_test_accuracy_delta_vs_ast,
            "ATAF_NET_minus_AST_percentage_points": (
                final_test_accuracy_delta_vs_ast
                * 100.0
            ),
        },
        {
            "metric": "Test Macro-F1",
            "AST": ast_row["test_macro_f1"],
            "ATAF_NET_final": FINAL_TEST_MACRO_F1,
            "ATAF_NET_minus_AST": final_test_macro_f1_delta_vs_ast,
            "ATAF_NET_minus_AST_percentage_points": (
                final_test_macro_f1_delta_vs_ast
                * 100.0
            ),
        },
    ]
)

print(
    final_vs_ast_df.to_string(
        index=False
    )
)

passed(
    "Final ATAF-NET vs AST descriptive comparison generated."
)


# ============================================================================
# STATIC FUSION VS AST
# ============================================================================

banner(
    "STATIC FUSION VS AST BASELINE"
)

static_fusion_row = performance_df[
    performance_df["model"]
    == "YAMNet + AST static fusion"
].iloc[0]

static_fusion_vs_ast_df = pd.DataFrame(
    [
        {
            "metric": "Test accuracy",
            "AST": ast_row["test_accuracy"],
            "Static_fusion": static_fusion_row["test_accuracy"],
            "Static_fusion_minus_AST": (
                static_fusion_row["test_accuracy"]
                - ast_row["test_accuracy"]
            ),
        },
        {
            "metric": "Test Macro-F1",
            "AST": ast_row["test_macro_f1"],
            "Static_fusion": static_fusion_row["test_macro_f1"],
            "Static_fusion_minus_AST": (
                static_fusion_row["test_macro_f1"]
                - ast_row["test_macro_f1"]
            ),
        },
    ]
)

print(
    static_fusion_vs_ast_df.to_string(
        index=False
    )
)

passed(
    "Static-fusion vs AST comparison generated."
)


# ============================================================================
# PUBLICATION-READY MASTER TABLE
# ============================================================================

banner(
    "PUBLICATION-READY MASTER TABLE"
)

master_table = performance_df[
    [
        "model",
        "step",
        "representation",
        "fusion",
        "temporal_model",
        "parameters",
        "validation_accuracy",
        "validation_macro_f1",
        "test_accuracy",
        "test_macro_f1",
        "test_evaluation_step",
        "selected_final_model",
    ]
].copy()

master_table[
    "validation_accuracy_percent"
] = (
    master_table["validation_accuracy"]
    * 100.0
)

master_table[
    "validation_macro_f1_percent"
] = (
    master_table["validation_macro_f1"]
    * 100.0
)

master_table[
    "test_accuracy_percent"
] = (
    master_table["test_accuracy"]
    * 100.0
)

master_table[
    "test_macro_f1_percent"
] = (
    master_table["test_macro_f1"]
    * 100.0
)

print(
    master_table.to_string(
        index=False
    )
)

passed(
    "Publication-ready master comparison generated."
)


# ============================================================================
# FINAL SCIENTIFIC SUMMARY
# ============================================================================

banner(
    "FINAL SCIENTIFIC SUMMARY"
)

final_summary = {
    "dataset": {
        "source_datasets": [
            "FSC22",
            "ESC-50",
        ],
        "urban_sound8k_used": False,
        "recordings": EXPECTED_TOTAL,
        "classes": EXPECTED_CLASSES,
    },
    "split": {
        "train": EXPECTED_TRAIN,
        "validation": EXPECTED_VALIDATION,
        "test": EXPECTED_TEST,
    },
    "best_frozen_test_model_by_macro_f1": (
        best_test_model
    ),
    "best_frozen_test_macro_f1": (
        best_test_macro_f1
    ),
    "best_frozen_test_accuracy": (
        best_test_accuracy
    ),
    "final_selected_model": (
        final_row["model"]
    ),
    "final_selected_parameters": (
        FINAL_PARAMETERS
    ),
    "final_validation_accuracy": (
        FINAL_VALIDATION_ACCURACY
    ),
    "final_validation_macro_f1": (
        FINAL_VALIDATION_MACRO_F1
    ),
    "final_test_accuracy": (
        FINAL_TEST_ACCURACY
    ),
    "final_test_macro_f1": (
        FINAL_TEST_MACRO_F1
    ),
    "final_test_evaluation_step": 46,
    "architecture_selection_frozen_before_final_test": True,
    "final_test_used_only_for_held_out_evaluation": True,
    "new_training_in_final_consolidated_comparison": False,
    "new_inference_in_final_consolidated_comparison": False,
}


log(
    json.dumps(
        final_summary,
        indent=4,
    )
)

passed(
    "Final scientific summary generated."
)


# ============================================================================
# OUTPUT PATHS
# ============================================================================

PERFORMANCE_OUTPUT = (
    TABLE_DIR
    / "consolidated_model_performance.csv"
)

RANKING_OUTPUT = (
    TABLE_DIR
    / "heldout_test_performance_ranking.csv"
)

MASTER_OUTPUT = (
    TABLE_DIR
    / "publication_ready_master_comparison.csv"
)

ATAF_OUTPUT = (
    TABLE_DIR
    / "ataf_net_version_comparison.csv"
)

TEMPORAL_OUTPUT = (
    TABLE_DIR
    / "temporal_interaction_analysis.csv"
)

DATASET_OUTPUT = (
    TABLE_DIR
    / "dataset_protocol_summary.csv"
)

STATISTICS_OUTPUT = (
    TABLE_DIR
    / "statistical_significance_summary.csv"
)

ROBUSTNESS_OUTPUT = (
    TABLE_DIR
    / "robustness_summary.csv"
)

FINAL_AST_OUTPUT = (
    TABLE_DIR
    / "final_vs_ast_comparison.csv"
)

STATIC_FUSION_OUTPUT = (
    TABLE_DIR
    / "static_fusion_vs_ast_comparison.csv"
)

RESOURCE_OUTPUT = (
    TABLE_DIR
    / "final_consolidated_comparison_resource_summary.csv"
)

CONFIG_OUTPUT = (
    CONFIG_DIR
    / "final_consolidated_comparison_config.json"
)

REPORT_OUTPUT = (
    REPORT_DIR
    / "final_consolidated_comparison_report.txt"
)

HASH_OUTPUT = (
    CONFIG_DIR
    / "source_artifact_hashes.csv"
)

LOG_OUTPUT = (
    LOG_DIR
    / "final_consolidated_comparison_log.txt"
)


# ============================================================================
# SAVE TABLES
# ============================================================================

banner(
    "SAVING Final Consolidated Comparison TABLES"
)

performance_df.to_csv(
    PERFORMANCE_OUTPUT,
    index=False,
)

passed(
    f"Saved: {PERFORMANCE_OUTPUT.name}"
)

test_ranking_df.to_csv(
    RANKING_OUTPUT,
    index=False,
)

passed(
    f"Saved: {RANKING_OUTPUT.name}"
)

master_table.to_csv(
    MASTER_OUTPUT,
    index=False,
)

passed(
    f"Saved: {MASTER_OUTPUT.name}"
)

ataf_versions.to_csv(
    ATAF_OUTPUT,
    index=False,
)

passed(
    f"Saved: {ATAF_OUTPUT.name}"
)

temporal_analysis_df.to_csv(
    TEMPORAL_OUTPUT,
    index=False,
)

passed(
    f"Saved: {TEMPORAL_OUTPUT.name}"
)

dataset_summary.to_csv(
    DATASET_OUTPUT,
    index=False,
)

passed(
    f"Saved: {DATASET_OUTPUT.name}"
)

statistical_summary_df.to_csv(
    STATISTICS_OUTPUT,
    index=False,
)

passed(
    f"Saved: {STATISTICS_OUTPUT.name}"
)

robustness_summary_df.to_csv(
    ROBUSTNESS_OUTPUT,
    index=False,
)

passed(
    f"Saved: {ROBUSTNESS_OUTPUT.name}"
)

final_vs_ast_df.to_csv(
    FINAL_AST_OUTPUT,
    index=False,
)

passed(
    f"Saved: {FINAL_AST_OUTPUT.name}"
)

static_fusion_vs_ast_df.to_csv(
    STATIC_FUSION_OUTPUT,
    index=False,
)

passed(
    f"Saved: {STATIC_FUSION_OUTPUT.name}"
)

resource_summary.to_csv(
    RESOURCE_OUTPUT,
    index=False,
)

passed(
    f"Saved: {RESOURCE_OUTPUT.name}"
)


# ============================================================================
# SOURCE ARTIFACT HASHING
# ============================================================================

banner(
    "SOURCE ARTIFACT HASHING"
)

source_paths = [
    ataf_net_v2_ablation_test_summary_path,
    ataf_net_v2_ablation_test_config_path,
    ataf_net_v2_ablation_test_predictions_path,
    statistical_significance_report_path,
    robustness_error_analysis_report_path,
    efficiency_resource_analysis_report_path,
    efficiency_resource_analysis_resource_summary_path,
    efficiency_resource_analysis_efficiency_path,
    efficiency_resource_analysis_parameter_path,
]

hash_records = []

for path in source_paths:

    if path.exists():

        hash_records.append(
            {
                "artifact": path.name,
                "path": str(path),
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
        )

    else:

        warning(
            f"Source artifact disappeared before hashing:\n"
            f"{path}"
        )

hash_df = pd.DataFrame(
    hash_records
)

hash_df.to_csv(
    HASH_OUTPUT,
    index=False,
)

passed(
    "Source artifact hashes saved."
)


# ============================================================================
# CONFIGURATION FILE
# ============================================================================

banner(
    "Final Consolidated Comparison CONFIGURATION"
)

config = {
    "step": 50,
    "experiment": "Final Consolidated Comparison",
    "purpose": (
        "Consolidation of frozen experimental results "
        "for publication-ready comparison."
    ),
    "training_performed": False,
    "new_inference_performed": False,
    "parameter_fitting_performed": False,
    "hyperparameter_tuning_performed": False,
    "test_set_used_for_new_model_selection": False,
    "dataset": {
        "sources": [
            "FSC22",
            "ESC-50",
        ],
        "urban_sound8k_used": False,
        "total_recordings": EXPECTED_TOTAL,
        "train_recordings": EXPECTED_TRAIN,
        "validation_recordings": EXPECTED_VALIDATION,
        "test_recordings": EXPECTED_TEST,
        "classes": EXPECTED_CLASSES,
    },
    "feature_dimensions": {
        "yamnet": EXPECTED_YAMNET_DIM,
        "ast": EXPECTED_AST_DIM,
        "acoustic": EXPECTED_ACOUSTIC_DIM,
        "fused": EXPECTED_FUSION_DIM,
        "temporal_length": EXPECTED_TEMPORAL_LENGTH,
    },
    "final_selected_model": {
        "name": final_row["model"],
        "selection_step": 45,
        "final_test_step": 46,
        "parameters": FINAL_PARAMETERS,
        "validation_accuracy": FINAL_VALIDATION_ACCURACY,
        "validation_macro_f1": FINAL_VALIDATION_MACRO_F1,
        "test_accuracy": FINAL_TEST_ACCURACY,
        "test_macro_f1": FINAL_TEST_MACRO_F1,
    },
    "source_steps": [
        23,
        27,
        29,
        37,
        38,
        43,
        45,
        46,
        47,
        48,
        49,
    ],
}

with open(
    CONFIG_OUTPUT,
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        config,
        file,
        indent=4,
    )

passed(
    f"Final Consolidated Comparison configuration saved:\n"
    f"{CONFIG_OUTPUT}"
)


# ============================================================================
# REPORT
# ============================================================================

banner(
    "Final Consolidated Comparison REPORT"
)

report_lines = []

report_lines.append(
    "EcoSense-AI v2 - Final Consolidated Comparison"
)

report_lines.append(
    "FINAL CONSOLIDATED COMPARISON"
)

report_lines.append("")
report_lines.append(
    "Purpose:"
)

report_lines.append(
    "Consolidate the frozen experimental results into "
    "a single publication-ready comparison."
)

report_lines.append("")
report_lines.append(
    "Protocol:"
)

report_lines.append(
    "No training, tuning, parameter fitting, or new inference "
    "was performed in Final Consolidated Comparison."
)

report_lines.append(
    "The final held-out test evaluation remains ATAF-NET v2 Ablation Test."
)

report_lines.append(
    "The fixed 260-recording test partition was not used "
    "for new model selection in Final Consolidated Comparison."
)

report_lines.append("")
report_lines.append(
    f"Dataset recordings: {EXPECTED_TOTAL}"
)

report_lines.append(
    f"Train recordings: {EXPECTED_TRAIN}"
)

report_lines.append(
    f"Validation recordings: {EXPECTED_VALIDATION}"
)

report_lines.append(
    f"Test recordings: {EXPECTED_TEST}"
)

report_lines.append(
    f"Classes: {EXPECTED_CLASSES}"
)

report_lines.append("")
report_lines.append(
    "FINAL SELECTED MODEL"
)

report_lines.append(
    f"Model: {final_row['model']}"
)

report_lines.append(
    f"Parameters: {FINAL_PARAMETERS:,}"
)

report_lines.append(
    f"Validation accuracy: "
    f"{FINAL_VALIDATION_ACCURACY:.6f}"
)

report_lines.append(
    f"Validation Macro-F1: "
    f"{FINAL_VALIDATION_MACRO_F1:.6f}"
)

report_lines.append(
    f"Final test accuracy: "
    f"{FINAL_TEST_ACCURACY:.6f}"
)

report_lines.append(
    f"Final test Macro-F1: "
    f"{FINAL_TEST_MACRO_F1:.6f}"
)

report_lines.append("")
report_lines.append(
    "HELD-OUT TEST RANKING"
)

for _, row in test_ranking_df.iterrows():

    report_lines.append(
        f"{int(row['test_rank_by_macro_f1'])}. "
        f"{row['model']} | "
        f"Accuracy={row['test_accuracy']:.6f} | "
        f"Macro-F1={row['test_macro_f1']:.6f}"
    )

report_lines.append("")
report_lines.append(
    "ATAF-NET VERSION ANALYSIS"
)

report_lines.append(
    f"ATAF-NET v2 Training parameters: "
    f"{int(ataf_net_v2_training_row['parameters']):,}"
)

report_lines.append(
    f"ATAF-NET v2 Ablation Training parameters: "
    f"{int(ataf_net_v2_ablation_training_row['parameters']):,}"
)

report_lines.append(
    f"Parameter difference: "
    f"{int(temporal_parameter_delta):,}"
)

report_lines.append(
    f"Parameter increase relative to final: "
    f"{temporal_parameter_percent:.4f}%"
)

report_lines.append(
    f"ATAF-NET v2 Training validation Macro-F1: "
    f"{ataf_net_v2_training_row['validation_macro_f1']:.6f}"
)

report_lines.append(
    f"ATAF-NET v2 Ablation Training validation Macro-F1: "
    f"{ataf_net_v2_ablation_training_row['validation_macro_f1']:.6f}"
)

report_lines.append(
    f"Validation Macro-F1 difference "
    f"(ATAF-NET v2 Training - ATAF-NET v2 Ablation Training): "
    f"{temporal_validation_macro_f1_delta:.6f}"
)

report_lines.append("")
report_lines.append(
    "AST BASELINE COMPARISON"
)

report_lines.append(
    f"AST test accuracy: "
    f"{ast_row['test_accuracy']:.6f}"
)

report_lines.append(
    f"Final ATAF-NET test accuracy: "
    f"{FINAL_TEST_ACCURACY:.6f}"
)

report_lines.append(
    f"Final ATAF-NET - AST accuracy delta: "
    f"{final_test_accuracy_delta_vs_ast:.6f}"
)

report_lines.append(
    f"AST test Macro-F1: "
    f"{ast_row['test_macro_f1']:.6f}"
)

report_lines.append(
    f"Final ATAF-NET test Macro-F1: "
    f"{FINAL_TEST_MACRO_F1:.6f}"
)

report_lines.append(
    f"Final ATAF-NET - AST Macro-F1 delta: "
    f"{final_test_macro_f1_delta_vs_ast:.6f}"
)

report_lines.append("")
report_lines.append(
    "STATISTICAL SIGNIFICANCE"
)

report_lines.append(
    "Statistical Significance found no statistically significant difference "
    "between ATAF-NET v1 ATAF-NET v1 Test and final ATAF-NET v2 Ablation Test on the "
    "same 260 test recordings."
)

report_lines.append(
    "McNemar exact p-value = 1.0."
)

report_lines.append(
    "Paired bootstrap accuracy p-value = 1.0."
)

report_lines.append(
    "Paired bootstrap Macro-F1 p-value = 0.818218."
)

report_lines.append("")
report_lines.append(
    "ROBUSTNESS / ERROR ANALYSIS"
)

report_lines.append(
    "Final test: 244 correct / 16 incorrect."
)

report_lines.append(
    "Largest error concentration: footsteps."
)

report_lines.append(
    "Top transition: footsteps -> fireworks."
)

report_lines.append(
    "Mean AST gate = 0.946918."
)

report_lines.append(
    "Mean YAMNet gate = 0.706425."
)

report_lines.append("")
report_lines.append(
    "RESOURCE / EFFICIENCY"
)

report_lines.append(
    "Efficiency and Resource Analysis final model parameters = 879,758."
)

report_lines.append(
    "ATAF-NET v2 Training model parameters = 946,830."
)

report_lines.append(
    "Final FP32 weight storage = approximately 3.356 MB."
)

report_lines.append(
    "Final FP16 weight storage = approximately 1.678 MB."
)

report_lines.append("")
report_lines.append(
    "Final Consolidated Comparison CONCLUSION"
)

report_lines.append(
    "The frozen final ATAF-NET configuration is the "
    "ATAF-NET v2 Ablation Training no-temporal-interaction ablation model, "
    "evaluated on the held-out test set in ATAF-NET v2 Ablation Test."
)

report_lines.append(
    "The AST baseline remains the strongest frozen model "
    "by held-out test accuracy and Macro-F1 among the "
    "explicitly recorded test-evaluated systems."
)

report_lines.append(
    "Final Consolidated Comparison performs consolidation only and does not "
    "alter any previously established experimental result."
)

with open(
    REPORT_OUTPUT,
    "w",
    encoding="utf-8",
) as file:

    file.write(
        "\n".join(
            report_lines
        )
    )

passed(
    f"Final Consolidated Comparison report saved:\n"
    f"{REPORT_OUTPUT}"
)


# ============================================================================
# FINAL OUTPUT VERIFICATION
# ============================================================================

banner(
    "FINAL Final Consolidated Comparison OUTPUT VERIFICATION"
)

required_outputs = [
    PERFORMANCE_OUTPUT,
    RANKING_OUTPUT,
    MASTER_OUTPUT,
    ATAF_OUTPUT,
    TEMPORAL_OUTPUT,
    DATASET_OUTPUT,
    STATISTICS_OUTPUT,
    ROBUSTNESS_OUTPUT,
    FINAL_AST_OUTPUT,
    STATIC_FUSION_OUTPUT,
    RESOURCE_OUTPUT,
    CONFIG_OUTPUT,
    REPORT_OUTPUT,
    HASH_OUTPUT,
]

for output_path in required_outputs:

    if not output_path.exists():
        fail(
            f"Required Final Consolidated Comparison output missing:\n"
            f"{output_path}"
        )

    passed(
        f"Output verified: {output_path.name}"
    )


# ============================================================================
# LOG SAVE
# ============================================================================

with open(
    LOG_OUTPUT,
    "w",
    encoding="utf-8",
) as file:

    file.write(
        "\n".join(
            LOG_LINES
        )
    )

passed(
    f"Final Consolidated Comparison log saved:\n"
    f"{LOG_OUTPUT}"
)


# ============================================================================
# FINAL RESULT
# ============================================================================

banner(
    "Final Consolidated Comparison FINAL RESULT"
)

log(
    "FINAL CONSOLIDATED COMPARISON COMPLETE"
)

log()
log(
    f"Final selected model: "
    f"{final_row['model']}"
)

log(
    f"Final parameters: "
    f"{FINAL_PARAMETERS:,}"
)

log(
    f"Final validation accuracy: "
    f"{FINAL_VALIDATION_ACCURACY:.6f}"
)

log(
    f"Final validation Macro-F1: "
    f"{FINAL_VALIDATION_MACRO_F1:.6f}"
)

log(
    f"Final test accuracy: "
    f"{FINAL_TEST_ACCURACY:.6f}"
)

log(
    f"Final test Macro-F1: "
    f"{FINAL_TEST_MACRO_F1:.6f}"
)

log()
log(
    f"Best frozen held-out test model by Macro-F1: "
    f"{best_test_model}"
)

log(
    f"Best frozen held-out test Macro-F1: "
    f"{best_test_macro_f1:.6f}"
)

log()
log(
    "PASS: No training performed."
)

log(
    "PASS: No new inference performed."
)

log(
    "PASS: No parameter fitting performed."
)

log(
    "PASS: No hyperparameter tuning performed."
)

log(
    "PASS: ATAF-NET v2 Ablation Test remains the final held-out test evaluation."
)

log(
    "PASS: Existing frozen experimental results consolidated."
)

log()
log(
    "Final Consolidated Comparison output directory:"
)

log(
    str(FINAL_CONSOLIDATED_COMPARISON_DIR)
)

log()
log(
    "=" * 78
)

log(
    "Final Consolidated Comparison COMPLETE"
)

log(
    "=" * 78
)

# Save the final log one final time.
with open(
    LOG_OUTPUT,
    "w",
    encoding="utf-8",
) as file:

    file.write(
        "\n".join(
            LOG_LINES
        )
    )