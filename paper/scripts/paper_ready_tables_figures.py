"""
EcoSense-AI v2 - Paper-Ready Tables and Figures
PAPER-READY TABLES AND FIGURES

Purpose:
    Generate publication-ready tables, figures, captions, and notes
    from the frozen results already established in Steps 46, 48, 49, 50.

IMPORTANT:
    - No training is performed.
    - No new inference is performed.
    - No parameter fitting is performed.
    - No hyperparameter tuning is performed.
    - No test-set-based model selection is performed.
    - Existing frozen artifacts are reused only.
    - ATAF-NET v2 Ablation Test remains the final held-out test evaluation.
    - Final Consolidated Comparison remains the consolidated comparison source.

Primary inputs:
    ATAF-NET v2 Ablation Test:
        Final ATAF-NET test predictions
        Final confusion matrix
        Final classification report
        Final test summary

    Robustness and Error Analysis:
        Robustness/error-analysis tables
        Temporal attention analysis
        Modality gate analysis
        Error concentration

    Efficiency and Resource Analysis:
        Resource and efficiency analysis

    Final Consolidated Comparison:
        Consolidated model comparison
        Publication-ready master comparison
        ATAF-NET version comparison
        Statistical significance summary
        Resource summary

Outputs:
    Publication-ready CSV tables
    Publication-ready PNG figures
    Publication-ready SVG figures
    Figure captions
    Table notes
    Paper-Ready Tables and Figures configuration
    Source artifact hashes
    Paper-Ready Tables and Figures report
    Paper-Ready Tables and Figures execution log
"""

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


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

ATAF_NET_V2_ABLATION_TEST_DIR = (
    ANALYSIS_ROOT
    / "ataf_net_v2_ablation_test"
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

PAPER_READY_TABLES_FIGURES_DIR = (
    ANALYSIS_ROOT
    / "paper_ready_tables_figures"
)

TABLE_DIR = (
    PAPER_READY_TABLES_FIGURES_DIR
    / "tables"
)

FIGURE_DIR = (
    PAPER_READY_TABLES_FIGURES_DIR
    / "figures"
)

CAPTION_DIR = (
    PAPER_READY_TABLES_FIGURES_DIR
    / "captions"
)

CONFIG_DIR = (
    PAPER_READY_TABLES_FIGURES_DIR
    / "config"
)

REPORT_DIR = (
    PAPER_READY_TABLES_FIGURES_DIR
    / "reports"
)

LOG_DIR = (
    PAPER_READY_TABLES_FIGURES_DIR
    / "logs"
)


for directory in [
    PAPER_READY_TABLES_FIGURES_DIR,
    TABLE_DIR,
    FIGURE_DIR,
    CAPTION_DIR,
    CONFIG_DIR,
    REPORT_DIR,
    LOG_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )


# ============================================================================
# FIXED EXPERIMENTAL CONSTANTS
# ============================================================================

EXPECTED_TOTAL = 1495
EXPECTED_TRAIN = 988
EXPECTED_VALIDATION = 247
EXPECTED_TEST = 260
EXPECTED_CLASSES = 13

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
# FROZEN KEY RESULTS
# ============================================================================

FINAL_TEST_ACCURACY = 0.938462
FINAL_TEST_MACRO_F1 = 0.938291

AST_TEST_ACCURACY = 0.953846
AST_TEST_MACRO_F1 = 0.953862

STATIC_TEST_ACCURACY = 0.946154
STATIC_TEST_MACRO_F1 = 0.946051

YAMNET_TEST_ACCURACY = 0.884615
YAMNET_TEST_MACRO_F1 = 0.885075

ATAF_V1_TEST_ACCURACY = 0.938462
ATAF_V1_TEST_MACRO_F1 = 0.938406

FINAL_PARAMETERS = 879758
ATAF_NET_V2_TRAINING_PARAMETERS = 946830

FINAL_VALIDATION_ACCURACY = 0.959514
FINAL_VALIDATION_MACRO_F1 = 0.959157

ATAF_NET_V2_TRAINING_VALIDATION_ACCURACY = 0.955466
ATAF_NET_V2_TRAINING_VALIDATION_MACRO_F1 = 0.955532

ATAF_NET_V1_TRAINING_VALIDATION_MACRO_F1 = 0.959003

ATAF_NET_V2_TRAINING_PARAMETER_REDUCTION = 67072
ATAF_NET_V2_TRAINING_PARAMETER_REDUCTION_PERCENT = 7.623915


# ============================================================================
# LOGGING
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


def passed(message):
    log(
        f"PASS: {message}"
    )


def warning(message):
    log(
        f"WARNING: {message}"
    )


def fail(message):
    log(
        f"FAIL: {message}"
    )
    raise RuntimeError(message)


def sha256_file(path):
    digest = hashlib.sha256()

    with open(
        path,
        "rb",
    ) as file:

        while True:

            block = file.read(
                1024 * 1024
            )

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


# ============================================================================
# FILE DISCOVERY
# ============================================================================

def find_exact_file(
    directory,
    filename,
):
    """
    Locate an exact filename recursively.

    This allows the script to work whether the previous step stored
    a required artifact at its root or under results/tables/config.
    """

    if not directory.exists():
        return None

    matches = sorted(
        directory.rglob(filename)
    )

    if len(matches) == 0:
        return None

    if len(matches) > 1:

        warning(
            f"Multiple copies of {filename} found."
        )

        for match in matches:
            warning(
                f"Candidate: {match}"
            )

    return matches[0]


def require_file(
    directory,
    filename,
    description,
):
    path = find_exact_file(
        directory,
        filename,
    )

    if path is None:
        fail(
            f"Required {description} was not found:\n"
            f"{directory / filename}"
        )

    passed(
        f"{description}: {path.name}"
    )

    return path


# ============================================================================
# DATAFRAME HELPERS
# ============================================================================

def first_existing_column(
    dataframe,
    candidates,
):
    for column in candidates:

        if column in dataframe.columns:
            return column

    return None


def require_column(
    dataframe,
    candidates,
    description,
):
    column = first_existing_column(
        dataframe,
        candidates,
    )

    if column is None:
        fail(
            f"Could not find {description}. "
            f"Tried: {candidates}. "
            f"Available columns: "
            f"{list(dataframe.columns)}"
        )

    return column


def make_numeric(
    series,
):
    return pd.to_numeric(
        series,
        errors="coerce",
    )


def save_figure(
    figure,
    stem,
):
    png_path = (
        FIGURE_DIR
        / f"{stem}.png"
    )

    svg_path = (
        FIGURE_DIR
        / f"{stem}.svg"
    )

    figure.savefig(
        png_path,
        dpi=600,
        bbox_inches="tight",
    )

    figure.savefig(
        svg_path,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )

    passed(
        f"Figure saved: {png_path.name}"
    )

    passed(
        f"Figure saved: {svg_path.name}"
    )

    return png_path, svg_path


# ============================================================================
# START
# ============================================================================

banner(
    "EcoSense-AI v2 - Paper-Ready Tables and Figures"
)

log(
    "PAPER-READY TABLES AND FIGURES"
)

log()
log(
    "No training, tuning, parameter fitting, or new inference is performed."
)

log(
    "Only frozen results from completed experimental steps are reused."
)


# ============================================================================
# DIRECTORY VERIFICATION
# ============================================================================

banner(
    "DIRECTORY VERIFICATION"
)

for name, directory in [
    ("Project root", PROJECT_ROOT),
    ("Analysis root", ANALYSIS_ROOT),
    ("ATAF-NET v2 Ablation Test", ATAF_NET_V2_ABLATION_TEST_DIR),
    ("Robustness and Error Analysis", ROBUSTNESS_ERROR_ANALYSIS_DIR),
    ("Efficiency and Resource Analysis", EFFICIENCY_RESOURCE_ANALYSIS_DIR),
    ("Final Consolidated Comparison", FINAL_CONSOLIDATED_COMPARISON_DIR),
]:

    if not directory.exists():

        fail(
            f"{name} directory does not exist:\n"
            f"{directory}"
        )

    passed(
        f"{name} directory exists."
    )


# ============================================================================
# INPUT ARTIFACT VERIFICATION
# ============================================================================

banner(
    "FROZEN SOURCE ARTIFACT VERIFICATION"
)

ATAF_NET_V2_ABLATION_TEST_PREDICTIONS = require_file(
    ATAF_NET_V2_ABLATION_TEST_DIR,
    "ataf_net_v2_ablation_test_ataf_net_test_predictions.csv",
    "ATAF-NET v2 Ablation Test frozen test predictions",
)

ATAF_NET_V2_ABLATION_TEST_CONFUSION = require_file(
    ATAF_NET_V2_ABLATION_TEST_DIR,
    "ataf_net_confusion_matrix.csv",
    "ATAF-NET v2 Ablation Test confusion matrix",
)

ATAF_NET_V2_ABLATION_TEST_CLASSIFICATION = require_file(
    ATAF_NET_V2_ABLATION_TEST_DIR,
    "ataf_net_classification_report.csv",
    "ATAF-NET v2 Ablation Test classification report",
)

ATAF_NET_V2_ABLATION_TEST_SUMMARY = require_file(
    ATAF_NET_V2_ABLATION_TEST_DIR,
    "ataf_net_test_summary.csv",
    "ATAF-NET v2 Ablation Test test summary",
)

ROBUSTNESS_ERROR_ANALYSIS_CLASSWISE = require_file(
    ROBUSTNESS_ERROR_ANALYSIS_DIR,
    "classwise_robustness_performance.csv",
    "Robustness and Error Analysis class-wise robustness table",
)

ROBUSTNESS_ERROR_ANALYSIS_ERRORS = require_file(
    ROBUSTNESS_ERROR_ANALYSIS_DIR,
    "error_concentration.csv",
    "Robustness and Error Analysis error concentration table",
)

ROBUSTNESS_ERROR_ANALYSIS_TRANSITIONS = require_file(
    ROBUSTNESS_ERROR_ANALYSIS_DIR,
    "error_transition_pairs.csv",
    "Robustness and Error Analysis error transition table",
)

ROBUSTNESS_ERROR_ANALYSIS_CONFIDENCE = require_file(
    ROBUSTNESS_ERROR_ANALYSIS_DIR,
    "confidence_correctness_analysis.csv",
    "Robustness and Error Analysis confidence analysis",
)

ROBUSTNESS_ERROR_ANALYSIS_ATTENTION = require_file(
    ROBUSTNESS_ERROR_ANALYSIS_DIR,
    "attention_summary.csv",
    "Robustness and Error Analysis attention summary",
)

ROBUSTNESS_ERROR_ANALYSIS_GATES = require_file(
    ROBUSTNESS_ERROR_ANALYSIS_DIR,
    "modality_gate_summary.csv",
    "Robustness and Error Analysis modality-gate summary",
)

ROBUSTNESS_ERROR_ANALYSIS_CLASS_ATTENTION = require_file(
    ROBUSTNESS_ERROR_ANALYSIS_DIR,
    "classwise_attention_summary.csv",
    "Robustness and Error Analysis class-wise attention summary",
)

ROBUSTNESS_ERROR_ANALYSIS_CLASS_GATES = require_file(
    ROBUSTNESS_ERROR_ANALYSIS_DIR,
    "classwise_gate_summary.csv",
    "Robustness and Error Analysis class-wise gate summary",
)

EFFICIENCY_RESOURCE_ANALYSIS_RESOURCE = require_file(
    EFFICIENCY_RESOURCE_ANALYSIS_DIR,
    "efficiency_resource_analysis_resource_summary.csv",
    "Efficiency and Resource Analysis resource summary",
)

EFFICIENCY_RESOURCE_ANALYSIS_EFFICIENCY = require_file(
    EFFICIENCY_RESOURCE_ANALYSIS_DIR,
    "ataf_net_version_efficiency_comparison.csv",
    "Efficiency and Resource Analysis efficiency comparison",
)

FINAL_CONSOLIDATED_COMPARISON_MASTER = require_file(
    FINAL_CONSOLIDATED_COMPARISON_DIR,
    "publication_ready_master_comparison.csv",
    "Final Consolidated Comparison publication-ready master comparison",
)

FINAL_CONSOLIDATED_COMPARISON_PERFORMANCE = require_file(
    FINAL_CONSOLIDATED_COMPARISON_DIR,
    "consolidated_model_performance.csv",
    "Final Consolidated Comparison consolidated model performance",
)

FINAL_CONSOLIDATED_COMPARISON_ATAF = require_file(
    FINAL_CONSOLIDATED_COMPARISON_DIR,
    "ataf_net_version_comparison.csv",
    "Final Consolidated Comparison ATAF-NET version comparison",
)

FINAL_CONSOLIDATED_COMPARISON_TEMPORAL = require_file(
    FINAL_CONSOLIDATED_COMPARISON_DIR,
    "temporal_interaction_analysis.csv",
    "Final Consolidated Comparison temporal interaction analysis",
)

FINAL_CONSOLIDATED_COMPARISON_STATISTICS = require_file(
    FINAL_CONSOLIDATED_COMPARISON_DIR,
    "statistical_significance_summary.csv",
    "Final Consolidated Comparison statistical significance summary",
)

FINAL_CONSOLIDATED_COMPARISON_ROBUSTNESS = require_file(
    FINAL_CONSOLIDATED_COMPARISON_DIR,
    "robustness_summary.csv",
    "Final Consolidated Comparison robustness summary",
)


# ============================================================================
# LOAD SOURCE TABLES
# ============================================================================

banner(
    "LOADING FROZEN SOURCE TABLES"
)

predictions = pd.read_csv(
    ATAF_NET_V2_ABLATION_TEST_PREDICTIONS
)

confusion_matrix_df = pd.read_csv(
    ATAF_NET_V2_ABLATION_TEST_CONFUSION,
    index_col=0,
)

classification_df = pd.read_csv(
    ATAF_NET_V2_ABLATION_TEST_CLASSIFICATION,
    index_col=0,
)

ataf_net_v2_ablation_test_summary_df = pd.read_csv(
    ATAF_NET_V2_ABLATION_TEST_SUMMARY
)

classwise_df = pd.read_csv(
    ROBUSTNESS_ERROR_ANALYSIS_CLASSWISE
)

error_concentration_df = pd.read_csv(
    ROBUSTNESS_ERROR_ANALYSIS_ERRORS
)

error_transition_df = pd.read_csv(
    ROBUSTNESS_ERROR_ANALYSIS_TRANSITIONS
)

confidence_df = pd.read_csv(
    ROBUSTNESS_ERROR_ANALYSIS_CONFIDENCE
)

attention_df = pd.read_csv(
    ROBUSTNESS_ERROR_ANALYSIS_ATTENTION
)

gate_df = pd.read_csv(
    ROBUSTNESS_ERROR_ANALYSIS_GATES
)

class_attention_df = pd.read_csv(
    ROBUSTNESS_ERROR_ANALYSIS_CLASS_ATTENTION
)

class_gate_df = pd.read_csv(
    ROBUSTNESS_ERROR_ANALYSIS_CLASS_GATES
)

resource_df = pd.read_csv(
    EFFICIENCY_RESOURCE_ANALYSIS_RESOURCE
)

efficiency_df = pd.read_csv(
    EFFICIENCY_RESOURCE_ANALYSIS_EFFICIENCY
)

master_df = pd.read_csv(
    FINAL_CONSOLIDATED_COMPARISON_MASTER
)

performance_df = pd.read_csv(
    FINAL_CONSOLIDATED_COMPARISON_PERFORMANCE
)

ataf_df = pd.read_csv(
    FINAL_CONSOLIDATED_COMPARISON_ATAF
)

temporal_df = pd.read_csv(
    FINAL_CONSOLIDATED_COMPARISON_TEMPORAL
)

statistics_df = pd.read_csv(
    FINAL_CONSOLIDATED_COMPARISON_STATISTICS
)

robustness_df = pd.read_csv(
    FINAL_CONSOLIDATED_COMPARISON_ROBUSTNESS
)

passed(
    "All frozen source tables loaded."
)


# ============================================================================
# ATAF-NET v2 Ablation Test TEST INTEGRITY
# ============================================================================

banner(
    "ATAF-NET v2 Ablation Test TEST INTEGRITY VERIFICATION"
)

required_prediction_columns = [
    "recording_id",
    "split",
    "true_class",
    "predicted_class",
    "correct",
    "confidence",
]

missing = [
    column
    for column in required_prediction_columns
    if column not in predictions.columns
]

if missing:
    fail(
        "ATAF-NET v2 Ablation Test prediction file is missing columns: "
        f"{missing}"
    )

passed(
    "ATAF-NET v2 Ablation Test prediction schema verified."
)

if len(predictions) != EXPECTED_TEST:
    fail(
        "ATAF-NET v2 Ablation Test prediction count mismatch. "
        f"Expected {EXPECTED_TEST}; "
        f"found {len(predictions)}."
    )

passed(
    f"ATAF-NET v2 Ablation Test contains exactly {EXPECTED_TEST} predictions."
)

if (
    predictions["recording_id"]
    .astype(str)
    .nunique()
    != EXPECTED_TEST
):
    fail(
        "ATAF-NET v2 Ablation Test recording IDs are not unique."
    )

passed(
    "ATAF-NET v2 Ablation Test recording IDs are unique."
)

if (
    set(
        predictions["split"]
        .astype(str)
        .str.lower()
    )
    != {"test"}
):
    fail(
        "ATAF-NET v2 Ablation Test contains non-test split labels."
    )

passed(
    "ATAF-NET v2 Ablation Test contains only test predictions."
)


# ============================================================================
# PREPARE PAPER-READY MASTER TABLE
# ============================================================================

banner(
    "PREPARING TABLE 1 - OVERALL MODEL COMPARISON"
)

table1_columns = [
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
]

available_table1 = [
    column
    for column in table1_columns
    if column in master_df.columns
]

table1 = master_df[
    available_table1
].copy()

rename_map = {
    "model": "Model",
    "step": "Step",
    "representation": "Representation",
    "fusion": "Fusion strategy",
    "temporal_model": "Temporal modeling",
    "parameters": "Parameters",
    "validation_accuracy_percent": "Validation Accuracy (%)",
    "validation_macro_f1_percent": "Validation Macro-F1 (%)",
    "test_accuracy_percent": "Test Accuracy (%)",
    "test_macro_f1_percent": "Test Macro-F1 (%)",
    "test_evaluation_step": "Test evaluation step",
}

table1 = table1.rename(
    columns=rename_map
)

table1.to_csv(
    TABLE_DIR
    / "table01_overall_model_comparison.csv",
    index=False,
)

passed(
    "Table 1 saved."
)


# ============================================================================
# TABLE 2 - FINAL CLASS-WISE PERFORMANCE
# ============================================================================

banner(
    "PREPARING TABLE 2 - FINAL CLASS-WISE PERFORMANCE"
)

class_column = first_existing_column(
    classification_df,
    ["precision", "Precision"],
)

if class_column is None:
    class_precision_column = None
else:
    class_precision_column = class_column

recall_column = first_existing_column(
    classification_df,
    ["recall", "Recall"],
)

f1_column = first_existing_column(
    classification_df,
    ["f1-score", "f1_score", "F1", "f1"],
)

support_column = first_existing_column(
    classification_df,
    ["support", "Support"],
)

if f1_column is None:
    fail(
        "Could not locate F1-score column in "
        "ATAF-NET v2 Ablation Test classification report."
    )

final_classwise = classification_df.copy()

final_classwise.index = (
    final_classwise.index.astype(str)
)

final_classwise = (
    final_classwise
    .loc[
        [
            class_name
            for class_name in CLASS_NAMES
            if class_name in final_classwise.index
        ]
    ]
    .copy()
)

paper_classwise = pd.DataFrame(
    index=final_classwise.index
)

if class_precision_column is not None:
    paper_classwise[
        "Precision"
    ] = make_numeric(
        final_classwise[
            class_precision_column
        ]
    )

if recall_column is not None:
    paper_classwise[
        "Recall"
    ] = make_numeric(
        final_classwise[
            recall_column
        ]
    )

paper_classwise[
    "F1-score"
] = make_numeric(
    final_classwise[
        f1_column
    ]
)

if support_column is not None:
    paper_classwise[
        "Support"
    ] = make_numeric(
        final_classwise[
            support_column
        ]
    )

paper_classwise.index.name = "Class"

paper_classwise.to_csv(
    TABLE_DIR
    / "table02_final_classwise_performance.csv"
)

passed(
    "Table 2 saved."
)


# ============================================================================
# TABLE 3 - CONFUSION MATRIX
# ============================================================================

banner(
    "PREPARING TABLE 3 - FINAL CONFUSION MATRIX"
)

cm = confusion_matrix_df.copy()

cm.index.name = "True class"

cm.to_csv(
    TABLE_DIR
    / "table03_final_confusion_matrix.csv"
)

passed(
    "Table 3 saved."
)


# ============================================================================
# TABLE 4 - NORMALIZED CONFUSION MATRIX
# ============================================================================

banner(
    "PREPARING TABLE 4 - NORMALIZED CONFUSION MATRIX"
)

cm_numeric = cm.apply(
    pd.to_numeric,
    errors="coerce",
)

row_sums = (
    cm_numeric.sum(
        axis=1
    )
)

normalized_cm = (
    cm_numeric
    .div(
        row_sums.replace(
            0,
            np.nan,
        ),
        axis=0,
    )
    * 100.0
)

normalized_cm.index.name = (
    "True class"
)

normalized_cm.to_csv(
    TABLE_DIR
    / "table04_normalized_confusion_matrix_percent.csv"
)

passed(
    "Table 4 saved."
)


# ============================================================================
# TABLE 5 - ERROR ANALYSIS
# ============================================================================

banner(
    "PREPARING TABLE 5 - ERROR ANALYSIS"
)

table5 = error_concentration_df.copy()

table5.to_csv(
    TABLE_DIR
    / "table05_error_concentration.csv",
    index=False,
)

passed(
    "Table 5 saved."
)


# ============================================================================
# TABLE 6 - TOP ERROR TRANSITIONS
# ============================================================================

banner(
    "PREPARING TABLE 6 - TOP ERROR TRANSITIONS"
)

table6 = error_transition_df.copy()

table6.to_csv(
    TABLE_DIR
    / "table06_error_transition_pairs.csv",
    index=False,
)

passed(
    "Table 6 saved."
)


# ============================================================================
# TABLE 7 - TEMPORAL ATTENTION
# ============================================================================

banner(
    "PREPARING TABLE 7 - TEMPORAL ATTENTION"
)

table7 = attention_df.copy()

table7.to_csv(
    TABLE_DIR
    / "table07_temporal_attention_summary.csv",
    index=False,
)

passed(
    "Table 7 saved."
)


# ============================================================================
# TABLE 8 - MODALITY GATES
# ============================================================================

banner(
    "PREPARING TABLE 8 - MODALITY GATE ANALYSIS"
)

table8 = gate_df.copy()

table8.to_csv(
    TABLE_DIR
    / "table08_modality_gate_summary.csv",
    index=False,
)

passed(
    "Table 8 saved."
)


# ============================================================================
# TABLE 9 - EFFICIENCY
# ============================================================================

banner(
    "PREPARING TABLE 9 - EFFICIENCY"
)

table9 = efficiency_df.copy()

table9.to_csv(
    TABLE_DIR
    / "table09_ataf_net_efficiency.csv",
    index=False,
)

passed(
    "Table 9 saved."
)


# ============================================================================
# TABLE 10 - STATISTICAL SIGNIFICANCE
# ============================================================================

banner(
    "PREPARING TABLE 10 - STATISTICAL SIGNIFICANCE"
)

table10 = statistics_df.copy()

table10.to_csv(
    TABLE_DIR
    / "table10_statistical_significance.csv",
    index=False,
)

passed(
    "Table 10 saved."
)


# ============================================================================
# TABLE 11 - RESOURCE SUMMARY
# ============================================================================

banner(
    "PREPARING TABLE 11 - RESOURCE REQUIREMENTS"
)

table11 = resource_df.copy()

table11.to_csv(
    TABLE_DIR
    / "table11_resource_summary.csv",
    index=False,
)

passed(
    "Table 11 saved."
)


# ============================================================================
# TABLE 12 - DATASET / EXPERIMENTAL PROTOCOL
# ============================================================================

banner(
    "PREPARING TABLE 12 - EXPERIMENTAL PROTOCOL"
)

protocol_table = pd.DataFrame(
    [
        {
            "Item": "Datasets",
            "Value": "FSC22 + ESC-50",
        },
        {
            "Item": "UrbanSound8K",
            "Value": "Not used",
        },
        {
            "Item": "Total recordings",
            "Value": EXPECTED_TOTAL,
        },
        {
            "Item": "Training recordings",
            "Value": EXPECTED_TRAIN,
        },
        {
            "Item": "Validation recordings",
            "Value": EXPECTED_VALIDATION,
        },
        {
            "Item": "Test recordings",
            "Value": EXPECTED_TEST,
        },
        {
            "Item": "Number of classes",
            "Value": EXPECTED_CLASSES,
        },
        {
            "Item": "YAMNet representation",
            "Value": "1024-D",
        },
        {
            "Item": "AST representation",
            "Value": "768-D",
        },
        {
            "Item": "Acoustic descriptors",
            "Value": "52-D",
        },
        {
            "Item": "Temporal length",
            "Value": "10 steps",
        },
        {
            "Item": "Final held-out evaluation",
            "Value": "ATAF-NET v2 Ablation Test",
        },
        {
            "Item": "New inference in Paper-Ready Tables and Figures",
            "Value": "No",
        },
        {
            "Item": "Training in Paper-Ready Tables and Figures",
            "Value": "No",
        },
    ]
)

protocol_table.to_csv(
    TABLE_DIR
    / "table12_experimental_protocol.csv",
    index=False,
)

passed(
    "Table 12 saved."
)


# ============================================================================
# FIGURE 1 - OVERALL TEST PERFORMANCE
# ============================================================================

banner(
    "FIGURE 1 - OVERALL HELD-OUT TEST PERFORMANCE"
)

test_models = pd.DataFrame(
    [
        {
            "Model": "YAMNet",
            "Accuracy": YAMNET_TEST_ACCURACY * 100,
            "Macro-F1": YAMNET_TEST_MACRO_F1 * 100,
        },
        {
            "Model": "AST",
            "Accuracy": AST_TEST_ACCURACY * 100,
            "Macro-F1": AST_TEST_MACRO_F1 * 100,
        },
        {
            "Model": "YAMNet + AST",
            "Accuracy": STATIC_TEST_ACCURACY * 100,
            "Macro-F1": STATIC_TEST_MACRO_F1 * 100,
        },
        {
            "Model": "ATAF-NET v1",
            "Accuracy": ATAF_V1_TEST_ACCURACY * 100,
            "Macro-F1": ATAF_V1_TEST_MACRO_F1 * 100,
        },
        {
            "Model": "ATAF-NET final",
            "Accuracy": FINAL_TEST_ACCURACY * 100,
            "Macro-F1": FINAL_TEST_MACRO_F1 * 100,
        },
    ]
)

x = np.arange(
    len(test_models)
)

width = 0.36

fig, ax = plt.subplots(
    figsize=(10, 6)
)

ax.bar(
    x - width / 2,
    test_models["Accuracy"],
    width,
    label="Accuracy",
)

ax.bar(
    x + width / 2,
    test_models["Macro-F1"],
    width,
    label="Macro-F1",
)

ax.set_ylabel(
    "Performance (%)"
)

ax.set_xlabel(
    "Model"
)

ax.set_title(
    "Held-Out Test Performance"
)

ax.set_xticks(
    x
)

ax.set_xticklabels(
    test_models["Model"],
    rotation=20,
    ha="right",
)

ax.set_ylim(
    80,
    100,
)

ax.legend()

fig.tight_layout()

save_figure(
    fig,
    "fig01_overall_test_performance",
)


# ============================================================================
# FIGURE 2 - VALIDATION VS TEST FOR FINAL ATAF-NET
# ============================================================================

banner(
    "FIGURE 2 - FINAL ATAF-NET VALIDATION VS TEST"
)

metrics = [
    "Accuracy",
    "Macro-F1",
]

validation_values = [
    FINAL_VALIDATION_ACCURACY * 100,
    FINAL_VALIDATION_MACRO_F1 * 100,
]

test_values = [
    FINAL_TEST_ACCURACY * 100,
    FINAL_TEST_MACRO_F1 * 100,
]

x = np.arange(
    len(metrics)
)

fig, ax = plt.subplots(
    figsize=(7, 5)
)

ax.bar(
    x - width / 2,
    validation_values,
    width,
    label="Validation",
)

ax.bar(
    x + width / 2,
    test_values,
    width,
    label="Held-out test",
)

ax.set_ylabel(
    "Performance (%)"
)

ax.set_xticks(
    x
)

ax.set_xticklabels(
    metrics
)

ax.set_ylim(
    85,
    100,
)

ax.set_title(
    "Final ATAF-NET Validation and Held-Out Test Performance"
)

ax.legend()

fig.tight_layout()

save_figure(
    fig,
    "fig02_final_validation_vs_test",
)


# ============================================================================
# FIGURE 3 - CLASS-WISE F1
# ============================================================================

banner(
    "FIGURE 3 - FINAL CLASS-WISE F1"
)

classwise_f1 = paper_classwise[
    "F1-score"
].astype(float)

fig, ax = plt.subplots(
    figsize=(10, 6)
)

ax.bar(
    np.arange(
        len(classwise_f1)
    ),
    classwise_f1 * 100,
)

ax.set_ylabel(
    "F1-score (%)"
)

ax.set_xlabel(
    "Environmental sound class"
)

ax.set_title(
    "Final ATAF-NET Class-wise F1-score"
)

ax.set_xticks(
    np.arange(
        len(classwise_f1)
    )
)

ax.set_xticklabels(
    classwise_f1.index,
    rotation=45,
    ha="right",
)

ax.set_ylim(
    80,
    100,
)

fig.tight_layout()

save_figure(
    fig,
    "fig03_final_classwise_f1",
)


# ============================================================================
# FIGURE 4 - CONFUSION MATRIX
# ============================================================================

banner(
    "FIGURE 4 - FINAL CONFUSION MATRIX"
)

cm_values = cm_numeric.values

fig, ax = plt.subplots(
    figsize=(9, 8)
)

image = ax.imshow(
    cm_values,
    aspect="auto",
)

ax.set_title(
    "Final ATAF-NET Confusion Matrix"
)

ax.set_xlabel(
    "Predicted class"
)

ax.set_ylabel(
    "True class"
)

ax.set_xticks(
    np.arange(
        len(CLASS_NAMES)
    )
)

ax.set_yticks(
    np.arange(
        len(CLASS_NAMES)
    )
)

ax.set_xticklabels(
    CLASS_NAMES,
    rotation=45,
    ha="right",
)

ax.set_yticklabels(
    CLASS_NAMES
)

for row in range(
    cm_values.shape[0]
):

    for column in range(
        cm_values.shape[1]
    ):

        value = cm_values[
            row,
            column
        ]

        ax.text(
            column,
            row,
            f"{int(round(value))}",
            ha="center",
            va="center",
            fontsize=8,
        )

fig.colorbar(
    image,
    ax=ax,
)

fig.tight_layout()

save_figure(
    fig,
    "fig04_final_confusion_matrix",
)


# ============================================================================
# FIGURE 5 - NORMALIZED CONFUSION MATRIX
# ============================================================================

banner(
    "FIGURE 5 - NORMALIZED CONFUSION MATRIX"
)

normalized_values = normalized_cm.values

fig, ax = plt.subplots(
    figsize=(9, 8)
)

image = ax.imshow(
    normalized_values,
    vmin=0,
    vmax=100,
    aspect="auto",
)

ax.set_title(
    "Final ATAF-NET Normalized Confusion Matrix"
)

ax.set_xlabel(
    "Predicted class"
)

ax.set_ylabel(
    "True class"
)

ax.set_xticks(
    np.arange(
        len(CLASS_NAMES)
    )
)

ax.set_yticks(
    np.arange(
        len(CLASS_NAMES)
    )
)

ax.set_xticklabels(
    CLASS_NAMES,
    rotation=45,
    ha="right",
)

ax.set_yticklabels(
    CLASS_NAMES
)

for row in range(
    normalized_values.shape[0]
):

    for column in range(
        normalized_values.shape[1]
    ):

        value = normalized_values[
            row,
            column
        ]

        if np.isfinite(value):

            ax.text(
                column,
                row,
                f"{value:.1f}",
                ha="center",
                va="center",
                fontsize=7,
            )

ax.figure.colorbar(
    image,
    ax=ax,
    label="Percentage (%)",
)

fig.tight_layout()

save_figure(
    fig,
    "fig05_normalized_confusion_matrix",
)


# ============================================================================
# FIGURE 6 - ERROR CONCENTRATION
# ============================================================================

banner(
    "FIGURE 6 - ERROR CONCENTRATION"
)

error_class_col = first_existing_column(
    error_concentration_df,
    [
        "class",
        "Class",
        "true_class",
        "true Class",
    ],
)

error_count_col = first_existing_column(
    error_concentration_df,
    [
        "error_count",
        "errors",
        "count",
        "incorrect_count",
    ],
)

if (
    error_class_col is not None
    and error_count_col is not None
):

    error_plot_df = (
        error_concentration_df[
            [
                error_class_col,
                error_count_col,
            ]
        ]
        .copy()
    )

    error_plot_df[
        error_count_col
    ] = make_numeric(
        error_plot_df[
            error_count_col
        ]
    )

    error_plot_df = (
        error_plot_df
        .sort_values(
            error_count_col,
            ascending=False,
        )
        .head(13)
    )

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.bar(
        np.arange(
            len(error_plot_df)
        ),
        error_plot_df[
            error_count_col
        ],
    )

    ax.set_ylabel(
        "Number of errors"
    )

    ax.set_xlabel(
        "Class"
    )

    ax.set_title(
        "Final ATAF-NET Error Concentration by Class"
    )

    ax.set_xticks(
        np.arange(
            len(error_plot_df)
        )
    )

    ax.set_xticklabels(
        error_plot_df[
            error_class_col
        ],
        rotation=45,
        ha="right",
    )

    fig.tight_layout()

    save_figure(
        fig,
        "fig06_error_concentration",
    )

else:

    warning(
        "Could not identify error-class/count columns. "
        "Figure 6 was skipped."
    )


# ============================================================================
# FIGURE 7 - TEMPORAL ATTENTION
# ============================================================================

banner(
    "FIGURE 7 - TEMPORAL ATTENTION DISTRIBUTION"
)

required_attention_columns = [
    "time_step",
    "attention_column",
    "mean_all",
    "mean_correct",
    "mean_incorrect",
]

missing_attention_columns = [
    column
    for column in required_attention_columns
    if column not in attention_df.columns
]

if missing_attention_columns:

    fail(
        "Robustness and Error Analysis attention summary is missing required columns: "
        f"{missing_attention_columns}"
    )

attention_plot_df = attention_df.copy()

attention_plot_df[
    "time_step"
] = pd.to_numeric(
    attention_plot_df[
        "time_step"
    ],
    errors="coerce",
)

for column in [
    "mean_all",
    "mean_correct",
    "mean_incorrect",
]:

    attention_plot_df[
        column
    ] = pd.to_numeric(
        attention_plot_df[
            column
        ],
        errors="coerce",
    )

attention_plot_df = (
    attention_plot_df
    .sort_values(
        "time_step"
    )
    .reset_index(
        drop=True
    )
)

if len(attention_plot_df) != 10:

    fail(
        "Expected exactly 10 temporal attention steps. "
        f"Found {len(attention_plot_df)}."
    )

if not np.all(
    np.isfinite(
        attention_plot_df[
            "mean_all"
        ]
    )
):

    fail(
        "Temporal attention mean_all contains non-finite values."
    )

attention_sum = (
    attention_plot_df[
        "mean_all"
    ].sum()
)

if not np.isclose(
    attention_sum,
    1.0,
    atol=1e-4,
):

    warning(
        f"Mean attention weights sum to "
        f"{attention_sum:.6f}, not exactly 1.0."
    )

else:

    passed(
        "Mean temporal attention weights sum to 1."
    )

attention_plot_data = attention_plot_df[
    [
        "time_step",
        "mean_all",
        "mean_correct",
        "mean_incorrect",
    ]
].copy()

attention_plot_data.to_csv(
    TABLE_DIR
    / "table07_temporal_attention_plot_data.csv",
    index=False,
)

passed(
    "Temporal attention plot data saved."
)

fig, ax = plt.subplots(
    figsize=(9, 6)
)

time_steps = attention_plot_df[
    "time_step"
].astype(int).to_numpy()

ax.plot(
    time_steps,
    attention_plot_df[
        "mean_all"
    ],
    marker="o",
    label="All",
)

ax.plot(
    time_steps,
    attention_plot_df[
        "mean_correct"
    ],
    marker="o",
    label="Correct",
)

if np.isfinite(
    attention_plot_df[
        "mean_incorrect"
    ]
).any():

    ax.plot(
        time_steps,
        attention_plot_df[
            "mean_incorrect"
        ],
        marker="o",
        label="Incorrect",
    )

ax.set_xlabel(
    "Temporal step"
)

ax.set_ylabel(
    "Mean attention weight"
)

ax.set_title(
    "ATAF-NET Temporal Attention Distribution"
)

ax.set_xticks(
    np.arange(
        1,
        11,
    )
)

ax.set_ylim(
    bottom=0,
)

ax.legend()

fig.tight_layout()

save_figure(
    fig,
    "fig07_temporal_attention_distribution",
)

# ============================================================================
# FIGURE 8 - MODALITY GATES
# ============================================================================

banner(
    "FIGURE 8 - MODALITY GATE BEHAVIOR"
)

required_gate_columns = [
    "group",
    "count",
    "mean_yamnet_gate",
    "mean_ast_gate",
]

missing_gate_columns = [
    column
    for column in required_gate_columns
    if column not in gate_df.columns
]

if missing_gate_columns:

    fail(
        "Robustness and Error Analysis modality-gate summary is missing required columns: "
        f"{missing_gate_columns}"
    )

gate_plot_df = gate_df.copy()

gate_plot_df[
    "group"
] = (
    gate_plot_df[
        "group"
    ]
    .astype(str)
    .str.strip()
    .str.lower()
)

gate_plot_df[
    "mean_yamnet_gate"
] = pd.to_numeric(
    gate_plot_df[
        "mean_yamnet_gate"
    ],
    errors="coerce",
)

gate_plot_df[
    "mean_ast_gate"
] = pd.to_numeric(
    gate_plot_df[
        "mean_ast_gate"
    ],
    errors="coerce",
)

expected_groups = [
    "all",
    "correct",
    "incorrect",
]

missing_groups = [
    group
    for group in expected_groups
    if group not in set(
        gate_plot_df["group"]
    )
]

if missing_groups:

    fail(
        "Robustness and Error Analysis modality-gate summary is missing groups: "
        f"{missing_groups}"
    )

gate_plot_df = (
    gate_plot_df
    .set_index(
        "group"
    )
    .loc[
        expected_groups
    ]
    .reset_index()
)

if not np.all(
    np.isfinite(
        gate_plot_df[
            "mean_yamnet_gate"
        ]
    )
):

    fail(
        "YAMNet gate values contain non-finite values."
    )

if not np.all(
    np.isfinite(
        gate_plot_df[
            "mean_ast_gate"
        ]
    )
):

    fail(
        "AST gate values contain non-finite values."
    )

# The paper-level overall modality-gate values must come
# from the "all" row, not the average of all/correct/incorrect rows.

all_gate_row = gate_plot_df[
    gate_plot_df["group"] == "all"
].iloc[0]

mean_yamnet_gate_all = float(
    all_gate_row[
        "mean_yamnet_gate"
    ]
)

mean_ast_gate_all = float(
    all_gate_row[
        "mean_ast_gate"
    ]
)

passed(
    f"Overall YAMNet gate = "
    f"{mean_yamnet_gate_all:.6f}"
)

passed(
    f"Overall AST gate = "
    f"{mean_ast_gate_all:.6f}"
)

gate_plot_df.to_csv(
    TABLE_DIR
    / "table08_modality_gate_plot_data.csv",
    index=False,
)

passed(
    "Modality-gate plot data saved."
)

fig, ax = plt.subplots(
    figsize=(8, 6)
)

groups_display = [
    "All",
    "Correct",
    "Incorrect",
]

x = np.arange(
    len(groups_display)
)

width = 0.35

ax.bar(
    x - width / 2,
    gate_plot_df[
        "mean_yamnet_gate"
    ],
    width,
    label="YAMNet gate",
)

ax.bar(
    x + width / 2,
    gate_plot_df[
        "mean_ast_gate"
    ],
    width,
    label="AST gate",
)

ax.set_xticks(
    x
)

ax.set_xticklabels(
    groups_display
)

ax.set_ylabel(
    "Mean gate value"
)

ax.set_xlabel(
    "Prediction group"
)

ax.set_title(
    "ATAF-NET Modality Gate Behavior"
)

ax.set_ylim(
    0,
    1,
)

ax.legend()

fig.tight_layout()

save_figure(
    fig,
    "fig08_modality_gate_behavior",
)
# ============================================================================
# FIGURE 9 - PARAMETERS / MODEL EFFICIENCY
# ============================================================================

banner(
    "FIGURE 9 - ATAF-NET PARAMETER EFFICIENCY"
)

parameter_rows = pd.DataFrame(
    [
        {
            "Model": "ATAF-NET v1",
            "Parameters": 879758,
            "Validation Macro-F1": 0.959003 * 100,
        },
        {
            "Model": "ATAF-NET v2 temporal",
            "Parameters": 946830,
            "Validation Macro-F1": 0.955532 * 100,
        },
        {
            "Model": "ATAF-NET v2 final",
            "Parameters": 879758,
            "Validation Macro-F1": 0.959157 * 100,
        },
    ]
)

fig, ax1 = plt.subplots(
    figsize=(8, 5)
)

x = np.arange(
    len(parameter_rows)
)

ax1.bar(
    x,
    parameter_rows[
        "Parameters"
    ],
)

ax1.set_ylabel(
    "Parameter count"
)

ax1.set_xticks(
    x
)

ax1.set_xticklabels(
    parameter_rows["Model"],
    rotation=15,
    ha="right",
)

ax1.set_title(
    "ATAF-NET Parameter Efficiency"
)

ax2 = ax1.twinx()

ax2.plot(
    x,
    parameter_rows[
        "Validation Macro-F1"
    ],
    marker="o",
)

ax2.set_ylabel(
    "Validation Macro-F1 (%)"
)

fig.tight_layout()

save_figure(
    fig,
    "fig09_ataf_net_parameter_efficiency",
)


# ============================================================================
# FIGURE 10 - TEST PERFORMANCE AND PARAMETER COUNT
# ============================================================================

banner(
    "FIGURE 10 - PERFORMANCE / PARAMETER TRADE-OFF"
)

tradeoff_df = pd.DataFrame(
    [
        {
            "Model": "YAMNet",
            "Parameters": np.nan,
            "Test Macro-F1": YAMNET_TEST_MACRO_F1 * 100,
        },
        {
            "Model": "AST",
            "Parameters": np.nan,
            "Test Macro-F1": AST_TEST_MACRO_F1 * 100,
        },
        {
            "Model": "YAMNet + AST",
            "Parameters": np.nan,
            "Test Macro-F1": STATIC_TEST_MACRO_F1 * 100,
        },
        {
            "Model": "ATAF-NET v1",
            "Parameters": FINAL_PARAMETERS,
            "Test Macro-F1": ATAF_V1_TEST_MACRO_F1 * 100,
        },
        {
            "Model": "ATAF-NET final",
            "Parameters": FINAL_PARAMETERS,
            "Test Macro-F1": FINAL_TEST_MACRO_F1 * 100,
        },
    ]
)

plot_tradeoff = tradeoff_df.dropna(
    subset=["Parameters"]
)

fig, ax = plt.subplots(
    figsize=(8, 6)
)

ax.scatter(
    plot_tradeoff[
        "Parameters"
    ],
    plot_tradeoff[
        "Test Macro-F1"
    ],
)

for _, row in plot_tradeoff.iterrows():

    ax.annotate(
        row["Model"],
        (
            row["Parameters"],
            row["Test Macro-F1"],
        ),
        xytext=(
            5,
            5,
        ),
        textcoords="offset points",
    )

ax.set_xlabel(
    "Parameter count"
)

ax.set_ylabel(
    "Test Macro-F1 (%)"
)

ax.set_title(
    "ATAF-NET Parameter / Test Performance Trade-off"
)

fig.tight_layout()

save_figure(
    fig,
    "fig10_parameter_performance_tradeoff",
)


# ============================================================================
# FIGURE 11 - TEST PERFORMANCE RANKING
# ============================================================================

banner(
    "FIGURE 11 - TEST PERFORMANCE RANKING"
)

ranking_df = pd.DataFrame(
    [
        {
            "Model": "AST baseline",
            "Macro-F1": AST_TEST_MACRO_F1 * 100,
        },
        {
            "Model": "YAMNet + AST static fusion",
            "Macro-F1": STATIC_TEST_MACRO_F1 * 100,
        },
        {
            "Model": "ATAF-NET v1",
            "Macro-F1": ATAF_V1_TEST_MACRO_F1 * 100,
        },
        {
            "Model": "ATAF-NET final",
            "Macro-F1": FINAL_TEST_MACRO_F1 * 100,
        },
        {
            "Model": "YAMNet baseline",
            "Macro-F1": YAMNET_TEST_MACRO_F1 * 100,
        },
    ]
).sort_values(
    "Macro-F1",
    ascending=True,
)

fig, ax = plt.subplots(
    figsize=(9, 6)
)

ax.barh(
    np.arange(
        len(ranking_df)
    ),
    ranking_df[
        "Macro-F1"
    ],
)

ax.set_xlabel(
    "Held-out test Macro-F1 (%)"
)

ax.set_yticks(
    np.arange(
        len(ranking_df)
    )
)

ax.set_yticklabels(
    ranking_df["Model"]
)

ax.set_xlim(
    85,
    97,
)

ax.set_title(
    "Frozen Held-Out Test Macro-F1 Ranking"
)

fig.tight_layout()

save_figure(
    fig,
    "fig11_test_macro_f1_ranking",
)


# ============================================================================
# FIGURE CAPTIONS
# ============================================================================

banner(
    "GENERATING FIGURE CAPTIONS"
)

captions = """
EcoSense-AI v2 - Paper-Ready Tables and Figures Figure Captions

Figure 1.
Held-out test performance comparison of the evaluated environmental sound
classification systems. Accuracy and Macro-F1 are reported on the fixed
260-recording test partition.

Figure 2.
Validation and held-out test performance of the final selected ATAF-NET
configuration. Model selection was completed before the final held-out
test evaluation.

Figure 3.
Class-wise F1-score of the final ATAF-NET configuration across the 13
environmental sound classes.

Figure 4.
Confusion matrix of the final ATAF-NET configuration on the fixed
260-recording held-out test partition. Rows represent true classes and
columns represent predicted classes.

Figure 5.
Row-normalized confusion matrix of the final ATAF-NET configuration.
Values represent the percentage distribution of predictions within each
true class.

Figure 6.
Distribution of final ATAF-NET classification errors across environmental
sound classes.

Figure 7.
Mean temporal attention weights across the aligned temporal sequence used
by the final ATAF-NET configuration.

Figure 8.
Mean modality gate behavior of the acoustic-guided adaptive fusion
mechanism in the final ATAF-NET configuration.

Figure 9.
Parameter efficiency comparison among ATAF-NET versions. The final
no-temporal-interaction configuration retains the lower parameter count
while achieving the strongest validation Macro-F1 among the compared
ATAF-NET configurations.

Figure 10.
Parameter-count versus held-out test Macro-F1 relationship for the
ATAF-NET configurations whose parameter counts were explicitly recorded.

Figure 11.
Ranking of the frozen systems by held-out test Macro-F1. The AST baseline
achieves the strongest recorded held-out test performance, while the final
ATAF-NET remains the selected proposed architecture from the preceding
validation/ablation protocol.
"""

with open(
    CAPTION_DIR
    / "figure_captions.txt",
    "w",
    encoding="utf-8",
) as file:

    file.write(
        captions.strip()
    )

passed(
    "Figure captions saved."
)


# ============================================================================
# TABLE NOTES
# ============================================================================

banner(
    "GENERATING TABLE NOTES"
)

table_notes = """
EcoSense-AI v2 - Paper-Ready Tables and Figures Table Notes

Table 1.
All values are consolidated from previously frozen experimental steps.
The 260-recording test partition was used only in the corresponding final
held-out evaluations.

Table 2.
Precision, recall, F1-score, and support are taken from the frozen ATAF-NET v2 Ablation Test
classification report for the final selected ATAF-NET configuration.

Table 3.
Raw confusion-matrix counts for the final selected ATAF-NET configuration.

Table 4.
Each row of the raw confusion matrix is normalized independently.
Values are percentages.

Table 5.
Error concentration is derived from the frozen Robustness and Error Analysis robustness and
error-analysis outputs.

Table 6.
Error-transition frequencies are taken from the frozen Robustness and Error Analysis error
analysis.

Table 7.
Temporal attention statistics are taken from the frozen Robustness and Error Analysis analysis.

Table 8.
Modality-gate statistics are taken from the frozen Robustness and Error Analysis analysis.

Table 9.
ATAF-NET efficiency values are taken from the frozen Efficiency and Resource Analysis analysis.

Table 10.
Statistical significance values are taken from the frozen Statistical Significance/Final Consolidated Comparison
analysis and do not represent new statistical testing in Paper-Ready Tables and Figures.

Table 11.
Resource values are taken from the frozen Efficiency and Resource Analysis resource analysis.

Table 12.
Experimental protocol summary for manuscript reproducibility.
"""

with open(
    CAPTION_DIR
    / "table_notes.txt",
    "w",
    encoding="utf-8",
) as file:

    file.write(
        table_notes.strip()
    )

passed(
    "Table notes saved."
)


# ============================================================================
# MANUSCRIPT RESULTS HIGHLIGHTS
# ============================================================================

banner(
    "GENERATING MANUSCRIPT RESULTS HIGHLIGHTS"
)

results_highlights = f"""
EcoSense-AI v2 - Paper-Ready Results Highlights

Dataset:
The study uses FSC22 and ESC-50 with a fixed 1,495-recording,
13-class common protocol. The final split contains 988 training,
247 validation, and 260 test recordings.

Baseline comparison:
The frozen YAMNet baseline achieved {YAMNET_TEST_ACCURACY * 100:.4f}%
accuracy and {YAMNET_TEST_MACRO_F1 * 100:.4f}% Macro-F1.

The frozen AST baseline achieved {AST_TEST_ACCURACY * 100:.4f}%
accuracy and {AST_TEST_MACRO_F1 * 100:.4f}% Macro-F1.

The frozen YAMNet + AST static-fusion system achieved
{STATIC_TEST_ACCURACY * 100:.4f}% accuracy and
{STATIC_TEST_MACRO_F1 * 100:.4f}% Macro-F1.

ATAF-NET:
ATAF-NET v1 achieved {ATAF_V1_TEST_ACCURACY * 100:.4f}% accuracy and
{ATAF_V1_TEST_MACRO_F1 * 100:.4f}% Macro-F1 on its frozen test evaluation.

The final selected ATAF-NET configuration achieved
{FINAL_VALIDATION_ACCURACY * 100:.4f}% validation accuracy and
{FINAL_VALIDATION_MACRO_F1 * 100:.4f}% validation Macro-F1.

Its final held-out test performance was
{FINAL_TEST_ACCURACY * 100:.4f}% accuracy and
{FINAL_TEST_MACRO_F1 * 100:.4f}% Macro-F1.

Temporal interaction:
The ATAF-NET v2 Training temporal-interaction model achieved
{ATAF_NET_V2_TRAINING_VALIDATION_ACCURACY * 100:.4f}% validation accuracy and
{ATAF_NET_V2_TRAINING_VALIDATION_MACRO_F1 * 100:.4f}% validation Macro-F1.

The final ATAF-NET v2 Ablation Training no-temporal-interaction model achieved
{FINAL_VALIDATION_ACCURACY * 100:.4f}% validation accuracy and
{FINAL_VALIDATION_MACRO_F1 * 100:.4f}% validation Macro-F1.

The final model uses {FINAL_PARAMETERS:,} parameters compared with
{ATAF_NET_V2_TRAINING_PARAMETERS:,} parameters for the ATAF-NET v2 Training temporal-interaction
version, corresponding to a reduction of
{ATAF_NET_V2_TRAINING_PARAMETER_REDUCTION:,} parameters.

Held-out test interpretation:
The AST baseline remains the strongest frozen test-performing system in
the consolidated comparison. The final ATAF-NET is therefore reported as
the selected proposed architecture, not as the highest-performing system
on the held-out test partition.

Statistical significance:
The frozen Statistical Significance comparison between ATAF-NET v1 and the final ATAF-NET
showed no statistically significant difference on the same 260 test
recordings.

Reproducibility:
Paper-Ready Tables and Figures performs no model training, parameter fitting, tuning, or new
inference. It only converts previously frozen outputs into manuscript-ready
tables and figures.
"""

with open(
    REPORT_DIR
    / "results_highlights.txt",
    "w",
    encoding="utf-8",
) as file:

    file.write(
        results_highlights.strip()
    )

passed(
    "Manuscript results highlights saved."
)


# ============================================================================
# SOURCE ARTIFACT HASHING
# ============================================================================

banner(
    "SOURCE ARTIFACT HASHING"
)

source_paths = [
    ATAF_NET_V2_ABLATION_TEST_PREDICTIONS,
    ATAF_NET_V2_ABLATION_TEST_CONFUSION,
    ATAF_NET_V2_ABLATION_TEST_CLASSIFICATION,
    ATAF_NET_V2_ABLATION_TEST_SUMMARY,
    ROBUSTNESS_ERROR_ANALYSIS_CLASSWISE,
    ROBUSTNESS_ERROR_ANALYSIS_ERRORS,
    ROBUSTNESS_ERROR_ANALYSIS_TRANSITIONS,
    ROBUSTNESS_ERROR_ANALYSIS_CONFIDENCE,
    ROBUSTNESS_ERROR_ANALYSIS_ATTENTION,
    ROBUSTNESS_ERROR_ANALYSIS_GATES,
    ROBUSTNESS_ERROR_ANALYSIS_CLASS_ATTENTION,
    ROBUSTNESS_ERROR_ANALYSIS_CLASS_GATES,
    EFFICIENCY_RESOURCE_ANALYSIS_RESOURCE,
    EFFICIENCY_RESOURCE_ANALYSIS_EFFICIENCY,
    FINAL_CONSOLIDATED_COMPARISON_MASTER,
    FINAL_CONSOLIDATED_COMPARISON_PERFORMANCE,
    FINAL_CONSOLIDATED_COMPARISON_ATAF,
    FINAL_CONSOLIDATED_COMPARISON_TEMPORAL,
    FINAL_CONSOLIDATED_COMPARISON_STATISTICS,
    FINAL_CONSOLIDATED_COMPARISON_ROBUSTNESS,
]

hash_records = []

for path in source_paths:

    if not path.exists():
        fail(
            f"Source artifact disappeared before hashing:\n"
            f"{path}"
        )

    hash_records.append(
        {
            "artifact": path.name,
            "path": str(path),
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
    )

source_hash_df = pd.DataFrame(
    hash_records
)

source_hash_path = (
    CONFIG_DIR
    / "source_artifact_hashes.csv"
)

source_hash_df.to_csv(
    source_hash_path,
    index=False,
)

passed(
    "Source artifact hashes saved."
)


# ============================================================================
# FIGURE INVENTORY
# ============================================================================

banner(
    "FIGURE INVENTORY"
)

figure_files = sorted(
    FIGURE_DIR.glob("*.png")
)

figure_inventory = []

for path in figure_files:

    svg_path = (
        FIGURE_DIR
        / f"{path.stem}.svg"
    )

    figure_inventory.append(
        {
            "figure_file_png": path.name,
            "figure_file_svg": (
                svg_path.name
                if svg_path.exists()
                else ""
            ),
            "png_size_bytes": path.stat().st_size,
            "svg_size_bytes": (
                svg_path.stat().st_size
                if svg_path.exists()
                else np.nan
            ),
        }
    )

figure_inventory_df = pd.DataFrame(
    figure_inventory
)

figure_inventory_df.to_csv(
    TABLE_DIR
    / "figure_inventory.csv",
    index=False,
)

passed(
    f"Figure inventory contains "
    f"{len(figure_inventory_df)} figures."
)


# ============================================================================
# CONFIGURATION
# ============================================================================

banner(
    "Paper-Ready Tables and Figures CONFIGURATION"
)

config = {
    "step": 51,
    "experiment": "Paper-ready tables and figures",
    "purpose": (
        "Convert frozen experimental outputs into "
        "publication-ready tables, figures, captions, "
        "and manuscript result highlights."
    ),
    "training_performed": False,
    "new_inference_performed": False,
    "parameter_fitting_performed": False,
    "hyperparameter_tuning_performed": False,
    "test_set_used_for_new_model_selection": False,
    "final_heldout_evaluation_step": 46,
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
    "final_model": {
        "name": "ATAF-NET v2 final selected",
        "parameters": FINAL_PARAMETERS,
        "validation_accuracy": FINAL_VALIDATION_ACCURACY,
        "validation_macro_f1": FINAL_VALIDATION_MACRO_F1,
        "test_accuracy": FINAL_TEST_ACCURACY,
        "test_macro_f1": FINAL_TEST_MACRO_F1,
    },
    "reference_baseline": {
        "name": "AST baseline",
        "test_accuracy": AST_TEST_ACCURACY,
        "test_macro_f1": AST_TEST_MACRO_F1,
    },
    "source_steps": [
        46,
        48,
        49,
        50,
    ],
    "output_format": {
        "tables": "CSV",
        "figures": [
            "PNG 600 DPI",
            "SVG",
        ],
    },
}

config_path = (
    CONFIG_DIR
    / "paper_ready_tables_figures_config.json"
)

with open(
    config_path,
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        config,
        file,
        indent=4,
    )

passed(
    "Paper-Ready Tables and Figures configuration saved."
)


# ============================================================================
# REPORT
# ============================================================================

banner(
    "Paper-Ready Tables and Figures REPORT"
)

report_lines = [
    "EcoSense-AI v2 - Paper-Ready Tables and Figures",
    "PAPER-READY TABLES AND FIGURES",
    "",
    "No training was performed.",
    "No new inference was performed.",
    "No parameter fitting was performed.",
    "No hyperparameter tuning was performed.",
    "No test-set-based model selection was performed.",
    "",
    f"Dataset recordings: {EXPECTED_TOTAL}",
    f"Training recordings: {EXPECTED_TRAIN}",
    f"Validation recordings: {EXPECTED_VALIDATION}",
    f"Test recordings: {EXPECTED_TEST}",
    f"Number of classes: {EXPECTED_CLASSES}",
    "",
    "Final selected model:",
    "ATAF-NET v2 final selected",
    f"Parameters: {FINAL_PARAMETERS:,}",
    f"Validation accuracy: {FINAL_VALIDATION_ACCURACY:.6f}",
    f"Validation Macro-F1: {FINAL_VALIDATION_MACRO_F1:.6f}",
    f"Final test accuracy: {FINAL_TEST_ACCURACY:.6f}",
    f"Final test Macro-F1: {FINAL_TEST_MACRO_F1:.6f}",
    "",
    "Strongest frozen held-out test baseline:",
    "AST baseline",
    f"Test accuracy: {AST_TEST_ACCURACY:.6f}",
    f"Test Macro-F1: {AST_TEST_MACRO_F1:.6f}",
    "",
    f"Tables generated: {len(list(TABLE_DIR.glob('*.csv')))}",
    f"Figures generated: {len(list(FIGURE_DIR.glob('*.png')))} PNG",
    f"SVG figures generated: {len(list(FIGURE_DIR.glob('*.svg')))}",
    "",
    "Paper-Ready Tables and Figures converts frozen results into paper-ready artifacts only.",
]

report_path = (
    REPORT_DIR
    / "paper_ready_tables_figures_report.txt"
)

with open(
    report_path,
    "w",
    encoding="utf-8",
) as file:

    file.write(
        "\n".join(
            report_lines
        )
    )

passed(
    "Paper-Ready Tables and Figures report saved."
)


# ============================================================================
# FINAL OUTPUT VERIFICATION
# ============================================================================

banner(
    "FINAL Paper-Ready Tables and Figures OUTPUT VERIFICATION"
)

required_outputs = [
    TABLE_DIR
    / "table01_overall_model_comparison.csv",

    TABLE_DIR
    / "table02_final_classwise_performance.csv",

    TABLE_DIR
    / "table03_final_confusion_matrix.csv",

    TABLE_DIR
    / "table04_normalized_confusion_matrix_percent.csv",

    TABLE_DIR
    / "table05_error_concentration.csv",

    TABLE_DIR
    / "table06_error_transition_pairs.csv",

    TABLE_DIR
    / "table07_temporal_attention_summary.csv",

    TABLE_DIR
    / "table08_modality_gate_summary.csv",

    TABLE_DIR
    / "table09_ataf_net_efficiency.csv",

    TABLE_DIR
    / "table10_statistical_significance.csv",

    TABLE_DIR
    / "table11_resource_summary.csv",

    TABLE_DIR
    / "table12_experimental_protocol.csv",

    TABLE_DIR
    / "figure_inventory.csv",

    CAPTION_DIR
    / "figure_captions.txt",

    CAPTION_DIR
    / "table_notes.txt",

    REPORT_DIR
    / "results_highlights.txt",

    REPORT_DIR
    / "paper_ready_tables_figures_report.txt",

    CONFIG_DIR
    / "source_artifact_hashes.csv",

    CONFIG_DIR
    / "paper_ready_tables_figures_config.json",
]


for path in required_outputs:

    if not path.exists():

        fail(
            f"Required Paper-Ready Tables and Figures output missing:\n"
            f"{path}"
        )

    passed(
        f"Output verified: {path.name}"
    )


# Verify figures separately.

png_files = sorted(
    FIGURE_DIR.glob("*.png")
)

svg_files = sorted(
    FIGURE_DIR.glob("*.svg")
)

if len(png_files) < 8:
    fail(
        "Fewer than 8 PNG figures were generated."
    )

passed(
    f"{len(png_files)} PNG figures verified."
)

if len(svg_files) < 8:
    fail(
        "Fewer than 8 SVG figures were generated."
    )

passed(
    f"{len(svg_files)} SVG figures verified."
)


# ============================================================================
# EXECUTION LOG
# ============================================================================

log_path = (
    LOG_DIR
    / "paper_ready_tables_figures_log.txt"
)

with open(
    log_path,
    "w",
    encoding="utf-8",
) as file:

    file.write(
        "\n".join(
            LOG_LINES
        )
    )

passed(
    f"Paper-Ready Tables and Figures log saved:\n"
    f"{log_path}"
)


# ============================================================================
# FINAL RESULT
# ============================================================================

banner(
    "Paper-Ready Tables and Figures FINAL RESULT"
)

log(
    "PAPER-READY TABLES AND FIGURES COMPLETE"
)

log()
log(
    f"Final selected model: ATAF-NET v2 final selected"
)

log(
    f"Final test accuracy: "
    f"{FINAL_TEST_ACCURACY:.6f}"
)

log(
    f"Final test Macro-F1: "
    f"{FINAL_TEST_MACRO_F1:.6f}"
)

log(
    f"Strongest frozen test baseline: AST baseline"
)

log(
    f"AST test accuracy: "
    f"{AST_TEST_ACCURACY:.6f}"
)

log(
    f"AST test Macro-F1: "
    f"{AST_TEST_MACRO_F1:.6f}"
)

log()
log(
    "PASS: Frozen source artifacts reused."
)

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
    "PASS: No test-set-based model selection performed."
)

log(
    "PASS: Publication-ready tables generated."
)

log(
    "PASS: Publication-ready figures generated."
)

log()
log(
    "Paper-Ready Tables and Figures output directory:"
)

log(
    str(PAPER_READY_TABLES_FIGURES_DIR)
)

log()
log(
    "=" * 78
)

log(
    "Paper-Ready Tables and Figures COMPLETE"
)

log(
    "=" * 78
)

with open(
    log_path,
    "w",
    encoding="utf-8",
) as file:

    file.write(
        "\n".join(
            LOG_LINES
        )
    )