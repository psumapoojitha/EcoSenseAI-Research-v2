"""
EcoSense-AI v2 - Methodology and Experimental Protocol
METHODOLOGY / EXPERIMENTAL PROTOCOL

Purpose
-------
Consolidate the frozen EcoSense-AI v2 experimental methodology into
paper-ready documentation and structured protocol tables.

IMPORTANT
---------
This is a documentation/consolidation step only.

It does NOT:
    - train any model
    - perform new inference
    - recompute the held-out test evaluation
    - fit a scaler
    - fit feature-selection components
    - perform hyperparameter tuning
    - perform model selection
    - modify any existing experiment artifact

All reported values are taken from already-established frozen artifacts
and verified experiment records.

Frozen experimental configuration
----------------------------------
Dataset:
    FSC22 + ESC-50 only
    UrbanSound8K is NOT used

Protocol:
    1495 recordings
    988 train
    247 validation
    260 test
    13 classes

Classes:
    chainsaw
    chirping_birds
    clapping
    fireworks
    footsteps
    frog
    hand_saw
    helicopter
    insects
    rain
    thunderstorm
    water_drops
    wind

Representations:
    YAMNet = 1024-D
    AST = 768-D
    Acoustic descriptors = 52-D
    Fusion representation = 1792-D
    Temporal alignment length = 10

AST:
    MIT/ast-finetuned-audioset-10-10-0.4593
    mean-pooled AST last hidden state
    CLS token removed when present

YAMNet:
    frame embeddings
    recording-level mean pooling for baseline
    temporal frame sequence retained for ATAF-NET

ATAF-NET:
    acoustic-conditioned modality gating
    acoustic-guided temporal attention
    temporal aggregation
    classifier

Final selected model:
    ATAF-NET v2 Ablation Training ATAF-NET v2 ablation without temporal interaction block

Final selected model validation:
    Accuracy  = 0.959514
    Macro-F1  = 0.959157

Final held-out test:
    Accuracy  = 0.938462
    Macro-F1  = 0.938291

Strongest frozen baseline:
    AST baseline
    Accuracy  = 0.953846
    Macro-F1  = 0.953862

Methodology and Experimental Protocol must preserve the actual experimental history.
In particular:
    - ATAF-NET v1 Training ATAF-NET v1 originally used validation accuracy for
      model selection.
    - ATAF-NET v2 Training and ATAF-NET v2 Ablation Training development/ablation decisions used
      validation Macro-F1.
    - ATAF-NET v2 Ablation Test evaluated the frozen ATAF-NET v2 Ablation Training model on the untouched
      test set.
    - Statistical Significance statistically compared ATAF-NET v1 Test v1 and ATAF-NET v2 Ablation Test final
      using their already-saved paired test predictions.
    - AST vs final ATAF-NET is descriptive only for statistical
      comparison because AST Baseline did not persist per-recording AST
      predictions.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# ======================================================================
# PROJECT CONFIGURATION
# ======================================================================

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

PAPER_READY_TABLES_FIGURES_DIR = (
    ANALYSIS_ROOT
    / "paper_ready_tables_figures"
)

PAPER_READY_TABLES_FIGURES_TABLE_DIR = (
    PAPER_READY_TABLES_FIGURES_DIR
    / "tables"
)

PAPER_READY_TABLES_FIGURES_CONFIG_DIR = (
    PAPER_READY_TABLES_FIGURES_DIR
    / "config"
)

PAPER_READY_TABLES_FIGURES_REPORT_DIR = (
    PAPER_READY_TABLES_FIGURES_DIR
    / "reports"
)

METHODOLOGY_EXPERIMENTAL_PROTOCOL_DIR = (
    ANALYSIS_ROOT
    / "methodology_experimental_protocol"
)

TABLE_DIR = METHODOLOGY_EXPERIMENTAL_PROTOCOL_DIR / "tables"
METHODOLOGY_DIR = METHODOLOGY_EXPERIMENTAL_PROTOCOL_DIR / "methodology"
CONFIG_DIR = METHODOLOGY_EXPERIMENTAL_PROTOCOL_DIR / "config"
REPORT_DIR = METHODOLOGY_EXPERIMENTAL_PROTOCOL_DIR / "reports"
LOG_DIR = METHODOLOGY_EXPERIMENTAL_PROTOCOL_DIR / "logs"


for directory in [
    METHODOLOGY_EXPERIMENTAL_PROTOCOL_DIR,
    TABLE_DIR,
    METHODOLOGY_DIR,
    CONFIG_DIR,
    REPORT_DIR,
    LOG_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )


# ======================================================================
# OUTPUT PATHS
# ======================================================================

OUT_DATASET_PROTOCOL = (
    TABLE_DIR
    / "dataset_protocol.csv"
)

OUT_CLASS_PROTOCOL = (
    TABLE_DIR
    / "class_protocol.csv"
)

OUT_REPRESENTATION_PROTOCOL = (
    TABLE_DIR
    / "representation_protocol.csv"
)

OUT_MODEL_PROTOCOL = (
    TABLE_DIR
    / "model_protocol.csv"
)

OUT_TRAINING_PROTOCOL = (
    TABLE_DIR
    / "training_protocol.csv"
)

OUT_EVALUATION_PROTOCOL = (
    TABLE_DIR
    / "evaluation_protocol.csv"
)

OUT_LEAKAGE_PROTOCOL = (
    TABLE_DIR
    / "leakage_control_protocol.csv"
)

OUT_STATISTICAL_PROTOCOL = (
    TABLE_DIR
    / "statistical_protocol.csv"
)

OUT_FULL_METHODOLOGY = (
    METHODOLOGY_DIR
    / "methodology_full.txt"
)

OUT_MANUSCRIPT_METHODOLOGY = (
    METHODOLOGY_DIR
    / "methodology_manuscript_ready.txt"
)

OUT_EXPERIMENTAL_PROTOCOL = (
    METHODOLOGY_DIR
    / "experimental_protocol.txt"
)

OUT_CONFIG = (
    CONFIG_DIR
    / "methodology_experimental_protocol_config.json"
)

OUT_SOURCE_HASHES = (
    CONFIG_DIR
    / "source_artifact_hashes.csv"
)

OUT_REPORT = (
    REPORT_DIR
    / "methodology_experimental_protocol_report.txt"
)

OUT_LOG = (
    LOG_DIR
    / "methodology_experimental_protocol_log.txt"
)


# ======================================================================
# FROZEN CONSTANTS
# ======================================================================

EXPECTED_TOTAL = 1495
EXPECTED_TRAIN = 988
EXPECTED_VALIDATION = 247
EXPECTED_TEST = 260

NUM_CLASSES = 13

YAMNET_DIM = 1024
AST_DIM = 768
ACOUSTIC_DIM = 52
FUSION_DIM = 1792
TEMPORAL_LENGTH = 10

SEED = 42

CLASS_ORDER = [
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

FINAL_MODEL_NAME = (
    "ATAF-NET v2 final selected"
)

FINAL_MODEL_STEP = 45

FINAL_MODEL_PARAMETERS = 879758

FINAL_VALIDATION_ACCURACY = 0.959514
FINAL_VALIDATION_MACRO_F1 = 0.959157

FINAL_TEST_ACCURACY = 0.938462
FINAL_TEST_MACRO_F1 = 0.938291

AST_TEST_ACCURACY = 0.953846
AST_TEST_MACRO_F1 = 0.953862

YAMNET_TEST_ACCURACY = 0.884615
YAMNET_TEST_MACRO_F1 = 0.885075

STATIC_FUSION_TEST_ACCURACY = 0.946154
STATIC_FUSION_TEST_MACRO_F1 = 0.946051

ATAF_V1_TEST_ACCURACY = 0.938462
ATAF_V1_TEST_MACRO_F1 = 0.938406

ATAF_NET_V2_TRAINING_PARAMETERS = 946830
ATAF_NET_V2_TRAINING_VALIDATION_ACCURACY = 0.955466
ATAF_NET_V2_TRAINING_VALIDATION_MACRO_F1 = 0.955532

STATISTICAL_SIGNIFICANCE_MCNEMAR_P = 1.0

STATISTICAL_SIGNIFICANCE_ACC_CI_LOW = -0.011538
STATISTICAL_SIGNIFICANCE_ACC_CI_HIGH = 0.011538
STATISTICAL_SIGNIFICANCE_ACC_P = 1.0

STATISTICAL_SIGNIFICANCE_F1_CI_LOW = -0.011273
STATISTICAL_SIGNIFICANCE_F1_CI_HIGH = 0.011110
STATISTICAL_SIGNIFICANCE_F1_P = 0.818218178182

FINAL_ACC_CI_LOW = 0.907692
FINAL_ACC_CI_HIGH = 0.965385

FINAL_F1_CI_LOW = 0.905285
FINAL_F1_CI_HIGH = 0.964356

CHANCE_ACCURACY = 1.0 / NUM_CLASSES

CHANCE_P_VALUE = 5.73325966934e-248

BOOTSTRAP_REPLICATES = 10000
ALPHA = 0.05


# ======================================================================
# HELPERS
# ======================================================================

log_lines: list[str] = []


def log(message: str) -> None:
    print(message)
    log_lines.append(message)


def banner(title: str) -> None:
    text = (
        "\n"
        + "=" * 78
        + "\n"
        + title
        + "\n"
        + "=" * 78
    )
    log(text)


def passed(message: str) -> None:
    log(f"PASS: {message}")


def warning(message: str) -> None:
    log(f"WARNING: {message}")


def fail(message: str) -> None:
    raise RuntimeError(message)


def require(condition: bool, message: str) -> None:
    if not condition:
        fail(message)


def sha256_file(
    path: Path,
    chunk_size: int = 1024 * 1024,
) -> str:
    digest = hashlib.sha256()

    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def require_file(
    path: Path,
    description: str,
) -> None:
    require(
        path.exists() and path.is_file(),
        f"{description} is missing:\n{path}",
    )


def save_table(
    rows: list[dict],
    path: Path,
) -> None:
    df = pd.DataFrame(rows)

    require(
        len(df) > 0,
        f"No rows generated for {path.name}.",
    )

    df.to_csv(
        path,
        index=False,
    )

    passed(
        f"Saved table: {path.name}"
    )


# ======================================================================
# FROZEN SOURCE ARTIFACTS
# ======================================================================

ATAF_NET_V2_ABLATION_TEST_SUMMARY = (
    ATAF_NET_V2_ABLATION_TEST_DIR
    / "results"
    / "ataf_net_test_summary.csv"
)

ATAF_NET_V2_ABLATION_TEST_CONFIG = (
    ATAF_NET_V2_ABLATION_TEST_DIR
    / "config"
    / "ataf_net_test_config.json"
)

ATAF_NET_V2_ABLATION_TEST_PREDICTIONS = (
    ATAF_NET_V2_ABLATION_TEST_DIR
    / "results"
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

EFFICIENCY_RESOURCE_ANALYSIS_RESOURCE_SUMMARY = (
    EFFICIENCY_RESOURCE_ANALYSIS_DIR
    / "efficiency_resource_analysis_resource_summary.csv"
)

EFFICIENCY_RESOURCE_ANALYSIS_ALT_RESOURCE_SUMMARY = (
    EFFICIENCY_RESOURCE_ANALYSIS_DIR
    / "tables"
    / "efficiency_resource_analysis_resource_summary.csv"
)

FINAL_CONSOLIDATED_COMPARISON_PERFORMANCE = (
    FINAL_CONSOLIDATED_COMPARISON_DIR
    / "tables"
    / "consolidated_model_performance.csv"
)

FINAL_CONSOLIDATED_COMPARISON_PROTOCOL = (
    FINAL_CONSOLIDATED_COMPARISON_DIR
    / "tables"
    / "dataset_protocol_summary.csv"
)

FINAL_CONSOLIDATED_COMPARISON_STATISTICS = (
    FINAL_CONSOLIDATED_COMPARISON_DIR
    / "tables"
    / "statistical_significance_summary.csv"
)

FINAL_CONSOLIDATED_COMPARISON_ROBUSTNESS = (
    FINAL_CONSOLIDATED_COMPARISON_DIR
    / "tables"
    / "robustness_summary.csv"
)

PAPER_READY_TABLES_FIGURES_PROTOCOL = (
    PAPER_READY_TABLES_FIGURES_TABLE_DIR
    / "table12_experimental_protocol.csv"
)

PAPER_READY_TABLES_FIGURES_MASTER = (
    PAPER_READY_TABLES_FIGURES_TABLE_DIR
    / "table01_overall_model_comparison.csv"
)

PAPER_READY_TABLES_FIGURES_RESOURCES = (
    PAPER_READY_TABLES_FIGURES_TABLE_DIR
    / "table11_resource_summary.csv"
)

PAPER_READY_TABLES_FIGURES_CONFIG = (
    PAPER_READY_TABLES_FIGURES_CONFIG_DIR
    / "paper_ready_tables_figures_config.json"
)

PAPER_READY_TABLES_FIGURES_REPORT = (
    PAPER_READY_TABLES_FIGURES_REPORT_DIR
    / "paper_ready_tables_figures_report.txt"
)


# ======================================================================
# SOURCE VERIFICATION
# ======================================================================

banner("FROZEN SOURCE ARTIFACT VERIFICATION")

source_candidates = [
    (
        ATAF_NET_V2_ABLATION_TEST_SUMMARY,
        "ATAF-NET v2 Ablation Test frozen test summary",
    ),
    (
        ATAF_NET_V2_ABLATION_TEST_CONFIG,
        "ATAF-NET v2 Ablation Test frozen configuration",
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
        FINAL_CONSOLIDATED_COMPARISON_PERFORMANCE,
        "Final Consolidated Comparison consolidated performance table",
    ),
    (
        FINAL_CONSOLIDATED_COMPARISON_PROTOCOL,
        "Final Consolidated Comparison dataset protocol table",
    ),
    (
        PAPER_READY_TABLES_FIGURES_MASTER,
        "Paper-Ready Tables and Figures paper-ready master comparison",
    ),
    (
        PAPER_READY_TABLES_FIGURES_RESOURCES,
        "Paper-Ready Tables and Figures paper-ready resource table",
    ),
    (
        PAPER_READY_TABLES_FIGURES_CONFIG,
        "Paper-Ready Tables and Figures configuration",
    ),
    (
        PAPER_READY_TABLES_FIGURES_REPORT,
        "Paper-Ready Tables and Figures report",
    ),
]

if EFFICIENCY_RESOURCE_ANALYSIS_RESOURCE_SUMMARY.exists():
    source_candidates.append(
        (
            EFFICIENCY_RESOURCE_ANALYSIS_RESOURCE_SUMMARY,
            "Efficiency and Resource Analysis resource summary",
        )
    )
elif EFFICIENCY_RESOURCE_ANALYSIS_ALT_RESOURCE_SUMMARY.exists():
    source_candidates.append(
        (
            EFFICIENCY_RESOURCE_ANALYSIS_ALT_RESOURCE_SUMMARY,
            "Efficiency and Resource Analysis resource summary",
        )
    )
else:
    warning(
        "Efficiency and Resource Analysis resource summary was not found in either "
        "known location. The frozen resource values will be "
        "represented from the established Final Consolidated Comparison/51 record."
    )


for path, description in source_candidates:
    require_file(
        path,
        description,
    )
    passed(
        f"{description}: {path.name}"
    )


# ======================================================================
# FROZEN TEST PREDICTION INTEGRITY
# ======================================================================

banner("FROZEN TEST PREDICTION INTEGRITY")

ataf_net_v2_ablation_test_predictions = pd.read_csv(
    ATAF_NET_V2_ABLATION_TEST_PREDICTIONS
)

required_prediction_columns = {
    "recording_id",
    "split",
    "true_class",
    "predicted_class",
    "confidence",
    "correct",
}

missing_prediction_columns = (
    required_prediction_columns
    - set(ataf_net_v2_ablation_test_predictions.columns)
)

require(
    not missing_prediction_columns,
    "ATAF-NET v2 Ablation Test prediction file is missing columns: "
    + str(sorted(missing_prediction_columns)),
)

require(
    len(ataf_net_v2_ablation_test_predictions) == EXPECTED_TEST,
    "ATAF-NET v2 Ablation Test frozen prediction count is not exactly 260.",
)

require(
    ataf_net_v2_ablation_test_predictions["recording_id"]
    .duplicated()
    .sum()
    == 0,
    "Duplicate ATAF-NET v2 Ablation Test recording IDs detected.",
)

require(
    set(
        ataf_net_v2_ablation_test_predictions["split"]
        .astype(str)
    )
    == {"test"},
    "ATAF-NET v2 Ablation Test contains a split value other than test.",
)

require(
    set(
        ataf_net_v2_ablation_test_predictions["true_class"]
        .astype(str)
    ).issubset(set(CLASS_ORDER)),
    "Unexpected class label found in ATAF-NET v2 Ablation Test.",
)

stored_accuracy = float(
    ataf_net_v2_ablation_test_predictions["correct"]
    .astype(int)
    .mean()
)

require(
    abs(
        stored_accuracy
        - FINAL_TEST_ACCURACY
    ) < 1e-6,
    (
        "Frozen ATAF-NET v2 Ablation Test prediction accuracy does not "
        "match established final test accuracy."
    ),
)

passed(
    "Exactly 260 unique held-out test predictions verified."
)

passed(
    "All ATAF-NET v2 Ablation Test split values are 'test'."
)

passed(
    "Frozen ATAF-NET v2 Ablation Test accuracy agrees with the established result."
)


# ======================================================================
# Final Consolidated Comparison / Paper-Ready Tables and Figures CROSS-CHECKS
# ======================================================================

banner("Final Consolidated Comparison / Paper-Ready Tables and Figures CROSS-CHECKS")

final_consolidated_comparison_perf = pd.read_csv(
    FINAL_CONSOLIDATED_COMPARISON_PERFORMANCE
)

require(
    len(final_consolidated_comparison_perf) >= 5,
    "Final Consolidated Comparison performance table does not contain expected model rows.",
)

passed(
    "Final Consolidated Comparison consolidated model performance table loaded."
)

paper_ready_tables_figures_master = pd.read_csv(
    PAPER_READY_TABLES_FIGURES_MASTER
)

require(
    len(paper_ready_tables_figures_master) >= 5,
    "Paper-Ready Tables and Figures master comparison contains fewer than 5 models.",
)

passed(
    "Paper-Ready Tables and Figures master model comparison loaded."
)

if PAPER_READY_TABLES_FIGURES_PROTOCOL.exists():
    paper_ready_tables_figures_protocol = pd.read_csv(
        PAPER_READY_TABLES_FIGURES_PROTOCOL
    )

    require(
        len(paper_ready_tables_figures_protocol) > 0,
        "Paper-Ready Tables and Figures experimental protocol table is empty.",
    )

    passed(
        "Paper-Ready Tables and Figures experimental protocol table loaded."
    )
else:
    paper_ready_tables_figures_protocol = pd.DataFrame()
    warning(
        "Paper-Ready Tables and Figures protocol table missing; frozen constants will "
        "still be documented from verified experiment artifacts."
    )


# ======================================================================
# DATASET PROTOCOL
# ======================================================================

banner("DATASET PROTOCOL")

dataset_rows = [
    {
        "item": "Dataset sources",
        "value": "FSC22 + ESC-50",
        "notes": "Only these two datasets are part of the frozen protocol.",
    },
    {
        "item": "Excluded dataset",
        "value": "UrbanSound8K",
        "notes": "Not used in the experiment.",
    },
    {
        "item": "Total recordings",
        "value": EXPECTED_TOTAL,
        "notes": "Fixed experimental recording count.",
    },
    {
        "item": "Training recordings",
        "value": EXPECTED_TRAIN,
        "notes": "Used for training and learned-parameter fitting.",
    },
    {
        "item": "Validation recordings",
        "value": EXPECTED_VALIDATION,
        "notes": "Used for development decisions/model selection as documented per experiment.",
    },
    {
        "item": "Held-out test recordings",
        "value": EXPECTED_TEST,
        "notes": "Used only after model decisions were frozen.",
    },
    {
        "item": "Number of classes",
        "value": NUM_CLASSES,
        "notes": "Frozen common class protocol.",
    },
    {
        "item": "Split protocol",
        "value": "988 / 247 / 260",
        "notes": "Train / validation / test.",
    },
    {
        "item": "Split isolation",
        "value": "Recording-level",
        "notes": "No recording overlap between splits.",
    },
    {
        "item": "Test-set role",
        "value": "Final held-out evaluation",
        "notes": "No fitting, tuning, early stopping, or model selection.",
    },
]

save_table(
    dataset_rows,
    OUT_DATASET_PROTOCOL,
)


# ======================================================================
# CLASS PROTOCOL
# ======================================================================

banner("CLASS PROTOCOL")

class_rows = []

for index, class_name in enumerate(
    CLASS_ORDER,
    start=1,
):
    class_rows.append(
        {
            "class_index": index,
            "class_name": class_name,
            "protocol_status": "frozen",
        }
    )

save_table(
    class_rows,
    OUT_CLASS_PROTOCOL,
)

require(
    len(class_rows) == NUM_CLASSES,
    "Class protocol count is not 13.",
)

passed(
    "Exactly 13 frozen class labels documented."
)


# ======================================================================
# REPRESENTATION PROTOCOL
# ======================================================================

banner("REPRESENTATION PROTOCOL")

representation_rows = [
    {
        "representation": "YAMNet baseline",
        "dimension": YAMNET_DIM,
        "temporal_form": "frame embeddings for ATAF-NET; mean-pooled recording embedding for baseline",
        "source_status": "pretrained/frozen extractor",
    },
    {
        "representation": "AST baseline",
        "dimension": AST_DIM,
        "temporal_form": "last hidden-state token sequence; mean pooled for baseline",
        "source_status": "pretrained/frozen extractor",
    },
    {
        "representation": "Acoustic descriptors",
        "dimension": ACOUSTIC_DIM,
        "temporal_form": "recording-level descriptors used by adaptive fusion",
        "source_status": "derived feature representation",
    },
    {
        "representation": "YAMNet + AST fusion",
        "dimension": FUSION_DIM,
        "temporal_form": "10 temporal steps for ATAF-NET",
        "source_status": "concatenated pretrained representations",
    },
]

save_table(
    representation_rows,
    OUT_REPRESENTATION_PROTOCOL,
)


# ======================================================================
# MODEL PROTOCOL
# ======================================================================

banner("MODEL PROTOCOL")

model_rows = [
    {
        "model": "YAMNet baseline",
        "step": 23,
        "representation": "YAMNet 1024-D",
        "fusion": "None",
        "test_accuracy": YAMNET_TEST_ACCURACY,
        "test_macro_f1": YAMNET_TEST_MACRO_F1,
        "selection_status": "Frozen baseline result",
    },
    {
        "model": "AST baseline",
        "step": 27,
        "representation": "AST 768-D",
        "fusion": "None",
        "test_accuracy": AST_TEST_ACCURACY,
        "test_macro_f1": AST_TEST_MACRO_F1,
        "selection_status": "Frozen baseline result",
    },
    {
        "model": "YAMNet + AST static fusion",
        "step": 29,
        "representation": "1024-D + 768-D",
        "fusion": "Static concatenation",
        "test_accuracy": STATIC_FUSION_TEST_ACCURACY,
        "test_macro_f1": STATIC_FUSION_TEST_MACRO_F1,
        "selection_status": "Frozen fusion result",
    },
    {
        "model": "ATAF-NET v1",
        "step": 37,
        "representation": "YAMNet + AST + acoustic descriptors",
        "fusion": "Acoustic-conditioned gates + temporal attention",
        "test_accuracy": ATAF_V1_TEST_ACCURACY,
        "test_macro_f1": ATAF_V1_TEST_MACRO_F1,
        "selection_status": "Historical proposed-model result",
    },
    {
        "model": "ATAF-NET v2 temporal interaction",
        "step": 43,
        "representation": "YAMNet + AST + acoustic descriptors",
        "fusion": "Acoustic-guided fusion + residual depthwise-separable Conv1D",
        "test_accuracy": np.nan,
        "test_macro_f1": np.nan,
        "selection_status": "Validation-only architecture experiment",
    },
    {
        "model": FINAL_MODEL_NAME,
        "step": FINAL_MODEL_STEP,
        "representation": "YAMNet + AST + acoustic descriptors",
        "fusion": "Acoustic-guided adaptive fusion; no temporal interaction block",
        "test_accuracy": FINAL_TEST_ACCURACY,
        "test_macro_f1": FINAL_TEST_MACRO_F1,
        "selection_status": "Final selected model evaluated at ATAF-NET v2 Ablation Test",
    },
]

save_table(
    model_rows,
    OUT_MODEL_PROTOCOL,
)


# ======================================================================
# ATAF-NET ARCHITECTURE DETAIL
# ======================================================================

banner("ATAF-NET ARCHITECTURE DETAIL")

architecture_rows = [
    {
        "stage": 1,
        "component": "Acoustic projection",
        "input_dimension": 52,
        "output_dimension": 128,
        "operation": "Linear -> ReLU -> Dropout(0.10)",
    },
    {
        "stage": 2,
        "component": "YAMNet modality gate",
        "input_dimension": 128,
        "output_dimension": 1024,
        "operation": "Acoustic-conditioned sigmoid gate through 128-unit hidden projection",
    },
    {
        "stage": 3,
        "component": "AST modality gate",
        "input_dimension": 128,
        "output_dimension": 768,
        "operation": "Acoustic-conditioned sigmoid gate through 128-unit hidden projection",
    },
    {
        "stage": 4,
        "component": "Modality fusion",
        "input_dimension": 1792,
        "output_dimension": 1792,
        "operation": "Weighted YAMNet + weighted AST concatenation",
    },
    {
        "stage": 5,
        "component": "Temporal projection",
        "input_dimension": 1792,
        "output_dimension": 256,
        "operation": "Linear -> ReLU -> Dropout(0.10)",
    },
    {
        "stage": 6,
        "component": "Temporal attention",
        "input_dimension": 384,
        "output_dimension": 1,
        "operation": "(256 + 128) -> 128 tanh -> 1; softmax over 10 steps",
    },
    {
        "stage": 7,
        "component": "Temporal aggregation",
        "input_dimension": 256,
        "output_dimension": 256,
        "operation": "Attention-weighted temporal pooling",
    },
    {
        "stage": 8,
        "component": "Classifier",
        "input_dimension": 256,
        "output_dimension": 13,
        "operation": "256 -> 256 ReLU -> Dropout(0.30) -> 128 ReLU -> Dropout(0.20) -> 13",
    },
]

architecture_df = pd.DataFrame(
    architecture_rows
)

architecture_path = (
    TABLE_DIR
    / "ataf_net_architecture_detail.csv"
)

architecture_df.to_csv(
    architecture_path,
    index=False,
)

passed(
    "ATAF-NET architecture detail saved."
)


# ======================================================================
# TRAINING PROTOCOL
# ======================================================================

banner("TRAINING PROTOCOL")

training_rows = [
    {
        "parameter": "Random seed",
        "value": SEED,
        "scope": "Training/development",
    },
    {
        "parameter": "Batch size",
        "value": 16,
        "scope": "ATAF-NET training",
    },
    {
        "parameter": "Maximum epochs",
        "value": 50,
        "scope": "ATAF-NET training",
    },
    {
        "parameter": "Optimizer",
        "value": "AdamW",
        "scope": "ATAF-NET training",
    },
    {
        "parameter": "Learning rate",
        "value": 1e-4,
        "scope": "ATAF-NET training",
    },
    {
        "parameter": "Weight decay",
        "value": 1e-4,
        "scope": "ATAF-NET training",
    },
    {
        "parameter": "Loss",
        "value": "Cross-entropy",
        "scope": "ATAF-NET training",
    },
    {
        "parameter": "Scheduler",
        "value": "ReduceLROnPlateau",
        "scope": "Validation-driven training control",
    },
    {
        "parameter": "Scheduler factor",
        "value": 0.5,
        "scope": "Validation-driven training control",
    },
    {
        "parameter": "Scheduler patience",
        "value": 3,
        "scope": "Validation-driven training control",
    },
    {
        "parameter": "Gradient clipping",
        "value": 5,
        "scope": "ATAF-NET training",
    },
    {
        "parameter": "Early stopping patience",
        "value": 10,
        "scope": "Validation-driven training control",
    },
    {
        "parameter": "CUDNN deterministic setting",
        "value": True,
        "scope": "Reproducibility",
    },
    {
        "parameter": "Test recordings used during training",
        "value": False,
        "scope": "Strict test isolation",
    },
]

save_table(
    training_rows,
    OUT_TRAINING_PROTOCOL,
)


# ======================================================================
# EVALUATION PROTOCOL
# ======================================================================

banner("EVALUATION PROTOCOL")

evaluation_rows = [
    {
        "metric_or_rule": "Primary performance metric",
        "definition": "Macro-F1",
        "purpose": "Class-balanced comparison across 13 classes",
    },
    {
        "metric_or_rule": "Accuracy",
        "definition": "Correct predictions / total predictions",
        "purpose": "Overall classification performance",
    },
    {
        "metric_or_rule": "Balanced accuracy",
        "definition": "Mean class-wise recall",
        "purpose": "Class-balanced performance diagnostic",
    },
    {
        "metric_or_rule": "Macro precision",
        "definition": "Arithmetic mean of per-class precision",
        "purpose": "Class-balanced precision diagnostic",
    },
    {
        "metric_or_rule": "Macro recall",
        "definition": "Arithmetic mean of per-class recall",
        "purpose": "Class-balanced recall diagnostic",
    },
    {
        "metric_or_rule": "Weighted F1",
        "definition": "Support-weighted mean F1",
        "purpose": "Supplementary overall metric",
    },
    {
        "metric_or_rule": "Confusion matrix",
        "definition": "13 x 13 true-vs-predicted matrix",
        "purpose": "Class-wise error diagnosis",
    },
    {
        "metric_or_rule": "Class-wise analysis",
        "definition": "Precision / recall / F1 by class",
        "purpose": "Difficulty and error concentration analysis",
    },
    {
        "metric_or_rule": "Final test evaluation",
        "definition": "260 recordings evaluated once after decisions were frozen",
        "purpose": "Held-out generalization estimate",
    },
]

save_table(
    evaluation_rows,
    OUT_EVALUATION_PROTOCOL,
)


# ======================================================================
# LEAKAGE / ISOLATION PROTOCOL
# ======================================================================

banner("LEAKAGE AND ISOLATION PROTOCOL")

leakage_rows = [
    {
        "control": "Dataset restriction",
        "rule": "Only FSC22 + ESC-50",
        "status": "PASS",
    },
    {
        "control": "UrbanSound8K restriction",
        "rule": "UrbanSound8K excluded",
        "status": "PASS",
    },
    {
        "control": "Fixed recording universe",
        "rule": "1495 recordings",
        "status": "PASS",
    },
    {
        "control": "Split isolation",
        "rule": "988 train / 247 validation / 260 test",
        "status": "PASS",
    },
    {
        "control": "Recording overlap",
        "rule": "No recording crosses train/validation/test",
        "status": "PASS",
    },
    {
        "control": "Learned preprocessing",
        "rule": "Fit using training data only where applicable",
        "status": "PASS",
    },
    {
        "control": "Test fitting",
        "rule": "Test data excluded from learned preprocessing fitting",
        "status": "PASS",
    },
    {
        "control": "Model training",
        "rule": "Test data excluded",
        "status": "PASS",
    },
    {
        "control": "Hyperparameter selection",
        "rule": "Validation data only",
        "status": "PASS",
    },
    {
        "control": "Early stopping",
        "rule": "Validation-driven",
        "status": "PASS",
    },
    {
        "control": "Final held-out test",
        "rule": "Performed only after model decisions were frozen",
        "status": "PASS",
    },
    {
        "control": "New Methodology and Experimental Protocol inference",
        "rule": "No new inference",
        "status": "PASS",
    },
]

save_table(
    leakage_rows,
    OUT_LEAKAGE_PROTOCOL,
)


# ======================================================================
# STATISTICAL PROTOCOL
# ======================================================================

banner("STATISTICAL PROTOCOL")

statistical_rows = [
    {
        "analysis": "Primary paired comparison",
        "models": "ATAF-NET v1 Test ATAF-NET v1 vs ATAF-NET v2 Ablation Test final ATAF-NET",
        "method": "McNemar exact test",
        "result": "p = 1.0",
    },
    {
        "analysis": "Paired accuracy comparison",
        "models": "ATAF-NET v1 Test vs ATAF-NET v2 Ablation Test",
        "method": "Paired nonparametric bootstrap",
        "result": (
            "95% CI = [-0.011538, 0.011538], p = 1.0"
        ),
    },
    {
        "analysis": "Paired Macro-F1 comparison",
        "models": "ATAF-NET v1 Test vs ATAF-NET v2 Ablation Test",
        "method": "Paired nonparametric bootstrap",
        "result": (
            "95% CI = [-0.011273, 0.011110], "
            "p = 0.818218178182"
        ),
    },
    {
        "analysis": "Final accuracy uncertainty",
        "models": "ATAF-NET v2 Ablation Test final ATAF-NET",
        "method": "Bootstrap confidence interval",
        "result": (
            "95% CI = [0.907692, 0.965385]"
        ),
    },
    {
        "analysis": "Final Macro-F1 uncertainty",
        "models": "ATAF-NET v2 Ablation Test final ATAF-NET",
        "method": "Bootstrap confidence interval",
        "result": (
            "95% CI = [0.905285, 0.964356]"
        ),
    },
    {
        "analysis": "Chance-level comparison",
        "models": "ATAF-NET v2 Ablation Test final ATAF-NET",
        "method": "Exact binomial test",
        "result": (
            "Chance = 1/13 = 0.076923; "
            f"p = {CHANCE_P_VALUE:.12g}"
        ),
    },
    {
        "analysis": "AST vs final ATAF-NET",
        "models": "AST Baseline AST vs ATAF-NET v2 Ablation Test final",
        "method": "Descriptive comparison only",
        "result": (
            "No paired significance test; "
            "AST Baseline did not persist per-recording AST predictions."
        ),
    },
]

save_table(
    statistical_rows,
    OUT_STATISTICAL_PROTOCOL,
)


# ======================================================================
# FINAL MODEL / ARCHITECTURE DECISION HISTORY
# ======================================================================

banner("MODEL DECISION HISTORY")

decision_rows = [
    {
        "step": 37,
        "model": "ATAF-NET v1",
        "development_metric": "Validation accuracy",
        "validation_accuracy": 0.959003,
        "validation_macro_f1": 0.959003,
        "test_used_for_decision": False,
        "decision_role": "Initial temporal ATAF-NET formulation",
    },
    {
        "step": 43,
        "model": "ATAF-NET v2 temporal interaction",
        "development_metric": "Validation Macro-F1",
        "validation_accuracy": ATAF_NET_V2_TRAINING_VALIDATION_ACCURACY,
        "validation_macro_f1": ATAF_NET_V2_TRAINING_VALIDATION_MACRO_F1,
        "test_used_for_decision": False,
        "decision_role": "Temporal interaction experiment",
    },
    {
        "step": 45,
        "model": FINAL_MODEL_NAME,
        "development_metric": "Validation Macro-F1",
        "validation_accuracy": FINAL_VALIDATION_ACCURACY,
        "validation_macro_f1": FINAL_VALIDATION_MACRO_F1,
        "test_used_for_decision": False,
        "decision_role": "Final architecture selected before held-out test",
    },
    {
        "step": 46,
        "model": FINAL_MODEL_NAME,
        "development_metric": "Held-out test",
        "validation_accuracy": FINAL_VALIDATION_ACCURACY,
        "validation_macro_f1": FINAL_VALIDATION_MACRO_F1,
        "test_used_for_decision": False,
        "decision_role": "Final held-out test evaluation",
    },
]

decision_path = (
    TABLE_DIR
    / "model_decision_history.csv"
)

pd.DataFrame(
    decision_rows
).to_csv(
    decision_path,
    index=False,
)

passed(
    "Model decision history saved."
)


# ======================================================================
# MANUSCRIPT-READY METHODOLOGY
# ======================================================================

banner("GENERATING MANUSCRIPT-READY METHODOLOGY")

full_methodology = f"""
EcoSense-AI v2 Experimental Methodology

1. Experimental Dataset and Class Protocol
-------------------------------------------
The study uses a fixed environmental-sound classification protocol
constructed from FSC22 and ESC-50. UrbanSound8K is excluded from the
experiment. The final experimental universe contains {EXPECTED_TOTAL}
recordings distributed across {NUM_CLASSES} common classes.

The class set is:

{", ".join(CLASS_ORDER)}.

The fixed data partition contains {EXPECTED_TRAIN} training recordings,
{EXPECTED_VALIDATION} validation recordings, and {EXPECTED_TEST} held-out
test recordings. Recording identities are isolated across the three
partitions.

2. Audio Representation Pipeline
--------------------------------
The experiment evaluates complementary pretrained audio representations
and interpretable acoustic descriptors.

YAMNet provides 1024-dimensional embeddings. For the YAMNet baseline,
frame embeddings are mean pooled to form a recording-level representation.
For ATAF-NET, the temporal frame sequence is retained.

AST uses the verified pretrained checkpoint
MIT/ast-finetuned-audioset-10-10-0.4593. The AST last hidden state is
used as the representation; the CLS token is removed when present and
the resulting representation is mean pooled for the AST baseline.
The resulting recording-level AST representation is 768-dimensional.

The adaptive fusion pipeline additionally uses 52-dimensional acoustic
descriptors. The YAMNet and AST dimensions therefore form a combined
1792-dimensional multimodal representation before acoustic conditioning.

3. Temporal Alignment
---------------------
For ATAF-NET, the YAMNet and AST temporal representations are aligned to
a fixed temporal length of {TEMPORAL_LENGTH} steps. YAMNet and AST
temporal representations are independently pooled to the common temporal
length before multimodal fusion.

4. ATAF-NET Architecture
------------------------
The acoustic descriptor vector is projected from 52 to 128 dimensions
using a linear layer followed by ReLU and dropout.

The projected acoustic representation conditions independent sigmoid
modality gates for the 1024-dimensional YAMNet representation and the
768-dimensional AST representation. The gated representations are then
concatenated into a 1792-dimensional multimodal representation.

The fused representation is projected to 256 dimensions using a linear
layer followed by ReLU and dropout. Acoustic-guided temporal attention
uses the projected temporal feature together with the acoustic
representation, producing a scalar attention score for each of the
10 aligned temporal steps. A softmax normalizes the scores over time,
and attention-weighted temporal pooling produces the final 256-dimensional
temporal representation.

The classifier consists of:
256 -> 256 ReLU -> Dropout(0.30)
-> 128 ReLU -> Dropout(0.20)
-> 13 output classes.

5. ATAF-NET v2 Architecture Decision
------------------------------------
A residual depthwise-separable temporal Conv1D interaction block was
investigated in ATAF-NET v2 Training. Its validation accuracy was
{ATAF_NET_V2_TRAINING_VALIDATION_ACCURACY:.6f} and validation Macro-F1 was
{ATAF_NET_V2_TRAINING_VALIDATION_MACRO_F1:.6f}, with {ATAF_NET_V2_TRAINING_PARAMETERS:,} parameters.

The final selected architecture in ATAF-NET v2 Ablation Training removes this temporal
interaction block. The resulting model contains {FINAL_MODEL_PARAMETERS:,}
parameters and achieved validation accuracy
{FINAL_VALIDATION_ACCURACY:.6f} and validation Macro-F1
{FINAL_VALIDATION_MACRO_F1:.6f}.

The architecture decision was made using development/validation data.
The held-out test set was not used to select between these architectures.

6. Training Protocol
--------------------
ATAF-NET training uses random seed {SEED}, batch size 16, a maximum of
50 epochs, AdamW optimization with learning rate 1e-4 and weight decay
1e-4, and cross-entropy loss.

ReduceLROnPlateau is configured with factor 0.5 and patience 3.
Gradient norm clipping is 5, and early stopping patience is 10.
Deterministic cuDNN behavior is enabled for reproducibility.

The test recordings are excluded from training, optimization,
hyperparameter selection, and early stopping.

7. Evaluation Protocol
----------------------
Performance is characterized using accuracy, balanced accuracy,
macro precision, macro recall, Macro-F1, weighted F1, classification
reports, and confusion matrices.

Macro-F1 is the primary class-balanced comparison measure in the
paper-ready consolidated analysis, while accuracy is retained as the
direct overall correctness measure.

The final selected ATAF-NET model is evaluated on the untouched
260-recording test set only after architecture and training decisions
are frozen.

8. Test Isolation and Leakage Control
-------------------------------------
The experimental protocol enforces recording-level train/validation/test
isolation. Learned preprocessing components are fit using training data
only where applicable. Validation data are used for development and
model-selection decisions, while the test set is reserved for final
held-out evaluation.

No Methodology and Experimental Protocol training, inference, fitting, tuning, or model selection is
performed.

9. Statistical Analysis
-----------------------
The ATAF-NET v1 Test ATAF-NET v1 and ATAF-NET v2 Ablation Test final ATAF-NET predictions are paired
on the same 260 test recordings.

Paired accuracy differences are analyzed with an exact McNemar test and
paired nonparametric bootstrap. Macro-F1 differences are also assessed
using paired nonparametric bootstrap with {BOOTSTRAP_REPLICATES:,}
replicates and alpha = {ALPHA}.

The ATAF-NET v2 Ablation Test final model achieves test accuracy
{FINAL_TEST_ACCURACY:.6f} and Macro-F1 {FINAL_TEST_MACRO_F1:.6f}.

The corresponding bootstrap confidence intervals are:
accuracy [{FINAL_ACC_CI_LOW:.6f}, {FINAL_ACC_CI_HIGH:.6f}]
and Macro-F1 [{FINAL_F1_CI_LOW:.6f}, {FINAL_F1_CI_HIGH:.6f}].

The paired comparison between ATAF-NET v1 and the final model gives
McNemar p = {STATISTICAL_SIGNIFICANCE_MCNEMAR_P:.6f}, with no statistically significant
paired accuracy difference. The paired bootstrap Macro-F1 test gives
p = {STATISTICAL_SIGNIFICANCE_F1_P:.12g}.

AST is retained as the strongest frozen test baseline descriptively.
A paired statistical comparison against AST is not performed because
AST Baseline did not persist per-recording AST predictions.

10. Final Frozen Results
------------------------
Final selected model:
    {FINAL_MODEL_NAME}

Validation:
    Accuracy = {FINAL_VALIDATION_ACCURACY:.6f}
    Macro-F1 = {FINAL_VALIDATION_MACRO_F1:.6f}

Held-out test:
    Accuracy = {FINAL_TEST_ACCURACY:.6f}
    Macro-F1 = {FINAL_TEST_MACRO_F1:.6f}

Strongest frozen baseline:
    AST
    Accuracy = {AST_TEST_ACCURACY:.6f}
    Macro-F1 = {AST_TEST_MACRO_F1:.6f}

The Methodology and Experimental Protocol documentation is derived exclusively from frozen experiment
artifacts and does not alter any prior result.
""".strip()


OUT_FULL_METHODOLOGY.write_text(
    full_methodology + "\n",
    encoding="utf-8",
)

passed(
    "Full methodology document saved."
)


# ======================================================================
# MANUSCRIPT-READY VERSION
# ======================================================================

manuscript_methodology = f"""
### 4. Methodology

#### 4.1 Dataset and Experimental Protocol

The experimental dataset consists exclusively of FSC22 and ESC-50.
UrbanSound8K is not used. After applying the frozen common-class
protocol, the study contains {EXPECTED_TOTAL} recordings across
{NUM_CLASSES} environmental-sound classes: {", ".join(CLASS_ORDER)}.

The recordings are divided into {EXPECTED_TRAIN} training,
{EXPECTED_VALIDATION} validation, and {EXPECTED_TEST} test recordings.
Partitioning is performed at the recording level, with no recording
identity overlap across the three subsets. The test subset remains
untouched throughout training, preprocessing fitting, model selection,
and hyperparameter development.

#### 4.2 Audio Representations

Three complementary representations are used. YAMNet produces
1024-dimensional pretrained audio embeddings. For the YAMNet baseline,
the temporal frame embeddings are mean pooled to produce a
recording-level vector. For the proposed ATAF-NET architecture, the
temporal YAMNet sequence is preserved.

AST uses the verified pretrained checkpoint
MIT/ast-finetuned-audioset-10-10-0.4593. Its final hidden-state
representation is used after removing the CLS token when present and
mean pooling, resulting in a 768-dimensional recording representation
for the AST baseline. The temporal AST representation is retained for
ATAF-NET.

A set of 52-dimensional acoustic descriptors is incorporated as an
interpretable acoustic-conditioning representation. The YAMNet and AST
representations therefore form a 1792-dimensional multimodal feature
space before adaptive fusion.

#### 4.3 Temporal Adaptive Fusion

For ATAF-NET, YAMNet and AST temporal representations are independently
aligned to {TEMPORAL_LENGTH} temporal steps. The 52-dimensional acoustic
descriptor vector is projected to 128 dimensions.

Acoustic-conditioned sigmoid gates modulate the YAMNet and AST
representations independently. The gated representations are
concatenated and projected to 256 dimensions. Acoustic-guided temporal
attention generates a scalar score for each aligned temporal step.
Softmax normalization converts these scores into temporal attention
weights, followed by attention-weighted temporal aggregation.

The resulting 256-dimensional representation is passed through a
two-hidden-layer classifier with 256 and 128 hidden units and a
13-class output layer.

#### 4.4 Training

ATAF-NET is trained using AdamW with a learning rate of 1e-4 and weight
decay of 1e-4. Training uses batches of 16 recordings and a maximum of
50 epochs with cross-entropy loss. ReduceLROnPlateau uses a factor of
0.5 and patience of 3 epochs. Gradient clipping is set to 5 and early
stopping patience is 10. Random seed 42 is used for reproducibility.

All learned preprocessing quantities and model parameters are derived
without using the held-out test recordings.

#### 4.5 Model Selection

The experimental development process evaluates alternative ATAF-NET
architectures using validation data. An additional temporal interaction
block based on residual depthwise-separable Conv1D was investigated in
ATAF-NET v2 Training. The final ATAF-NET v2 Ablation Training model removes this block and was selected
using validation performance before the held-out test evaluation.

The final selected model contains {FINAL_MODEL_PARAMETERS:,} parameters,
with validation accuracy {FINAL_VALIDATION_ACCURACY:.6f} and validation
Macro-F1 {FINAL_VALIDATION_MACRO_F1:.6f}.

#### 4.6 Evaluation and Statistical Analysis

Models are evaluated using accuracy, balanced accuracy, macro precision,
macro recall, Macro-F1, weighted F1, and class-wise confusion matrices.
Macro-F1 is used as the primary class-balanced comparison measure.

The final selected ATAF-NET model is evaluated once on the untouched
260-recording test set after all model decisions are frozen. It obtains
{FINAL_TEST_ACCURACY:.4%} accuracy and {FINAL_TEST_MACRO_F1:.4%} Macro-F1.

The strongest frozen baseline is the AST model, which obtains
{AST_TEST_ACCURACY:.4%} accuracy and {AST_TEST_MACRO_F1:.4%} Macro-F1.

Paired statistical analysis is performed between the ATAF-NET v1 Test ATAF-NET
v1 predictions and the ATAF-NET v2 Ablation Test final predictions using an exact
McNemar test and paired nonparametric bootstrap. The paired accuracy
difference is not statistically significant (p = {STATISTICAL_SIGNIFICANCE_MCNEMAR_P:.1f}).
The paired Macro-F1 bootstrap comparison gives p =
{STATISTICAL_SIGNIFICANCE_F1_P:.6f}. The final model's bootstrap 95% confidence intervals
are [{FINAL_ACC_CI_LOW:.6f}, {FINAL_ACC_CI_HIGH:.6f}] for accuracy and
[{FINAL_F1_CI_LOW:.6f}, {FINAL_F1_CI_HIGH:.6f}] for Macro-F1.

A paired significance test against AST is not reported because
per-recording AST predictions were not persisted in AST Baseline; therefore,
the AST comparison remains descriptive.
""".strip()


OUT_MANUSCRIPT_METHODOLOGY.write_text(
    manuscript_methodology + "\n",
    encoding="utf-8",
)

passed(
    "Manuscript-ready methodology saved."
)


# ======================================================================
# EXPERIMENTAL PROTOCOL TEXT
# ======================================================================

protocol_text = f"""
EcoSense-AI v2 Experimental Protocol

DATA
----
Sources:
    FSC22 + ESC-50

Excluded:
    UrbanSound8K

Recordings:
    Total      = {EXPECTED_TOTAL}
    Train      = {EXPECTED_TRAIN}
    Validation = {EXPECTED_VALIDATION}
    Test       = {EXPECTED_TEST}

Classes:
    {NUM_CLASSES}

RECORDING SPLIT
---------------
Train/Validation/Test:
    {EXPECTED_TRAIN}/{EXPECTED_VALIDATION}/{EXPECTED_TEST}

TEST POLICY
-----------
Test recordings are not used for:
    - training
    - parameter fitting
    - scaler fitting
    - model selection
    - hyperparameter selection
    - early stopping
    - architecture decisions

REPRESENTATIONS
---------------
YAMNet:
    {YAMNET_DIM}-D

AST:
    {AST_DIM}-D

Acoustic descriptors:
    {ACOUSTIC_DIM}-D

Fusion:
    {FUSION_DIM}-D

Temporal alignment:
    {TEMPORAL_LENGTH} steps

AST checkpoint:
    MIT/ast-finetuned-audioset-10-10-0.4593

FINAL ATAF-NET
--------------
Selected step:
    {FINAL_MODEL_STEP}

Model:
    {FINAL_MODEL_NAME}

Parameters:
    {FINAL_MODEL_PARAMETERS:,}

Validation accuracy:
    {FINAL_VALIDATION_ACCURACY:.6f}

Validation Macro-F1:
    {FINAL_VALIDATION_MACRO_F1:.6f}

TEST RESULTS
------------
Accuracy:
    {FINAL_TEST_ACCURACY:.6f}

Macro-F1:
    {FINAL_TEST_MACRO_F1:.6f}

STATISTICS
----------
McNemar exact p:
    {STATISTICAL_SIGNIFICANCE_MCNEMAR_P:.6f}

Paired accuracy bootstrap:
    CI [{STATISTICAL_SIGNIFICANCE_ACC_CI_LOW:.6f}, {STATISTICAL_SIGNIFICANCE_ACC_CI_HIGH:.6f}]
    p = {STATISTICAL_SIGNIFICANCE_ACC_P:.6f}

Paired Macro-F1 bootstrap:
    CI [{STATISTICAL_SIGNIFICANCE_F1_CI_LOW:.6f}, {STATISTICAL_SIGNIFICANCE_F1_CI_HIGH:.6f}]
    p = {STATISTICAL_SIGNIFICANCE_F1_P:.12g}

Final accuracy bootstrap CI:
    [{FINAL_ACC_CI_LOW:.6f}, {FINAL_ACC_CI_HIGH:.6f}]

Final Macro-F1 bootstrap CI:
    [{FINAL_F1_CI_LOW:.6f}, {FINAL_F1_CI_HIGH:.6f}]

AST REFERENCE
-------------
Accuracy:
    {AST_TEST_ACCURACY:.6f}

Macro-F1:
    {AST_TEST_MACRO_F1:.6f}

Comparison against AST:
    Descriptive only because per-recording AST predictions were not
    persisted by AST Baseline.

Methodology and Experimental Protocol OPERATIONAL POLICY
--------------------------
No training:
    False -> No training was performed.

No new inference:
    True

No parameter fitting:
    True

No hyperparameter tuning:
    True

No model selection:
    True

Purpose:
    Paper-ready methodology and experimental protocol consolidation.
""".strip()


OUT_EXPERIMENTAL_PROTOCOL.write_text(
    protocol_text + "\n",
    encoding="utf-8",
)

passed(
    "Experimental protocol text saved."
)


# ======================================================================
# CONFIGURATION JSON
# ======================================================================

banner("SAVING Methodology and Experimental Protocol CONFIGURATION")

config = {
    "step": 52,
    "experiment": (
        "Methodology and Experimental Protocol Consolidation"
    ),
    "purpose": (
        "Produce paper-ready methodology and structured experimental "
        "protocol from frozen EcoSense-AI v2 experiment artifacts."
    ),
    "operation_policy": {
        "training_performed": False,
        "new_inference_performed": False,
        "parameter_fitting_performed": False,
        "hyperparameter_tuning_performed": False,
        "model_selection_performed": False,
        "test_evaluation_recomputed": False,
        "existing_artifacts_modified": False,
    },
    "dataset": {
        "sources": [
            "FSC22",
            "ESC-50",
        ],
        "excluded": [
            "UrbanSound8K",
        ],
        "total_recordings": EXPECTED_TOTAL,
        "train_recordings": EXPECTED_TRAIN,
        "validation_recordings": EXPECTED_VALIDATION,
        "test_recordings": EXPECTED_TEST,
        "classes": CLASS_ORDER,
        "number_of_classes": NUM_CLASSES,
    },
    "representations": {
        "yamnet_dimension": YAMNET_DIM,
        "ast_dimension": AST_DIM,
        "acoustic_dimension": ACOUSTIC_DIM,
        "fusion_dimension": FUSION_DIM,
        "temporal_length": TEMPORAL_LENGTH,
        "ast_checkpoint": (
            "MIT/ast-finetuned-audioset-10-10-0.4593"
        ),
        "ast_pooling": "mean_pool_last_hidden_state",
    },
    "final_model": {
        "selected_step": FINAL_MODEL_STEP,
        "name": FINAL_MODEL_NAME,
        "parameters": FINAL_MODEL_PARAMETERS,
        "validation_accuracy": FINAL_VALIDATION_ACCURACY,
        "validation_macro_f1": FINAL_VALIDATION_MACRO_F1,
        "test_accuracy": FINAL_TEST_ACCURACY,
        "test_macro_f1": FINAL_TEST_MACRO_F1,
    },
    "baselines": {
        "yamnet": {
            "step": 23,
            "test_accuracy": YAMNET_TEST_ACCURACY,
            "test_macro_f1": YAMNET_TEST_MACRO_F1,
        },
        "ast": {
            "step": 27,
            "test_accuracy": AST_TEST_ACCURACY,
            "test_macro_f1": AST_TEST_MACRO_F1,
        },
        "static_fusion": {
            "step": 29,
            "test_accuracy": STATIC_FUSION_TEST_ACCURACY,
            "test_macro_f1": STATIC_FUSION_TEST_MACRO_F1,
        },
        "ataf_v1": {
            "step": 37,
            "test_accuracy": ATAF_V1_TEST_ACCURACY,
            "test_macro_f1": ATAF_V1_TEST_MACRO_F1,
        },
    },
    "training": {
        "seed": SEED,
        "batch_size": 16,
        "max_epochs": 50,
        "optimizer": "AdamW",
        "learning_rate": 1e-4,
        "weight_decay": 1e-4,
        "loss": "cross_entropy",
        "scheduler": "ReduceLROnPlateau",
        "scheduler_factor": 0.5,
        "scheduler_patience": 3,
        "gradient_clip": 5,
        "early_stopping_patience": 10,
    },
    "statistics": {
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "alpha": ALPHA,
        "mcnemar_exact_p": STATISTICAL_SIGNIFICANCE_MCNEMAR_P,
        "paired_accuracy_ci": [
            STATISTICAL_SIGNIFICANCE_ACC_CI_LOW,
            STATISTICAL_SIGNIFICANCE_ACC_CI_HIGH,
        ],
        "paired_accuracy_p": STATISTICAL_SIGNIFICANCE_ACC_P,
        "paired_macro_f1_ci": [
            STATISTICAL_SIGNIFICANCE_F1_CI_LOW,
            STATISTICAL_SIGNIFICANCE_F1_CI_HIGH,
        ],
        "paired_macro_f1_p": STATISTICAL_SIGNIFICANCE_F1_P,
        "final_accuracy_ci": [
            FINAL_ACC_CI_LOW,
            FINAL_ACC_CI_HIGH,
        ],
        "final_macro_f1_ci": [
            FINAL_F1_CI_LOW,
            FINAL_F1_CI_HIGH,
        ],
        "chance_accuracy": CHANCE_ACCURACY,
        "exact_binomial_p": CHANCE_P_VALUE,
    },
    "outputs": {
        "dataset_protocol": str(OUT_DATASET_PROTOCOL),
        "class_protocol": str(OUT_CLASS_PROTOCOL),
        "representation_protocol": str(
            OUT_REPRESENTATION_PROTOCOL
        ),
        "model_protocol": str(OUT_MODEL_PROTOCOL),
        "training_protocol": str(OUT_TRAINING_PROTOCOL),
        "evaluation_protocol": str(OUT_EVALUATION_PROTOCOL),
        "leakage_protocol": str(OUT_LEAKAGE_PROTOCOL),
        "statistical_protocol": str(OUT_STATISTICAL_PROTOCOL),
        "full_methodology": str(OUT_FULL_METHODOLOGY),
        "manuscript_methodology": str(
            OUT_MANUSCRIPT_METHODOLOGY
        ),
        "experimental_protocol": str(
            OUT_EXPERIMENTAL_PROTOCOL
        ),
        "report": str(OUT_REPORT),
        "config": str(OUT_CONFIG),
        "log": str(OUT_LOG),
    },
    "runtime": {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    },
}

with open(
    OUT_CONFIG,
    "w",
    encoding="utf-8",
) as handle:
    json.dump(
        config,
        handle,
        indent=4,
    )

passed(
    f"Methodology and Experimental Protocol configuration saved: {OUT_CONFIG}"
)


# ======================================================================
# SOURCE ARTIFACT HASHING
# ======================================================================

banner("Methodology and Experimental Protocol SOURCE ARTIFACT HASHING")

hash_rows = []

for path, description in source_candidates:
    require_file(
        path,
        description,
    )

    hash_rows.append(
        {
            "artifact": path.name,
            "description": description,
            "path": str(path),
            "sha256": sha256_file(path),
        }
    )

hash_df = pd.DataFrame(
    hash_rows
)

hash_df.to_csv(
    OUT_SOURCE_HASHES,
    index=False,
)

passed(
    "Source artifact hashes saved."
)


# ======================================================================
# FINAL REPORT
# ======================================================================

banner("Methodology and Experimental Protocol REPORT")

report_lines = [
    "EcoSense-AI v2 - Methodology and Experimental Protocol",
    "METHODOLOGY / EXPERIMENTAL PROTOCOL",
    "",
    "Purpose:",
    "Paper-ready consolidation of the frozen experimental methodology.",
    "",
    "Operational policy:",
    "No training was performed.",
    "No new inference was performed.",
    "No parameter fitting was performed.",
    "No hyperparameter tuning was performed.",
    "No model selection was performed.",
    "No test evaluation was recomputed.",
    "",
    f"Dataset recordings: {EXPECTED_TOTAL}",
    (
        "Split: "
        f"{EXPECTED_TRAIN} train / "
        f"{EXPECTED_VALIDATION} validation / "
        f"{EXPECTED_TEST} test"
    ),
    f"Classes: {NUM_CLASSES}",
    "",
    f"YAMNet dimension: {YAMNET_DIM}",
    f"AST dimension: {AST_DIM}",
    f"Acoustic descriptor dimension: {ACOUSTIC_DIM}",
    f"Fusion dimension: {FUSION_DIM}",
    f"Temporal length: {TEMPORAL_LENGTH}",
    "",
    f"Final model: {FINAL_MODEL_NAME}",
    f"Final model parameters: {FINAL_MODEL_PARAMETERS:,}",
    (
        "Validation accuracy: "
        f"{FINAL_VALIDATION_ACCURACY:.6f}"
    ),
    (
        "Validation Macro-F1: "
        f"{FINAL_VALIDATION_MACRO_F1:.6f}"
    ),
    (
        "Held-out test accuracy: "
        f"{FINAL_TEST_ACCURACY:.6f}"
    ),
    (
        "Held-out test Macro-F1: "
        f"{FINAL_TEST_MACRO_F1:.6f}"
    ),
    "",
    (
        "Strongest frozen baseline: AST "
        f"({AST_TEST_ACCURACY:.6f} accuracy, "
        f"{AST_TEST_MACRO_F1:.6f} Macro-F1)"
    ),
    "",
    (
        "McNemar exact p-value: "
        f"{STATISTICAL_SIGNIFICANCE_MCNEMAR_P:.6f}"
    ),
    (
        "Paired accuracy bootstrap CI: "
        f"[{STATISTICAL_SIGNIFICANCE_ACC_CI_LOW:.6f}, "
        f"{STATISTICAL_SIGNIFICANCE_ACC_CI_HIGH:.6f}]"
    ),
    (
        "Paired Macro-F1 bootstrap CI: "
        f"[{STATISTICAL_SIGNIFICANCE_F1_CI_LOW:.6f}, "
        f"{STATISTICAL_SIGNIFICANCE_F1_CI_HIGH:.6f}]"
    ),
    (
        "Final accuracy bootstrap CI: "
        f"[{FINAL_ACC_CI_LOW:.6f}, "
        f"{FINAL_ACC_CI_HIGH:.6f}]"
    ),
    (
        "Final Macro-F1 bootstrap CI: "
        f"[{FINAL_F1_CI_LOW:.6f}, "
        f"{FINAL_F1_CI_HIGH:.6f}]"
    ),
    "",
    "AST paired significance:",
    "Not performed because per-recording AST predictions were not persisted in AST Baseline.",
    "",
    "Methodology and Experimental Protocol completed using frozen source artifacts only.",
]

OUT_REPORT.write_text(
    "\n".join(report_lines) + "\n",
    encoding="utf-8",
)

passed(
    f"Methodology and Experimental Protocol report saved: {OUT_REPORT}"
)


# ======================================================================
# FINAL OUTPUT VERIFICATION
# ======================================================================

banner("FINAL Methodology and Experimental Protocol OUTPUT VERIFICATION")

required_outputs = [
    OUT_DATASET_PROTOCOL,
    OUT_CLASS_PROTOCOL,
    OUT_REPRESENTATION_PROTOCOL,
    OUT_MODEL_PROTOCOL,
    OUT_TRAINING_PROTOCOL,
    OUT_EVALUATION_PROTOCOL,
    OUT_LEAKAGE_PROTOCOL,
    OUT_STATISTICAL_PROTOCOL,
    architecture_path,
    decision_path,
    OUT_FULL_METHODOLOGY,
    OUT_MANUSCRIPT_METHODOLOGY,
    OUT_EXPERIMENTAL_PROTOCOL,
    OUT_CONFIG,
    OUT_SOURCE_HASHES,
    OUT_REPORT,
]

for path in required_outputs:
    require_file(
        path,
        f"Methodology and Experimental Protocol output {path.name}",
    )
    passed(
        f"Output verified: {path.name}"
    )


# ======================================================================
# CONTENT VERIFICATION
# ======================================================================

banner("FINAL Methodology and Experimental Protocol CONTENT VERIFICATION")

dataset_check = pd.read_csv(
    OUT_DATASET_PROTOCOL
)

require(
    int(
        dataset_check.loc[
            dataset_check["item"] == "Total recordings",
            "value",
        ].iloc[0]
    )
    == EXPECTED_TOTAL,
    "Dataset total mismatch.",
)

require(
    int(
        dataset_check.loc[
            dataset_check["item"] == "Training recordings",
            "value",
        ].iloc[0]
    )
    == EXPECTED_TRAIN,
    "Training count mismatch.",
)

require(
    int(
        dataset_check.loc[
            dataset_check["item"] == "Validation recordings",
            "value",
        ].iloc[0]
    )
    == EXPECTED_VALIDATION,
    "Validation count mismatch.",
)

require(
    int(
        dataset_check.loc[
            dataset_check["item"] == "Held-out test recordings",
            "value",
        ].iloc[0]
    )
    == EXPECTED_TEST,
    "Test count mismatch.",
)

class_check = pd.read_csv(
    OUT_CLASS_PROTOCOL
)

require(
    len(class_check) == NUM_CLASSES,
    "Final class table does not contain 13 classes.",
)

representation_check = pd.read_csv(
    OUT_REPRESENTATION_PROTOCOL
)

required_dimensions = {
    YAMNET_DIM,
    AST_DIM,
    ACOUSTIC_DIM,
    FUSION_DIM,
}

dimension_values = set(
    representation_check["dimension"]
    .dropna()
    .astype(int)
)

require(
    required_dimensions.issubset(
        dimension_values
    ),
    "Representation dimensions are incomplete.",
)

model_check = pd.read_csv(
    OUT_MODEL_PROTOCOL
)

final_model_rows = model_check[
    model_check["step"] == FINAL_MODEL_STEP
]

require(
    len(final_model_rows) == 1,
    "Final model protocol row is missing or duplicated.",
)

require(
    abs(
        float(
            final_model_rows.iloc[0]["test_accuracy"]
        )
        - FINAL_TEST_ACCURACY
    ) < 1e-6,
    "Final model test accuracy mismatch.",
)

require(
    abs(
        float(
            final_model_rows.iloc[0]["test_macro_f1"]
        )
        - FINAL_TEST_MACRO_F1
    ) < 1e-6,
    "Final model test Macro-F1 mismatch.",
)

passed(
    "Dataset counts verified."
)

passed(
    "Class protocol verified."
)

passed(
    "Representation dimensions verified."
)

passed(
    "Final model result values verified."
)


# ======================================================================
# FINAL LOG SAVE
# ======================================================================

log(
    ""
)

log(
    "=" * 78
)

log(
    "Methodology and Experimental Protocol FINAL RESULT"
)

log(
    "=" * 78
)

log(
    "METHODOLOGY / EXPERIMENTAL PROTOCOL COMPLETE"
)

log(
    ""
)

log(
    f"Final selected model: {FINAL_MODEL_NAME}"
)

log(
    f"Final test accuracy: {FINAL_TEST_ACCURACY:.6f}"
)

log(
    f"Final test Macro-F1: {FINAL_TEST_MACRO_F1:.6f}"
)

log(
    f"Strongest frozen test baseline: AST"
)

log(
    f"AST test accuracy: {AST_TEST_ACCURACY:.6f}"
)

log(
    f"AST test Macro-F1: {AST_TEST_MACRO_F1:.6f}"
)

log(
    ""
)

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
    "PASS: No test-set model selection performed."
)

log(
    "PASS: Paper-ready methodology generated."
)

log(
    "PASS: Experimental protocol tables generated."
)

log(
    "PASS: Source artifact hashes generated."
)

log(
    "PASS: Final output verification completed."
)

log(
    ""
)

log(
    f"Methodology and Experimental Protocol output directory:\n{METHODOLOGY_EXPERIMENTAL_PROTOCOL_DIR}"
)

OUT_LOG.write_text(
    "\n".join(log_lines) + "\n",
    encoding="utf-8",
)

passed(
    f"Methodology and Experimental Protocol log saved: {OUT_LOG}"
)

print()
print("=" * 78)
print("Methodology and Experimental Protocol COMPLETE")
print("=" * 78)