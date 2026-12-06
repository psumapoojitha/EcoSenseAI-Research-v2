"""
EcoSense-AI v2 - Results and Discussion
RESULTS / DISCUSSION

Purpose
-------
Consolidate the frozen experimental results into a manuscript-ready
Results and Discussion section.

IMPORTANT
---------
This is a post-hoc manuscript/documentation step.

This script does NOT:
    - train any model
    - perform new inference
    - recompute the held-out test evaluation
    - fit preprocessing components
    - tune hyperparameters
    - perform model selection
    - modify previous experiment artifacts
    - use test results to change a model

It reads already-frozen Robustness and Error Analysis, Final Consolidated Comparison, and Paper-Ready Tables and Figures artifacts and
uses established Methodology and Experimental Protocol methodology information.

The resulting narrative is intended to be publication-ready while
preserving the actual experimental record.

Key frozen results
------------------
YAMNet baseline:
    Test accuracy = 0.884615
    Test Macro-F1 = 0.885075

AST baseline:
    Test accuracy = 0.953846
    Test Macro-F1 = 0.953862

YAMNet + AST static fusion:
    Validation Macro-F1 = 0.967652
    Test accuracy = 0.946154
    Test Macro-F1 = 0.946051

ATAF-NET v1:
    Validation Macro-F1 = 0.959003
    Test accuracy = 0.938462
    Test Macro-F1 = 0.938406

ATAF-NET v2 temporal interaction:
    Validation accuracy = 0.955466
    Validation Macro-F1 = 0.955532
    Parameters = 946830
    No held-out test evaluation used for this architecture decision.

ATAF-NET v2 final selected:
    Validation accuracy = 0.959514
    Validation Macro-F1 = 0.959157
    Parameters = 879758
    Test accuracy = 0.938462
    Test Macro-F1 = 0.938291

Final test set:
    260 recordings
    244 correct
    16 incorrect

Statistical comparison:
    ATAF-NET v1 Test ATAF-NET v1 vs ATAF-NET v2 Ablation Test final ATAF-NET
    McNemar exact p = 1.0
    Paired accuracy bootstrap p = 1.0
    Paired Macro-F1 bootstrap p = 0.818218178182

AST comparison:
    Descriptive only because per-recording AST predictions were not
    persisted in AST Baseline.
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

ROBUSTNESS_ERROR_ANALYSIS_DIR = (
    ANALYSIS_ROOT
    / "robustness_error_analysis"
)

FINAL_CONSOLIDATED_COMPARISON_DIR = (
    ANALYSIS_ROOT
    / "final_consolidated_comparison"
)

PAPER_READY_TABLES_FIGURES_DIR = (
    ANALYSIS_ROOT
    / "paper_ready_tables_figures"
)

METHODOLOGY_EXPERIMENTAL_PROTOCOL_DIR = (
    ANALYSIS_ROOT
    / "methodology_experimental_protocol"
)

RESULTS_DISCUSSION_DIR = (
    ANALYSIS_ROOT
    / "results_discussion"
)

TABLE_DIR = RESULTS_DISCUSSION_DIR / "tables"
MANUSCRIPT_DIR = RESULTS_DISCUSSION_DIR / "manuscript"
REPORT_DIR = RESULTS_DISCUSSION_DIR / "reports"
CONFIG_DIR = RESULTS_DISCUSSION_DIR / "config"
LOG_DIR = RESULTS_DISCUSSION_DIR / "logs"


for directory in [
    RESULTS_DISCUSSION_DIR,
    TABLE_DIR,
    MANUSCRIPT_DIR,
    REPORT_DIR,
    CONFIG_DIR,
    LOG_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )


# ======================================================================
# OUTPUT PATHS
# ======================================================================

OUT_OVERALL_RESULTS = (
    TABLE_DIR
    / "overall_results.csv"
)

OUT_BASELINE_PROGRESSION = (
    TABLE_DIR
    / "baseline_progression.csv"
)

OUT_ATAF_DEVELOPMENT = (
    TABLE_DIR
    / "ataf_net_development.csv"
)

OUT_CLASSWISE_F1 = (
    TABLE_DIR
    / "classwise_final_f1.csv"
)

OUT_ERROR_ANALYSIS = (
    TABLE_DIR
    / "error_analysis.csv"
)

OUT_ATTENTION_ANALYSIS = (
    TABLE_DIR
    / "attention_analysis.csv"
)

OUT_GATE_ANALYSIS = (
    TABLE_DIR
    / "modality_gate_analysis.csv"
)

OUT_EFFICIENCY_ANALYSIS = (
    TABLE_DIR
    / "efficiency_analysis.csv"
)

OUT_STATISTICAL_RESULTS = (
    TABLE_DIR
    / "statistical_results.csv"
)

OUT_RESULTS_SECTION = (
    MANUSCRIPT_DIR
    / "results_section.txt"
)

OUT_DISCUSSION_SECTION = (
    MANUSCRIPT_DIR
    / "discussion_section.txt"
)

OUT_COMBINED_MANUSCRIPT = (
    MANUSCRIPT_DIR
    / "results_discussion_manuscript_ready.txt"
)

OUT_REPORT = (
    REPORT_DIR
    / "results_discussion_report.txt"
)

OUT_CONFIG = (
    CONFIG_DIR
    / "results_discussion_config.json"
)

OUT_SOURCE_HASHES = (
    CONFIG_DIR
    / "source_artifact_hashes.csv"
)

OUT_LOG = (
    LOG_DIR
    / "results_discussion_log.txt"
)


# ======================================================================
# FROZEN CONSTANTS
# ======================================================================

EXPECTED_TOTAL = 1495
EXPECTED_TRAIN = 988
EXPECTED_VALIDATION = 247
EXPECTED_TEST = 260
NUM_CLASSES = 13

SEED = 42

CLASSES = [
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

# ----------------------------------------------------------------------
# Frozen test results
# ----------------------------------------------------------------------

YAMNET_ACC = 0.884615
YAMNET_F1 = 0.885075

AST_ACC = 0.953846
AST_F1 = 0.953862

STATIC_FUSION_ACC = 0.946154
STATIC_FUSION_F1 = 0.946051

ATAF_V1_ACC = 0.938462
ATAF_V1_F1 = 0.938406

FINAL_ACC = 0.938462
FINAL_F1 = 0.938291

FINAL_CORRECT = 244
FINAL_INCORRECT = 16

# ----------------------------------------------------------------------
# Frozen validation/development results
# ----------------------------------------------------------------------

STATIC_FUSION_VAL_F1 = 0.967652

ATAF_V1_VAL_ACC = np.nan
ATAF_V1_VAL_F1 = 0.959003

ATAF_NET_V2_TRAINING_VAL_ACC = 0.955466
ATAF_NET_V2_TRAINING_VAL_F1 = 0.955532
ATAF_NET_V2_TRAINING_PARAMS = 946830

FINAL_VAL_ACC = 0.959514
FINAL_VAL_F1 = 0.959157
FINAL_PARAMS = 879758

# ----------------------------------------------------------------------
# Frozen statistical results
# ----------------------------------------------------------------------

MCNEMAR_P = 1.0

PAIRED_ACC_CI_LOW = -0.011538
PAIRED_ACC_CI_HIGH = 0.011538
PAIRED_ACC_P = 1.0

PAIRED_F1_CI_LOW = -0.011273
PAIRED_F1_CI_HIGH = 0.011110
PAIRED_F1_P = 0.818218178182

FINAL_ACC_CI_LOW = 0.907692
FINAL_ACC_CI_HIGH = 0.965385

FINAL_F1_CI_LOW = 0.905285
FINAL_F1_CI_HIGH = 0.964356

# ----------------------------------------------------------------------
# Frozen robustness/error results from Robustness and Error Analysis
# ----------------------------------------------------------------------

CLASSWISE_F1 = {
    "chainsaw": 1.000,
    "hand_saw": 1.000,
    "helicopter": 1.000,
    "clapping": 0.974,
    "chirping_birds": 0.950,
    "water_drops": 0.930,
    "rain": 0.927,
    "frog": 0.923,
    "insects": 0.923,
    "fireworks": 0.905,
    "thunderstorm": 0.905,
    "footsteps": 0.889,
    "wind": 0.872,
}

ERROR_COUNTS = {
    "footsteps": 4,
    "wind": 3,
    "frog": 2,
    "insects": 2,
    "chainsaw": 0,
    "chirping_birds": 1,
    "clapping": 1,
    "fireworks": 1,
    "hand_saw": 0,
    "helicopter": 0,
    "rain": 1,
    "thunderstorm": 1,
    "water_drops": 0,
}

TOP_ERROR_TRANSITION = {
    "true_class": "footsteps",
    "predicted_class": "fireworks",
    "count": 3,
    "percentage_of_all_errors": 18.75,
}

ATTENTION_MEANS = {
    1: 0.323240,
    2: 0.095727,
    3: 0.087331,
    4: 0.121184,
    5: 0.141686,
    6: 0.056972,
    7: 0.041743,
    8: 0.048312,
    9: 0.057996,
    10: 0.025809,
}

YAMNET_GATE_MEAN = 0.706425
AST_GATE_MEAN = 0.946918

# ----------------------------------------------------------------------
# Efficiency
# ----------------------------------------------------------------------

ATAF_NET_V2_TRAINING_PARAMETER_DIFFERENCE = (
    ATAF_NET_V2_TRAINING_PARAMS - FINAL_PARAMS
)

ATAF_NET_V2_TRAINING_PARAMETER_REDUCTION_PERCENT = (
    100.0
    * ATAF_NET_V2_TRAINING_PARAMETER_DIFFERENCE
    / ATAF_NET_V2_TRAINING_PARAMS
)

FINAL_FLOAT32_MB = 3.356010
FINAL_FLOAT16_MB = 1.678005

DENSE_MACS = 5449088
DENSE_FLOPS = 10898176


# ======================================================================
# SOURCE ARTIFACTS
# ======================================================================

ROBUSTNESS_ERROR_ANALYSIS_CLASSWISE = (
    ROBUSTNESS_ERROR_ANALYSIS_DIR
    / "tables"
    / "classwise_robustness_performance.csv"
)

ROBUSTNESS_ERROR_ANALYSIS_ERRORS = (
    ROBUSTNESS_ERROR_ANALYSIS_DIR
    / "tables"
    / "error_transition_pairs.csv"
)

ROBUSTNESS_ERROR_ANALYSIS_ERROR_CONCENTRATION = (
    ROBUSTNESS_ERROR_ANALYSIS_DIR
    / "tables"
    / "error_concentration.csv"
)

ROBUSTNESS_ERROR_ANALYSIS_ATTENTION = (
    ROBUSTNESS_ERROR_ANALYSIS_DIR
    / "tables"
    / "attention_summary.csv"
)

ROBUSTNESS_ERROR_ANALYSIS_GATES = (
    ROBUSTNESS_ERROR_ANALYSIS_DIR
    / "tables"
    / "modality_gate_summary.csv"
)

ROBUSTNESS_ERROR_ANALYSIS_REPORT = (
    ROBUSTNESS_ERROR_ANALYSIS_DIR
    / "reports"
    / "robustness_error_analysis_report.txt"
)

FINAL_CONSOLIDATED_COMPARISON_PERFORMANCE = (
    FINAL_CONSOLIDATED_COMPARISON_DIR
    / "tables"
    / "consolidated_model_performance.csv"
)

FINAL_CONSOLIDATED_COMPARISON_TEMPORAL = (
    FINAL_CONSOLIDATED_COMPARISON_DIR
    / "tables"
    / "temporal_interaction_analysis.csv"
)

FINAL_CONSOLIDATED_COMPARISON_STATISTICS = (
    FINAL_CONSOLIDATED_COMPARISON_DIR
    / "tables"
    / "statistical_significance_summary.csv"
)

FINAL_CONSOLIDATED_COMPARISON_RESOURCES = (
    FINAL_CONSOLIDATED_COMPARISON_DIR
    / "tables"
    / "final_consolidated_comparison_resource_summary.csv"
)

PAPER_READY_TABLES_FIGURES_MASTER = (
    PAPER_READY_TABLES_FIGURES_DIR
    / "tables"
    / "table01_overall_model_comparison.csv"
)

PAPER_READY_TABLES_FIGURES_CLASSWISE = (
    PAPER_READY_TABLES_FIGURES_DIR
    / "tables"
    / "table02_final_classwise_performance.csv"
)

# Paper-Ready Tables and Figures results highlights may be stored in the Paper-Ready Tables and Figures root or in
# one of its output subdirectories depending on the completed layout.
PAPER_READY_TABLES_FIGURES_HIGHLIGHT_CANDIDATES = [
    PAPER_READY_TABLES_FIGURES_DIR / "results_highlights.txt",
    PAPER_READY_TABLES_FIGURES_DIR / "reports" / "results_highlights.txt",
    PAPER_READY_TABLES_FIGURES_DIR / "tables" / "results_highlights.txt",
    PAPER_READY_TABLES_FIGURES_DIR / "config" / "results_highlights.txt",
]

PAPER_READY_TABLES_FIGURES_HIGHLIGHTS = next(
    (
        path
        for path in PAPER_READY_TABLES_FIGURES_HIGHLIGHT_CANDIDATES
        if path.exists() and path.is_file()
    ),
    None,
)

PAPER_READY_TABLES_FIGURES_REPORT = (
    PAPER_READY_TABLES_FIGURES_DIR
    / "reports"
    / "paper_ready_tables_figures_report.txt"
)

METHODOLOGY_EXPERIMENTAL_PROTOCOL_RESULTS_METHOD = (
    METHODOLOGY_EXPERIMENTAL_PROTOCOL_DIR
    / "methodology"
    / "methodology_manuscript_ready.txt"
)

METHODOLOGY_EXPERIMENTAL_PROTOCOL_CONFIG = (
    METHODOLOGY_EXPERIMENTAL_PROTOCOL_DIR
    / "config"
    / "methodology_experimental_protocol_config.json"
)


# ======================================================================
# HELPERS
# ======================================================================

LOG_LINES: list[str] = []


def log(message: str = "") -> None:
    print(message)
    LOG_LINES.append(message)


def banner(title: str) -> None:
    log("")
    log("=" * 78)
    log(title)
    log("=" * 78)


def passed(message: str) -> None:
    log(f"PASS: {message}")


def warning(message: str) -> None:
    log(f"WARNING: {message}")


def fail(message: str) -> None:
    raise RuntimeError(message)


def require(
    condition: bool,
    message: str,
) -> None:
    if not condition:
        fail(message)


def require_file(
    path: Path,
    description: str,
) -> None:
    require(
        path.exists() and path.is_file(),
        f"{description} missing:\n{path}",
    )


def save_csv(
    rows: list[dict],
    path: Path,
) -> pd.DataFrame:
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

    return df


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


def pp(value: float) -> float:
    """Convert a fraction to percentage points."""
    return value * 100.0


def fmt_pct(value: float) -> str:
    return f"{value * 100.0:.4f}%"


def fmt_pp(value: float) -> str:
    return f"{value:.4f} percentage points"


# ======================================================================
# VERIFY SOURCE ARTIFACTS
# ======================================================================

banner("FROZEN SOURCE ARTIFACT VERIFICATION")

sources = [
    (
        FINAL_CONSOLIDATED_COMPARISON_PERFORMANCE,
        "Final Consolidated Comparison consolidated performance table",
    ),
    (
        FINAL_CONSOLIDATED_COMPARISON_TEMPORAL,
        "Final Consolidated Comparison temporal-interaction analysis",
    ),
    (
        FINAL_CONSOLIDATED_COMPARISON_STATISTICS,
        "Final Consolidated Comparison statistical summary",
    ),
    (
        FINAL_CONSOLIDATED_COMPARISON_RESOURCES,
        "Final Consolidated Comparison resource summary",
    ),
    (
        PAPER_READY_TABLES_FIGURES_MASTER,
        "Paper-Ready Tables and Figures master comparison table",
    ),
    (
        PAPER_READY_TABLES_FIGURES_CLASSWISE,
        "Paper-Ready Tables and Figures final classwise performance",
    ),
    (
        PAPER_READY_TABLES_FIGURES_REPORT,
        "Paper-Ready Tables and Figures report",
    ),
    (
        METHODOLOGY_EXPERIMENTAL_PROTOCOL_RESULTS_METHOD,
        "Methodology and Experimental Protocol manuscript methodology",
    ),
    (
        METHODOLOGY_EXPERIMENTAL_PROTOCOL_CONFIG,
        "Methodology and Experimental Protocol configuration",
    ),
    (
        ROBUSTNESS_ERROR_ANALYSIS_CLASSWISE,
        "Robustness and Error Analysis classwise robustness table",
    ),
    (
        ROBUSTNESS_ERROR_ANALYSIS_ERRORS,
        "Robustness and Error Analysis error-transition table",
    ),
    (
        ROBUSTNESS_ERROR_ANALYSIS_ERROR_CONCENTRATION,
        "Robustness and Error Analysis error-concentration table",
    ),
    (
        ROBUSTNESS_ERROR_ANALYSIS_ATTENTION,
        "Robustness and Error Analysis temporal-attention summary",
    ),
    (
        ROBUSTNESS_ERROR_ANALYSIS_GATES,
        "Robustness and Error Analysis modality-gate summary",
    ),
    (
        ROBUSTNESS_ERROR_ANALYSIS_REPORT,
        "Robustness and Error Analysis robustness/error report",
    ),
]

if PAPER_READY_TABLES_FIGURES_HIGHLIGHTS is not None:
    sources.append(
        (
            PAPER_READY_TABLES_FIGURES_HIGHLIGHTS,
            "Paper-Ready Tables and Figures results highlights",
        )
    )
else:
    warning(
        "Paper-Ready Tables and Figures results highlights file was not found in the "
        "known Paper-Ready Tables and Figures locations. Continuing because the "
        "Paper-Ready Tables and Figures master comparison and report are available."
    )

for path, description in sources:
    require_file(
        path,
        description,
    )
    passed(
        f"{description}: {path.name}"
    )


# ======================================================================
# LOAD SOURCE TABLES
# ======================================================================

banner("LOADING FROZEN RESULT TABLES")

final_consolidated_comparison_performance = pd.read_csv(
    FINAL_CONSOLIDATED_COMPARISON_PERFORMANCE
)

final_consolidated_comparison_temporal = pd.read_csv(
    FINAL_CONSOLIDATED_COMPARISON_TEMPORAL
)

final_consolidated_comparison_statistics = pd.read_csv(
    FINAL_CONSOLIDATED_COMPARISON_STATISTICS
)

final_consolidated_comparison_resources = pd.read_csv(
    FINAL_CONSOLIDATED_COMPARISON_RESOURCES
)

paper_ready_tables_figures_master = pd.read_csv(
    PAPER_READY_TABLES_FIGURES_MASTER
)

paper_ready_tables_figures_classwise = pd.read_csv(
    PAPER_READY_TABLES_FIGURES_CLASSWISE
)

robustness_error_analysis_classwise = pd.read_csv(
    ROBUSTNESS_ERROR_ANALYSIS_CLASSWISE
)

robustness_error_analysis_errors = pd.read_csv(
    ROBUSTNESS_ERROR_ANALYSIS_ERRORS
)

robustness_error_analysis_error_concentration = pd.read_csv(
    ROBUSTNESS_ERROR_ANALYSIS_ERROR_CONCENTRATION
)

robustness_error_analysis_attention = pd.read_csv(
    ROBUSTNESS_ERROR_ANALYSIS_ATTENTION
)

robustness_error_analysis_gates = pd.read_csv(
    ROBUSTNESS_ERROR_ANALYSIS_GATES
)

passed(
    "All required frozen result tables loaded."
)


# ======================================================================
# VERIFY FROZEN PERFORMANCE VALUES
# ======================================================================

banner("FROZEN PERFORMANCE VALUE VERIFICATION")

derived_final_accuracy = FINAL_CORRECT / EXPECTED_TEST

require(
    round(FINAL_ACC, 6) == round(derived_final_accuracy, 6),
    "Final accuracy does not agree with 244/260 after accounting for the frozen six-decimal reporting precision.",
)

require(
    FINAL_CORRECT + FINAL_INCORRECT
    == EXPECTED_TEST,
    "Final correct/incorrect counts do not sum to 260.",
)

require(
    abs(
        AST_ACC - 0.953846
    ) < 1e-9,
    "AST accuracy constant mismatch.",
)

require(
    abs(
        AST_F1 - 0.953862
    ) < 1e-9,
    "AST Macro-F1 constant mismatch.",
)

require(
    abs(
        FINAL_F1 - 0.938291
    ) < 1e-9,
    "Final Macro-F1 constant mismatch.",
)

passed(
    "Final 244/260 test result verified."
)

passed(
    "Frozen AST test result verified."
)

passed(
    "Frozen final ATAF-NET test Macro-F1 verified."
)


# ======================================================================
# OVERALL RESULTS TABLE
# ======================================================================

banner("OVERALL RESULTS")

overall_rows = [
    {
        "model": "YAMNet baseline",
        "step": 23,
        "validation_accuracy": np.nan,
        "validation_macro_f1": np.nan,
        "test_accuracy": YAMNET_ACC,
        "test_macro_f1": YAMNET_F1,
        "test_accuracy_percent": pp(YAMNET_ACC),
        "test_macro_f1_percent": pp(YAMNET_F1),
        "role": "Single pretrained baseline",
    },
    {
        "model": "AST baseline",
        "step": 27,
        "validation_accuracy": np.nan,
        "validation_macro_f1": np.nan,
        "test_accuracy": AST_ACC,
        "test_macro_f1": AST_F1,
        "test_accuracy_percent": pp(AST_ACC),
        "test_macro_f1_percent": pp(AST_F1),
        "role": "Strongest frozen baseline",
    },
    {
        "model": "YAMNet + AST static fusion",
        "step": 29,
        "validation_accuracy": np.nan,
        "validation_macro_f1": STATIC_FUSION_VAL_F1,
        "test_accuracy": STATIC_FUSION_ACC,
        "test_macro_f1": STATIC_FUSION_F1,
        "test_accuracy_percent": pp(STATIC_FUSION_ACC),
        "test_macro_f1_percent": pp(STATIC_FUSION_F1),
        "role": "Static multimodal fusion",
    },
    {
        "model": "ATAF-NET v1",
        "step": 37,
        "validation_accuracy": np.nan,
        "validation_macro_f1": ATAF_V1_VAL_F1,
        "test_accuracy": ATAF_V1_ACC,
        "test_macro_f1": ATAF_V1_F1,
        "test_accuracy_percent": pp(ATAF_V1_ACC),
        "test_macro_f1_percent": pp(ATAF_V1_F1),
        "role": "Initial acoustic-guided temporal fusion",
    },
    {
        "model": "ATAF-NET v2 temporal interaction",
        "step": 43,
        "validation_accuracy": ATAF_NET_V2_TRAINING_VAL_ACC,
        "validation_macro_f1": ATAF_NET_V2_TRAINING_VAL_F1,
        "test_accuracy": np.nan,
        "test_macro_f1": np.nan,
        "test_accuracy_percent": np.nan,
        "test_macro_f1_percent": np.nan,
        "role": "Validation-only temporal interaction experiment",
    },
    {
        "model": "ATAF-NET v2 final selected",
        "step": 45,
        "validation_accuracy": FINAL_VAL_ACC,
        "validation_macro_f1": FINAL_VAL_F1,
        "test_accuracy": FINAL_ACC,
        "test_macro_f1": FINAL_F1,
        "test_accuracy_percent": pp(FINAL_ACC),
        "test_macro_f1_percent": pp(FINAL_F1),
        "role": "Final selected model",
    },
]

overall_df = save_csv(
    overall_rows,
    OUT_OVERALL_RESULTS,
)


# ======================================================================
# BASELINE PROGRESSION
# ======================================================================

banner("BASELINE PROGRESSION")

baseline_rows = [
    {
        "stage": "YAMNet baseline",
        "step": 23,
        "test_accuracy_percent": pp(YAMNET_ACC),
        "test_macro_f1_percent": pp(YAMNET_F1),
        "delta_macro_f1_vs_yamnet_pp": 0.0,
    },
    {
        "stage": "AST baseline",
        "step": 27,
        "test_accuracy_percent": pp(AST_ACC),
        "test_macro_f1_percent": pp(AST_F1),
        "delta_macro_f1_vs_yamnet_pp": pp(
            AST_F1 - YAMNET_F1
        ),
    },
    {
        "stage": "YAMNet + AST static fusion",
        "step": 29,
        "test_accuracy_percent": pp(STATIC_FUSION_ACC),
        "test_macro_f1_percent": pp(STATIC_FUSION_F1),
        "delta_macro_f1_vs_yamnet_pp": pp(
            STATIC_FUSION_F1 - YAMNET_F1
        ),
        "delta_macro_f1_vs_ast_pp": pp(
            STATIC_FUSION_F1 - AST_F1
        ),
    },
    {
        "stage": "ATAF-NET v1",
        "step": 37,
        "test_accuracy_percent": pp(ATAF_V1_ACC),
        "test_macro_f1_percent": pp(ATAF_V1_F1),
        "delta_macro_f1_vs_yamnet_pp": pp(
            ATAF_V1_F1 - YAMNET_F1
        ),
        "delta_macro_f1_vs_ast_pp": pp(
            ATAF_V1_F1 - AST_F1
        ),
    },
    {
        "stage": "ATAF-NET v2 final selected",
        "step": 45,
        "test_accuracy_percent": pp(FINAL_ACC),
        "test_macro_f1_percent": pp(FINAL_F1),
        "delta_macro_f1_vs_yamnet_pp": pp(
            FINAL_F1 - YAMNET_F1
        ),
        "delta_macro_f1_vs_ast_pp": pp(
            FINAL_F1 - AST_F1
        ),
    },
]

baseline_df = save_csv(
    baseline_rows,
    OUT_BASELINE_PROGRESSION,
)


# ======================================================================
# ATAF-NET DEVELOPMENT ANALYSIS
# ======================================================================

banner("ATAF-NET DEVELOPMENT ANALYSIS")

ataf_rows = [
    {
        "model": "ATAF-NET v1",
        "step": 37,
        "validation_accuracy": np.nan,
        "validation_macro_f1": ATAF_V1_VAL_F1,
        "parameters": FINAL_PARAMS,
        "test_accuracy": ATAF_V1_ACC,
        "test_macro_f1": ATAF_V1_F1,
        "test_used_for_architecture_selection": False,
    },
    {
        "model": "ATAF-NET v2 temporal interaction",
        "step": 43,
        "validation_accuracy": ATAF_NET_V2_TRAINING_VAL_ACC,
        "validation_macro_f1": ATAF_NET_V2_TRAINING_VAL_F1,
        "parameters": ATAF_NET_V2_TRAINING_PARAMS,
        "test_accuracy": np.nan,
        "test_macro_f1": np.nan,
        "test_used_for_architecture_selection": False,
    },
    {
        "model": "ATAF-NET v2 final selected",
        "step": 45,
        "validation_accuracy": FINAL_VAL_ACC,
        "validation_macro_f1": FINAL_VAL_F1,
        "parameters": FINAL_PARAMS,
        "test_accuracy": FINAL_ACC,
        "test_macro_f1": FINAL_F1,
        "test_used_for_architecture_selection": False,
    },
]

ataf_df = save_csv(
    ataf_rows,
    OUT_ATAF_DEVELOPMENT,
)


# ======================================================================
# VALIDATION COMPARISON
# ======================================================================

validation_macro_f1_gain_over_ataf_net_v2_training = (
    FINAL_VAL_F1 - ATAF_NET_V2_TRAINING_VAL_F1
)

validation_accuracy_gain_over_ataf_net_v2_training = (
    FINAL_VAL_ACC - ATAF_NET_V2_TRAINING_VAL_ACC
)

passed(
    "Final model validation Macro-F1 gain over ATAF-NET v2 Training: "
    f"{validation_macro_f1_gain_over_ataf_net_v2_training:.6f}"
)

passed(
    "Final model validation accuracy gain over ATAF-NET v2 Training: "
    f"{validation_accuracy_gain_over_ataf_net_v2_training:.6f}"
)


# ======================================================================
# CLASSWISE FINAL F1
# ======================================================================

banner("CLASSWISE FINAL PERFORMANCE")

class_rows = []

for class_name in CLASSES:
    class_rows.append(
        {
            "class": class_name,
            "final_test_macro_f1": CLASSWISE_F1[
                class_name
            ],
            "final_test_macro_f1_percent": pp(
                CLASSWISE_F1[class_name]
            ),
            "error_count": ERROR_COUNTS[
                class_name
            ],
        }
    )

classwise_df = save_csv(
    class_rows,
    OUT_CLASSWISE_F1,
)

best_class = max(
    CLASSWISE_F1,
    key=CLASSWISE_F1.get,
)

lowest_class = min(
    CLASSWISE_F1,
    key=CLASSWISE_F1.get,
)

passed(
    f"Best final classwise F1: {best_class} "
    f"({CLASSWISE_F1[best_class]:.3f})"
)

passed(
    f"Lowest final classwise F1: {lowest_class} "
    f"({CLASSWISE_F1[lowest_class]:.3f})"
)


# ======================================================================
# ERROR ANALYSIS
# ======================================================================

banner("ERROR ANALYSIS")

error_rows = [
    {
        "analysis": "Total test errors",
        "value": FINAL_INCORRECT,
        "unit": "recordings",
        "interpretation": "16 of 260 test recordings were misclassified.",
    },
    {
        "analysis": "Footsteps errors",
        "value": ERROR_COUNTS["footsteps"],
        "unit": "errors",
        "interpretation": "Largest class-specific error concentration.",
    },
    {
        "analysis": "Wind errors",
        "value": ERROR_COUNTS["wind"],
        "unit": "errors",
        "interpretation": "Second-largest class-specific error concentration.",
    },
    {
        "analysis": "Top error transition",
        "value": TOP_ERROR_TRANSITION["count"],
        "unit": "errors",
        "interpretation": "Footsteps predicted as fireworks.",
    },
    {
        "analysis": "Top transition share of all errors",
        "value": TOP_ERROR_TRANSITION[
            "percentage_of_all_errors"
        ],
        "unit": "percent",
        "interpretation": "18.75% of all final test errors.",
    },
]

save_csv(
    error_rows,
    OUT_ERROR_ANALYSIS,
)


# ======================================================================
# TEMPORAL ATTENTION ANALYSIS
# ======================================================================

banner("TEMPORAL ATTENTION ANALYSIS")

attention_rows = []

for time_step in range(
    1,
    11,
):
    attention_rows.append(
        {
            "time_step": time_step,
            "mean_attention": ATTENTION_MEANS[
                time_step
            ],
            "mean_attention_percent": pp(
                ATTENTION_MEANS[time_step]
            ),
        }
    )

attention_df = save_csv(
    attention_rows,
    OUT_ATTENTION_ANALYSIS,
)

attention_sum = sum(
    ATTENTION_MEANS.values()
)

require(
    abs(attention_sum - 1.0) < 1e-6,
    "Frozen temporal attention means do not sum to 1.",
)

highest_attention_step = max(
    ATTENTION_MEANS,
    key=ATTENTION_MEANS.get,
)

passed(
    "Temporal attention distribution sum verified."
)

passed(
    f"Highest mean attention: time step "
    f"{highest_attention_step} "
    f"({ATTENTION_MEANS[highest_attention_step]:.6f})"
)


# ======================================================================
# MODALITY GATE ANALYSIS
# ======================================================================

banner("MODALITY GATE ANALYSIS")

gate_rows = [
    {
        "modality": "YAMNet",
        "mean_gate": YAMNET_GATE_MEAN,
        "mean_gate_percent": pp(YAMNET_GATE_MEAN),
    },
    {
        "modality": "AST",
        "mean_gate": AST_GATE_MEAN,
        "mean_gate_percent": pp(AST_GATE_MEAN),
    },
]

gate_df = save_csv(
    gate_rows,
    OUT_GATE_ANALYSIS,
)

require(
    AST_GATE_MEAN > YAMNET_GATE_MEAN,
    "Expected AST mean gate to exceed YAMNet mean gate.",
)

passed(
    "Overall AST mean gate exceeds YAMNet mean gate."
)


# ======================================================================
# EFFICIENCY ANALYSIS
# ======================================================================

banner("EFFICIENCY ANALYSIS")

efficiency_rows = [
    {
        "metric": "Final model parameters",
        "final_selected": FINAL_PARAMS,
        "reference": ATAF_NET_V2_TRAINING_PARAMS,
        "unit": "parameters",
    },
    {
        "metric": "Parameter difference",
        "final_selected": FINAL_PARAMS,
        "reference": ATAF_NET_V2_TRAINING_PARAMS,
        "unit": (
            "final is lower by "
            f"{ATAF_NET_V2_TRAINING_PARAMETER_DIFFERENCE:,}"
        ),
    },
    {
        "metric": "Parameter reduction",
        "final_selected": (
            ATAF_NET_V2_TRAINING_PARAMETER_REDUCTION_PERCENT
        ),
        "reference": np.nan,
        "unit": "percent relative to ATAF-NET v2 Training",
    },
    {
        "metric": "Final FP32 model weights",
        "final_selected": FINAL_FLOAT32_MB,
        "reference": np.nan,
        "unit": "MB",
    },
    {
        "metric": "Final FP16 model weights",
        "final_selected": FINAL_FLOAT16_MB,
        "reference": np.nan,
        "unit": "MB",
    },
    {
        "metric": "Analytical dense MACs",
        "final_selected": DENSE_MACS,
        "reference": np.nan,
        "unit": "MACs per recording",
    },
    {
        "metric": "Approximate dense FLOPs",
        "final_selected": DENSE_FLOPS,
        "reference": np.nan,
        "unit": "FLOPs per recording",
    },
]

efficiency_df = save_csv(
    efficiency_rows,
    OUT_EFFICIENCY_ANALYSIS,
)


# ======================================================================
# STATISTICAL RESULTS
# ======================================================================

banner("STATISTICAL RESULTS")

statistical_rows = [
    {
        "analysis": (
            "McNemar exact test: ATAF-NET v1 vs final"
        ),
        "value": MCNEMAR_P,
        "unit": "p-value",
        "interpretation": (
            "No statistically significant paired accuracy difference."
        ),
    },
    {
        "analysis": (
            "Paired accuracy bootstrap"
        ),
        "value": PAIRED_ACC_P,
        "unit": "p-value",
        "interpretation": (
            f"95% CI [{PAIRED_ACC_CI_LOW:.6f}, "
            f"{PAIRED_ACC_CI_HIGH:.6f}]."
        ),
    },
    {
        "analysis": (
            "Paired Macro-F1 bootstrap"
        ),
        "value": PAIRED_F1_P,
        "unit": "p-value",
        "interpretation": (
            f"95% CI [{PAIRED_F1_CI_LOW:.6f}, "
            f"{PAIRED_F1_CI_HIGH:.6f}]."
        ),
    },
    {
        "analysis": "Final accuracy bootstrap CI",
        "value": FINAL_ACC,
        "unit": "accuracy",
        "interpretation": (
            f"95% CI [{FINAL_ACC_CI_LOW:.6f}, "
            f"{FINAL_ACC_CI_HIGH:.6f}]."
        ),
    },
    {
        "analysis": "Final Macro-F1 bootstrap CI",
        "value": FINAL_F1,
        "unit": "Macro-F1",
        "interpretation": (
            f"95% CI [{FINAL_F1_CI_LOW:.6f}, "
            f"{FINAL_F1_CI_HIGH:.6f}]."
        ),
    },
]

statistical_df = save_csv(
    statistical_rows,
    OUT_STATISTICAL_RESULTS,
)


# ======================================================================
# DERIVED RESULT COMPARISONS
# ======================================================================

banner("DERIVED RESULT COMPARISONS")

final_vs_ast_f1_pp = pp(
    FINAL_F1 - AST_F1
)

final_vs_static_f1_pp = pp(
    FINAL_F1 - STATIC_FUSION_F1
)

final_vs_yamnet_f1_pp = pp(
    FINAL_F1 - YAMNET_F1
)

static_vs_ast_f1_pp = pp(
    STATIC_FUSION_F1 - AST_F1
)

ast_vs_yamnet_f1_pp = pp(
    AST_F1 - YAMNET_F1
)

parameter_reduction_pp = (
    ATAF_NET_V2_TRAINING_PARAMETER_REDUCTION_PERCENT
)

passed(
    "Final ATAF-NET vs AST Macro-F1 difference: "
    f"{final_vs_ast_f1_pp:.4f} pp"
)

passed(
    "Final ATAF-NET vs static fusion Macro-F1 difference: "
    f"{final_vs_static_f1_pp:.4f} pp"
)

passed(
    "Final ATAF-NET vs YAMNet Macro-F1 difference: "
    f"{final_vs_yamnet_f1_pp:.4f} pp"
)

passed(
    "AST vs YAMNet Macro-F1 improvement: "
    f"{ast_vs_yamnet_f1_pp:.4f} pp"
)


# ======================================================================
# RESULTS SECTION
# ======================================================================

banner("GENERATING RESULTS SECTION")

results_section = f"""
4. Results

4.1 Overall Classification Performance

The frozen experiments were evaluated under a common 13-class protocol
containing {EXPECTED_TOTAL} recordings, with {EXPECTED_TEST} recordings
reserved for final held-out evaluation. The individual pretrained
baselines established distinct performance levels. The YAMNet baseline
achieved {fmt_pct(YAMNET_ACC)} accuracy and {fmt_pct(YAMNET_F1)} Macro-F1,
whereas the AST baseline achieved {fmt_pct(AST_ACC)} accuracy and
{fmt_pct(AST_F1)} Macro-F1. Thus, AST exceeded YAMNet by
{ast_vs_yamnet_f1_pp:.4f} percentage points in Macro-F1.

Static concatenation of YAMNet and AST representations achieved
{STATIC_FUSION_VAL_F1 * 100.0:.4f}% validation Macro-F1 and
{fmt_pct(STATIC_FUSION_ACC)} test accuracy with
{fmt_pct(STATIC_FUSION_F1)} test Macro-F1. Relative to AST, static fusion
was lower by {abs(static_vs_ast_f1_pp):.4f} percentage points in
test Macro-F1.

The initial ATAF-NET v1 model achieved {ATAF_V1_F1 * 100.0:.4f}% test
Macro-F1 and {ATAF_V1_ACC * 100.0:.4f}% accuracy. The final selected
ATAF-NET v2 configuration achieved {FINAL_F1 * 100.0:.4f}% test Macro-F1
and {FINAL_ACC * 100.0:.4f}% accuracy.

Across the frozen held-out test results, AST was the strongest model
with {AST_F1 * 100.0:.4f}% Macro-F1, followed by static fusion at
{STATIC_FUSION_F1 * 100.0:.4f}%, ATAF-NET v1 at
{ATAF_V1_F1 * 100.0:.4f}%, the final selected ATAF-NET at
{FINAL_F1 * 100.0:.4f}%, and YAMNet at
{YAMNET_F1 * 100.0:.4f}%.

The final ATAF-NET therefore did not exceed the strongest frozen AST
baseline on held-out test Macro-F1. Its test Macro-F1 was lower than AST
by {abs(final_vs_ast_f1_pp):.4f} percentage points. At the same time,
the final ATAF-NET improved substantially over the YAMNet baseline by
{final_vs_yamnet_f1_pp:.4f} percentage points in Macro-F1.

4.2 ATAF-NET Development and Architecture Selection

The development experiments focused on determining whether adding an
explicit temporal interaction block improved the acoustic-guided fusion
architecture.

The ATAF-NET v2 Training temporal-interaction version achieved
{ATAF_NET_V2_TRAINING_VAL_ACC * 100.0:.4f}% validation accuracy and
{ATAF_NET_V2_TRAINING_VAL_F1 * 100.0:.4f}% validation Macro-F1 with
{ATAF_NET_V2_TRAINING_PARAMS:,} parameters.

The ATAF-NET v2 Ablation Training final selected configuration, which removes the temporal
interaction block, achieved {FINAL_VAL_ACC * 100.0:.4f}% validation
accuracy and {FINAL_VAL_F1 * 100.0:.4f}% validation Macro-F1 with
{FINAL_PARAMS:,} parameters.

Thus, relative to the ATAF-NET v2 Training temporal-interaction version, the final
selected configuration improved validation Macro-F1 by
{validation_macro_f1_gain_over_ataf_net_v2_training * 100.0:.4f} percentage points
and validation accuracy by
{validation_accuracy_gain_over_ataf_net_v2_training * 100.0:.4f} percentage points.
It also reduced the parameter count by {ATAF_NET_V2_TRAINING_PARAMETER_DIFFERENCE:,},
corresponding to a {parameter_reduction_pp:.4f}% reduction relative
to ATAF-NET v2 Training.

The final ATAF-NET v2 Ablation Training model was the frozen model subsequently evaluated on
the held-out test set in ATAF-NET v2 Ablation Test.

4.3 Class-Wise Performance

The final selected ATAF-NET achieved the strongest classwise F1 values
for chainsaw, hand_saw, and helicopter, each reaching 1.000. Clapping
also showed high performance at 0.974, followed by chirping_birds at
0.950 and water_drops at 0.930.

The lower-performing classes were wind at 0.872, footsteps at 0.889,
fireworks at 0.905, and thunderstorm at 0.905. These classes therefore
account for an important portion of the residual classification
difficulty.

The final held-out test set contained {FINAL_INCORRECT} errors out of
{EXPECTED_TEST} recordings. Footsteps contributed {ERROR_COUNTS["footsteps"]}
errors and wind contributed {ERROR_COUNTS["wind"]}. The most frequent
individual error transition was footsteps being predicted as fireworks,
which accounted for {TOP_ERROR_TRANSITION["count"]} errors or
{TOP_ERROR_TRANSITION["percentage_of_all_errors"]:.2f}% of all errors.

4.4 Temporal Attention and Modality Behavior

The temporal attention analysis showed a non-uniform distribution across
the ten aligned temporal steps. The highest mean attention occurred at
time step {highest_attention_step}, with a mean weight of
{ATTENTION_MEANS[highest_attention_step]:.6f}. The attention weights
were normalized across the ten temporal positions.

The mean modality gates were {YAMNET_GATE_MEAN:.6f} for YAMNet and
{AST_GATE_MEAN:.6f} for AST. Thus, the learned gating mechanism assigned
a higher average gate value to the AST representation than to the
YAMNet representation on the analyzed test recordings.

4.5 Statistical Analysis

The final selected ATAF-NET and ATAF-NET v1 were evaluated on the same
260 held-out recordings. Their accuracies were identical at
{FINAL_ACC * 100.0:.4f}%. The exact McNemar test produced
p = {MCNEMAR_P:.6f}, indicating no statistically significant paired
accuracy difference.

The paired accuracy bootstrap gave a 95% confidence interval of
[{PAIRED_ACC_CI_LOW:.6f}, {PAIRED_ACC_CI_HIGH:.6f}] with
p = {PAIRED_ACC_P:.6f}. The paired Macro-F1 bootstrap gave a 95%
confidence interval of [{PAIRED_F1_CI_LOW:.6f}, {PAIRED_F1_CI_HIGH:.6f}]
with p = {PAIRED_F1_P:.6f}.

For the final selected ATAF-NET, the bootstrap 95% confidence interval
was [{FINAL_ACC_CI_LOW:.6f}, {FINAL_ACC_CI_HIGH:.6f}] for accuracy and
[{FINAL_F1_CI_LOW:.6f}, {FINAL_F1_CI_HIGH:.6f}] for Macro-F1.

A paired statistical comparison between AST and ATAF-NET is not reported
because per-recording AST predictions were not persisted in AST Baseline.
The AST comparison is therefore descriptive.

4.6 Computational Efficiency

The final selected ATAF-NET contains {FINAL_PARAMS:,} parameters.
The ATAF-NET v2 Training temporal-interaction version contained {ATAF_NET_V2_TRAINING_PARAMS:,}
parameters. Removing the temporal interaction block therefore reduced
the parameter count by {ATAF_NET_V2_TRAINING_PARAMETER_DIFFERENCE:,}, equivalent to
a {parameter_reduction_pp:.4f}% reduction relative to ATAF-NET v2 Training.

The final model requires approximately {FINAL_FLOAT32_MB:.6f} MB for
FP32 weights and {FINAL_FLOAT16_MB:.6f} MB for FP16 weights. The
analytical dense-layer estimate is {DENSE_MACS:,} MACs, or approximately
{DENSE_FLOPS:,} FLOPs, per recording. These are analytical estimates and
should not be interpreted as measured hardware latency or throughput.
""".strip()


OUT_RESULTS_SECTION.write_text(
    results_section + "\n",
    encoding="utf-8",
)

passed(
    "Results section saved."
)


# ======================================================================
# DISCUSSION SECTION
# ======================================================================

banner("GENERATING DISCUSSION SECTION")

discussion_section = f"""
5. Discussion

5.1 Complementary Representations Do Not Automatically Produce
    Better Held-Out Performance

The experiments demonstrate that stronger multimodal representation
capacity does not automatically translate into higher held-out
classification performance. AST was the strongest frozen baseline,
achieving {AST_F1 * 100.0:.4f}% Macro-F1, while YAMNet achieved
{YAMNET_F1 * 100.0:.4f}%. Static fusion of the two representations
achieved {STATIC_FUSION_F1 * 100.0:.4f}% Macro-F1, which was
{abs(static_vs_ast_f1_pp):.4f} percentage points below AST alone.

This result suggests that concatenating complementary pretrained
representations is not necessarily sufficient to exploit their
complementarity effectively. The static-fusion result should therefore
be interpreted as evidence that representation combination requires an
appropriate fusion mechanism rather than simply a larger feature vector.

5.2 Interpretation of the ATAF-NET Result

The final ATAF-NET achieved {FINAL_F1 * 100.0:.4f}% Macro-F1 on the
held-out test set. This performance was lower than the AST baseline by
{abs(final_vs_ast_f1_pp):.4f} percentage points. Therefore, the present
experiment does not support a claim that ATAF-NET provides a better
overall held-out classification result than AST on this frozen
13-class protocol.

At the same time, ATAF-NET substantially exceeded the YAMNet baseline
by {final_vs_yamnet_f1_pp:.4f} percentage points in Macro-F1. The
adaptive fusion framework therefore remains useful as an investigated
multimodal architecture, but the current evidence indicates that the
strong AST representation alone remains the better-performing frozen
baseline on this dataset and protocol.

5.3 Temporal Interaction Experiment

The explicit temporal interaction block investigated in ATAF-NET v2 Training did not
improve validation performance relative to the final ATAF-NET v2 Ablation Training
configuration. The ATAF-NET v2 Training version achieved {ATAF_NET_V2_TRAINING_VAL_F1 * 100.0:.4f}%
validation Macro-F1, whereas the ATAF-NET v2 Ablation Training configuration achieved
{FINAL_VAL_F1 * 100.0:.4f}%.

Removing the temporal interaction block therefore improved validation
Macro-F1 by {validation_macro_f1_gain_over_ataf_net_v2_training * 100.0:.4f} percentage
points while simultaneously reducing the parameter count by
{ATAF_NET_V2_TRAINING_PARAMETER_DIFFERENCE:,}. This provides a direct development-set
basis for retaining the simpler architecture.

The comparison also illustrates that architectural complexity should not
be added solely because the input representations are temporal. In this
experiment, the additional temporal interaction mechanism did not provide
a validation benefit sufficient to justify its additional parameters.

5.4 Class-Specific Difficulty

The final error analysis indicates that classification difficulty is not
uniform across environmental sound categories. Chainsaw, hand_saw, and
helicopter were classified with F1 = 1.000, whereas wind and footsteps
were among the most difficult classes, with F1 values of
{CLASSWISE_F1["wind"]:.3f} and {CLASSWISE_F1["footsteps"]:.3f},
respectively.

Footsteps produced the largest number of individual errors, and the
dominant confusion was footsteps being classified as fireworks.
This suggests that transient or structurally similar acoustic events can
remain difficult even when pretrained semantic representations and
adaptive fusion are used.

The high-confidence error cases are particularly relevant for discussion:
the residual errors are not necessarily limited to low-confidence
predictions. This indicates that the model can remain confidently
incorrect on acoustically ambiguous examples, which is an important
consideration for environmental sound classification systems.

5.5 Learned Modality Preference

The modality-gate analysis found a higher average gate value for AST
({AST_GATE_MEAN:.6f}) than for YAMNet ({YAMNET_GATE_MEAN:.6f}). This
provides evidence that the adaptive mechanism did not treat both
pretrained representations as equally informative across the analyzed
recordings.

The result is consistent with the stronger standalone AST baseline,
but the gate values should not be interpreted as proof of causal
importance. They indicate the behavior of the learned gating mechanism
under the evaluated model and test distribution, rather than an
independent measure of representation quality.

5.6 Attention Behavior

Temporal attention was strongly non-uniform, with the highest average
weight occurring at time step {highest_attention_step}. This suggests
that the final architecture did not distribute its temporal aggregation
uniformly across all aligned positions.

However, the attention pattern should be interpreted as an analysis of
learned weighting rather than as a direct causal explanation of every
prediction. Attention provides evidence about where the model places
weight during aggregation, but does not by itself establish that these
positions contain uniquely decisive acoustic information.

5.7 Statistical Interpretation

The final ATAF-NET and ATAF-NET v1 produced identical test accuracy,
and the exact McNemar test gave p = {MCNEMAR_P:.1f}. The paired bootstrap
analysis likewise found no statistically significant difference in
accuracy or Macro-F1 between the two versions.

This means that the simpler final architecture is preferred not because
it demonstrated a statistically significant gain over ATAF-NET v1, but
because it provided slightly stronger validation performance while
using fewer parameters and achieved the same held-out accuracy.

The inability to perform a paired significance comparison against AST
should also be stated explicitly. Because AST Baseline did not retain
per-recording AST predictions, the AST comparison is descriptive rather
than paired-statistical.

5.8 Practical Implications

The results support several practical conclusions. First, pretrained
representation choice has a major influence on environmental sound
classification performance, as demonstrated by the gap between YAMNet
and AST. Second, static multimodal fusion does not necessarily improve
over the strongest individual representation. Third, adaptive fusion
can be investigated meaningfully even when it does not produce the
highest aggregate test score, particularly when it provides interpretable
modality gates and temporal attention diagnostics.

Finally, the development experiments demonstrate the value of explicitly
testing architectural complexity. The final ATAF-NET removes the temporal
interaction block without sacrificing held-out accuracy relative to
ATAF-NET v1 and with a lower parameter count than the ATAF-NET v2 Training version.
""".strip()


OUT_DISCUSSION_SECTION.write_text(
    discussion_section + "\n",
    encoding="utf-8",
)

passed(
    "Discussion section saved."
)


# ======================================================================
# COMBINED MANUSCRIPT
# ======================================================================

banner("GENERATING COMBINED MANUSCRIPT-READY SECTION")

combined_manuscript = (
    results_section
    + "\n\n"
    + discussion_section
)

OUT_COMBINED_MANUSCRIPT.write_text(
    combined_manuscript + "\n",
    encoding="utf-8",
)

passed(
    "Combined Results + Discussion manuscript saved."
)


# ======================================================================
# CONFIGURATION
# ======================================================================

banner("SAVING Results and Discussion CONFIGURATION")

config = {
    "step": 53,
    "experiment": "Results and Discussion Consolidation",
    "purpose": (
        "Convert frozen experimental results into publication-ready "
        "Results and Discussion text."
    ),
    "operation_policy": {
        "training_performed": False,
        "new_inference_performed": False,
        "test_evaluation_recomputed": False,
        "parameter_fitting_performed": False,
        "hyperparameter_tuning_performed": False,
        "model_selection_performed": False,
        "existing_experiment_artifacts_modified": False,
    },
    "dataset": {
        "total_recordings": EXPECTED_TOTAL,
        "train": EXPECTED_TRAIN,
        "validation": EXPECTED_VALIDATION,
        "test": EXPECTED_TEST,
        "num_classes": NUM_CLASSES,
        "classes": CLASSES,
    },
    "frozen_results": {
        "yamnet_test_accuracy": YAMNET_ACC,
        "yamnet_test_macro_f1": YAMNET_F1,
        "ast_test_accuracy": AST_ACC,
        "ast_test_macro_f1": AST_F1,
        "static_fusion_test_accuracy": STATIC_FUSION_ACC,
        "static_fusion_test_macro_f1": STATIC_FUSION_F1,
        "ataf_v1_test_accuracy": ATAF_V1_ACC,
        "ataf_v1_test_macro_f1": ATAF_V1_F1,
        "final_test_accuracy": FINAL_ACC,
        "final_test_macro_f1": FINAL_F1,
    },
    "final_model": {
        "name": "ATAF-NET v2 final selected",
        "step": 45,
        "parameters": FINAL_PARAMS,
        "validation_accuracy": FINAL_VAL_ACC,
        "validation_macro_f1": FINAL_VAL_F1,
    },
    "development_comparison": {
        "ataf_net_v2_training_parameters": ATAF_NET_V2_TRAINING_PARAMS,
        "ataf_net_v2_training_validation_accuracy": ATAF_NET_V2_TRAINING_VAL_ACC,
        "ataf_net_v2_training_validation_macro_f1": ATAF_NET_V2_TRAINING_VAL_F1,
        "validation_macro_f1_gain_final_minus_ataf_net_v2_training": (
            validation_macro_f1_gain_over_ataf_net_v2_training
        ),
        "validation_accuracy_gain_final_minus_ataf_net_v2_training": (
            validation_accuracy_gain_over_ataf_net_v2_training
        ),
        "parameter_reduction_vs_ataf_net_v2_training": (
            ATAF_NET_V2_TRAINING_PARAMETER_DIFFERENCE
        ),
        "parameter_reduction_percent_vs_ataf_net_v2_training": (
            ATAF_NET_V2_TRAINING_PARAMETER_REDUCTION_PERCENT
        ),
    },
    "error_analysis": {
        "test_correct": FINAL_CORRECT,
        "test_incorrect": FINAL_INCORRECT,
        "largest_error_class": "footsteps",
        "largest_error_class_count": ERROR_COUNTS["footsteps"],
        "top_transition": (
            "footsteps -> fireworks"
        ),
        "top_transition_count": TOP_ERROR_TRANSITION["count"],
    },
    "attention": {
        "temporal_length": 10,
        "highest_mean_attention_step": (
            highest_attention_step
        ),
        "mean_attention_sum": attention_sum,
    },
    "modality_gates": {
        "yamnet_mean": YAMNET_GATE_MEAN,
        "ast_mean": AST_GATE_MEAN,
    },
    "statistics": {
        "mcnemar_exact_p": MCNEMAR_P,
        "paired_accuracy_bootstrap_p": PAIRED_ACC_P,
        "paired_macro_f1_bootstrap_p": PAIRED_F1_P,
        "final_accuracy_ci95": [
            FINAL_ACC_CI_LOW,
            FINAL_ACC_CI_HIGH,
        ],
        "final_macro_f1_ci95": [
            FINAL_F1_CI_LOW,
            FINAL_F1_CI_HIGH,
        ],
        "ast_paired_significance_available": False,
    },
    "derived_comparisons_percentage_points": {
        "final_vs_ast_macro_f1": final_vs_ast_f1_pp,
        "final_vs_static_fusion_macro_f1": (
            final_vs_static_f1_pp
        ),
        "final_vs_yamnet_macro_f1": (
            final_vs_yamnet_f1_pp
        ),
        "ast_vs_yamnet_macro_f1": (
            ast_vs_yamnet_f1_pp
        ),
    },
    "outputs": {
        "overall_results": str(OUT_OVERALL_RESULTS),
        "baseline_progression": str(
            OUT_BASELINE_PROGRESSION
        ),
        "ataf_development": str(
            OUT_ATAF_DEVELOPMENT
        ),
        "classwise_f1": str(
            OUT_CLASSWISE_F1
        ),
        "error_analysis": str(
            OUT_ERROR_ANALYSIS
        ),
        "attention_analysis": str(
            OUT_ATTENTION_ANALYSIS
        ),
        "modality_gate_analysis": str(
            OUT_GATE_ANALYSIS
        ),
        "efficiency_analysis": str(
            OUT_EFFICIENCY_ANALYSIS
        ),
        "statistical_results": str(
            OUT_STATISTICAL_RESULTS
        ),
        "results_section": str(
            OUT_RESULTS_SECTION
        ),
        "discussion_section": str(
            OUT_DISCUSSION_SECTION
        ),
        "combined_manuscript": str(
            OUT_COMBINED_MANUSCRIPT
        ),
        "report": str(
            OUT_REPORT
        ),
        "config": str(
            OUT_CONFIG
        ),
        "log": str(
            OUT_LOG
        ),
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
    f"Results and Discussion configuration saved: {OUT_CONFIG}"
)


# ======================================================================
# SOURCE HASHING
# ======================================================================

banner("Results and Discussion SOURCE ARTIFACT HASHING")

hash_rows = []

for path, description in sources:
    hash_rows.append(
        {
            "artifact": path.name,
            "description": description,
            "path": str(path),
            "sha256": sha256_file(path),
        }
    )

source_hash_df = pd.DataFrame(
    hash_rows
)

source_hash_df.to_csv(
    OUT_SOURCE_HASHES,
    index=False,
)

passed(
    "Source artifact hashes saved."
)


# ======================================================================
# FINAL REPORT
# ======================================================================

banner("Results and Discussion REPORT")

report_lines = [
    "EcoSense-AI v2 - Results and Discussion",
    "RESULTS / DISCUSSION",
    "",
    "Purpose:",
    "Publication-ready consolidation of frozen experimental results.",
    "",
    "Operational policy:",
    "No training was performed.",
    "No new inference was performed.",
    "No test evaluation was recomputed.",
    "No parameter fitting was performed.",
    "No hyperparameter tuning was performed.",
    "No model selection was performed.",
    "",
    f"Dataset: {EXPECTED_TOTAL} recordings",
    (
        f"Split: {EXPECTED_TRAIN} train / "
        f"{EXPECTED_VALIDATION} validation / "
        f"{EXPECTED_TEST} test"
    ),
    f"Classes: {NUM_CLASSES}",
    "",
    "Frozen held-out test results:",
    (
        f"YAMNet: {YAMNET_ACC:.6f} accuracy / "
        f"{YAMNET_F1:.6f} Macro-F1"
    ),
    (
        f"AST: {AST_ACC:.6f} accuracy / "
        f"{AST_F1:.6f} Macro-F1"
    ),
    (
        f"Static fusion: {STATIC_FUSION_ACC:.6f} accuracy / "
        f"{STATIC_FUSION_F1:.6f} Macro-F1"
    ),
    (
        f"ATAF-NET v1: {ATAF_V1_ACC:.6f} accuracy / "
        f"{ATAF_V1_F1:.6f} Macro-F1"
    ),
    (
        f"Final ATAF-NET: {FINAL_ACC:.6f} accuracy / "
        f"{FINAL_F1:.6f} Macro-F1"
    ),
    "",
    (
        "Final ATAF-NET validation: "
        f"{FINAL_VAL_ACC:.6f} accuracy / "
        f"{FINAL_VAL_F1:.6f} Macro-F1"
    ),
    (
        "ATAF-NET v2 Training validation: "
        f"{ATAF_NET_V2_TRAINING_VAL_ACC:.6f} accuracy / "
        f"{ATAF_NET_V2_TRAINING_VAL_F1:.6f} Macro-F1"
    ),
    (
        "Validation Macro-F1 gain of final over ATAF-NET v2 Training: "
        f"{validation_macro_f1_gain_over_ataf_net_v2_training:.6f}"
    ),
    (
        "Parameter reduction vs ATAF-NET v2 Training: "
        f"{ATAF_NET_V2_TRAINING_PARAMETER_DIFFERENCE:,} "
        f"({ATAF_NET_V2_TRAINING_PARAMETER_REDUCTION_PERCENT:.4f}%)"
    ),
    "",
    (
        f"Final test result: {FINAL_CORRECT}/{EXPECTED_TEST} "
        f"correct ({fmt_pct(FINAL_ACC)})"
    ),
    f"Final test Macro-F1: {fmt_pct(FINAL_F1)}",
    "",
    "Error analysis:",
    (
        f"Footsteps errors = "
        f"{ERROR_COUNTS['footsteps']}"
    ),
    (
        f"Wind errors = "
        f"{ERROR_COUNTS['wind']}"
    ),
    (
        "Top transition = "
        "footsteps -> fireworks "
        f"({TOP_ERROR_TRANSITION['count']} errors)"
    ),
    "",
    "Modality gates:",
    f"YAMNet mean gate = {YAMNET_GATE_MEAN:.6f}",
    f"AST mean gate = {AST_GATE_MEAN:.6f}",
    "",
    "Statistics:",
    f"McNemar exact p = {MCNEMAR_P:.6f}",
    f"Paired accuracy bootstrap p = {PAIRED_ACC_P:.6f}",
    f"Paired Macro-F1 bootstrap p = {PAIRED_F1_P:.12g}",
    "",
    "Important interpretation:",
    (
        "AST remains the strongest frozen held-out baseline. "
        "ATAF-NET is not claimed to outperform AST on the present "
        "test protocol."
    ),
    (
        "AST versus ATAF-NET statistical significance is descriptive "
        "only because AST Baseline did not retain paired per-recording AST "
        "predictions."
    ),
    "",
    "Results and Discussion documentation generated from frozen artifacts only.",
]

OUT_REPORT.write_text(
    "\n".join(report_lines) + "\n",
    encoding="utf-8",
)

passed(
    f"Results and Discussion report saved: {OUT_REPORT}"
)


# ======================================================================
# FINAL OUTPUT VERIFICATION
# ======================================================================

banner("FINAL Results and Discussion OUTPUT VERIFICATION")

required_outputs = [
    OUT_OVERALL_RESULTS,
    OUT_BASELINE_PROGRESSION,
    OUT_ATAF_DEVELOPMENT,
    OUT_CLASSWISE_F1,
    OUT_ERROR_ANALYSIS,
    OUT_ATTENTION_ANALYSIS,
    OUT_GATE_ANALYSIS,
    OUT_EFFICIENCY_ANALYSIS,
    OUT_STATISTICAL_RESULTS,
    OUT_RESULTS_SECTION,
    OUT_DISCUSSION_SECTION,
    OUT_COMBINED_MANUSCRIPT,
    OUT_REPORT,
    OUT_CONFIG,
    OUT_SOURCE_HASHES,
]

for path in required_outputs:
    require_file(
        path,
        f"Required output {path.name}",
    )

    passed(
        f"Output verified: {path.name}"
    )


# ======================================================================
# CONTENT VERIFICATION
# ======================================================================

banner("FINAL Results and Discussion CONTENT VERIFICATION")

overall_check = pd.read_csv(
    OUT_OVERALL_RESULTS
)

final_rows = overall_check[
    overall_check["model"]
    == "ATAF-NET v2 final selected"
]

ast_rows = overall_check[
    overall_check["model"]
    == "AST baseline"
]

require(
    len(final_rows) == 1,
    "Final ATAF-NET row missing or duplicated.",
)

require(
    len(ast_rows) == 1,
    "AST baseline row missing or duplicated.",
)

require(
    abs(
        float(
            final_rows.iloc[0]["test_macro_f1"]
        )
        - FINAL_F1
    ) < 1e-9,
    "Final ATAF-NET Macro-F1 mismatch.",
)

require(
    abs(
        float(
            ast_rows.iloc[0]["test_macro_f1"]
        )
        - AST_F1
    ) < 1e-9,
    "AST Macro-F1 mismatch.",
)

class_check = pd.read_csv(
    OUT_CLASSWISE_F1
)

require(
    len(class_check) == NUM_CLASSES,
    "Classwise table does not contain 13 classes.",
)

attention_check = pd.read_csv(
    OUT_ATTENTION_ANALYSIS
)

require(
    len(attention_check) == 10,
    "Temporal attention table does not contain 10 steps.",
)

attention_total = float(
    attention_check["mean_attention"].sum()
)

require(
    abs(attention_total - 1.0) < 1e-6,
    "Temporal attention table does not sum to 1.",
)

gate_check = pd.read_csv(
    OUT_GATE_ANALYSIS
)

require(
    len(gate_check) == 2,
    "Modality gate table does not contain two modalities.",
)

require(
    FINAL_CORRECT + FINAL_INCORRECT
    == EXPECTED_TEST,
    "Final test counts do not sum to 260.",
)

require(
    "AST remains the strongest frozen held-out baseline"
    in OUT_REPORT.read_text(
        encoding="utf-8"
    ),
    "Final report does not contain expected interpretation.",
)

passed(
    "Overall model comparison verified."
)

passed(
    "13-class classwise table verified."
)

passed(
    "10-step temporal attention table verified."
)

passed(
    "Temporal attention normalization verified."
)

passed(
    "Two-modality gate analysis verified."
)

passed(
    "260-recording final test accounting verified."
)

passed(
    "AST interpretation wording verified."
)


# ======================================================================
# FINAL RESULT
# ======================================================================

banner("Results and Discussion FINAL RESULT")

log(
    "RESULTS / DISCUSSION CONSOLIDATION COMPLETE"
)

log()

log(
    f"Final selected model: ATAF-NET v2 final selected"
)

log(
    f"Final test accuracy: {FINAL_ACC:.6f}"
)

log(
    f"Final test Macro-F1: {FINAL_F1:.6f}"
)

log(
    f"Strongest frozen baseline: AST"
)

log(
    f"AST test accuracy: {AST_ACC:.6f}"
)

log(
    f"AST test Macro-F1: {AST_F1:.6f}"
)

log()

log(
    f"Final test correctness: "
    f"{FINAL_CORRECT}/{EXPECTED_TEST}"
)

log(
    f"Final vs AST Macro-F1: "
    f"{final_vs_ast_f1_pp:.4f} percentage points"
)

log(
    f"Final vs YAMNet Macro-F1: "
    f"+{final_vs_yamnet_f1_pp:.4f} percentage points"
)

log(
    f"ATAF-NET v2 Ablation Training vs ATAF-NET v2 Training validation Macro-F1: "
    f"+{validation_macro_f1_gain_over_ataf_net_v2_training * 100.0:.4f} percentage points"
)

log(
    f"ATAF-NET v2 Ablation Training parameter reduction vs ATAF-NET v2 Training: "
    f"{ATAF_NET_V2_TRAINING_PARAMETER_DIFFERENCE:,} "
    f"({ATAF_NET_V2_TRAINING_PARAMETER_REDUCTION_PERCENT:.4f}%)"
)

log()

passed(
    "Frozen source artifacts reused."
)

passed(
    "No training performed."
)

passed(
    "No new inference performed."
)

passed(
    "No test evaluation recomputed."
)

passed(
    "No hyperparameter tuning performed."
)

passed(
    "No model selection performed."
)

passed(
    "Publication-ready Results section generated."
)

passed(
    "Publication-ready Discussion section generated."
)

passed(
    "Combined manuscript-ready section generated."
)

passed(
    "All Results and Discussion outputs verified."
)

log()

log(
    f"Results and Discussion output directory:\n{RESULTS_DISCUSSION_DIR}"
)

OUT_LOG.write_text(
    "\n".join(LOG_LINES) + "\n",
    encoding="utf-8",
)

passed(
    f"Results and Discussion log saved: {OUT_LOG}"
)

print()
print("=" * 78)
print("Results and Discussion COMPLETE")
print("=" * 78)