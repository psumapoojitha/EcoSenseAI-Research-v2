"""
EcoSense-AI v2 - Robustness and Error Analysis
ROBUSTNESS AND ERROR ANALYSIS

Purpose:
    Analyze the frozen final ATAF-NET test predictions from ATAF-NET v2 Ablation Test
    without retraining, tuning, model selection, or any new test inference.

Inputs:
    ATAF-NET v2 Ablation Test final held-out test artifacts:
        - ataf_net_v2_ablation_test_ataf_net_test_predictions.csv
        - ataf_net_test_errors.csv
        - ataf_net_classification_report.csv
        - ataf_net_test_classwise_performance.csv
        - ataf_net_confusion_matrix.csv
        - ataf_net_test_summary.csv
        - ataf_net_attention_gate_outputs.csv
        - ataf_net_test_config.json
        - artifact_hashes.csv

    ATAF-NET v1 Test frozen ATAF-NET v1 test predictions:
        - ataf_net_v1_test_ataf_net_test_predictions.csv

Important:
    - No training is performed.
    - No model selection is performed.
    - No new inference is performed.
    - No test labels are used to modify any model.
    - All analysis is post-hoc analysis of already-frozen predictions.
    - ATAF-NET v1 Test is used only as a descriptive historical comparison.
"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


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

ATAF_NET_V1_TEST_DIR = (
    ANALYSIS_ROOT
    / "ataf_net_v1_test"
)

ATAF_NET_V1_TEST_RESULT_DIR = (
    ATAF_NET_V1_TEST_DIR
    / "results"
)

ROBUSTNESS_ERROR_ANALYSIS_DIR = (
    ANALYSIS_ROOT
    / "robustness_error_analysis"
)

FIGURE_DIR = (
    ROBUSTNESS_ERROR_ANALYSIS_DIR
    / "figures"
)

TABLE_DIR = (
    ROBUSTNESS_ERROR_ANALYSIS_DIR
    / "tables"
)

REPORT_DIR = (
    ROBUSTNESS_ERROR_ANALYSIS_DIR
    / "reports"
)

CONFIG_DIR = (
    ROBUSTNESS_ERROR_ANALYSIS_DIR
    / "config"
)

LOG_DIR = (
    ROBUSTNESS_ERROR_ANALYSIS_DIR
    / "logs"
)

for directory in [
    ROBUSTNESS_ERROR_ANALYSIS_DIR,
    FIGURE_DIR,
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
# FIXED EXPERIMENT CONSTANTS
# ======================================================================

EXPECTED_TOTAL = 1495
EXPECTED_TRAIN = 988
EXPECTED_VALIDATION = 247
EXPECTED_TEST = 260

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

NUM_CLASSES = len(EXPECTED_CLASSES)


# ======================================================================
# INPUT ARTIFACT PATHS
# ======================================================================

ATAF_NET_V2_ABLATION_TEST_PREDICTIONS = (
    ATAF_NET_V2_ABLATION_TEST_RESULT_DIR
    / "ataf_net_v2_ablation_test_ataf_net_test_predictions.csv"
)

ATAF_NET_V2_ABLATION_TEST_ERRORS = (
    ATAF_NET_V2_ABLATION_TEST_RESULT_DIR
    / "ataf_net_test_errors.csv"
)

ATAF_NET_V2_ABLATION_TEST_CLASSIFICATION_REPORT = (
    ATAF_NET_V2_ABLATION_TEST_RESULT_DIR
    / "ataf_net_classification_report.csv"
)

ATAF_NET_V2_ABLATION_TEST_CLASSWISE = (
    ATAF_NET_V2_ABLATION_TEST_RESULT_DIR
    / "ataf_net_test_classwise_performance.csv"
)

ATAF_NET_V2_ABLATION_TEST_CONFUSION = (
    ATAF_NET_V2_ABLATION_TEST_RESULT_DIR
    / "ataf_net_confusion_matrix.csv"
)

ATAF_NET_V2_ABLATION_TEST_SUMMARY = (
    ATAF_NET_V2_ABLATION_TEST_RESULT_DIR
    / "ataf_net_test_summary.csv"
)

ATAF_NET_V2_ABLATION_TEST_ATTENTION_GATES = (
    ATAF_NET_V2_ABLATION_TEST_RESULT_DIR
    / "ataf_net_attention_gate_outputs.csv"
)

ATAF_NET_V2_ABLATION_TEST_CONFIG = (
    ATAF_NET_V2_ABLATION_TEST_CONFIG_DIR
    / "ataf_net_test_config.json"
)

ATAF_NET_V2_ABLATION_TEST_ARTIFACT_HASHES = (
    ATAF_NET_V2_ABLATION_TEST_RESULT_DIR
    / "artifact_hashes.csv"
)

ATAF_NET_V1_TEST_PREDICTIONS = (
    ATAF_NET_V1_TEST_RESULT_DIR
    / "ataf_net_v1_test_ataf_net_test_predictions.csv"
)


# ======================================================================
# OUTPUT PATHS
# ======================================================================

OUT_CLASS_PERFORMANCE = (
    TABLE_DIR
    / "classwise_robustness_performance.csv"
)

OUT_ERROR_PAIRS = (
    TABLE_DIR
    / "error_transition_pairs.csv"
)

OUT_ERROR_CONCENTRATION = (
    TABLE_DIR
    / "error_concentration.csv"
)

OUT_CONFIDENCE = (
    TABLE_DIR
    / "confidence_correctness_analysis.csv"
)

OUT_ATTENTION_SUMMARY = (
    TABLE_DIR
    / "attention_summary.csv"
)

OUT_GATE_SUMMARY = (
    TABLE_DIR
    / "modality_gate_summary.csv"
)

OUT_CLASS_ATTENTION = (
    TABLE_DIR
    / "classwise_attention_summary.csv"
)

OUT_CLASS_GATE = (
    TABLE_DIR
    / "classwise_gate_summary.csv"
)

OUT_HARD_CASES = (
    TABLE_DIR
    / "hard_case_recordings.csv"
)

OUT_V1_VS_FINAL = (
    TABLE_DIR
    / "v1_vs_final_descriptive_comparison.csv"
)

OUT_SOURCE_HASHES = (
    CONFIG_DIR
    / "source_artifact_hashes.csv"
)

OUT_CONFIG = (
    CONFIG_DIR
    / "robustness_error_analysis_config.json"
)

OUT_REPORT = (
    REPORT_DIR
    / "robustness_error_analysis_report.txt"
)

OUT_LOG = (
    LOG_DIR
    / "robustness_error_analysis_log.txt"
)


# ======================================================================
# UTILITY FUNCTIONS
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
    sha256 = hashlib.sha256()

    with open(path, "rb") as file:
        while True:
            block = file.read(1024 * 1024)

            if not block:
                break

            sha256.update(block)

    return sha256.hexdigest()


def require_file(path, description):
    if not path.exists():
        fail(
            f"Required {description} does not exist:\n{path}"
        )


def save_figure(fig, path):
    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def safe_mean(values):
    values = np.asarray(values, dtype=np.float64)

    if values.size == 0:
        return np.nan

    return float(np.mean(values))


def safe_std(values):
    values = np.asarray(values, dtype=np.float64)

    if values.size == 0:
        return np.nan

    return float(np.std(values, ddof=1)) if values.size > 1 else 0.0


# ======================================================================
# START
# ======================================================================

banner("EcoSense-AI v2 - Robustness and Error Analysis")
log("ROBUSTNESS AND ERROR ANALYSIS")
log()
log(
    "This step analyzes already-frozen test predictions and diagnostic "
    "outputs only."
)
log(
    "No training, model selection, tuning, or new test inference "
    "is performed."
)


# ======================================================================
# REQUIRED INPUT VERIFICATION
# ======================================================================

banner("ATAF-NET v2 Ablation Test INPUT ARTIFACT VERIFICATION")

required_ataf_net_v2_ablation_test = [
    (ATAF_NET_V2_ABLATION_TEST_PREDICTIONS, "ATAF-NET v2 Ablation Test test predictions"),
    (ATAF_NET_V2_ABLATION_TEST_ERRORS, "ATAF-NET v2 Ablation Test test errors"),
    (ATAF_NET_V2_ABLATION_TEST_CLASSIFICATION_REPORT, "ATAF-NET v2 Ablation Test classification report"),
    (ATAF_NET_V2_ABLATION_TEST_CLASSWISE, "ATAF-NET v2 Ablation Test classwise performance"),
    (ATAF_NET_V2_ABLATION_TEST_CONFUSION, "ATAF-NET v2 Ablation Test confusion matrix"),
    (ATAF_NET_V2_ABLATION_TEST_SUMMARY, "ATAF-NET v2 Ablation Test test summary"),
    (ATAF_NET_V2_ABLATION_TEST_ATTENTION_GATES, "ATAF-NET v2 Ablation Test attention/gate outputs"),
    (ATAF_NET_V2_ABLATION_TEST_CONFIG, "ATAF-NET v2 Ablation Test test configuration"),
    (ATAF_NET_V2_ABLATION_TEST_ARTIFACT_HASHES, "ATAF-NET v2 Ablation Test artifact hashes"),
]

for path, description in required_ataf_net_v2_ablation_test:
    require_file(path, description)
    passed(f"{description}: {path.name}")

banner("ATAF-NET v1 Test DESCRIPTIVE REFERENCE VERIFICATION")

require_file(
    ATAF_NET_V1_TEST_PREDICTIONS,
    "ATAF-NET v1 Test v1 test predictions",
)
passed(
    f"ATAF-NET v1 Test v1 test predictions: "
    f"{ATAF_NET_V1_TEST_PREDICTIONS.name}"
)


# ======================================================================
# LOAD DATA
# ======================================================================

banner("LOADING FROZEN TEST ARTIFACTS")

pred = pd.read_csv(ATAF_NET_V2_ABLATION_TEST_PREDICTIONS)
errors = pd.read_csv(ATAF_NET_V2_ABLATION_TEST_ERRORS)
class_report = pd.read_csv(ATAF_NET_V2_ABLATION_TEST_CLASSIFICATION_REPORT)
classwise = pd.read_csv(ATAF_NET_V2_ABLATION_TEST_CLASSWISE)
confusion = pd.read_csv(
    ATAF_NET_V2_ABLATION_TEST_CONFUSION,
    index_col=0,
)
summary = pd.read_csv(ATAF_NET_V2_ABLATION_TEST_SUMMARY)
attention_gate = pd.read_csv(ATAF_NET_V2_ABLATION_TEST_ATTENTION_GATES)
v1_pred = pd.read_csv(ATAF_NET_V1_TEST_PREDICTIONS)

with open(
    ATAF_NET_V2_ABLATION_TEST_CONFIG,
    "r",
    encoding="utf-8",
) as file:
    ataf_net_v2_ablation_test_config = json.load(file)

log(
    f"ATAF-NET v2 Ablation Test prediction rows: {len(pred)}"
)
log(
    f"ATAF-NET v2 Ablation Test attention/gate rows: "
    f"{len(attention_gate)}"
)
log(
    f"ATAF-NET v1 Test v1 prediction rows: "
    f"{len(v1_pred)}"
)


# ======================================================================
# BASIC SCHEMA VERIFICATION
# ======================================================================

banner("SCHEMA VERIFICATION")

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
    - set(pred.columns)
)

if missing_prediction_columns:
    fail(
        "ATAF-NET v2 Ablation Test prediction artifact is missing "
        f"columns: {sorted(missing_prediction_columns)}"
    )

required_attention_columns = {
    "recording_id",
}

missing_attention_columns = (
    required_attention_columns
    - set(attention_gate.columns)
)

if missing_attention_columns:
    fail(
        "ATAF-NET v2 Ablation Test attention/gate artifact is missing "
        f"columns: {sorted(missing_attention_columns)}"
    )

attention_columns = [
    f"attention_t{i}"
    for i in range(1, 11)
]

missing_attention_weight_columns = [
    column
    for column in attention_columns
    if column not in attention_gate.columns
]

if missing_attention_weight_columns:
    fail(
        "Missing temporal attention columns: "
        f"{missing_attention_weight_columns}"
    )

yamnet_gate_columns = [
    column
    for column in attention_gate.columns
    if column.startswith("yamnet_gate_dim_")
]

ast_gate_columns = [
    column
    for column in attention_gate.columns
    if column.startswith("ast_gate_dim_")
]

if len(yamnet_gate_columns) != 1024:
    fail(
        "Expected 1024 YAMNet gate columns but found "
        f"{len(yamnet_gate_columns)}."
    )

if len(ast_gate_columns) != 768:
    fail(
        "Expected 768 AST gate columns but found "
        f"{len(ast_gate_columns)}."
    )

passed("ATAF-NET v2 Ablation Test prediction schema verified.")
passed("Ten temporal attention columns verified.")
passed("1024 YAMNet gate dimensions verified.")
passed("768 AST gate dimensions verified.")


# ======================================================================
# FIXED TEST SET VERIFICATION
# ======================================================================

banner("FIXED 260-RECORDING TEST SET VERIFICATION")

if len(pred) != EXPECTED_TEST:
    fail(
        f"ATAF-NET v2 Ablation Test prediction count is {len(pred)}, "
        f"expected {EXPECTED_TEST}."
    )

if pred["recording_id"].duplicated().any():
    fail(
        "Duplicate ATAF-NET v2 Ablation Test recording IDs detected."
    )

if set(pred["split"].astype(str)) != {"test"}:
    fail(
        "ATAF-NET v2 Ablation Test predictions contain a non-test split."
    )

if set(attention_gate["recording_id"]) != set(
    pred["recording_id"]
):
    fail(
        "Attention/gate recording IDs do not exactly "
        "match ATAF-NET v2 Ablation Test prediction IDs."
    )

if v1_pred["recording_id"].duplicated().any():
    fail(
        "Duplicate ATAF-NET v1 Test v1 recording IDs detected."
    )

if len(v1_pred) != EXPECTED_TEST:
    fail(
        f"ATAF-NET v1 Test v1 prediction count is {len(v1_pred)}, "
        f"expected {EXPECTED_TEST}."
    )

if set(v1_pred["recording_id"]) != set(
    pred["recording_id"]
):
    fail(
        "ATAF-NET v1 Test and ATAF-NET v2 Ablation Test test recording IDs do not "
        "match exactly."
    )

passed("ATAF-NET v2 Ablation Test contains exactly 260 unique test recordings.")
passed("All ATAF-NET v2 Ablation Test predictions are test split.")
passed("Attention/gate IDs match ATAF-NET v2 Ablation Test test IDs.")
passed("ATAF-NET v1 Test and ATAF-NET v2 Ablation Test test IDs match exactly.")


# ======================================================================
# CORRECTNESS AND CONFIDENCE ANALYSIS
# ======================================================================

banner("CONFIDENCE VS CORRECTNESS ANALYSIS")

pred["correct_bool"] = (
    pred["correct"].astype(int) == 1
)

correct_conf = pred.loc[
    pred["correct_bool"],
    "confidence",
].astype(float)

incorrect_conf = pred.loc[
    ~pred["correct_bool"],
    "confidence",
].astype(float
)

confidence_summary = pd.DataFrame(
    {
        "group": [
            "correct",
            "incorrect",
            "all",
        ],
        "count": [
            len(correct_conf),
            len(incorrect_conf),
            len(pred),
        ],
        "mean_confidence": [
            safe_mean(correct_conf),
            safe_mean(incorrect_conf),
            safe_mean(pred["confidence"]),
        ],
        "std_confidence": [
            safe_std(correct_conf),
            safe_std(incorrect_conf),
            safe_std(pred["confidence"]),
        ],
        "min_confidence": [
            float(correct_conf.min())
            if len(correct_conf) else np.nan,
            float(incorrect_conf.min())
            if len(incorrect_conf) else np.nan,
            float(pred["confidence"].min()),
        ],
        "median_confidence": [
            float(correct_conf.median())
            if len(correct_conf) else np.nan,
            float(incorrect_conf.median())
            if len(incorrect_conf) else np.nan,
            float(pred["confidence"].median()),
        ],
        "max_confidence": [
            float(correct_conf.max())
            if len(correct_conf) else np.nan,
            float(incorrect_conf.max())
            if len(incorrect_conf) else np.nan,
            float(pred["confidence"].max()),
        ],
    }
)

confidence_summary.to_csv(
    OUT_CONFIDENCE,
    index=False,
)

log(
    confidence_summary.to_string(
        index=False
    )
)


# ----------------------------------------------------------------------
# Confidence bins
# ----------------------------------------------------------------------

confidence_bins = [
    0.0,
    0.50,
    0.60,
    0.70,
    0.80,
    0.90,
    0.95,
    1.000001,
]

bin_labels = [
    "<0.50",
    "0.50-0.59",
    "0.60-0.69",
    "0.70-0.79",
    "0.80-0.89",
    "0.90-0.94",
    ">=0.95",
]

pred["confidence_bin"] = pd.cut(
    pred["confidence"].astype(float),
    bins=confidence_bins,
    labels=bin_labels,
    right=False,
    include_lowest=True,
)

confidence_bin_analysis = (
    pred.groupby(
        "confidence_bin",
        observed=False,
    )
    .agg(
        recordings=("recording_id", "count"),
        correct=("correct_bool", "sum"),
        mean_confidence=("confidence", "mean"),
    )
    .reset_index()
)

confidence_bin_analysis["accuracy"] = (
    confidence_bin_analysis["correct"]
    / confidence_bin_analysis["recordings"]
)

confidence_bin_analysis.to_csv(
    TABLE_DIR
    / "confidence_bins.csv",
    index=False,
)

# ----------------------------------------------------------------------
# Confidence figure
# ----------------------------------------------------------------------

fig = plt.figure(figsize=(9, 6))

plt.hist(
    correct_conf,
    bins=10,
    alpha=0.65,
    label="Correct predictions",
)

if len(incorrect_conf):
    plt.hist(
        incorrect_conf,
        bins=10,
        alpha=0.65,
        label="Incorrect predictions",
    )

plt.xlabel("Prediction confidence")
plt.ylabel("Number of recordings")
plt.title(
    "ATAF-NET Test Confidence: Correct vs Incorrect"
)
plt.legend()
plt.tight_layout()

save_figure(
    fig,
    FIGURE_DIR
    / "confidence_correct_vs_incorrect.png",
)

passed(
    "Confidence correctness analysis completed."
)


# ======================================================================
# CLASS-WISE ROBUSTNESS / PERFORMANCE
# ======================================================================

banner("CLASS-WISE ROBUSTNESS ANALYSIS")

rows = []

for class_name in EXPECTED_CLASSES:
    class_df = pred[
        pred["true_class"] == class_name
    ].copy()

    count = len(class_df)

    if count == 0:
        fail(
            f"Test class has no recordings: {class_name}"
        )

    correct_count = int(
        class_df["correct_bool"].sum()
    )

    accuracy = (
        correct_count / count
    )

    incorrect_df = class_df[
        ~class_df["correct_bool"]
    ].copy()

    rows.append(
        {
            "class": class_name,
            "test_count": count,
            "correct": correct_count,
            "incorrect": len(incorrect_df),
            "accuracy": accuracy,
            "error_rate": 1.0 - accuracy,
            "mean_confidence_all": safe_mean(
                class_df["confidence"]
            ),
            "mean_confidence_correct": safe_mean(
                class_df.loc[
                    class_df["correct_bool"],
                    "confidence",
                ]
            ),
            "mean_confidence_incorrect": safe_mean(
                class_df.loc[
                    ~class_df["correct_bool"],
                    "confidence",
                ]
            ),
        }
    )

class_robustness_df = pd.DataFrame(rows)

# Add precision / recall / F1 from the frozen report
report_df = class_report.copy()

report_class_column = report_df.columns[0]

report_df = report_df.rename(
    columns={
        report_class_column: "class"
    }
)

report_class_rows = report_df[
    report_df["class"].isin(EXPECTED_CLASSES)
].copy()

for metric_column in [
    "precision",
    "recall",
    "f1-score",
]:
    if metric_column not in report_class_rows.columns:
        fail(
            f"Expected '{metric_column}' in ATAF-NET v2 Ablation Test "
            "classification report."
        )

report_class_rows = (
    report_class_rows[
        [
            "class",
            "precision",
            "recall",
            "f1-score",
        ]
    ]
    .rename(
        columns={
            "precision": "precision",
            "recall": "recall",
            "f1-score": "f1",
        }
    )
)

class_robustness_df = (
    class_robustness_df
    .merge(
        report_class_rows,
        on="class",
        how="left",
        validate="one_to_one",
    )
)

class_robustness_df["robustness_rank"] = (
    class_robustness_df["f1"]
    .rank(
        ascending=False,
        method="min",
    )
    .astype(int)
)

class_robustness_df = (
    class_robustness_df
    .sort_values(
        [
            "f1",
            "accuracy",
            "class",
        ],
        ascending=[
            False,
            False,
            True,
        ],
    )
    .reset_index(drop=True)
)

class_robustness_df.to_csv(
    OUT_CLASS_PERFORMANCE,
    index=False,
)

log(
    class_robustness_df.to_string(
        index=False
    )
)

fig = plt.figure(figsize=(11, 6))

x = np.arange(
    len(class_robustness_df)
)

plt.bar(
    x,
    class_robustness_df["f1"].to_numpy(),
)

plt.xticks(
    x,
    class_robustness_df["class"],
    rotation=45,
    ha="right",
)

plt.ylim(0, 1.05)
plt.ylabel("F1-score")
plt.xlabel("Class")
plt.title(
    "ATAF-NET Test Class-wise F1 Performance"
)
plt.tight_layout()

save_figure(
    fig,
    FIGURE_DIR
    / "classwise_f1.png",
)

passed(
    "Class-wise robustness/performance analysis completed."
)


# ======================================================================
# ERROR PAIR ANALYSIS
# ======================================================================

banner("ERROR CONFUSION STRUCTURE ANALYSIS")

error_pairs = (
    pred.loc[
        ~pred["correct_bool"],
        [
            "true_class",
            "predicted_class",
        ],
    ]
    .value_counts()
    .reset_index(name="error_count")
)

error_pairs = error_pairs.rename(
    columns={
        "true_class": "true_class",
        "predicted_class": "predicted_class",
    }
)

error_pairs["error_fraction"] = (
    error_pairs["error_count"]
    / len(errors)
    if len(errors)
    else 0.0
)

error_pairs.to_csv(
    OUT_ERROR_PAIRS,
    index=False,
)

error_concentration = (
    pred.loc[
        ~pred["correct_bool"]
    ]
    .groupby("true_class")
    .agg(
        errors=("recording_id", "count"),
        mean_error_confidence=(
            "confidence",
            "mean",
        ),
    )
    .reset_index()
)

error_concentration["fraction_of_all_errors"] = (
    error_concentration["errors"]
    / len(errors)
    if len(errors)
    else 0.0
)

error_concentration = (
    error_concentration
    .sort_values(
        "errors",
        ascending=False,
    )
    .reset_index(drop=True)
)

error_concentration.to_csv(
    OUT_ERROR_CONCENTRATION,
    index=False,
)

log("Top error transitions:")
log(
    error_pairs.head(15).to_string(
        index=False
    )
)

log()
log("Error concentration by true class:")
log(
    error_concentration.to_string(
        index=False
    )
)

# Error concentration figure
if len(error_concentration):
    fig = plt.figure(figsize=(10, 6))

    plt.bar(
        error_concentration["true_class"],
        error_concentration["errors"],
    )

    plt.xticks(
        rotation=45,
        ha="right",
    )

    plt.xlabel("True class")
    plt.ylabel("Number of errors")
    plt.title(
        "ATAF-NET Test Error Concentration by True Class"
    )
    plt.tight_layout()

    save_figure(
        fig,
        FIGURE_DIR
        / "error_concentration_by_class.png",
    )

passed(
    "Confusion/error concentration analysis completed."
)


# ======================================================================
# HARD CASE RECORDINGS
# ======================================================================

banner("HARD-CASE RECORDING ANALYSIS")

hard_cases = pred[
    ~pred["correct_bool"]
].copy()

hard_cases = hard_cases.sort_values(
    [
        "confidence",
        "true_class",
        "predicted_class",
    ],
    ascending=[
        False,
        True,
        True,
    ],
)

# Retain the most informative high-confidence errors first.
hard_cases = hard_cases[
    [
        "recording_id",
        "true_class",
        "predicted_class",
        "confidence",
        "correct",
    ]
].reset_index(drop=True)

hard_cases.insert(
    0,
    "error_rank",
    np.arange(
        1,
        len(hard_cases) + 1,
    ),
)

hard_cases.to_csv(
    OUT_HARD_CASES,
    index=False,
)

log(
    "Highest-confidence incorrect predictions:"
)

log(
    hard_cases.head(15).to_string(
        index=False
    )
)

passed(
    "Hard-case recording table created."
)


# ======================================================================
# TEMPORAL ATTENTION ANALYSIS
# ======================================================================

banner("TEMPORAL ATTENTION ROBUSTNESS ANALYSIS")

attention_only = attention_gate[
    [
        "recording_id",
        *attention_columns,
    ]
].copy()

attention_only = attention_only.merge(
    pred[
        [
            "recording_id",
            "true_class",
            "predicted_class",
            "correct_bool",
        ]
    ],
    on="recording_id",
    how="inner",
    validate="one_to_one",
)

if len(attention_only) != EXPECTED_TEST:
    fail(
        "Merged attention/prediction table does not "
        "contain exactly 260 recordings."
    )

attention_array = attention_only[
    attention_columns
].to_numpy(dtype=np.float64)

if not np.allclose(
    attention_array.sum(axis=1),
    1.0,
    atol=1e-6,
):
    fail(
        "Temporal attention weights do not sum to 1."
    )

attention_summary_rows = []

for index, column in enumerate(
    attention_columns,
    start=1,
):
    all_values = attention_only[column].to_numpy(
        dtype=np.float64
    )

    correct_values = attention_only.loc[
        attention_only["correct_bool"],
        column,
    ].to_numpy(dtype=np.float64)

    incorrect_values = attention_only.loc[
        ~attention_only["correct_bool"],
        column,
    ].to_numpy(dtype=np.float64)

    attention_summary_rows.append(
        {
            "time_step": index,
            "attention_column": column,
            "mean_all": safe_mean(all_values),
            "std_all": safe_std(all_values),
            "mean_correct": safe_mean(correct_values),
            "mean_incorrect": safe_mean(incorrect_values),
        }
    )

attention_summary_df = pd.DataFrame(
    attention_summary_rows
)

attention_summary_df.to_csv(
    OUT_ATTENTION_SUMMARY,
    index=False,
)

log(
    attention_summary_df.to_string(
        index=False
    )
)

fig = plt.figure(figsize=(9, 6))

time_steps = np.arange(
    1,
    len(attention_columns) + 1,
)

plt.plot(
    time_steps,
    attention_summary_df["mean_all"],
    marker="o",
    label="All",
)

plt.plot(
    time_steps,
    attention_summary_df["mean_correct"],
    marker="o",
    label="Correct",
)

if len(incorrect_conf):
    plt.plot(
        time_steps,
        attention_summary_df["mean_incorrect"],
        marker="o",
        label="Incorrect",
    )

plt.xlabel("Temporal step")
plt.ylabel("Mean attention weight")
plt.title(
    "ATAF-NET Temporal Attention Distribution"
)
plt.xticks(time_steps)
plt.legend()
plt.tight_layout()

save_figure(
    fig,
    FIGURE_DIR
    / "temporal_attention_distribution.png",
)

passed(
    "Temporal attention analysis completed and normalization verified."
)


# ----------------------------------------------------------------------
# Class-wise attention
# ----------------------------------------------------------------------

class_attention_rows = []

for class_name in EXPECTED_CLASSES:
    class_subset = attention_only[
        attention_only["true_class"] == class_name
    ]

    row = {
        "class": class_name,
        "test_count": len(class_subset),
    }

    for column in attention_columns:
        row[
            f"mean_{column}"
        ] = safe_mean(
            class_subset[column]
        )

    class_attention_rows.append(row)

class_attention_df = pd.DataFrame(
    class_attention_rows
)

class_attention_df.to_csv(
    OUT_CLASS_ATTENTION,
    index=False,
)

passed(
    "Class-wise temporal attention summary completed."
)


# ======================================================================
# MODALITY GATE ANALYSIS
# ======================================================================

banner("YAMNET / AST MODALITY GATE ANALYSIS")

gate_numeric = attention_gate[
    [
        "recording_id",
        *yamnet_gate_columns,
        *ast_gate_columns,
    ]
].copy()

gate_numeric = gate_numeric.merge(
    pred[
        [
            "recording_id",
            "true_class",
            "predicted_class",
            "correct_bool",
        ]
    ],
    on="recording_id",
    how="inner",
    validate="one_to_one",
)

if len(gate_numeric) != EXPECTED_TEST:
    fail(
        "Merged gate/prediction table does not contain "
        "exactly 260 recordings."
    )

yamnet_gate = gate_numeric[
    yamnet_gate_columns
].to_numpy(dtype=np.float64)

ast_gate = gate_numeric[
    ast_gate_columns
].to_numpy(dtype=np.float64)

if (
    np.min(yamnet_gate) < -1e-6
    or np.max(yamnet_gate) > 1.0 + 1e-6
):
    fail(
        "YAMNet gate values are outside [0,1]."
    )

if (
    np.min(ast_gate) < -1e-6
    or np.max(ast_gate) > 1.0 + 1e-6
):
    fail(
        "AST gate values are outside [0,1]."
    )

yamnet_mean = yamnet_gate.mean(axis=1)
ast_mean = ast_gate.mean(axis=1)

gate_summary = pd.DataFrame(
    {
        "group": [
            "all",
            "correct",
            "incorrect",
        ],
        "count": [
            EXPECTED_TEST,
            int(pred["correct_bool"].sum()),
            int((~pred["correct_bool"]).sum()),
        ],
        "mean_yamnet_gate": [
            safe_mean(yamnet_mean),
            safe_mean(
                yamnet_mean[
                    pred["correct_bool"].to_numpy()
                ]
            ),
            safe_mean(
                yamnet_mean[
                    (~pred["correct_bool"]).to_numpy()
                ]
            ),
        ],
        "std_yamnet_gate": [
            safe_std(yamnet_mean),
            safe_std(
                yamnet_mean[
                    pred["correct_bool"].to_numpy()
                ]
            ),
            safe_std(
                yamnet_mean[
                    (~pred["correct_bool"]).to_numpy()
                ]
            ),
        ],
        "mean_ast_gate": [
            safe_mean(ast_mean),
            safe_mean(
                ast_mean[
                    pred["correct_bool"].to_numpy()
                ]
            ),
            safe_mean(
                ast_mean[
                    (~pred["correct_bool"]).to_numpy()
                ]
            ),
        ],
        "std_ast_gate": [
            safe_std(ast_mean),
            safe_std(
                ast_mean[
                    pred["correct_bool"].to_numpy()
                ]
            ),
            safe_std(
                ast_mean[
                    (~pred["correct_bool"]).to_numpy()
                ]
            ),
        ],
    }
)

gate_summary.to_csv(
    OUT_GATE_SUMMARY,
    index=False,
)

log(
    gate_summary.to_string(
        index=False
    )
)

fig = plt.figure(figsize=(8, 6))

groups = [
    "All",
    "Correct",
    "Incorrect",
]

x = np.arange(3)
width = 0.35

plt.bar(
    x - width / 2,
    gate_summary["mean_yamnet_gate"],
    width,
    label="YAMNet gate",
)

plt.bar(
    x + width / 2,
    gate_summary["mean_ast_gate"],
    width,
    label="AST gate",
)

plt.xticks(
    x,
    groups,
)

plt.ylabel("Mean gate value")
plt.xlabel("Prediction group")
plt.title(
    "ATAF-NET Modality Gate Behavior"
)
plt.legend()
plt.tight_layout()

save_figure(
    fig,
    FIGURE_DIR
    / "modality_gate_behavior.png",
)

# ----------------------------------------------------------------------
# Class-wise gates
# ----------------------------------------------------------------------

class_gate_rows = []

for class_name in EXPECTED_CLASSES:
    mask = (
        pred["true_class"].to_numpy()
        == class_name
    )

    class_gate_rows.append(
        {
            "class": class_name,
            "test_count": int(mask.sum()),
            "mean_yamnet_gate": safe_mean(
                yamnet_mean[mask]
            ),
            "mean_ast_gate": safe_mean(
                ast_mean[mask]
            ),
            "yamnet_minus_ast_gate": (
                safe_mean(yamnet_mean[mask])
                - safe_mean(ast_mean[mask])
            ),
        }
    )

class_gate_df = pd.DataFrame(
    class_gate_rows
)

class_gate_df.to_csv(
    OUT_CLASS_GATE,
    index=False,
)

passed(
    "YAMNet and AST gate ranges verified within [0,1]."
)
passed(
    "Modality gate analysis completed."
)


# ======================================================================
# DESCRIPTIVE ATAF-NET v1 Test V1 VS ATAF-NET v2 Ablation Test FINAL COMPARISON
# ======================================================================

banner("DESCRIPTIVE V1 VS FINAL TEST COMPARISON")

v1_join = v1_pred[
    [
        "recording_id",
        "true_class",
        "predicted_class",
        "correct",
        "confidence",
    ]
].rename(
    columns={
        "predicted_class": "v1_predicted_class",
        "correct": "v1_correct",
        "confidence": "v1_confidence",
    }
)

final_join = pred[
    [
        "recording_id",
        "true_class",
        "predicted_class",
        "correct",
        "confidence",
    ]
].rename(
    columns={
        "predicted_class": "final_predicted_class",
        "correct": "final_correct",
        "confidence": "final_confidence",
    }
)

v1_final_join = v1_join.merge(
    final_join,
    on="recording_id",
    how="inner",
    validate="one_to_one",
    suffixes=("_v1", "_final"),
)

if len(v1_final_join) != EXPECTED_TEST:
    fail(
        "V1/final descriptive comparison does not contain "
        "260 paired test recordings."
    )

v1_final_join["true_class_match"] = (
    v1_final_join["true_class_v1"]
    == v1_final_join["true_class_final"]
)

if not v1_final_join["true_class_match"].all():
    fail(
        "True class labels differ between ATAF-NET v1 Test "
        "and ATAF-NET v2 Ablation Test for at least one recording."
    )

v1_final_join["both_correct"] = (
    (v1_final_join["v1_correct"] == 1)
    & (v1_final_join["final_correct"] == 1)
)

v1_final_join["v1_correct_final_wrong"] = (
    (v1_final_join["v1_correct"] == 1)
    & (v1_final_join["final_correct"] == 0)
)

v1_final_join["v1_wrong_final_correct"] = (
    (v1_final_join["v1_correct"] == 0)
    & (v1_final_join["final_correct"] == 1)
)

v1_final_join["both_wrong"] = (
    (v1_final_join["v1_correct"] == 0)
    & (v1_final_join["final_correct"] == 0)
)

comparison_summary = pd.DataFrame(
    {
        "metric": [
            "test_recordings",
            "v1_accuracy",
            "final_accuracy",
            "accuracy_difference_final_minus_v1",
            "v1_correct_final_correct",
            "v1_correct_final_wrong",
            "v1_wrong_final_correct",
            "both_wrong",
            "mean_v1_confidence",
            "mean_final_confidence",
        ],
        "value": [
            EXPECTED_TEST,
            v1_final_join["v1_correct"].mean(),
            v1_final_join["final_correct"].mean(),
            (
                v1_final_join["final_correct"].mean()
                - v1_final_join["v1_correct"].mean()
            ),
            int(
                v1_final_join["both_correct"].sum()
            ),
            int(
                v1_final_join[
                    "v1_correct_final_wrong"
                ].sum()
            ),
            int(
                v1_final_join[
                    "v1_wrong_final_correct"
                ].sum()
            ),
            int(
                v1_final_join["both_wrong"].sum()
            ),
            v1_final_join["v1_confidence"].mean(),
            v1_final_join["final_confidence"].mean(),
        ],
    }
)

comparison_summary.to_csv(
    OUT_V1_VS_FINAL,
    index=False,
)

log(
    comparison_summary.to_string(
        index=False
    )
)

passed(
    "ATAF-NET v1 Test v1 vs ATAF-NET v2 Ablation Test final comparison is descriptive only."
)


# ======================================================================
# CONFIGURATION / PROTOCOL RECORD
# ======================================================================

banner("Robustness and Error Analysis CONFIGURATION")

source_artifacts = [
    ATAF_NET_V2_ABLATION_TEST_PREDICTIONS,
    ATAF_NET_V2_ABLATION_TEST_ERRORS,
    ATAF_NET_V2_ABLATION_TEST_CLASSIFICATION_REPORT,
    ATAF_NET_V2_ABLATION_TEST_CLASSWISE,
    ATAF_NET_V2_ABLATION_TEST_CONFUSION,
    ATAF_NET_V2_ABLATION_TEST_SUMMARY,
    ATAF_NET_V2_ABLATION_TEST_ATTENTION_GATES,
    ATAF_NET_V2_ABLATION_TEST_CONFIG,
    ATAF_NET_V2_ABLATION_TEST_ARTIFACT_HASHES,
    ATAF_NET_V1_TEST_PREDICTIONS,
]

source_hash_rows = []

for path in source_artifacts:
    require_file(
        path,
        "source artifact",
    )

    source_hash_rows.append(
        {
            "artifact": path.name,
            "path": str(path),
            "sha256": sha256_file(path),
        }
    )

source_hash_df = pd.DataFrame(
    source_hash_rows
)

source_hash_df.to_csv(
    OUT_SOURCE_HASHES,
    index=False,
)

robustness_error_analysis_config = {
    "step": 48,
    "experiment": "Robustness and Error Analysis",
    "purpose": (
        "Post-hoc analysis of frozen ATAF-NET v2 Ablation Test final test "
        "predictions and diagnostic outputs."
    ),
    "dataset": {
        "total_recordings": EXPECTED_TOTAL,
        "training_recordings": EXPECTED_TRAIN,
        "validation_recordings": EXPECTED_VALIDATION,
        "test_recordings": EXPECTED_TEST,
        "num_classes": NUM_CLASSES,
        "classes": EXPECTED_CLASSES,
    },
    "protocol": {
        "training_performed": False,
        "new_inference_performed": False,
        "parameter_fitting_performed": False,
        "model_selection_performed": False,
        "hyperparameter_tuning_performed": False,
        "test_labels_used_to_modify_model": False,
        "primary_input": "ATAF-NET v2 Ablation Test frozen final test artifacts",
        "historical_reference": (
            "ATAF-NET v1 Test frozen v1 test predictions "
            "for descriptive comparison only"
        ),
    },
    "analyses": [
        "confidence_vs_correctness",
        "confidence_bins",
        "classwise_performance",
        "error_transition_pairs",
        "error_concentration",
        "hard_case_recordings",
        "temporal_attention_distribution",
        "classwise_temporal_attention",
        "modality_gate_behavior",
        "classwise_modality_gates",
        "descriptive_v1_vs_final_comparison",
    ],
    "source_artifacts": [
        str(path)
        for path in source_artifacts
    ],
    "outputs": {
        "tables": str(TABLE_DIR),
        "figures": str(FIGURE_DIR),
        "reports": str(REPORT_DIR),
        "config": str(CONFIG_DIR),
    },
}

with open(
    OUT_CONFIG,
    "w",
    encoding="utf-8",
) as file:
    json.dump(
        robustness_error_analysis_config,
        file,
        indent=4,
    )

passed(
    f"Robustness and Error Analysis configuration saved: {OUT_CONFIG}"
)


# ======================================================================
# REPORT GENERATION
# ======================================================================

banner("Robustness and Error Analysis REPORT")

overall_accuracy = (
    pred["correct_bool"].mean()
)

overall_error_rate = (
    1.0 - overall_accuracy
)

lowest_f1_class = (
    class_robustness_df
    .sort_values("f1")
    .iloc[0]
)

highest_f1_class = (
    class_robustness_df
    .sort_values("f1", ascending=False)
    .iloc[0]
)

top_error = (
    error_pairs.iloc[0]
    if len(error_pairs)
    else None
)

mean_attention = (
    attention_summary_df
    .sort_values(
        "mean_all",
        ascending=False,
    )
    .iloc[0]
)

mean_yamnet_gate_all = (
    gate_summary.loc[
        gate_summary["group"] == "all",
        "mean_yamnet_gate",
    ].iloc[0]
)

mean_ast_gate_all = (
    gate_summary.loc[
        gate_summary["group"] == "all",
        "mean_ast_gate",
    ].iloc[0]
)

report_lines = [
    "EcoSense-AI v2 - Robustness and Error Analysis",
    "ROBUSTNESS AND ERROR ANALYSIS",
    "",
    "Protocol:",
    "Robustness and Error Analysis is a post-hoc analysis step.",
    "No training was performed.",
    "No new inference was performed.",
    "No model selection was performed.",
    "No hyperparameter tuning was performed.",
    "The ATAF-NET v2 Ablation Test test artifacts remained frozen.",
    "",
    f"Test recordings: {EXPECTED_TEST}",
    f"Overall accuracy: {overall_accuracy:.6f}",
    f"Overall error rate: {overall_error_rate:.6f}",
    "",
    "Class-wise robustness:",
    (
        f"Highest F1 class: "
        f"{highest_f1_class['class']} "
        f"(F1={highest_f1_class['f1']:.6f})"
    ),
    (
        f"Lowest F1 class: "
        f"{lowest_f1_class['class']} "
        f"(F1={lowest_f1_class['f1']:.6f})"
    ),
    "",
    "Confidence analysis:",
    (
        f"Mean confidence, correct: "
        f"{safe_mean(correct_conf):.6f}"
    ),
    (
        f"Mean confidence, incorrect: "
        f"{safe_mean(incorrect_conf):.6f}"
    ),
    "",
    "Error structure:",
]

if top_error is not None:
    report_lines.append(
        (
            f"Most frequent error transition: "
            f"{top_error['true_class']} -> "
            f"{top_error['predicted_class']} "
            f"({int(top_error['error_count'])} cases)"
        )
    )
else:
    report_lines.append(
        "No errors were present."
    )

report_lines.extend(
    [
        "",
        "Temporal attention:",
        (
            f"Most attended temporal step: "
            f"t{int(mean_attention['time_step'])} "
            f"(mean={mean_attention['mean_all']:.6f})"
        ),
        "",
        "Mean modality gates:",
        (
            f"YAMNet gate mean: "
            f"{mean_yamnet_gate_all:.6f}"
        ),
        (
            f"AST gate mean: "
            f"{mean_ast_gate_all:.6f}"
        ),
        "",
        "Historical ATAF-NET v1 Test v1 reference:",
        (
            f"v1 accuracy: "
            f"{v1_final_join['v1_correct'].mean():.6f}"
        ),
        (
            f"final accuracy: "
            f"{v1_final_join['final_correct'].mean():.6f}"
        ),
        (
            f"accuracy difference (final - v1): "
            f"{v1_final_join['final_correct'].mean() - v1_final_join['v1_correct'].mean():.6f}"
        ),
        "",
        "Interpretation note:",
        "Robustness and Error Analysis identifies where the final ATAF-NET model is strong,",
        "where errors concentrate, whether incorrect predictions are",
        "high-confidence, and how temporal attention and modality gates",
        "behave on the frozen test predictions.",
        "These observations are descriptive and are not used to alter",
        "the final model.",
    ]
)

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
    f"Robustness and Error Analysis report saved: {OUT_REPORT}"
)


# ======================================================================
# FINAL OUTPUT INVENTORY
# ======================================================================

banner("FINAL Robustness and Error Analysis OUTPUT VERIFICATION")

final_outputs = [
    OUT_CLASS_PERFORMANCE,
    OUT_ERROR_PAIRS,
    OUT_ERROR_CONCENTRATION,
    OUT_CONFIDENCE,
    TABLE_DIR
    / "confidence_bins.csv",
    OUT_ATTENTION_SUMMARY,
    OUT_GATE_SUMMARY,
    OUT_CLASS_ATTENTION,
    OUT_CLASS_GATE,
    OUT_HARD_CASES,
    OUT_V1_VS_FINAL,
    FIGURE_DIR
    / "confidence_correct_vs_incorrect.png",
    FIGURE_DIR
    / "classwise_f1.png",
    FIGURE_DIR
    / "error_concentration_by_class.png",
    FIGURE_DIR
    / "temporal_attention_distribution.png",
    FIGURE_DIR
    / "modality_gate_behavior.png",
    OUT_SOURCE_HASHES,
    OUT_CONFIG,
    OUT_REPORT,
]

for path in final_outputs:
    if not path.exists():
        fail(
            f"Expected Robustness and Error Analysis output is missing:\n{path}"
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
    f"Robustness and Error Analysis log saved: {OUT_LOG}"
)

log()
log("=" * 78)
log("Robustness and Error Analysis COMPLETE")
log("=" * 78)
