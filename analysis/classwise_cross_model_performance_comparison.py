# ==============================================================================
# EcoSense-AI v2 - Classwise Cross-Model Comparison
# ==============================================================================
# CLASS-WISE CROSS-MODEL PERFORMANCE COMPARISON
#
# Classwise Cross-Model Comparison is an evaluation and comparison step.
# No model is retrained.
# No model parameters are modified.
# No test recording is used for model selection.
#
# This step compares the already-generated:
#   - AST Baseline AST baseline results
#   - ATAF-NET v1 Test ATAF-NET test results
#   - AST vs ATAF-NET Diagnostic AST vs ATAF-NET diagnostic results
#
# IMPORTANT:
# The AST Baseline classification report CSV stores class names in the first
# column/index rather than in a column literally named "class".
# This script explicitly supports that structure.
# ==============================================================================

from pathlib import Path
import hashlib
import json
import random
import sys

import numpy as np
import pandas as pd


# ==============================================================================
# Classwise Cross-Model Comparison IDENTIFICATION
# ==============================================================================

STEP_NAME = "Classwise Cross-Model Comparison"
STEP_TITLE = "CLASS-WISE CROSS-MODEL PERFORMANCE COMPARISON"
SEED = 42
DEVICE = "cpu"


# ==============================================================================
# PROJECT DIRECTORIES
# ==============================================================================

SCRIPT_PATH = Path(__file__).resolve()

# Expected structure:
# EcoSense-AI_Research/
# ├── code/
# │   └── dataset_analysis/
# │       └── classwise_cross_model_performance_comparison.py
# └── datasets/
#     └── analysis/
#         ├── ast_baseline/
#         ├── ataf_net_v1_test/
#         ├── ast_vs_ataf_net_diagnostic/
#         └── classwise_cross_model_comparison/

PROJECT_ROOT = SCRIPT_PATH.parents[2]

DATASETS_ANALYSIS_DIR = PROJECT_ROOT / "datasets" / "analysis"

AST_BASELINE_DIR = DATASETS_ANALYSIS_DIR / "ast_baseline"
ATAF_NET_V1_TEST_DIR = DATASETS_ANALYSIS_DIR / "ataf_net_v1_test"
AST_VS_ATAF_NET_DIAGNOSTIC_DIR = DATASETS_ANALYSIS_DIR / "ast_vs_ataf_net_diagnostic"
CLASSWISE_CROSS_MODEL_COMPARISON_DIR = (
    DATASETS_ANALYSIS_DIR
    / "classwise_cross_model_comparison"
)

AST_BASELINE_RESULTS_DIR = AST_BASELINE_DIR / "results"
ATAF_NET_V1_TEST_RESULTS_DIR = ATAF_NET_V1_TEST_DIR / "results"
AST_VS_ATAF_NET_DIAGNOSTIC_RESULTS_DIR = AST_VS_ATAF_NET_DIAGNOSTIC_DIR / "results"

CLASSWISE_CROSS_MODEL_COMPARISON_RESULTS_DIR = CLASSWISE_CROSS_MODEL_COMPARISON_DIR / "results"
CLASSWISE_CROSS_MODEL_COMPARISON_REPORTS_DIR = CLASSWISE_CROSS_MODEL_COMPARISON_DIR / "reports"
CLASSWISE_CROSS_MODEL_COMPARISON_CONFIG_DIR = CLASSWISE_CROSS_MODEL_COMPARISON_DIR / "config"


# ==============================================================================
# EXPECTED EXPERIMENTAL TAXONOMY
# ==============================================================================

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

CLASS_TO_INDEX = {
    class_name: index
    for index, class_name in enumerate(EXPECTED_CLASSES)
}

INDEX_TO_CLASS = {
    index: class_name
    for index, class_name in enumerate(EXPECTED_CLASSES)
}


# ==============================================================================
# EXPECTED SOURCE ARTIFACTS
# ==============================================================================

AST_CLASSWISE_FILE = (
    AST_BASELINE_RESULTS_DIR
    / "test_classwise_performance.csv"
)

AST_CLASSIFICATION_REPORT_FILE = (
    AST_BASELINE_RESULTS_DIR
    / "test_classification_report.csv"
)

AST_CONFUSION_MATRIX_FILE = (
    AST_BASELINE_RESULTS_DIR
    / "test_confusion_matrix.csv"
)

AST_TEST_RESULTS_FILE = (
    AST_BASELINE_RESULTS_DIR
    / "test_results.csv"
)

AST_SUMMARY_FILE = (
    AST_BASELINE_RESULTS_DIR
    / "ast_baseline_summary.csv"
)

ATAF_CLASSIFICATION_REPORT_FILE = (
    ATAF_NET_V1_TEST_RESULTS_DIR
    / "ataf_net_classification_report.csv"
)

ATAF_CONFUSION_MATRIX_FILE = (
    ATAF_NET_V1_TEST_RESULTS_DIR
    / "ataf_net_confusion_matrix.csv"
)

ATAF_PREDICTIONS_FILE = (
    ATAF_NET_V1_TEST_RESULTS_DIR
    / "ataf_net_v1_test_ataf_net_test_predictions.csv"
)

ATAF_SUMMARY_FILE = (
    ATAF_NET_V1_TEST_RESULTS_DIR
    / "ataf_net_test_summary.csv"
)

ATAF_ERRORS_FILE = (
    ATAF_NET_V1_TEST_RESULTS_DIR
    / "ataf_net_test_errors.csv"
)

AST_VS_ATAF_NET_DIAGNOSTIC_CLASSWISE_FILE = (
    AST_VS_ATAF_NET_DIAGNOSTIC_RESULTS_DIR
    / "classwise_ast_vs_ataf_net.csv"
)


# ==============================================================================
# Classwise Cross-Model Comparison OUTPUT ARTIFACTS
# ==============================================================================

OUTPUT_CLASSWISE_PERFORMANCE = (
    CLASSWISE_CROSS_MODEL_COMPARISON_RESULTS_DIR
    / "classwise_cross_model_performance.csv"
)

OUTPUT_CLASSWISE_PRF = (
    CLASSWISE_CROSS_MODEL_COMPARISON_RESULTS_DIR
    / "classwise_precision_recall_f1_comparison.csv"
)

OUTPUT_CLASSWISE_CONFUSION = (
    CLASSWISE_CROSS_MODEL_COMPARISON_RESULTS_DIR
    / "classwise_confusion_analysis.csv"
)

OUTPUT_MODEL_SUMMARY = (
    CLASSWISE_CROSS_MODEL_COMPARISON_RESULTS_DIR
    / "cross_model_summary.csv"
)

OUTPUT_MODEL_METRICS = (
    CLASSWISE_CROSS_MODEL_COMPARISON_RESULTS_DIR
    / "overall_metric_comparison.csv"
)

OUTPUT_PERFORMANCE_GAPS = (
    CLASSWISE_CROSS_MODEL_COMPARISON_RESULTS_DIR
    / "performance_gaps.csv"
)

OUTPUT_STRENGTHS_WEAKNESSES = (
    CLASSWISE_CROSS_MODEL_COMPARISON_RESULTS_DIR
    / "classwise_strengths_weaknesses.csv"
)

OUTPUT_RANKING = (
    CLASSWISE_CROSS_MODEL_COMPARISON_RESULTS_DIR
    / "classwise_model_ranking.csv"
)

OUTPUT_CONFUSION_COMPARISON = (
    CLASSWISE_CROSS_MODEL_COMPARISON_RESULTS_DIR
    / "confusion_matrix_comparison.csv"
)

OUTPUT_REPORT = (
    CLASSWISE_CROSS_MODEL_COMPARISON_REPORTS_DIR
    / "classwise_cross_model_report.txt"
)

OUTPUT_CONFIG = (
    CLASSWISE_CROSS_MODEL_COMPARISON_CONFIG_DIR
    / "classwise_cross_model_config.json"
)

OUTPUT_HASHES = (
    CLASSWISE_CROSS_MODEL_COMPARISON_RESULTS_DIR
    / "source_artifact_hashes.csv"
)


# ==============================================================================
# UTILITY FUNCTIONS
# ==============================================================================

def print_header(title):
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def print_subheader(title):
    print()
    print("-" * 78)
    print(title)
    print("-" * 78)


def fail(message):
    print()
    print("FAIL:", message)
    raise RuntimeError(message)


def ensure_directory(path):
    path.mkdir(parents=True, exist_ok=True)


def require_file(path, description):
    if not path.exists():
        fail(
            f"{description} not found.\n"
            f"Expected path: {path}"
        )

    print(f"PASS: {description}")
    print(f"      {path}")


def save_csv(df, path):
    ensure_directory(path.parent)
    df.to_csv(path, index=False)
    print(f"PASS: Saved: {path}")


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


def file_sha256(path):
    sha256 = hashlib.sha256()

    with open(path, "rb") as file:
        while True:
            chunk = file.read(1024 * 1024)

            if not chunk:
                break

            sha256.update(chunk)

    return sha256.hexdigest()


def clean_class_name(value):
    if pd.isna(value):
        return None

    value = str(value).strip()

    # Remove accidental whitespace.
    value = " ".join(value.split())

    return value


# ==============================================================================
# CLASSIFICATION REPORT LOADER
# ==============================================================================

def normalize_report_columns(df):
    """
    Normalize classification-report CSV structure.

    IMPORTANT FIX:
    AST Baseline classification report does NOT necessarily have a literal
    'class' column.

    Typical pandas CSV produced from a classification report may look like:

        Unnamed: 0,precision,recall,f1-score,support
        chainsaw,1.0,1.0,1.0,20
        ...
        accuracy,0.9538,0.9538,0.9538,260
        macro avg,...
        weighted avg,...

    Therefore:
      1. Detect a class column if one exists.
      2. Otherwise use the first column as the class/index column.
      3. Rename it to 'class'.
    """

    df = df.copy()

    if df.empty:
        fail("Classification report is empty.")

    # Normalize column names.
    df.columns = [
        str(column).strip()
        for column in df.columns
    ]

    # Case-insensitive search for an actual class column.
    class_candidates = [
        column
        for column in df.columns
        if str(column).strip().lower()
        in {
            "class",
            "class_name",
            "label",
            "category",
            "target",
        }
    ]

    if class_candidates:
        class_column = class_candidates[0]

        if class_column != "class":
            df = df.rename(
                columns={
                    class_column: "class"
                }
            )

    else:
        # ------------------------------------------------------------------
        # CRITICAL FIX:
        # The first column is the pandas index exported to CSV.
        # ------------------------------------------------------------------
        first_column = df.columns[0]

        df = df.rename(
            columns={
                first_column: "class"
            }
        )

    df["class"] = df["class"].apply(clean_class_name)

    return df


def extract_report_metrics(
    report_df,
    model_name
):
    """
    Extract class-wise precision, recall, F1 and support.

    Ignores:
      - accuracy
      - macro avg
      - weighted avg
      - other aggregate rows

    Requires all 13 experimental classes.
    """

    df = normalize_report_columns(report_df)

    required_metric_columns = {
        "precision",
        "recall",
        "f1-score",
        "support",
    }

    missing = [
        column
        for column in required_metric_columns
        if column not in df.columns
    ]

    if missing:
        fail(
            f"{model_name} classification report is missing "
            f"required columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )

    rows = []

    for class_name in EXPECTED_CLASSES:

        matching = df[
            df["class"].astype(str).str.strip()
            == class_name
        ]

        if matching.empty:
            fail(
                f"{model_name} classification report does not contain "
                f"class '{class_name}'.\n"
                f"Available class labels: "
                f"{df['class'].dropna().tolist()}"
            )

        row = matching.iloc[0]

        rows.append(
            {
                "class": class_name,
                f"{model_name.lower()}_precision": float(
                    row["precision"]
                ),
                f"{model_name.lower()}_recall": float(
                    row["recall"]
                ),
                f"{model_name.lower()}_f1": float(
                    row["f1-score"]
                ),
                f"{model_name.lower()}_support": int(
                    round(float(row["support"]))
                ),
            }
        )

    result = pd.DataFrame(rows)

    print(
        f"PASS: Extracted {model_name} class-wise "
        f"precision, recall and F1."
    )

    return result


# ==============================================================================
# CLASS-WISE ACCURACY EXTRACTION
# ==============================================================================

def extract_ast_classwise_accuracy(ast_classwise_df):
    df = ast_classwise_df.copy()

    df.columns = [
        str(column).strip()
        for column in df.columns
    ]

    required = {
        "class",
        "correct",
        "total",
        "class_accuracy",
    }

    missing = required - set(df.columns)

    if missing:
        fail(
            "AST class-wise performance file is missing columns: "
            f"{sorted(missing)}"
        )

    df["class"] = df["class"].apply(clean_class_name)

    result_rows = []

    for class_name in EXPECTED_CLASSES:

        matching = df[
            df["class"] == class_name
        ]

        if matching.empty:
            fail(
                f"AST class-wise performance does not contain "
                f"class '{class_name}'."
            )

        row = matching.iloc[0]

        result_rows.append(
            {
                "class": class_name,
                "ast_correct": int(row["correct"]),
                "ast_total": int(row["total"]),
                "ast_accuracy": float(
                    row["class_accuracy"]
                ),
            }
        )

    result = pd.DataFrame(result_rows)

    return result


# ==============================================================================
# ATAF-NET CLASS-WISE ACCURACY
# ==============================================================================

def extract_ataf_classwise_accuracy(
    predictions_df
):
    df = predictions_df.copy()

    df.columns = [
        str(column).strip()
        for column in df.columns
    ]

    # Expected columns from ATAF-NET v1 Test.
    possible_true_columns = [
        "true_class",
        "true_label",
        "actual_class",
        "target_class",
        "class",
    ]

    possible_pred_columns = [
        "predicted_class",
        "pred_class",
        "prediction",
        "predicted_label",
    ]

    true_column = None
    pred_column = None

    for column in possible_true_columns:
        if column in df.columns:
            true_column = column
            break

    for column in possible_pred_columns:
        if column in df.columns:
            pred_column = column
            break

    if true_column is None:
        fail(
            "ATAF-NET test predictions do not contain a recognizable "
            "true-class column.\n"
            f"Available columns: {list(df.columns)}"
        )

    if pred_column is None:
        fail(
            "ATAF-NET test predictions do not contain a recognizable "
            "predicted-class column.\n"
            f"Available columns: {list(df.columns)}"
        )

    df[true_column] = df[true_column].apply(
        clean_class_name
    )

    df[pred_column] = df[pred_column].apply(
        clean_class_name
    )

    rows = []

    for class_name in EXPECTED_CLASSES:

        class_rows = df[
            df[true_column] == class_name
        ]

        total = len(class_rows)

        correct = int(
            (
                class_rows[true_column]
                == class_rows[pred_column]
            ).sum()
        )

        if total == 0:
            fail(
                f"ATAF-NET predictions contain no test samples "
                f"for class '{class_name}'."
            )

        accuracy = correct / total

        rows.append(
            {
                "class": class_name,
                "ataf_net_correct": correct,
                "ataf_net_total": total,
                "ataf_net_accuracy": accuracy,
            }
        )

    result = pd.DataFrame(rows)

    return result


# ==============================================================================
# CONFUSION MATRIX LOADING
# ==============================================================================

def load_confusion_matrix(
    path,
    model_name
):
    df = pd.read_csv(path)

    if df.empty:
        fail(
            f"{model_name} confusion matrix is empty."
        )

    # The expected pandas-exported matrix is 13 rows x 14 columns:
    # first column = class/index label
    # remaining 13 columns = predicted classes
    #
    # Drop an automatically exported index column if present.

    if df.shape[1] == 14:
        first_column = df.columns[0]

        first_values = (
            df[first_column]
            .astype(str)
            .str.strip()
            .tolist()
        )

        if all(
            value in EXPECTED_CLASSES
            for value in first_values
        ):
            df = df.drop(
                columns=[first_column]
            )

    elif df.shape[1] == 13:
        pass

    else:
        fail(
            f"{model_name} confusion matrix has unexpected "
            f"shape {df.shape}. Expected 13x13 or 13x14."
        )

    # Ensure numeric.
    df = df.apply(
        pd.to_numeric,
        errors="coerce"
    )

    if df.isna().any().any():
        fail(
            f"{model_name} confusion matrix contains "
            f"non-numeric or missing values."
        )

    matrix = df.to_numpy(dtype=int)

    if matrix.shape != (13, 13):
        fail(
            f"{model_name} confusion matrix could not be "
            f"normalized to (13, 13). Got {matrix.shape}."
        )

    return matrix


# ==============================================================================
# OVERALL METRICS
# ==============================================================================

def calculate_overall_metrics_from_classwise(
    ast_classwise,
    ataf_classwise,
    ast_report,
    ataf_report
):
    ast_total = int(
        ast_classwise["ast_total"].sum()
    )

    ast_correct = int(
        ast_classwise["ast_correct"].sum()
    )

    ataf_total = int(
        ataf_classwise["ataf_net_total"].sum()
    )

    ataf_correct = int(
        ataf_classwise["ataf_net_correct"].sum()
    )

    ast_accuracy = (
        ast_correct / ast_total
        if ast_total > 0
        else np.nan
    )

    ataf_accuracy = (
        ataf_correct / ataf_total
        if ataf_total > 0
        else np.nan
    )

    ast_report_normalized = normalize_report_columns(
        ast_report
    )

    ataf_report_normalized = normalize_report_columns(
        ataf_report
    )

    def get_macro_metric(
        report,
        metric_column
    ):
        rows = report[
            report["class"].astype(str).str.strip()
            == "macro avg"
        ]

        if rows.empty:
            return np.nan

        return float(
            rows.iloc[0][metric_column]
        )

    def get_weighted_metric(
        report,
        metric_column
    ):
        rows = report[
            report["class"].astype(str).str.strip()
            == "weighted avg"
        ]

        if rows.empty:
            return np.nan

        return float(
            rows.iloc[0][metric_column]
        )

    ast_macro_precision = get_macro_metric(
        ast_report_normalized,
        "precision"
    )

    ast_macro_recall = get_macro_metric(
        ast_report_normalized,
        "recall"
    )

    ast_macro_f1 = get_macro_metric(
        ast_report_normalized,
        "f1-score"
    )

    ast_weighted_f1 = get_weighted_metric(
        ast_report_normalized,
        "f1-score"
    )

    ataf_macro_precision = get_macro_metric(
        ataf_report_normalized,
        "precision"
    )

    ataf_macro_recall = get_macro_metric(
        ataf_report_normalized,
        "recall"
    )

    ataf_macro_f1 = get_macro_metric(
        ataf_report_normalized,
        "f1-score"
    )

    ataf_weighted_f1 = get_weighted_metric(
        ataf_report_normalized,
        "f1-score"
    )

    ast_balanced_accuracy = float(
        ast_classwise["ast_accuracy"].mean()
    )

    ataf_balanced_accuracy = float(
        ataf_classwise["ataf_net_accuracy"].mean()
    )

    rows = [
        {
            "model": "AST",
            "accuracy": ast_accuracy,
            "balanced_accuracy": ast_balanced_accuracy,
            "macro_precision": ast_macro_precision,
            "macro_recall": ast_macro_recall,
            "macro_f1": ast_macro_f1,
            "weighted_f1": ast_weighted_f1,
            "test_samples": ast_total,
        },
        {
            "model": "ATAF-NET",
            "accuracy": ataf_accuracy,
            "balanced_accuracy": ataf_balanced_accuracy,
            "macro_precision": ataf_macro_precision,
            "macro_recall": ataf_macro_recall,
            "macro_f1": ataf_macro_f1,
            "weighted_f1": ataf_weighted_f1,
            "test_samples": ataf_total,
        },
    ]

    return pd.DataFrame(rows)


# ==============================================================================
# MAIN
# ==============================================================================

def main():

    print_header(
        "EcoSense-AI v2 - Classwise Cross-Model Comparison"
    )

    print(
        "CLASS-WISE CROSS-MODEL PERFORMANCE COMPARISON"
    )

    print()
    print(
        "Classwise Cross-Model Comparison is an evaluation and comparison step."
    )
    print(
        "No model is retrained."
    )
    print(
        "No model parameters are modified."
    )
    print(
        "No test recording is used for model selection."
    )

    # ==========================================================================
    # DIRECTORY VERIFICATION
    # ==========================================================================

    print_subheader(
        "DIRECTORY VERIFICATION"
    )

    if not PROJECT_ROOT.exists():
        fail(
            f"Project root does not exist: {PROJECT_ROOT}"
        )

    print("PASS: Project root exists.")

    if not AST_BASELINE_DIR.exists():
        fail(
            f"AST Baseline AST directory does not exist: {AST_BASELINE_DIR}"
        )

    print("PASS: AST Baseline AST directory exists.")

    if not ATAF_NET_V1_TEST_DIR.exists():
        fail(
            f"ATAF-NET v1 Test ATAF-NET directory does not exist: {ATAF_NET_V1_TEST_DIR}"
        )

    print("PASS: ATAF-NET v1 Test ATAF-NET directory exists.")

    if not AST_VS_ATAF_NET_DIAGNOSTIC_DIR.exists():
        fail(
            f"AST vs ATAF-NET Diagnostic diagnostic directory does not exist: {AST_VS_ATAF_NET_DIAGNOSTIC_DIR}"
        )

    print("PASS: AST vs ATAF-NET Diagnostic diagnostic directory exists.")

    ensure_directory(CLASSWISE_CROSS_MODEL_COMPARISON_RESULTS_DIR)
    ensure_directory(CLASSWISE_CROSS_MODEL_COMPARISON_REPORTS_DIR)
    ensure_directory(CLASSWISE_CROSS_MODEL_COMPARISON_CONFIG_DIR)

    print(
        "PASS: Classwise Cross-Model Comparison output directories are ready."
    )

    # ==========================================================================
    # SOURCE ARTIFACT VERIFICATION
    # ==========================================================================

    print_subheader(
        "SOURCE ARTIFACT VERIFICATION"
    )

    source_artifacts = [
        (
            AST_CLASSWISE_FILE,
            "AST test_classwise_performance.csv",
        ),
        (
            AST_CLASSIFICATION_REPORT_FILE,
            "AST test_classification_report.csv",
        ),
        (
            AST_CONFUSION_MATRIX_FILE,
            "AST test_confusion_matrix.csv",
        ),
        (
            AST_TEST_RESULTS_FILE,
            "AST test_results.csv",
        ),
        (
            AST_SUMMARY_FILE,
            "AST ast_baseline_summary.csv",
        ),
        (
            ATAF_CLASSIFICATION_REPORT_FILE,
            "ATAF-NET ataf_net_classification_report.csv",
        ),
        (
            ATAF_CONFUSION_MATRIX_FILE,
            "ATAF-NET ataf_net_confusion_matrix.csv",
        ),
        (
            ATAF_PREDICTIONS_FILE,
            "ATAF-NET ataf_net_v1_test_ataf_net_test_predictions.csv",
        ),
        (
            ATAF_SUMMARY_FILE,
            "ATAF-NET ataf_net_test_summary.csv",
        ),
        (
            ATAF_ERRORS_FILE,
            "ATAF-NET ataf_net_test_errors.csv",
        ),
        (
            AST_VS_ATAF_NET_DIAGNOSTIC_CLASSWISE_FILE,
            "AST vs ATAF-NET Diagnostic class-wise comparison artifact",
        ),
    ]

    for path, description in source_artifacts:
        require_file(
            path,
            description
        )

    # ==========================================================================
    # REPRODUCIBILITY
    # ==========================================================================

    print_subheader(
        "REPRODUCIBILITY CONFIGURATION"
    )

    set_random_seed(SEED)

    print(f"Seed: {SEED}")
    print(f"Device: {DEVICE}")
    print("PASS: Random seed configured.")

    # ==========================================================================
    # LOAD EXISTING ARTIFACTS
    # ==========================================================================

    print_subheader(
        "LOADING EXISTING ARTIFACTS"
    )

    ast_classwise = pd.read_csv(
        AST_CLASSWISE_FILE
    )

    ast_report = pd.read_csv(
        AST_CLASSIFICATION_REPORT_FILE
    )

    ast_confusion_df = pd.read_csv(
        AST_CONFUSION_MATRIX_FILE
    )

    ast_test_results = pd.read_csv(
        AST_TEST_RESULTS_FILE
    )

    ast_summary = pd.read_csv(
        AST_SUMMARY_FILE
    )

    ataf_report = pd.read_csv(
        ATAF_CLASSIFICATION_REPORT_FILE
    )

    ataf_confusion_df = pd.read_csv(
        ATAF_CONFUSION_MATRIX_FILE
    )

    ataf_predictions = pd.read_csv(
        ATAF_PREDICTIONS_FILE
    )

    ataf_summary = pd.read_csv(
        ATAF_SUMMARY_FILE
    )

    ataf_errors = pd.read_csv(
        ATAF_ERRORS_FILE
    )

    ast_vs_ataf_net_diagnostic_classwise = pd.read_csv(
        AST_VS_ATAF_NET_DIAGNOSTIC_CLASSWISE_FILE
    )

    print(
        "PASS: Loaded AST class-wise performance"
    )
    print(
        f"      Rows: {len(ast_classwise)}"
    )
    print(
        f"      Columns: {len(ast_classwise.columns)}"
    )

    print(
        "PASS: Loaded AST classification report"
    )
    print(
        f"      Rows: {len(ast_report)}"
    )
    print(
        f"      Columns: {len(ast_report.columns)}"
    )

    print(
        "PASS: Loaded AST confusion matrix"
    )
    print(
        f"      Rows: {len(ast_confusion_df)}"
    )
    print(
        f"      Columns: {len(ast_confusion_df.columns)}"
    )

    print(
        "PASS: Loaded AST test results"
    )
    print(
        f"      Rows: {len(ast_test_results)}"
    )
    print(
        f"      Columns: {len(ast_test_results.columns)}"
    )

    print(
        "PASS: Loaded AST summary"
    )
    print(
        f"      Rows: {len(ast_summary)}"
    )
    print(
        f"      Columns: {len(ast_summary.columns)}"
    )

    print(
        "PASS: Loaded ATAF-NET classification report"
    )
    print(
        f"      Rows: {len(ataf_report)}"
    )
    print(
        f"      Columns: {len(ataf_report.columns)}"
    )

    print(
        "PASS: Loaded ATAF-NET confusion matrix"
    )
    print(
        f"      Rows: {len(ataf_confusion_df)}"
    )
    print(
        f"      Columns: {len(ataf_confusion_df.columns)}"
    )

    print(
        "PASS: Loaded ATAF-NET test predictions"
    )
    print(
        f"      Rows: {len(ataf_predictions)}"
    )
    print(
        f"      Columns: {len(ataf_predictions.columns)}"
    )

    print(
        "PASS: Loaded ATAF-NET test summary"
    )
    print(
        f"      Rows: {len(ataf_summary)}"
    )
    print(
        f"      Columns: {len(ataf_summary.columns)}"
    )

    print(
        "PASS: Loaded ATAF-NET test errors"
    )
    print(
        f"      Rows: {len(ataf_errors)}"
    )
    print(
        f"      Columns: {len(ataf_errors.columns)}"
    )

    print(
        "PASS: Loaded AST vs ATAF-NET Diagnostic class-wise comparison"
    )
    print(
        f"      Rows: {len(ast_vs_ataf_net_diagnostic_classwise)}"
    )
    print(
        f"      Columns: {len(ast_vs_ataf_net_diagnostic_classwise.columns)}"
    )

    # ==========================================================================
    # DATASET VERIFICATION
    # ==========================================================================

    print_subheader(
        "DATASET VERIFICATION"
    )

    ataf_test_rows = len(
        ataf_predictions
    )

    print(
        f"ATAF-NET test prediction rows: "
        f"{ataf_test_rows}"
    )

    if ataf_test_rows != 260:
        fail(
            "ATAF-NET test predictions do not contain "
            "exactly 260 recordings."
        )

    print(
        "PASS: ATAF-NET contains exactly 260 test predictions."
    )

    # ==========================================================================
    # CLASS VERIFICATION
    # ==========================================================================

    print_subheader(
        "CLASS VERIFICATION"
    )

    print(
        "Expected 13-class experimental taxonomy:"
    )

    for index, class_name in enumerate(
        EXPECTED_CLASSES
    ):
        print(
            f"{index:2d}: {class_name}"
        )

    print(
        "PASS: Expected 13-class experimental taxonomy loaded."
    )

    # ==========================================================================
    # EXTRACT AST CLASS-WISE ACCURACY
    # ==========================================================================

    print_subheader(
        "EXTRACTING AST CLASS-WISE METRICS"
    )

    ast_accuracy = extract_ast_classwise_accuracy(
        ast_classwise
    )

    print(
        ast_accuracy.to_string(
            index=False
        )
    )

    print(
        "PASS: AST class-wise metrics verified."
    )

    # ==========================================================================
    # EXTRACT ATAF-NET CLASS-WISE ACCURACY
    # ==========================================================================

    print_subheader(
        "EXTRACTING ATAF-NET CLASS-WISE METRICS"
    )

    ataf_accuracy = extract_ataf_classwise_accuracy(
        ataf_predictions
    )

    print(
        ataf_accuracy.to_string(
            index=False
        )
    )

    print(
        "PASS: ATAF-NET class-wise metrics verified."
    )

    # ==========================================================================
    # CLASS-WISE ACCURACY COMPARISON
    # ==========================================================================

    print_subheader(
        "CLASS-WISE CROSS-MODEL PERFORMANCE COMPARISON"
    )

    classwise = ast_accuracy.merge(
        ataf_accuracy,
        on="class",
        how="inner",
        validate="one_to_one",
    )

    if len(classwise) != 13:
        fail(
            "Class-wise AST and ATAF-NET comparison does not "
            "contain exactly 13 classes."
        )

    classwise["accuracy_difference"] = (
        classwise["ataf_net_accuracy"]
        - classwise["ast_accuracy"]
    )

    classwise[
        "difference_percentage_points"
    ] = (
        classwise["accuracy_difference"]
        * 100.0
    )

    classwise["ataf_better"] = (
        classwise["accuracy_difference"] > 0
    )

    classwise["ast_better"] = (
        classwise["accuracy_difference"] < 0
    )

    classwise["tie"] = (
        classwise["accuracy_difference"] == 0
    )

    # Rank:
    # 1 = best
    # 2 = tie/equal
    # 3 = lower
    #
    # Since only two models are being compared:
    # ATAF-NET gets rank 1 if better,
    # AST gets rank 1 if AST is better.
    #
    # For compatibility with the established Classwise Cross-Model Comparison output,
    # accuracy_rank represents ATAF-NET's rank:
    # 1 = ATAF-NET better
    # 2 = tie
    # 3 = AST better.

    classwise["accuracy_rank"] = np.select(
        [
            classwise["ataf_better"],
            classwise["tie"],
            classwise["ast_better"],
        ],
        [
            1.0,
            2.0,
            3.0,
        ],
        default=np.nan,
    )

    print(
        classwise.to_string(
            index=False
        )
    )

    save_csv(
        classwise,
        OUTPUT_CLASSWISE_PERFORMANCE
    )

    # ==========================================================================
    # CLASS-WISE PRECISION, RECALL AND F1
    # ==========================================================================

    print_subheader(
        "CLASS-WISE PRECISION, RECALL AND F1 COMPARISON"
    )

    print(
        "Reading AST classification report."
    )

    print(
        "AST report raw columns:"
    )
    print(
        list(ast_report.columns)
    )

    # --------------------------------------------------------------------------
    # THIS IS THE FIX FOR THE FAILURE:
    #
    # The first column may be "Unnamed: 0" because the class names were stored
    # as the DataFrame index when AST Baseline exported the classification report.
    #
    # extract_report_metrics() automatically renames that first column to
    # "class".
    # --------------------------------------------------------------------------

    ast_report_metrics = extract_report_metrics(
        ast_report,
        "AST"
    )

    print(
        ast_report_metrics.to_string(
            index=False
        )
    )

    print(
        "PASS: AST class-wise precision/recall/F1 extracted."
    )

    print()
    print(
        "Reading ATAF-NET classification report."
    )

    print(
        "ATAF-NET report raw columns:"
    )
    print(
        list(ataf_report.columns)
    )

    ataf_report_metrics = extract_report_metrics(
        ataf_report,
        "ATAF-NET"
    )

    print(
        ataf_report_metrics.to_string(
            index=False
        )
    )

    print(
        "PASS: ATAF-NET class-wise precision/recall/F1 extracted."
    )

    classwise_prf = ast_report_metrics.merge(
        ataf_report_metrics,
        on="class",
        how="inner",
        validate="one_to_one",
    )

    if len(classwise_prf) != 13:
        fail(
            "Class-wise precision/recall/F1 comparison does not "
            "contain exactly 13 classes."
        )

    classwise_prf[
        "precision_difference"
    ] = (
        classwise_prf["ataf-net_precision"]
        if "ataf-net_precision"
        in classwise_prf.columns
        else 0
    )

    # The column name generated from "ATAF-NET" becomes
    # "ataf-net_precision", which is awkward but valid.
    #
    # Rename to clean names.

    classwise_prf = classwise_prf.rename(
        columns={
            "ataf-net_precision":
                "ataf_net_precision",
            "ataf-net_recall":
                "ataf_net_recall",
            "ataf-net_f1":
                "ataf_net_f1",
            "ataf-net_support":
                "ataf_net_support",
        }
    )

    classwise_prf = classwise_prf.drop(
        columns=[
            "precision_difference"
        ],
        errors="ignore",
    )

    classwise_prf[
        "precision_difference"
    ] = (
        classwise_prf["ataf_net_precision"]
        - classwise_prf["ast_precision"]
    )

    classwise_prf[
        "recall_difference"
    ] = (
        classwise_prf["ataf_net_recall"]
        - classwise_prf["ast_recall"]
    )

    classwise_prf[
        "f1_difference"
    ] = (
        classwise_prf["ataf_net_f1"]
        - classwise_prf["ast_f1"]
    )

    classwise_prf[
        "precision_difference_percentage_points"
    ] = (
        classwise_prf["precision_difference"]
        * 100.0
    )

    classwise_prf[
        "recall_difference_percentage_points"
    ] = (
        classwise_prf["recall_difference"]
        * 100.0
    )

    classwise_prf[
        "f1_difference_percentage_points"
    ] = (
        classwise_prf["f1_difference"]
        * 100.0
    )

    print(
        classwise_prf.to_string(
            index=False
        )
    )

    save_csv(
        classwise_prf,
        OUTPUT_CLASSWISE_PRF
    )

    # ==========================================================================
    # OVERALL METRIC COMPARISON
    # ==========================================================================

    print_subheader(
        "OVERALL CROSS-MODEL METRIC COMPARISON"
    )

    overall_metrics = (
        calculate_overall_metrics_from_classwise(
            ast_accuracy,
            ataf_accuracy,
            ast_report,
            ataf_report,
        )
    )

    print(
        overall_metrics.to_string(
            index=False
        )
    )

    save_csv(
        overall_metrics,
        OUTPUT_MODEL_METRICS
    )

    # ==========================================================================
    # PERFORMANCE GAPS
    # ==========================================================================

    print_subheader(
        "ATAF-NET PERFORMANCE GAP RELATIVE TO AST"
    )

    ast_row = overall_metrics[
        overall_metrics["model"] == "AST"
    ].iloc[0]

    ataf_row = overall_metrics[
        overall_metrics["model"] == "ATAF-NET"
    ].iloc[0]

    comparison_metrics = [
        "accuracy",
        "balanced_accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
    ]

    gap_rows = []

    for metric in comparison_metrics:

        ast_value = float(
            ast_row[metric]
        )

        ataf_value = float(
            ataf_row[metric]
        )

        difference = (
            ataf_value
            - ast_value
        )

        gap_rows.append(
            {
                "metric": metric,
                "AST": ast_value,
                "ATAF_NET": ataf_value,
                "ATAF_NET_minus_AST": difference,
                "absolute_gap_percentage_points":
                    difference * 100.0,
            }
        )

    metric_gaps = pd.DataFrame(
        gap_rows
    )

    print(
        metric_gaps.to_string(
            index=False
        )
    )

    save_csv(
        metric_gaps,
        OUTPUT_PERFORMANCE_GAPS
    )

    # ==========================================================================
    # CLASS-WISE RANKING
    # ==========================================================================

    print_subheader(
        "CLASS-WISE MODEL RANKING"
    )

    ranking_rows = []

    for _, row in classwise.iterrows():

        ast_acc = float(
            row["ast_accuracy"]
        )

        ataf_acc = float(
            row["ataf_net_accuracy"]
        )

        if ataf_acc > ast_acc:
            best_model = "ATAF-NET"
        elif ast_acc > ataf_acc:
            best_model = "AST"
        else:
            best_model = "Tie"

        ranking_rows.append(
            {
                "class": row["class"],
                "AST_accuracy": ast_acc,
                "ATAF_NET_accuracy": ataf_acc,
                "best_model": best_model,
                "accuracy_difference_percentage_points":
                    float(
                        row[
                            "difference_percentage_points"
                        ]
                    ),
            }
        )

    ranking = pd.DataFrame(
        ranking_rows
    )

    print(
        ranking.to_string(
            index=False
        )
    )

    save_csv(
        ranking,
        OUTPUT_RANKING
    )

    # ==========================================================================
    # CLASS-WISE STRENGTHS AND WEAKNESSES
    # ==========================================================================

    print_subheader(
        "CLASS-WISE STRENGTHS AND WEAKNESSES"
    )

    strengths_weaknesses = classwise[
        [
            "class",
            "ast_accuracy",
            "ataf_net_accuracy",
            "accuracy_difference",
            "difference_percentage_points",
            "ataf_better",
            "ast_better",
            "tie",
        ]
    ].copy()

    def classify_relation(row):

        if row["ataf_better"]:
            return "ATAF-NET stronger"

        if row["ast_better"]:
            return "AST stronger"

        return "Equal"

    strengths_weaknesses[
        "comparison"
    ] = strengths_weaknesses.apply(
        classify_relation,
        axis=1,
    )

    print(
        strengths_weaknesses.to_string(
            index=False
        )
    )

    save_csv(
        strengths_weaknesses,
        OUTPUT_STRENGTHS_WEAKNESSES
    )

    # ==========================================================================
    # CONFUSION MATRIX ANALYSIS
    # ==========================================================================

    print_subheader(
        "CONFUSION MATRIX ANALYSIS"
    )

    ast_matrix = load_confusion_matrix(
        AST_CONFUSION_MATRIX_FILE,
        "AST",
    )

    ataf_matrix = load_confusion_matrix(
        ATAF_CONFUSION_MATRIX_FILE,
        "ATAF-NET",
    )

    print(
        f"PASS: AST confusion matrix verified: "
        f"{ast_matrix.shape}"
    )

    print(
        f"PASS: ATAF-NET confusion matrix verified: "
        f"{ataf_matrix.shape}"
    )

    confusion_rows = []

    for true_index, true_class in enumerate(
        EXPECTED_CLASSES
    ):

        for predicted_index, predicted_class in enumerate(
            EXPECTED_CLASSES
        ):

            ast_count = int(
                ast_matrix[
                    true_index,
                    predicted_index
                ]
            )

            ataf_count = int(
                ataf_matrix[
                    true_index,
                    predicted_index
                ]
            )

            if (
                ast_count == 0
                and ataf_count == 0
            ):
                continue

            confusion_rows.append(
                {
                    "true_class": true_class,
                    "predicted_class":
                        predicted_class,
                    "ast_count": ast_count,
                    "ataf_net_count":
                        ataf_count,
                    "ataf_net_minus_ast":
                        ataf_count - ast_count,
                    "absolute_change":
                        abs(
                            ataf_count - ast_count
                        ),
                    "is_correct_classification":
                        true_index == predicted_index,
                }
            )

    confusion_comparison = pd.DataFrame(
        confusion_rows
    )

    if not confusion_comparison.empty:
        confusion_comparison = (
            confusion_comparison
            .sort_values(
                [
                    "absolute_change",
                    "ast_count",
                    "ataf_net_count",
                ],
                ascending=False,
            )
            .reset_index(drop=True)
        )

    print(
        confusion_comparison.head(30).to_string(
            index=False
        )
    )

    save_csv(
        confusion_comparison,
        OUTPUT_CONFUSION_COMPARISON
    )

    # ==========================================================================
    # CLASS-WISE CONFUSION ANALYSIS
    # ==========================================================================

    print_subheader(
        "CLASS-WISE CONFUSION ANALYSIS"
    )

    confusion_analysis_rows = []

    for index, class_name in enumerate(
        EXPECTED_CLASSES
    ):

        ast_row = ast_matrix[index]
        ataf_row = ataf_matrix[index]

        ast_total = int(
            ast_row.sum()
        )

        ataf_total = int(
            ataf_row.sum()
        )

        ast_correct = int(
            ast_row[index]
        )

        ataf_correct = int(
            ataf_row[index]
        )

        ast_errors = (
            ast_total - ast_correct
        )

        ataf_errors = (
            ataf_total - ataf_correct
        )

        # Largest incorrect prediction.
        ast_incorrect = ast_row.copy()
        ast_incorrect[index] = 0

        ataf_incorrect = ataf_row.copy()
        ataf_incorrect[index] = 0

        ast_major_index = int(
            np.argmax(ast_incorrect)
        )

        ataf_major_index = int(
            np.argmax(ataf_incorrect)
        )

        ast_major_count = int(
            ast_incorrect[
                ast_major_index
            ]
        )

        ataf_major_count = int(
            ataf_incorrect[
                ataf_major_index
            ]
        )

        confusion_analysis_rows.append(
            {
                "class": class_name,
                "ast_correct": ast_correct,
                "ast_errors": ast_errors,
                "ast_total": ast_total,
                "ast_accuracy":
                    ast_correct / ast_total,
                "ast_major_confusion":
                    (
                        INDEX_TO_CLASS[
                            ast_major_index
                        ]
                        if ast_major_count > 0
                        else ""
                    ),
                "ast_major_confusion_count":
                    ast_major_count,
                "ataf_net_correct":
                    ataf_correct,
                "ataf_net_errors":
                    ataf_errors,
                "ataf_net_total":
                    ataf_total,
                "ataf_net_accuracy":
                    ataf_correct / ataf_total,
                "ataf_net_major_confusion":
                    (
                        INDEX_TO_CLASS[
                            ataf_major_index
                        ]
                        if ataf_major_count > 0
                        else ""
                    ),
                "ataf_net_major_confusion_count":
                    ataf_major_count,
            }
        )

    confusion_analysis = pd.DataFrame(
        confusion_analysis_rows
    )

    print(
        confusion_analysis.to_string(
            index=False
        )
    )

    save_csv(
        confusion_analysis,
        OUTPUT_CLASSWISE_CONFUSION
    )

    # ==========================================================================
    # OVERALL SUMMARY
    # ==========================================================================

    print_subheader(
        "Classwise Cross-Model Comparison CROSS-MODEL SUMMARY"
    )

    ast_accuracy_value = float(
        ast_row["ast_accuracy"]
    ) if "ast_accuracy" in ast_row else float(
        overall_metrics.loc[
            overall_metrics["model"] == "AST",
            "accuracy",
        ].iloc[0]
    )

    ataf_accuracy_value = float(
        ataf_row["ataf_net_accuracy"]
    ) if "ataf_net_accuracy" in ataf_row else float(
        overall_metrics.loc[
            overall_metrics["model"] == "ATAF-NET",
            "accuracy",
        ].iloc[0]
    )

    ast_overall_accuracy = float(
        overall_metrics.loc[
            overall_metrics["model"] == "AST",
            "accuracy",
        ].iloc[0]
    )

    ataf_overall_accuracy = float(
        overall_metrics.loc[
            overall_metrics["model"] == "ATAF-NET",
            "accuracy",
        ].iloc[0]
    )

    ast_macro_f1 = float(
        overall_metrics.loc[
            overall_metrics["model"] == "AST",
            "macro_f1",
        ].iloc[0]
    )

    ataf_macro_f1 = float(
        overall_metrics.loc[
            overall_metrics["model"] == "ATAF-NET",
            "macro_f1",
        ].iloc[0]
    )

    ast_better_count = int(
        classwise["ast_better"].sum()
    )

    ataf_better_count = int(
        classwise["ataf_better"].sum()
    )

    tie_count = int(
        classwise["tie"].sum()
    )

    weakest_ataf_row = classwise.loc[
        classwise["accuracy_difference"].idxmin()
    ]

    strongest_ataf_row = classwise.loc[
        classwise["accuracy_difference"].idxmax()
    ]

    summary_rows = [
        {
            "metric": "AST_accuracy",
            "value": ast_overall_accuracy,
        },
        {
            "metric": "ATAF_NET_accuracy",
            "value": ataf_overall_accuracy,
        },
        {
            "metric": "ATAF_NET_minus_AST_accuracy",
            "value":
                ataf_overall_accuracy
                - ast_overall_accuracy,
        },
        {
            "metric": "AST_macro_F1",
            "value": ast_macro_f1,
        },
        {
            "metric": "ATAF_NET_macro_F1",
            "value": ataf_macro_f1,
        },
        {
            "metric": "ATAF_NET_minus_AST_macro_F1",
            "value":
                ataf_macro_f1
                - ast_macro_f1,
        },
        {
            "metric": "classes_AST_better",
            "value": ast_better_count,
        },
        {
            "metric": "classes_ATAF_NET_better",
            "value": ataf_better_count,
        },
        {
            "metric": "classes_equal",
            "value": tie_count,
        },
        {
            "metric": "ATAF_NET_weakest_class",
            "value":
                weakest_ataf_row["class"],
        },
        {
            "metric":
                "ATAF_NET_weakest_class_gap_percentage_points",
            "value":
                float(
                    weakest_ataf_row[
                        "difference_percentage_points"
                    ]
                ),
        },
        {
            "metric": "ATAF_NET_strongest_class",
            "value":
                strongest_ataf_row["class"],
        },
        {
            "metric":
                "ATAF_NET_strongest_class_gap_percentage_points",
            "value":
                float(
                    strongest_ataf_row[
                        "difference_percentage_points"
                    ]
                ),
        },
    ]

    summary_df = pd.DataFrame(
        summary_rows
    )

    print(
        summary_df.to_string(
            index=False
        )
    )

    save_csv(
        summary_df,
        OUTPUT_MODEL_SUMMARY
    )

    # ==========================================================================
    # RESEARCH-ORIENTED TEXT REPORT
    # ==========================================================================

    print_subheader(
        "Classwise Cross-Model Comparison RESEARCH INTERPRETATION"
    )

    accuracy_gap_pp = (
        ataf_overall_accuracy
        - ast_overall_accuracy
    ) * 100.0

    macro_f1_gap_pp = (
        ataf_macro_f1
        - ast_macro_f1
    ) * 100.0

    weaker_classes = classwise[
        classwise["ast_better"]
    ].copy()

    stronger_classes = classwise[
        classwise["ataf_better"]
    ].copy()

    tie_classes = classwise[
        classwise["tie"]
    ].copy()

    report_lines = []

    report_lines.append(
        "EcoSense-AI v2 - Classwise Cross-Model Comparison"
    )
    report_lines.append(
        "CLASS-WISE CROSS-MODEL PERFORMANCE COMPARISON"
    )
    report_lines.append("")
    report_lines.append(
        "Classwise Cross-Model Comparison is an evaluation and comparison step."
    )
    report_lines.append(
        "No model is retrained."
    )
    report_lines.append(
        "No model parameters are modified."
    )
    report_lines.append(
        "No test recording is used for model selection."
    )
    report_lines.append("")

    report_lines.append(
        "OVERALL TEST PERFORMANCE"
    )
    report_lines.append(
        "-------------------------"
    )
    report_lines.append(
        f"AST accuracy      : "
        f"{ast_overall_accuracy * 100:.4f}%"
    )
    report_lines.append(
        f"ATAF-NET accuracy : "
        f"{ataf_overall_accuracy * 100:.4f}%"
    )
    report_lines.append(
        f"Accuracy gap      : "
        f"{accuracy_gap_pp:.4f} percentage points"
    )
    report_lines.append("")
    report_lines.append(
        f"AST Macro F1      : "
        f"{ast_macro_f1 * 100:.4f}%"
    )
    report_lines.append(
        f"ATAF-NET Macro F1 : "
        f"{ataf_macro_f1 * 100:.4f}%"
    )
    report_lines.append(
        f"Macro F1 gap      : "
        f"{macro_f1_gap_pp:.4f} percentage points"
    )
    report_lines.append("")

    report_lines.append(
        "CLASS-WISE COMPARISON"
    )
    report_lines.append(
        "----------------------"
    )
    report_lines.append(
        f"Classes where AST is better      : "
        f"{ast_better_count}"
    )
    report_lines.append(
        f"Classes where ATAF-NET is better : "
        f"{ataf_better_count}"
    )
    report_lines.append(
        f"Classes with equal accuracy      : "
        f"{tie_count}"
    )
    report_lines.append("")

    report_lines.append(
        "CLASSES WHERE AST IS BETTER"
    )
    report_lines.append(
        "---------------------------"
    )

    if weaker_classes.empty:
        report_lines.append(
            "None"
        )
    else:
        for _, row in weaker_classes.iterrows():
            report_lines.append(
                f"{row['class']}: "
                f"AST={row['ast_accuracy'] * 100:.2f}%, "
                f"ATAF-NET={row['ataf_net_accuracy'] * 100:.2f}%, "
                f"gap={row['difference_percentage_points']:.2f} pp"
            )

    report_lines.append("")

    report_lines.append(
        "CLASSES WHERE ATAF-NET IS BETTER"
    )
    report_lines.append(
        "--------------------------------"
    )

    if stronger_classes.empty:
        report_lines.append(
            "None"
        )
    else:
        for _, row in stronger_classes.iterrows():
            report_lines.append(
                f"{row['class']}: "
                f"AST={row['ast_accuracy'] * 100:.2f}%, "
                f"ATAF-NET={row['ataf_net_accuracy'] * 100:.2f}%, "
                f"gap={row['difference_percentage_points']:.2f} pp"
            )

    report_lines.append("")

    report_lines.append(
        "CLASSES WITH EQUAL ACCURACY"
    )
    report_lines.append(
        "---------------------------"
    )

    if tie_classes.empty:
        report_lines.append(
            "None"
        )
    else:
        for _, row in tie_classes.iterrows():
            report_lines.append(
                f"{row['class']}: "
                f"{row['ast_accuracy'] * 100:.2f}%"
            )

    report_lines.append("")

    report_lines.append(
        "PRIMARY CLASS-WISE FINDINGS"
    )
    report_lines.append(
        "----------------------------"
    )
    report_lines.append(
        f"ATAF-NET weakest relative class: "
        f"{weakest_ataf_row['class']}"
    )
    report_lines.append(
        f"Accuracy difference: "
        f"{weakest_ataf_row['difference_percentage_points']:.2f} "
        f"percentage points"
    )
    report_lines.append(
        f"ATAF-NET strongest relative class: "
        f"{strongest_ataf_row['class']}"
    )
    report_lines.append(
        f"Accuracy difference: "
        f"{strongest_ataf_row['difference_percentage_points']:.2f} "
        f"percentage points"
    )
    report_lines.append("")

    report_lines.append(
        "INTERPRETATION"
    )
    report_lines.append(
        "--------------"
    )

    if accuracy_gap_pp < 0:
        report_lines.append(
            "ATAF-NET is below AST in overall test accuracy."
        )
    elif accuracy_gap_pp > 0:
        report_lines.append(
            "ATAF-NET is above AST in overall test accuracy."
        )
    else:
        report_lines.append(
            "ATAF-NET and AST have equal overall test accuracy."
        )

    if macro_f1_gap_pp < 0:
        report_lines.append(
            "ATAF-NET is below AST in macro F1."
        )
    elif macro_f1_gap_pp > 0:
        report_lines.append(
            "ATAF-NET is above AST in macro F1."
        )
    else:
        report_lines.append(
            "ATAF-NET and AST have equal macro F1."
        )

    report_lines.append("")
    report_lines.append(
        "This step compares previously generated test results "
        "and does not perform model training, retraining, "
        "parameter optimization, or model selection."
    )

    report_text = "\n".join(
        report_lines
    )

    ensure_directory(
        OUTPUT_REPORT.parent
    )

    OUTPUT_REPORT.write_text(
        report_text,
        encoding="utf-8",
    )

    print(
        f"PASS: Report saved: {OUTPUT_REPORT}"
    )

    # ==========================================================================
    # SOURCE ARTIFACT HASHING
    # ==========================================================================

    print_subheader(
        "Classwise Cross-Model Comparison SOURCE ARTIFACT HASHING"
    )

    hash_sources = [
        (
            AST_CLASSWISE_FILE,
            "AST_ast_baseline_test_classwise_performance.csv",
        ),
        (
            AST_CLASSIFICATION_REPORT_FILE,
            "AST_ast_baseline_test_classification_report.csv",
        ),
        (
            AST_CONFUSION_MATRIX_FILE,
            "AST_ast_baseline_test_confusion_matrix.csv",
        ),
        (
            AST_TEST_RESULTS_FILE,
            "AST_ast_baseline_test_results.csv",
        ),
        (
            AST_SUMMARY_FILE,
            "AST_ast_baseline_ast_baseline_summary.csv",
        ),
        (
            ATAF_CLASSIFICATION_REPORT_FILE,
            "ATAF_ataf_net_v1_test_ataf_net_classification_report.csv",
        ),
        (
            ATAF_CONFUSION_MATRIX_FILE,
            "ATAF_ataf_net_v1_test_ataf_net_confusion_matrix.csv",
        ),
        (
            ATAF_PREDICTIONS_FILE,
            "ATAF_ataf_net_v1_test_ataf_net_test_predictions.csv",
        ),
        (
            ATAF_SUMMARY_FILE,
            "ATAF_ataf_net_v1_test_ataf_net_test_summary.csv",
        ),
        (
            ATAF_ERRORS_FILE,
            "ATAF_ataf_net_v1_test_ataf_net_test_errors.csv",
        ),
        (
            AST_VS_ATAF_NET_DIAGNOSTIC_CLASSWISE_FILE,
            "classwise_ast_vs_ataf_net.csv",
        ),
    ]

    hash_rows = []

    for path, artifact_name in hash_sources:

        print(
            f"Hashing: {artifact_name}"
        )

        hash_rows.append(
            {
                "artifact_name":
                    artifact_name,
                "source_path":
                    str(path),
                "sha256":
                    file_sha256(path),
                "file_size_bytes":
                    path.stat().st_size,
            }
        )

    source_hashes = pd.DataFrame(
        hash_rows
    )

    save_csv(
        source_hashes,
        OUTPUT_HASHES
    )

    # ==========================================================================
    # CONFIGURATION
    # ==========================================================================

    config = {
        "step": 41,
        "step_title":
            STEP_TITLE,
        "purpose":
            "Class-wise cross-model performance comparison",
        "evaluation_only": True,
        "model_retraining": False,
        "model_parameter_modification": False,
        "test_recording_model_selection": False,
        "seed": SEED,
        "device": DEVICE,
        "project_root":
            str(PROJECT_ROOT),
        "ast_baseline_directory":
            str(AST_BASELINE_DIR),
        "ataf_net_v1_test_directory":
            str(ATAF_NET_V1_TEST_DIR),
        "ast_vs_ataf_net_diagnostic_directory":
            str(AST_VS_ATAF_NET_DIAGNOSTIC_DIR),
        "classwise_cross_model_comparison_directory":
            str(CLASSWISE_CROSS_MODEL_COMPARISON_DIR),
        "expected_classes":
            EXPECTED_CLASSES,
        "expected_class_count":
            len(EXPECTED_CLASSES),
        "expected_test_recordings":
            260,
        "source_artifacts": {
            "ast_classwise":
                str(AST_CLASSWISE_FILE),
            "ast_classification_report":
                str(AST_CLASSIFICATION_REPORT_FILE),
            "ast_confusion_matrix":
                str(AST_CONFUSION_MATRIX_FILE),
            "ast_test_results":
                str(AST_TEST_RESULTS_FILE),
            "ast_summary":
                str(AST_SUMMARY_FILE),
            "ataf_classification_report":
                str(ATAF_CLASSIFICATION_REPORT_FILE),
            "ataf_confusion_matrix":
                str(ATAF_CONFUSION_MATRIX_FILE),
            "ataf_predictions":
                str(ATAF_PREDICTIONS_FILE),
            "ataf_summary":
                str(ATAF_SUMMARY_FILE),
            "ataf_errors":
                str(ATAF_ERRORS_FILE),
            "classwise":
                str(AST_VS_ATAF_NET_DIAGNOSTIC_CLASSWISE_FILE),
        },
        "outputs": {
            "classwise_performance":
                str(OUTPUT_CLASSWISE_PERFORMANCE),
            "classwise_precision_recall_f1":
                str(OUTPUT_CLASSWISE_PRF),
            "classwise_confusion_analysis":
                str(OUTPUT_CLASSWISE_CONFUSION),
            "cross_model_summary":
                str(OUTPUT_MODEL_SUMMARY),
            "overall_metric_comparison":
                str(OUTPUT_MODEL_METRICS),
            "performance_gaps":
                str(OUTPUT_PERFORMANCE_GAPS),
            "strengths_weaknesses":
                str(OUTPUT_STRENGTHS_WEAKNESSES),
            "classwise_ranking":
                str(OUTPUT_RANKING),
            "confusion_comparison":
                str(OUTPUT_CONFUSION_COMPARISON),
            "report":
                str(OUTPUT_REPORT),
            "source_hashes":
                str(OUTPUT_HASHES),
        },
        "results": {
            "ast_test_accuracy":
                ast_overall_accuracy,
            "ataf_net_test_accuracy":
                ataf_overall_accuracy,
            "accuracy_difference":
                ataf_overall_accuracy
                - ast_overall_accuracy,
            "ast_macro_f1":
                ast_macro_f1,
            "ataf_net_macro_f1":
                ataf_macro_f1,
            "macro_f1_difference":
                ataf_macro_f1
                - ast_macro_f1,
            "classes_ast_better":
                ast_better_count,
            "classes_ataf_net_better":
                ataf_better_count,
            "classes_equal":
                tie_count,
        },
    }

    ensure_directory(
        OUTPUT_CONFIG.parent
    )

    with open(
        OUTPUT_CONFIG,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            config,
            file,
            indent=2,
        )

    print(
        f"PASS: Configuration saved: {OUTPUT_CONFIG}"
    )

    # ==========================================================================
    # OUTPUT VERIFICATION
    # ==========================================================================

    print_subheader(
        "Classwise Cross-Model Comparison OUTPUT VERIFICATION"
    )

    output_files = [
        (
            OUTPUT_CLASSWISE_PERFORMANCE,
            "classwise_cross_model_performance.csv",
        ),
        (
            OUTPUT_CLASSWISE_PRF,
            "classwise_precision_recall_f1_comparison.csv",
        ),
        (
            OUTPUT_CLASSWISE_CONFUSION,
            "classwise_confusion_analysis.csv",
        ),
        (
            OUTPUT_MODEL_SUMMARY,
            "cross_model_summary.csv",
        ),
        (
            OUTPUT_MODEL_METRICS,
            "overall_metric_comparison.csv",
        ),
        (
            OUTPUT_PERFORMANCE_GAPS,
            "performance_gaps.csv",
        ),
        (
            OUTPUT_STRENGTHS_WEAKNESSES,
            "classwise_strengths_weaknesses.csv",
        ),
        (
            OUTPUT_RANKING,
            "classwise_model_ranking.csv",
        ),
        (
            OUTPUT_CONFUSION_COMPARISON,
            "confusion_matrix_comparison.csv",
        ),
        (
            OUTPUT_MODEL_SUMMARY,
            "cross_model_summary.csv",
        ),
        (
            OUTPUT_HASHES,
            "source_artifact_hashes.csv",
        ),
        (
            OUTPUT_REPORT,
            "classwise_cross_model_report.txt",
        ),
        (
            OUTPUT_CONFIG,
            "classwise_cross_model_config.json",
        ),
    ]

    verified_paths = set()

    for path, name in output_files:

        if str(path) in verified_paths:
            continue

        if not path.exists():
            fail(
                f"Expected Classwise Cross-Model Comparison output was not created: "
                f"{path}"
            )

        print(
            f"PASS: {name}"
        )

        verified_paths.add(
            str(path)
        )

    # ==========================================================================
    # FINAL RESULT
    # ==========================================================================

    print_subheader(
        "Classwise Cross-Model Comparison FINAL RESULT"
    )

    print(
        "PASS: Class-wise cross-model performance comparison completed."
    )

    print()
    print(
        f"AST test accuracy      : "
        f"{ast_overall_accuracy * 100:.4f}%"
    )

    print(
        f"ATAF-NET test accuracy : "
        f"{ataf_overall_accuracy * 100:.4f}%"
    )

    print(
        f"Accuracy difference    : "
        f"{accuracy_gap_pp:.4f} percentage points"
    )

    print()
    print(
        f"AST Macro F1           : "
        f"{ast_macro_f1 * 100:.4f}%"
    )

    print(
        f"ATAF-NET Macro F1      : "
        f"{ataf_macro_f1 * 100:.4f}%"
    )

    print(
        f"Macro F1 difference    : "
        f"{macro_f1_gap_pp:.4f} percentage points"
    )

    print()
    print(
        f"AST-better classes     : "
        f"{ast_better_count}/13"
    )

    print(
        f"ATAF-NET-better classes: "
        f"{ataf_better_count}/13"
    )

    print(
        f"Equal classes          : "
        f"{tie_count}/13"
    )

    print()
    print(
        "Classwise Cross-Model Comparison does NOT retrain AST."
    )
    print(
        "Classwise Cross-Model Comparison does NOT retrain ATAF-NET."
    )
    print(
        "Classwise Cross-Model Comparison does NOT modify either model."
    )
    print(
        "Classwise Cross-Model Comparison performs evaluation and cross-model comparison only."
    )

    print()
    print(
        "Output directory:"
    )
    print(
        CLASSWISE_CROSS_MODEL_COMPARISON_DIR
    )

    print()
    print("=" * 78)
    print("Classwise Cross-Model Comparison COMPLETE")
    print("=" * 78)


# ==============================================================================
# ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    try:
        main()

    except Exception as exc:
        print()
        print("=" * 78)
        print("Classwise Cross-Model Comparison FAILED")
        print("=" * 78)
        print(str(exc))
        sys.exit(1)