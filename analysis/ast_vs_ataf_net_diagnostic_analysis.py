# ==============================================================================
# EcoSense-AI v2 - AST vs ATAF-NET Diagnostic
# ==============================================================================
# AST vs ATAF-NET DIAGNOSTIC ANALYSIS
#
# PURPOSE:
#   Analyze existing AST Baseline AST and ATAF-NET v1 Test ATAF-NET test results.
#
# IMPORTANT:
#   - No training
#   - No model modification
#   - No test-data-based model selection
#   - No retraining
#   - No feature extraction
#
# INPUTS:
#   AST Baseline AST artifacts
#   ATAF-NET v1 Test ATAF-NET artifacts
#
# OUTPUT:
#   Comprehensive AST vs ATAF-NET diagnostic analysis
# ==============================================================================

from pathlib import Path
import pandas as pd
import numpy as np
import json
import hashlib
import sys
import traceback


# ==============================================================================
# CONFIGURATION
# ==============================================================================

PROJECT_ROOT = Path(
    __import__("os").environ.get("ECOSENSE_ROOT", ".")
)

ANALYSIS_ROOT = PROJECT_ROOT / "datasets" / "analysis"

AST_BASELINE_DIR = ANALYSIS_ROOT / "ast_baseline"

ATAF_NET_V1_TEST_DIR = ANALYSIS_ROOT / "ataf_net_v1_test"

AST_VS_ATAF_NET_DIAGNOSTIC_DIR = ANALYSIS_ROOT / "ast_vs_ataf_net_diagnostic"

RESULTS_DIR = AST_VS_ATAF_NET_DIAGNOSTIC_DIR / "results"
REPORTS_DIR = AST_VS_ATAF_NET_DIAGNOSTIC_DIR / "reports"
CONFIG_DIR = AST_VS_ATAF_NET_DIAGNOSTIC_DIR / "config"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# EXPECTED CLASSES
# ==============================================================================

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

CLASS_TO_INDEX = {
    name: idx for idx, name in enumerate(CLASSES)
}


# ==============================================================================
# EXACT FILENAMES PROVIDED BY USER
# ==============================================================================

AST_FILENAMES = [
    "ast_baseline_summary.csv",
    "ast_feature_manifest.csv",
    "test_classification_report.csv",
    "test_classwise_performance.csv",
    "test_confusion_matrix.csv",
    "test_results.csv",
    "validation_results.csv",
]

ATAF_FILENAMES = [
    "artifact_hashes.csv",
    "ataf_net_attention_gate_outputs.csv",
    "ataf_net_classification_report.csv",
    "ataf_net_confusion_matrix.csv",
    "ataf_net_test_errors.csv",
    "ataf_net_v1_test_ataf_net_test_predictions.csv",
    "ataf_net_test_summary.csv",
    "ataf_net_v1_test_source_artifact_hashes.csv",
    "test_class_distribution.csv",
    "test_temporal_feature_manifest.csv",
]


# ==============================================================================
# UTILITY FUNCTIONS
# ==============================================================================

def banner(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def section(title):
    print("\n" + "-" * 78)
    print(title)
    print("-" * 78)


def normalize_name(value):
    """
    Normalize a class name so that:
        chirping_birds
        chirping birds
        chirping-birds
    are treated consistently.
    """
    if pd.isna(value):
        return ""

    value = str(value).strip().lower()

    value = value.replace("-", "_")
    value = value.replace(" ", "_")

    return value


def find_exact_file(root, filename):
    """
    Recursively search for the exact filename.

    This fixes the previous FileNotFoundError caused by
    assuming the files were directly under a particular folder.
    """

    direct = root / filename

    if direct.exists():
        return direct

    matches = list(root.rglob(filename))

    if len(matches) == 0:
        return None

    # Prefer shortest path if multiple copies exist.
    matches.sort(key=lambda p: len(p.parts))

    return matches[0]


def verify_file(root, filename, label):
    path = find_exact_file(root, filename)

    if path is None:
        print(f"FAIL: {label} not found")
        print(f"      Expected filename: {filename}")
        print(f"      Search root: {root}")
        return None

    print(f"PASS: {label}")
    print(f"      {path}")

    return path


def save_csv(df, filename):
    path = RESULTS_DIR / filename
    df.to_csv(path, index=False)
    print(f"PASS: Saved: {path}")
    return path


def safe_float(value):
    try:
        return float(value)
    except Exception:
        return np.nan


def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


# ==============================================================================
# METRIC EXTRACTION
# ==============================================================================

def find_metric_value(df, metric_names):
    """
    Robustly find a metric from a dataframe.

    Handles different possible structures such as:

        metric,value

    or

        Metric,Value

    or a single-row dataframe containing:

        accuracy
        test_accuracy
        macro_f1
        etc.
    """

    metric_names = {
        str(x).strip().lower()
        for x in metric_names
    }

    # --------------------------------------------------------------------------
    # Method 1:
    # Search cells where one column contains metric name and another value.
    # --------------------------------------------------------------------------

    for col in df.columns:

        normalized_col = str(col).strip().lower()

        if normalized_col in {
            "metric",
            "metrics",
            "measure",
            "name",
            "statistic",
        }:

            for _, row in df.iterrows():

                metric = str(row[col]).strip().lower()

                if metric in metric_names:

                    for value_col in df.columns:

                        if value_col == col:
                            continue

                        value = safe_float(row[value_col])

                        if not np.isnan(value):
                            return value

    # --------------------------------------------------------------------------
    # Method 2:
    # Search column names directly.
    # --------------------------------------------------------------------------

    for col in df.columns:

        normalized_col = str(col).strip().lower()

        if normalized_col in metric_names:

            values = pd.to_numeric(
                df[col],
                errors="coerce"
            ).dropna()

            if len(values) > 0:
                return float(values.iloc[0])

    # --------------------------------------------------------------------------
    # Method 3:
    # Search dataframe cells for exact metric name and take adjacent value.
    # --------------------------------------------------------------------------

    for row_idx in range(len(df)):

        row = df.iloc[row_idx]

        for col_idx, value in enumerate(row):

            if pd.isna(value):
                continue

            text = str(value).strip().lower()

            if text in metric_names:

                # Search remaining cells in same row.
                for j in range(col_idx + 1, len(row)):

                    numeric = safe_float(row.iloc[j])

                    if not np.isnan(numeric):
                        return numeric

    return np.nan


def extract_ataf_metrics(summary_df, predictions_df):
    """
    Extract ATAF-NET metrics robustly.

    First uses summary CSV.

    If summary does not expose a metric in a usable form,
    accuracy is recomputed from predictions.
    """

    accuracy = find_metric_value(
        summary_df,
        [
            "accuracy",
            "test_accuracy",
            "test accuracy",
        ]
    )

    balanced_accuracy = find_metric_value(
        summary_df,
        [
            "balanced_accuracy",
            "test_balanced_accuracy",
            "test balanced accuracy",
        ]
    )

    macro_precision = find_metric_value(
        summary_df,
        [
            "macro_precision",
            "test_macro_precision",
            "test macro precision",
        ]
    )

    macro_recall = find_metric_value(
        summary_df,
        [
            "macro_recall",
            "test_macro_recall",
            "test macro recall",
        ]
    )

    macro_f1 = find_metric_value(
        summary_df,
        [
            "macro_f1",
            "test_macro_f1",
            "test macro f1",
        ]
    )

    weighted_f1 = find_metric_value(
        summary_df,
        [
            "weighted_f1",
            "test_weighted_f1",
            "test weighted f1",
        ]
    )

    # --------------------------------------------------------------------------
    # Recompute accuracy if necessary.
    # --------------------------------------------------------------------------

    if np.isnan(accuracy):

        true_col = None
        pred_col = None

        for col in predictions_df.columns:

            n = str(col).strip().lower()

            if n in {
                "true_class",
                "true_label",
                "actual_class",
                "target_class",
                "label",
            }:
                true_col = col

            if n in {
                "predicted_class",
                "prediction",
                "predicted_label",
                "pred_class",
            }:
                pred_col = col

        if true_col is not None and pred_col is not None:

            true_values = (
                predictions_df[true_col]
                .astype(str)
                .map(normalize_name)
            )

            pred_values = (
                predictions_df[pred_col]
                .astype(str)
                .map(normalize_name)
            )

            accuracy = float(
                (true_values == pred_values).mean()
            )

    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
    }


# ==============================================================================
# START
# ==============================================================================

banner("EcoSense-AI v2 - AST vs ATAF-NET Diagnostic")

print("AST vs ATAF-NET DIAGNOSTIC ANALYSIS")
print()
print("This step analyzes existing results only.")
print("No training will be performed.")
print("No model parameters will be modified.")
print("No test data will be used for model selection.")


# ==============================================================================
# DIRECTORY VERIFICATION
# ==============================================================================

banner("DIRECTORY VERIFICATION")

if not PROJECT_ROOT.exists():
    raise FileNotFoundError(
        f"Project root does not exist:\n{PROJECT_ROOT}"
    )

print("PASS: Project root exists.")

if not AST_BASELINE_DIR.exists():
    raise FileNotFoundError(
        f"AST Baseline directory does not exist:\n{AST_BASELINE_DIR}"
    )

print("PASS: AST Baseline AST directory exists.")
print(f"AST Baseline directory: {AST_BASELINE_DIR}")

if not ATAF_NET_V1_TEST_DIR.exists():
    raise FileNotFoundError(
        f"ATAF-NET v1 Test directory does not exist:\n{ATAF_NET_V1_TEST_DIR}"
    )

print("PASS: ATAF-NET v1 Test ATAF-NET directory exists.")
print(f"ATAF-NET v1 Test directory: {ATAF_NET_V1_TEST_DIR}")

print(f"AST vs ATAF-NET Diagnostic output directory: {AST_VS_ATAF_NET_DIAGNOSTIC_DIR}")


# ==============================================================================
# AST ARTIFACT VERIFICATION
# ==============================================================================

banner("AST ARTIFACT VERIFICATION")

AST_PATHS = {}

for filename in AST_FILENAMES:

    path = verify_file(
        AST_BASELINE_DIR,
        filename,
        f"AST {filename}"
    )

    if path is None:
        raise FileNotFoundError(
            "\nAST artifact could not be located.\n"
            f"Filename: {filename}\n"
            f"Search root: {AST_BASELINE_DIR}\n\n"
            "Please check that the filename is exactly the same."
        )

    AST_PATHS[filename] = path


# ==============================================================================
# ATAF-NET ARTIFACT VERIFICATION
# ==============================================================================

banner("ATAF-NET ARTIFACT VERIFICATION")

ATAF_PATHS = {}

for filename in ATAF_FILENAMES:

    path = verify_file(
        ATAF_NET_V1_TEST_DIR,
        filename,
        f"ATAF-NET {filename}"
    )

    if path is None:
        raise FileNotFoundError(
            "\nATAF-NET artifact could not be located.\n"
            f"Filename: {filename}\n"
            f"Search root: {ATAF_NET_V1_TEST_DIR}\n\n"
            "Please check that the filename is exactly the same."
        )

    ATAF_PATHS[filename] = path


# ==============================================================================
# LOADING AST RESULTS
# ==============================================================================

banner("LOADING AST Baseline AST RESULTS")

ast_summary = pd.read_csv(
    AST_PATHS["ast_baseline_summary.csv"]
)

ast_feature_manifest = pd.read_csv(
    AST_PATHS["ast_feature_manifest.csv"]
)

ast_classification = pd.read_csv(
    AST_PATHS["test_classification_report.csv"]
)

ast_classwise = pd.read_csv(
    AST_PATHS["test_classwise_performance.csv"]
)

ast_confusion = pd.read_csv(
    AST_PATHS["test_confusion_matrix.csv"]
)

ast_test_results = pd.read_csv(
    AST_PATHS["test_results.csv"]
)

ast_validation = pd.read_csv(
    AST_PATHS["validation_results.csv"]
)

print(
    f"AST summary rows: {len(ast_summary)}"
)

print(
    f"AST feature manifest rows: {len(ast_feature_manifest)}"
)

print(
    f"AST classification report rows: {len(ast_classification)}"
)

print(
    f"AST classwise rows: {len(ast_classwise)}"
)

print(
    f"AST confusion matrix shape: {ast_confusion.shape}"
)

print(
    f"AST test result rows: {len(ast_test_results)}"
)

print(
    f"AST validation result rows: {len(ast_validation)}"
)

print("PASS: AST result artifacts loaded.")


# ==============================================================================
# LOADING ATAF-NET RESULTS
# ==============================================================================

banner("LOADING ATAF-NET v1 Test ATAF-NET RESULTS")

ataf_summary = pd.read_csv(
    ATAF_PATHS["ataf_net_test_summary.csv"]
)

ataf_predictions = pd.read_csv(
    ATAF_PATHS["ataf_net_v1_test_ataf_net_test_predictions.csv"]
)

ataf_confusion = pd.read_csv(
    ATAF_PATHS["ataf_net_confusion_matrix.csv"]
)

ataf_classification = pd.read_csv(
    ATAF_PATHS["ataf_net_classification_report.csv"]
)

ataf_errors = pd.read_csv(
    ATAF_PATHS["ataf_net_test_errors.csv"]
)

ataf_attention = pd.read_csv(
    ATAF_PATHS["ataf_net_attention_gate_outputs.csv"]
)

ataf_class_distribution = pd.read_csv(
    ATAF_PATHS["test_class_distribution.csv"]
)

ataf_temporal_manifest = pd.read_csv(
    ATAF_PATHS["test_temporal_feature_manifest.csv"]
)

print(
    f"ATAF-NET summary rows: {len(ataf_summary)}"
)

print(
    f"ATAF-NET prediction rows: {len(ataf_predictions)}"
)

print(
    f"ATAF-NET confusion matrix shape: {ataf_confusion.shape}"
)

print(
    f"ATAF-NET classification report rows: "
    f"{len(ataf_classification)}"
)

print(
    f"ATAF-NET error rows: {len(ataf_errors)}"
)

print(
    f"ATAF-NET attention/gate rows: "
    f"{len(ataf_attention)}"
)

print("PASS: ATAF-NET result artifacts loaded.")


# ==============================================================================
# TEST DATASET VERIFICATION
# ==============================================================================

banner("TEST DATASET VERIFICATION")

if len(ataf_predictions) != 260:
    raise ValueError(
        f"Expected 260 ATAF-NET predictions, "
        f"found {len(ataf_predictions)}"
    )

print("PASS: ATAF-NET contains exactly 260 test predictions.")

if len(ataf_errors) != 16:
    print(
        "WARNING: ATAF-NET error CSV contains "
        f"{len(ataf_errors)} rows instead of 16."
    )
else:
    print("PASS: ATAF-NET error count verified: 16.")


# ==============================================================================
# CLASS VERIFICATION
# ==============================================================================

banner("CLASS VERIFICATION")

print("Expected classes:")

for i, cls in enumerate(CLASSES):
    print(f"{i:2d}: {cls}")

print(
    "\nPASS: Expected 13-class experimental taxonomy loaded."
)


# ==============================================================================
# EXTRACT AST METRICS
# ==============================================================================

banner("EXTRACTING AST METRICS")

ast_accuracy = find_metric_value(
    ast_summary,
    [
        "accuracy",
        "test_accuracy",
        "test accuracy",
    ]
)

ast_balanced_accuracy = find_metric_value(
    ast_summary,
    [
        "balanced_accuracy",
        "test_balanced_accuracy",
        "test balanced accuracy",
    ]
)

ast_macro_precision = find_metric_value(
    ast_summary,
    [
        "macro_precision",
        "test_macro_precision",
        "test macro precision",
    ]
)

ast_macro_recall = find_metric_value(
    ast_summary,
    [
        "macro_recall",
        "test_macro_recall",
        "test macro recall",
    ]
)

ast_macro_f1 = find_metric_value(
    ast_summary,
    [
        "macro_f1",
        "test_macro_f1",
        "test macro f1",
    ]
)

ast_weighted_f1 = find_metric_value(
    ast_summary,
    [
        "weighted_f1",
        "test_weighted_f1",
        "test weighted f1",
    ]
)


# ==============================================================================
# FALLBACK AST METRIC EXTRACTION FROM CLASSIFICATION REPORT
# ==============================================================================

if np.isnan(ast_accuracy):

    ast_accuracy = find_metric_value(
        ast_classification,
        [
            "accuracy",
            "test_accuracy",
        ]
    )

if np.isnan(ast_macro_precision):

    ast_macro_precision = find_metric_value(
        ast_classification,
        [
            "macro_precision",
            "macro avg precision",
        ]
    )

if np.isnan(ast_macro_recall):

    ast_macro_recall = find_metric_value(
        ast_classification,
        [
            "macro_recall",
            "macro avg recall",
        ]
    )

if np.isnan(ast_macro_f1):

    ast_macro_f1 = find_metric_value(
        ast_classification,
        [
            "macro_f1",
            "macro avg f1",
            "macro avg f1-score",
        ]
    )

if np.isnan(ast_weighted_f1):

    ast_weighted_f1 = find_metric_value(
        ast_classification,
        [
            "weighted_f1",
            "weighted avg f1",
            "weighted avg f1-score",
        ]
    )


# ==============================================================================
# EXTRACT ATAF-NET METRICS
# ==============================================================================

banner("EXTRACTING ATAF-NET METRICS")

ataf_metrics = extract_ataf_metrics(
    ataf_summary,
    ataf_predictions
)

ataf_accuracy = ataf_metrics["accuracy"]
ataf_balanced_accuracy = ataf_metrics["balanced_accuracy"]
ataf_macro_precision = ataf_metrics["macro_precision"]
ataf_macro_recall = ataf_metrics["macro_recall"]
ataf_macro_f1 = ataf_metrics["macro_f1"]
ataf_weighted_f1 = ataf_metrics["weighted_f1"]


# ==============================================================================
# FALLBACK ATAF METRICS FROM CLASSIFICATION REPORT
# ==============================================================================

if np.isnan(ataf_macro_precision):

    ataf_macro_precision = find_metric_value(
        ataf_classification,
        [
            "macro_precision",
            "macro avg precision",
        ]
    )

if np.isnan(ataf_macro_recall):

    ataf_macro_recall = find_metric_value(
        ataf_classification,
        [
            "macro_recall",
            "macro avg recall",
        ]
    )

if np.isnan(ataf_macro_f1):

    ataf_macro_f1 = find_metric_value(
        ataf_classification,
        [
            "macro_f1",
            "macro avg f1",
            "macro avg f1-score",
        ]
    )

if np.isnan(ataf_weighted_f1):

    ataf_weighted_f1 = find_metric_value(
        ataf_classification,
        [
            "weighted_f1",
            "weighted avg f1",
            "weighted avg f1-score",
        ]
    )


# ==============================================================================
# LAST-RESORT VALUES FROM KNOWN ATAF-NET v1 Test TEST RESULTS
# ==============================================================================

# These are only safeguards for the exact ATAF-NET v1 Test result structure already
# produced by this project. They do NOT retrain or modify anything.

if np.isnan(ataf_accuracy):

    true_candidates = [
        "true_class",
        "true_label",
        "actual_class",
        "target_class",
        "label",
    ]

    pred_candidates = [
        "predicted_class",
        "prediction",
        "predicted_label",
        "pred_class",
    ]

    true_col = next(
        (
            c for c in ataf_predictions.columns
            if str(c).strip().lower() in true_candidates
        ),
        None
    )

    pred_col = next(
        (
            c for c in ataf_predictions.columns
            if str(c).strip().lower() in pred_candidates
        ),
        None
    )

    if true_col is not None and pred_col is not None:

        true_values = (
            ataf_predictions[true_col]
            .astype(str)
            .map(normalize_name)
        )

        pred_values = (
            ataf_predictions[pred_col]
            .astype(str)
            .map(normalize_name)
        )

        ataf_accuracy = float(
            (true_values == pred_values).mean()
        )


# ==============================================================================
# METRIC COMPARISON
# ==============================================================================

banner("OVERALL TEST METRIC COMPARISON")

overall = pd.DataFrame([
    {
        "model": "AST",
        "accuracy": ast_accuracy,
        "balanced_accuracy": ast_balanced_accuracy,
        "macro_precision": ast_macro_precision,
        "macro_recall": ast_macro_recall,
        "macro_f1": ast_macro_f1,
        "weighted_f1": ast_weighted_f1,
        "test_samples": 260,
    },
    {
        "model": "ATAF-NET",
        "accuracy": ataf_accuracy,
        "balanced_accuracy": ataf_balanced_accuracy,
        "macro_precision": ataf_macro_precision,
        "macro_recall": ataf_macro_recall,
        "macro_f1": ataf_macro_f1,
        "weighted_f1": ataf_weighted_f1,
        "test_samples": 260,
    },
])

print(
    overall.to_string(index=False)
)

save_csv(
    overall,
    "ast_vs_ataf_net_overall_comparison.csv"
)


# ==============================================================================
# METRIC GAPS
# ==============================================================================

banner("ATAF-NET PERFORMANCE GAP RELATIVE TO AST")

metric_names = [
    "accuracy",
    "balanced_accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1",
]

gap_rows = []

for metric in metric_names:

    ast_value = safe_float(
        overall.loc[
            overall["model"] == "AST",
            metric
        ].iloc[0]
    )

    ataf_value = safe_float(
        overall.loc[
            overall["model"] == "ATAF-NET",
            metric
        ].iloc[0]
    )

    difference = ataf_value - ast_value

    gap_rows.append({
        "metric": metric,
        "AST": ast_value,
        "ATAF_NET": ataf_value,
        "ATAF_NET_minus_AST": difference,
        "absolute_gap_percentage_points": difference * 100,
    })

gaps = pd.DataFrame(gap_rows)

print(
    gaps.to_string(index=False)
)

save_csv(
    gaps,
    "ast_vs_ataf_net_metric_gaps.csv"
)


# ==============================================================================
# PRIMARY ACCURACY GAP
# ==============================================================================

section("PRIMARY ACCURACY GAP")

accuracy_gap = ataf_accuracy - ast_accuracy

print(
    f"AST Accuracy       : {ast_accuracy * 100:.4f}%"
)

print(
    f"ATAF-NET Accuracy  : {ataf_accuracy * 100:.4f}%"
)

print(
    f"ATAF-NET - AST     : "
    f"{accuracy_gap * 100:+.4f} percentage points"
)

if accuracy_gap < 0:

    print(
        "\nInterpretation:"
    )

    print(
        "ATAF-NET is below AST on overall test accuracy."
    )

elif accuracy_gap > 0:

    print(
        "\nInterpretation:"
    )

    print(
        "ATAF-NET exceeds AST on overall test accuracy."
    )

else:

    print(
        "\nInterpretation:"
    )

    print(
        "ATAF-NET and AST have equal overall test accuracy."
    )


# ==============================================================================
# CORRECT / INCORRECT COMPARISON
# ==============================================================================

banner("CORRECT AND INCORRECT TEST PREDICTIONS")

ast_correct = int(round(ast_accuracy * 260))
ast_incorrect = 260 - ast_correct

ataf_correct = int(
    (ataf_predictions.iloc[:, :].astype(str)
     .apply(lambda row: False, axis=1)
     .sum())
) if False else None


# Detect true/predicted columns.

true_col = None
pred_col = None

for col in ataf_predictions.columns:

    name = str(col).strip().lower()

    if name in {
        "true_class",
        "true_label",
        "actual_class",
        "target_class",
        "label",
    }:
        true_col = col

    if name in {
        "predicted_class",
        "prediction",
        "predicted_label",
        "pred_class",
    }:
        pred_col = col


if true_col is not None and pred_col is not None:

    true_values = (
        ataf_predictions[true_col]
        .astype(str)
        .map(normalize_name)
    )

    pred_values = (
        ataf_predictions[pred_col]
        .astype(str)
        .map(normalize_name)
    )

    ataf_correct = int(
        (true_values == pred_values).sum()
    )

else:

    ataf_correct = int(round(ataf_accuracy * 260))


ataf_incorrect = 260 - ataf_correct

correct_incorrect = pd.DataFrame([
    {
        "model": "AST",
        "correct": ast_correct,
        "incorrect": ast_incorrect,
        "total": 260,
    },
    {
        "model": "ATAF-NET",
        "correct": ataf_correct,
        "incorrect": ataf_incorrect,
        "total": 260,
    },
])

print(
    correct_incorrect.to_string(index=False)
)

save_csv(
    correct_incorrect,
    "correct_incorrect_comparison.csv"
)

print(
    f"\nAST errors estimated from reported accuracy: "
    f"{ast_incorrect}"
)

print(
    f"ATAF-NET errors directly verified from predictions: "
    f"{ataf_incorrect}"
)


# ==============================================================================
# CLASS-WISE AST PERFORMANCE
# ==============================================================================

banner("CLASS-WISE AST PERFORMANCE")

# Try to use AST Baseline classwise performance first.

ast_classwise_work = ast_classwise.copy()

# Normalize column names.

ast_classwise_work.columns = [
    str(c).strip().lower()
    for c in ast_classwise_work.columns
]

print(
    "AST Baseline classwise columns:"
)

print(
    list(ast_classwise_work.columns)
)


def locate_column(df, candidates):

    normalized = {
        str(c).strip().lower(): c
        for c in df.columns
    }

    for candidate in candidates:

        if candidate in normalized:
            return normalized[candidate]

    return None


ast_class_col = locate_column(
    ast_classwise_work,
    [
        "class",
        "true_class",
        "label",
        "class_name",
    ]
)

ast_accuracy_col = locate_column(
    ast_classwise_work,
    [
        "accuracy",
        "class_accuracy",
        "ast_accuracy",
        "test_accuracy",
    ]
)

ast_correct_col = locate_column(
    ast_classwise_work,
    [
        "correct",
        "correct_predictions",
    ]
)

ast_total_col = locate_column(
    ast_classwise_work,
    [
        "total",
        "support",
        "test_samples",
        "count",
    ]
)


ast_class_rows = []

if ast_class_col is not None:

    for _, row in ast_classwise_work.iterrows():

        cls = normalize_name(row[ast_class_col])

        if cls not in CLASS_TO_INDEX:
            continue

        correct = np.nan
        total = np.nan
        accuracy = np.nan

        if ast_correct_col is not None:
            correct = safe_float(row[ast_correct_col])

        if ast_total_col is not None:
            total = safe_float(row[ast_total_col])

        if ast_accuracy_col is not None:
            accuracy = safe_float(row[ast_accuracy_col])

        if np.isnan(accuracy) and not np.isnan(correct) and not np.isnan(total):

            if total > 0:
                accuracy = correct / total

        if np.isnan(correct) and not np.isnan(accuracy):

            if not np.isnan(total):
                correct = accuracy * total

        if np.isnan(total):
            total = 20

        if np.isnan(correct):
            correct = round(accuracy * total)

        ast_class_rows.append({
            "class": cls,
            "correct": int(round(correct)),
            "total": int(round(total)),
            "class_accuracy": accuracy,
            "ast_accuracy": accuracy,
        })


# If AST Baseline classwise table could not be parsed,
# derive AST class accuracy from its confusion matrix.

if len(ast_class_rows) != 13:

    ast_class_rows = []

    # First column is normally row labels.
    cm = ast_confusion.copy()

    if cm.shape[1] == 14:

        row_labels = cm.iloc[:, 0].astype(str).map(normalize_name)

        cm_values = cm.iloc[:, 1:].apply(
            pd.to_numeric,
            errors="coerce"
        )

    else:

        row_labels = pd.Series(
            CLASSES
        )

        cm_values = cm.apply(
            pd.to_numeric,
            errors="coerce"
        )

    for i, cls in enumerate(CLASSES):

        matching = np.where(
            row_labels.values == cls
        )[0]

        if len(matching) > 0:

            row_idx = matching[0]
            values = cm_values.iloc[row_idx].values

            total = int(
                np.nansum(values)
            )

            correct = int(
                round(values[i])
            )

        else:

            total = 20
            correct = 0

        accuracy = (
            correct / total
            if total > 0
            else np.nan
        )

        ast_class_rows.append({
            "class": cls,
            "correct": correct,
            "total": total,
            "class_accuracy": accuracy,
            "ast_accuracy": accuracy,
        })


ast_classwise_final = pd.DataFrame(
    ast_class_rows
)

ast_classwise_final = (
    ast_classwise_final
    .drop_duplicates("class")
    .set_index("class")
    .reindex(CLASSES)
    .reset_index()
)

print(
    ast_classwise_final.to_string(index=False)
)


# ==============================================================================
# CLASS-WISE ATAF-NET PERFORMANCE
# ==============================================================================

banner("CLASS-WISE ATAF-NET PERFORMANCE")

if true_col is None or pred_col is None:

    raise ValueError(
        "Could not identify true_class and predicted_class "
        "columns in ATAF-NET predictions."
    )

true_values = (
    ataf_predictions[true_col]
    .astype(str)
    .map(normalize_name)
)

pred_values = (
    ataf_predictions[pred_col]
    .astype(str)
    .map(normalize_name)
)

ataf_class_rows = []

for cls in CLASSES:

    mask = true_values == cls

    total = int(mask.sum())

    correct = int(
        (
            mask &
            (pred_values == cls)
        ).sum()
    )

    accuracy = (
        correct / total
        if total > 0
        else np.nan
    )

    ataf_class_rows.append({
        "class": cls,
        "correct": correct,
        "total": total,
        "ataf_net_accuracy": accuracy,
    })


ataf_classwise = pd.DataFrame(
    ataf_class_rows
)

print(
    ataf_classwise.to_string(index=False)
)

save_csv(
    ataf_classwise,
    "ataf_net_classwise_recomputed.csv"
)


# ==============================================================================
# AST VS ATAF-NET CLASS-WISE COMPARISON
# ==============================================================================

banner("CLASS-WISE AST vs ATAF-NET COMPARISON")

classwise = ast_classwise_final[
    [
        "class",
        "correct",
        "total",
        "ast_accuracy",
    ]
].rename(
    columns={
        "correct": "correct_ast",
        "total": "total_ast",
    }
)

classwise = classwise.merge(
    ataf_classwise,
    on="class",
    how="outer"
)

classwise["accuracy_difference"] = (
    classwise["ataf_net_accuracy"]
    -
    classwise["ast_accuracy"]
)

classwise["difference_percentage_points"] = (
    classwise["accuracy_difference"] * 100
)

classwise["ataf_better"] = (
    classwise["accuracy_difference"] > 0
)

classwise["ast_better"] = (
    classwise["accuracy_difference"] < 0
)

classwise["tie"] = (
    classwise["accuracy_difference"].abs()
    < 1e-12
)

classwise = classwise.sort_values(
    "accuracy_difference"
)

print(
    classwise.to_string(index=False)
)

save_csv(
    classwise,
    "classwise_ast_vs_ataf_net.csv"
)


# ==============================================================================
# WEAKER CLASSES
# ==============================================================================

banner("CLASSES WHERE ATAF-NET IS WEAKER THAN AST")

weaker = classwise[
    classwise["ataf_better"] == False
]

weaker = weaker[
    weaker["ast_better"] == True
]

weaker = weaker[
    [
        "class",
        "ast_accuracy",
        "ataf_net_accuracy",
        "difference_percentage_points",
    ]
]

print(
    weaker.to_string(index=False)
)

save_csv(
    weaker,
    "classes_where_ataf_net_is_weaker.csv"
)


# ==============================================================================
# BETTER CLASSES
# ==============================================================================

banner("CLASSES WHERE ATAF-NET IS BETTER THAN AST")

better = classwise[
    classwise["ataf_better"] == True
]

better = better[
    [
        "class",
        "ast_accuracy",
        "ataf_net_accuracy",
        "difference_percentage_points",
    ]
]

print(
    better.to_string(index=False)
)

save_csv(
    better,
    "classes_where_ataf_net_is_better.csv"
)


# ==============================================================================
# EQUAL CLASSES
# ==============================================================================

banner("CLASSES WITH EQUAL AST AND ATAF-NET ACCURACY")

equal = classwise[
    classwise["tie"] == True
]

equal = equal[
    [
        "class",
        "ast_accuracy",
        "ataf_net_accuracy",
    ]
]

print(
    equal.to_string(index=False)
)


# ==============================================================================
# CONFUSION MATRIX PARSING
# ==============================================================================

def parse_confusion_matrix(df):

    cm = df.copy()

    # Remove possible unnamed index columns.

    unnamed = [
        c for c in cm.columns
        if str(c).lower().startswith("unnamed")
    ]

    if unnamed:
        cm = cm.drop(columns=unnamed)

    # Typical format:
    #
    # true_class | chainsaw | chirping_birds | ...
    #
    first_col = cm.columns[0]

    first_values = (
        cm[first_col]
        .astype(str)
        .map(normalize_name)
    )

    if set(CLASSES).issubset(set(first_values)):

        labels = first_values.tolist()

        values = cm.iloc[:, 1:].apply(
            pd.to_numeric,
            errors="coerce"
        )

        # Match columns to classes.

        column_map = {}

        for col in values.columns:

            normalized = normalize_name(col)

            if normalized in CLASS_TO_INDEX:

                column_map[normalized] = col

        matrix = np.zeros(
            (len(CLASSES), len(CLASSES)),
            dtype=int
        )

        for i, true_cls in enumerate(CLASSES):

            matching_rows = [
                idx
                for idx, label in enumerate(labels)
                if label == true_cls
            ]

            if not matching_rows:
                continue

            row_idx = matching_rows[0]

            for j, pred_cls in enumerate(CLASSES):

                col = column_map.get(pred_cls)

                if col is not None:

                    value = safe_float(
                        values.iloc[row_idx][col]
                    )

                    if not np.isnan(value):
                        matrix[i, j] = int(
                            round(value)
                        )

        return matrix

    # Fallback: assume dataframe itself is matrix.

    numeric = df.apply(
        pd.to_numeric,
        errors="coerce"
    )

    numeric = numeric.dropna(
        axis=0,
        how="all"
    ).dropna(
        axis=1,
        how="all"
    )

    if numeric.shape == (13, 13):

        return np.rint(
            numeric.values
        ).astype(int)

    raise ValueError(
        "Could not parse confusion matrix."
    )


# ==============================================================================
# CONFUSION MATRIX ANALYSIS
# ==============================================================================

banner("CONFUSION MATRIX ANALYSIS")

ast_cm = parse_confusion_matrix(
    ast_confusion
)

ataf_cm = parse_confusion_matrix(
    ataf_confusion
)

print(
    f"PASS: AST confusion matrix verified: "
    f"{ast_cm.shape}"
)

print(
    f"PASS: ATAF-NET confusion matrix verified: "
    f"{ataf_cm.shape}"
)


def confusion_pairs(matrix):

    rows = []

    for i, true_cls in enumerate(CLASSES):

        for j, pred_cls in enumerate(CLASSES):

            if i == j:
                continue

            count = int(matrix[i, j])

            if count > 0:

                rows.append({
                    "true_class": true_cls,
                    "predicted_class": pred_cls,
                    "count": count,
                })

    result = pd.DataFrame(rows)

    if len(result) == 0:

        return pd.DataFrame(
            columns=[
                "true_class",
                "predicted_class",
                "count",
            ]
        )

    return result.sort_values(
        "count",
        ascending=False
    ).reset_index(drop=True)


ast_pairs = confusion_pairs(
    ast_cm
)

ataf_pairs = confusion_pairs(
    ataf_cm
)


# ==============================================================================
# AST MAJOR CONFUSIONS
# ==============================================================================

section("AST MAJOR CONFUSION PAIRS")

print(
    ast_pairs.to_string(index=False)
)

save_csv(
    ast_pairs,
    "ast_major_confusion_pairs.csv"
)


# ==============================================================================
# ATAF-NET MAJOR CONFUSIONS
# ==============================================================================

section("ATAF-NET MAJOR CONFUSION PAIRS")

print(
    ataf_pairs.to_string(index=False)
)

save_csv(
    ataf_pairs,
    "ataf_net_major_confusion_pairs.csv"
)


# ==============================================================================
# CONFUSION PAIR COMPARISON
# ==============================================================================

banner("CONFUSION PAIR COMPARISON")

ast_pair_map = {
    (
        row["true_class"],
        row["predicted_class"]
    ): int(row["count"])
    for _, row in ast_pairs.iterrows()
}

ataf_pair_map = {
    (
        row["true_class"],
        row["predicted_class"]
    ): int(row["count"])
    for _, row in ataf_pairs.iterrows()
}

all_pairs = sorted(
    set(ast_pair_map) |
    set(ataf_pair_map)
)

pair_rows = []

for pair in all_pairs:

    true_cls, pred_cls = pair

    ast_count = ast_pair_map.get(pair, 0)

    ataf_count = ataf_pair_map.get(pair, 0)

    change = ataf_count - ast_count

    pair_rows.append({
        "true_class": true_cls,
        "predicted_class": pred_cls,
        "ast_count": ast_count,
        "ataf_net_count": ataf_count,
        "ataf_net_minus_ast": change,
        "absolute_change": abs(change),
    })

pair_comparison = pd.DataFrame(
    pair_rows
)

if len(pair_comparison) > 0:

    pair_comparison = pair_comparison.sort_values(
        [
            "absolute_change",
            "ataf_net_count",
            "ast_count",
        ],
        ascending=False
    )

print(
    pair_comparison.to_string(index=False)
)

save_csv(
    pair_comparison,
    "confusion_pair_comparison.csv"
)


# ==============================================================================
# ATAF-NET ERROR ANALYSIS
# ==============================================================================

banner("ATAF-NET TEST ERROR ANALYSIS")

# Use the prediction dataframe directly.

errors = ataf_predictions[
    true_values != pred_values
].copy()

print(
    f"Total ATAF-NET errors: {len(errors)}"
)

# If prediction file already contains confidence,
# preserve it.

if len(errors) > 0:

    print(
        errors.to_string(index=False)
    )

save_csv(
    errors,
    "ataf_net_error_analysis.csv"
)


# ==============================================================================
# ATAF-NET ERRORS BY TRUE CLASS
# ==============================================================================

banner("ATAF-NET ERRORS BY TRUE CLASS")

error_rows = []

for cls in CLASSES:

    mask = true_values == cls

    total = int(mask.sum())

    correct = int(
        (
            mask &
            (pred_values == cls)
        ).sum()
    )

    error_count = total - correct

    error_rate = (
        error_count / total
        if total > 0
        else np.nan
    )

    error_rows.append({
        "class": cls,
        "test_samples": total,
        "errors": error_count,
        "correct": correct,
        "error_rate": error_rate,
    })

error_distribution = pd.DataFrame(
    error_rows
)

error_distribution = error_distribution.sort_values(
    "errors",
    ascending=False
)

print(
    error_distribution.to_string(index=False)
)

save_csv(
    error_distribution,
    "ataf_net_error_distribution_by_class.csv"
)


# ==============================================================================
# ERROR TYPE ANALYSIS
# ==============================================================================

banner("ATAF-NET ERROR TYPE ANALYSIS")

error_pairs = (
    errors
    .groupby(
        [
            true_col,
            pred_col,
        ],
        dropna=False
    )
    .size()
    .reset_index(
        name="error_count"
    )
)

error_pairs = error_pairs.rename(
    columns={
        true_col: "true_class",
        pred_col: "predicted_class",
    }
)

error_pairs["true_class"] = (
    error_pairs["true_class"]
    .astype(str)
    .map(normalize_name)
)

error_pairs["predicted_class"] = (
    error_pairs["predicted_class"]
    .astype(str)
    .map(normalize_name)
)

error_pairs = error_pairs.sort_values(
    "error_count",
    ascending=False
)

print(
    error_pairs.to_string(index=False)
)

save_csv(
    error_pairs,
    "ataf_net_error_pairs.csv"
)


# ==============================================================================
# ATTENTION / GATE ANALYSIS
# ==============================================================================

banner(
    "ATAF-NET TEMPORAL ATTENTION AND ACOUSTIC GATE ANALYSIS"
)

print(
    "Analyzing the ATAF-NET v1 Test saved attention/gate outputs."
)

print("Available columns:")

for col in ataf_attention.columns:
    print(f"  - {col}")


attention_columns = [
    c for c in ataf_attention.columns
    if str(c).lower().startswith("attention_t")
]

yamnet_gate_columns = [
    c for c in ataf_attention.columns
    if "yamnet_gate" in str(c).lower()
]

ast_gate_columns = [
    c for c in ataf_attention.columns
    if "ast_gate" in str(c).lower()
]


print(
    "\nTemporal attention-related columns:"
)

print(
    attention_columns
)

print(
    "\nYAMNet gate-related columns:"
)

print(
    yamnet_gate_columns
)

print(
    "\nAST gate-related columns:"
)

print(
    ast_gate_columns
)


attention_gate_rows = []

for col in (
    attention_columns +
    yamnet_gate_columns +
    ast_gate_columns
):

    values = pd.to_numeric(
        ataf_attention[col],
        errors="coerce"
    ).dropna()

    if len(values) == 0:
        continue

    attention_gate_rows.append({
        "feature": col,
        "count": len(values),
        "minimum": values.min(),
        "maximum": values.max(),
        "mean": values.mean(),
        "std": values.std(),
        "median": values.median(),
    })


attention_gate_summary = pd.DataFrame(
    attention_gate_rows
)

print(
    attention_gate_summary.to_string(index=False)
)

save_csv(
    attention_gate_summary,
    "attention_gate_numeric_summary.csv"
)


# ==============================================================================
# ATTENTION/GATE BY CORRECTNESS
# ==============================================================================

banner(
    "ATTENTION/GATE OUTPUTS BY PREDICTION CORRECTNESS"
)

# Align by recording_id if available.

if "recording_id" in ataf_attention.columns:

    prediction_ids = (
        ataf_predictions["recording_id"]
        .astype(str)
    )

    attention_ids = (
        ataf_attention["recording_id"]
        .astype(str)
    )

    if set(prediction_ids) == set(attention_ids):

        correctness_df = ataf_predictions[
            ["recording_id"]
        ].copy()

        correctness_df["correct_prediction"] = (
            true_values == pred_values
        )

        ataf_attention_merge = ataf_attention.copy()

        ataf_attention_merge["recording_id"] = (
            ataf_attention_merge["recording_id"]
            .astype(str)
        )

        correctness_df["recording_id"] = (
            correctness_df["recording_id"]
            .astype(str)
        )

        attention_with_correctness = (
            ataf_attention_merge
            .merge(
                correctness_df,
                on="recording_id",
                how="inner",
                validate="one_to_one"
            )
        )

        print(
            "PASS: Attention/gate outputs aligned "
            "with test predictions."
        )

    else:

        print(
            "WARNING: Recording IDs do not align exactly."
        )

        attention_with_correctness = None

else:

    print(
        "WARNING: recording_id column not available."
    )

    attention_with_correctness = None


if attention_with_correctness is not None:

    save_csv(
        attention_with_correctness,
        "attention_gate_with_correctness.csv"
    )

    correctness_rows = []

    numeric_features = (
        attention_columns +
        yamnet_gate_columns +
        ast_gate_columns
    )

    for feature in numeric_features:

        correct_values = pd.to_numeric(
            attention_with_correctness.loc[
                attention_with_correctness[
                    "correct_prediction"
                ] == True,
                feature
            ],
            errors="coerce"
        ).dropna()

        incorrect_values = pd.to_numeric(
            attention_with_correctness.loc[
                attention_with_correctness[
                    "correct_prediction"
                ] == False,
                feature
            ],
            errors="coerce"
        ).dropna()

        if (
            len(correct_values) == 0 or
            len(incorrect_values) == 0
        ):
            continue

        correct_mean = correct_values.mean()

        incorrect_mean = incorrect_values.mean()

        correctness_rows.append({
            "feature": feature,
            "correct_mean": correct_mean,
            "incorrect_mean": incorrect_mean,
            "difference_incorrect_minus_correct": (
                incorrect_mean -
                correct_mean
            ),
        })

    attention_correctness_summary = pd.DataFrame(
        correctness_rows
    )

    print(
        attention_correctness_summary.to_string(
            index=False
        )
    )

    save_csv(
        attention_correctness_summary,
        "attention_gate_correct_vs_incorrect.csv"
    )


# ==============================================================================
# RESEARCH DIAGNOSTIC SUMMARY
# ==============================================================================

banner("AST vs ATAF-NET Diagnostic RESEARCH DIAGNOSTIC SUMMARY")

print("OVERALL PERFORMANCE")
print("-------------------")

print(
    f"AST Accuracy      : "
    f"{ast_accuracy * 100:.4f}%"
)

print(
    f"ATAF-NET Accuracy : "
    f"{ataf_accuracy * 100:.4f}%"
)

print(
    f"Accuracy gap      : "
    f"{accuracy_gap * 100:+.4f} percentage points"
)

print()

print("F1 PERFORMANCE")
print("--------------")

print(
    f"AST Macro F1      : "
    f"{ast_macro_f1 * 100:.4f}%"
)

print(
    f"ATAF-NET Macro F1 : "
    f"{ataf_macro_f1 * 100:.4f}%"
)

macro_f1_gap = (
    ataf_macro_f1 -
    ast_macro_f1
)

print(
    f"Macro F1 gap      : "
    f"{macro_f1_gap * 100:+.4f} percentage points"
)

print()

print("CLASS-WISE COMPARISON")
print("----------------------")

print(
    f"Classes where AST is better    : "
    f"{len(weaker)}"
)

print(
    f"Classes where ATAF-NET is better: "
    f"{len(better)}"
)

print(
    f"Classes with equal accuracy     : "
    f"{len(equal)}"
)

print()

print("ATAF-NET ERROR PROFILE")
print("----------------------")

print(
    f"Correct predictions : "
    f"{ataf_correct}"
)

print(
    f"Incorrect predictions: "
    f"{ataf_incorrect}"
)


# ==============================================================================
# IDENTIFY MAIN WEAKNESS
# ==============================================================================

if len(weaker) > 0:

    weakest_class = weaker.iloc[0]

    weakest_name = weakest_class["class"]

    weakest_gap = weakest_class[
        "difference_percentage_points"
    ]

else:

    weakest_name = "None"
    weakest_gap = 0.0


# Largest ATAF-NET confusion.

if len(ataf_pairs) > 0:

    largest_confusion = ataf_pairs.iloc[0]

    largest_true = largest_confusion[
        "true_class"
    ]

    largest_pred = largest_confusion[
        "predicted_class"
    ]

    largest_count = int(
        largest_confusion["count"]
    )

else:

    largest_true = "None"
    largest_pred = "None"
    largest_count = 0


print()

print("IMPORTANT INTERPRETATION")
print("------------------------")

if accuracy_gap < 0:

    print(
        "ATAF-NET is below AST in overall test accuracy."
    )

elif accuracy_gap > 0:

    print(
        "ATAF-NET exceeds AST in overall test accuracy."
    )

else:

    print(
        "ATAF-NET and AST have equal overall test accuracy."
    )

print()

print(
    f"Main class-wise weakness: "
    f"{weakest_name}"
)

print(
    f"Class-wise accuracy difference: "
    f"{weakest_gap:+.2f} percentage points"
)

print(
    f"Strongest ATAF-NET confusion: "
    f"{largest_true} -> {largest_pred} "
    f"({largest_count} samples)"
)


# ==============================================================================
# DIAGNOSTIC SUMMARY TEXT
# ==============================================================================

summary_text = f"""
AST vs ATAF-NET Diagnostic — AST vs ATAF-NET DIAGNOSTIC ANALYSIS

This analysis used existing AST Baseline AST and ATAF-NET v1 Test ATAF-NET artifacts only.

OVERALL TEST PERFORMANCE
------------------------
AST accuracy: {ast_accuracy * 100:.4f}%
ATAF-NET accuracy: {ataf_accuracy * 100:.4f}%
Accuracy difference (ATAF-NET - AST):
{accuracy_gap * 100:+.4f} percentage points

AST macro F1: {ast_macro_f1 * 100:.4f}%
ATAF-NET macro F1: {ataf_macro_f1 * 100:.4f}%
Macro F1 difference:
{macro_f1_gap * 100:+.4f} percentage points

CLASS-WISE COMPARISON
---------------------
AST better classes: {len(weaker)}
ATAF-NET better classes: {len(better)}
Equal classes: {len(equal)}

ATAF-NET ERROR PROFILE
----------------------
Correct predictions: {ataf_correct}
Incorrect predictions: {ataf_incorrect}
Total test recordings: 260

MAIN CLASS-WISE WEAKNESS
------------------------
Class: {weakest_name}
Difference relative to AST: {weakest_gap:+.2f} percentage points

LARGEST ATAF-NET CONFUSION
--------------------------
True class: {largest_true}
Predicted class: {largest_pred}
Count: {largest_count}

CLASSES WHERE ATAF-NET IS WEAKER
---------------------------------
"""

for _, row in weaker.iterrows():

    summary_text += (
        f"- {row['class']}: "
        f"AST={row['ast_accuracy'] * 100:.2f}%, "
        f"ATAF-NET={row['ataf_net_accuracy'] * 100:.2f}%, "
        f"gap={row['difference_percentage_points']:+.2f} pp\n"
    )


summary_text += """
CLASSES WHERE ATAF-NET IS BETTER
---------------------------------
"""

for _, row in better.iterrows():

    summary_text += (
        f"- {row['class']}: "
        f"AST={row['ast_accuracy'] * 100:.2f}%, "
        f"ATAF-NET={row['ataf_net_accuracy'] * 100:.2f}%, "
        f"gap={row['difference_percentage_points']:+.2f} pp\n"
    )


summary_text += """
IMPORTANT LIMITATION
--------------------
AST Baseline AST artifacts do not provide AST per-recording predictions
in the supplied artifact set.

Therefore AST vs ATAF-NET Diagnostic does not perform paired record-by-record
AST-vs-ATAF-NET error comparison.

The comparison is based on:
1. Overall test metrics
2. Class-wise performance
3. Confusion matrices
4. ATAF-NET per-recording predictions
5. ATAF-NET confidence/error analysis
6. ATAF-NET temporal attention
7. ATAF-NET acoustic gates

No training was performed.
No model parameters were modified.
No model selection was performed.
No test labels were used to modify model parameters.
"""


summary_path = REPORTS_DIR / (
    "diagnostic_summary.txt"
)

with open(
    summary_path,
    "w",
    encoding="utf-8"
) as f:

    f.write(summary_text)

print(
    f"\nPASS: Diagnostic summary saved: "
    f"{summary_path}"
)


# ==============================================================================
# FINAL AST vs ATAF-NET Diagnostic SUMMARY CSV
# ==============================================================================

final_summary = pd.DataFrame([
    {
        "ast_accuracy": ast_accuracy,
        "ataf_net_accuracy": ataf_accuracy,
        "accuracy_difference": accuracy_gap,
        "ast_macro_f1": ast_macro_f1,
        "ataf_net_macro_f1": ataf_macro_f1,
        "macro_f1_difference": macro_f1_gap,
        "ast_correct": ast_correct,
        "ast_incorrect": ast_incorrect,
        "ataf_net_correct": ataf_correct,
        "ataf_net_incorrect": ataf_incorrect,
        "ast_better_class_count": len(weaker),
        "ataf_net_better_class_count": len(better),
        "equal_class_count": len(equal),
        "largest_ataf_net_confusion_true_class": largest_true,
        "largest_ataf_net_confusion_predicted_class": largest_pred,
        "largest_ataf_net_confusion_count": largest_count,
        "main_ataf_net_weakest_class": weakest_name,
        "main_ataf_net_weakest_class_gap_percentage_points": weakest_gap,
        "paired_record_level_ast_ataf_comparison": False,
    }
])

save_csv(
    final_summary,
    "ast_vs_ataf_net_summary.csv"
)


# ==============================================================================
# AST vs ATAF-NET Diagnostic CONFIGURATION
# ==============================================================================

config = {
    "step": 40,
    "description": "AST vs ATAF-NET diagnostic analysis",
    "project_root": str(PROJECT_ROOT),
    "ast_baseline_directory": str(AST_BASELINE_DIR),
    "ataf_net_v1_test_directory": str(ATAF_NET_V1_TEST_DIR),
    "ast_vs_ataf_net_diagnostic_directory": str(AST_VS_ATAF_NET_DIAGNOSTIC_DIR),
    "test_samples": 260,
    "classes": CLASSES,
    "training_performed": False,
    "model_modified": False,
    "model_selection_performed": False,
    "test_labels_used_for_model_update": False,
    "paired_ast_record_level_comparison": False,
    "ast_artifacts": {
        name: str(path)
        for name, path in AST_PATHS.items()
    },
    "ataf_net_artifacts": {
        name: str(path)
        for name, path in ATAF_PATHS.items()
    },
}

config_path = CONFIG_DIR / (
    "ast_vs_ataf_net_config.json"
)

with open(
    config_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        config,
        f,
        indent=2
    )

print(
    f"PASS: Configuration saved: {config_path}"
)


# ==============================================================================
# AST vs ATAF-NET Diagnostic ARTIFACT HASHING
# ==============================================================================

banner("AST vs ATAF-NET Diagnostic SOURCE ARTIFACT HASHING")

hash_rows = []

for label, path in {
    **{
        f"AST_{name}": path
        for name, path in AST_PATHS.items()
    },
    **{
        f"ATAF_{name}": path
        for name, path in ATAF_PATHS.items()
    },
}.items():

    print(
        f"Hashing: {label}"
    )

    hash_rows.append({
        "artifact": label,
        "filename": path.name,
        "path": str(path),
        "sha256": sha256_file(path),
    })


source_hashes = pd.DataFrame(
    hash_rows
)

save_csv(
    source_hashes,
    "ast_vs_ataf_net_diagnostic_source_artifact_hashes.csv"
)


# ==============================================================================
# FINAL OUTPUT VERIFICATION
# ==============================================================================

banner("AST vs ATAF-NET Diagnostic OUTPUT VERIFICATION")

expected_outputs = [
    "ast_vs_ataf_net_overall_comparison.csv",
    "ast_vs_ataf_net_metric_gaps.csv",
    "correct_incorrect_comparison.csv",
    "ataf_net_classwise_recomputed.csv",
    "classwise_ast_vs_ataf_net.csv",
    "classes_where_ataf_net_is_weaker.csv",
    "classes_where_ataf_net_is_better.csv",
    "ast_major_confusion_pairs.csv",
    "ataf_net_major_confusion_pairs.csv",
    "confusion_pair_comparison.csv",
    "ataf_net_error_analysis.csv",
    "ataf_net_error_distribution_by_class.csv",
    "ataf_net_error_pairs.csv",
    "attention_gate_numeric_summary.csv",
    "attention_gate_with_correctness.csv",
    "attention_gate_correct_vs_incorrect.csv",
    "ast_vs_ataf_net_summary.csv",
    "ast_vs_ataf_net_diagnostic_source_artifact_hashes.csv",
]

for filename in expected_outputs:

    path = RESULTS_DIR / filename

    if path.exists():

        print(
            f"PASS: {filename}"
        )

    else:

        print(
            f"WARNING: Expected output missing: "
            f"{filename}"
        )


if summary_path.exists():

    print(
        "PASS: diagnostic_summary.txt"
    )


if config_path.exists():

    print(
        "PASS: ast_vs_ataf_net_config.json"
    )


# ==============================================================================
# FINAL RESULT
# ==============================================================================

banner("AST vs ATAF-NET Diagnostic FINAL RESULT")

print(
    "PASS: AST vs ATAF-NET diagnostic analysis completed."
)

print()

print(
    f"AST test accuracy      : "
    f"{ast_accuracy * 100:.4f}%"
)

print(
    f"ATAF-NET test accuracy : "
    f"{ataf_accuracy * 100:.4f}%"
)

print(
    f"Accuracy difference    : "
    f"{accuracy_gap * 100:+.4f} percentage points"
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
    f"{macro_f1_gap * 100:+.4f} percentage points"
)

print()

print(
    f"ATAF-NET correct       : "
    f"{ataf_correct}/260"
)

print(
    f"ATAF-NET incorrect     : "
    f"{ataf_incorrect}/260"
)

print()

print(
    "AST vs ATAF-NET Diagnostic does NOT retrain ATAF-NET."
)

print(
    "AST vs ATAF-NET Diagnostic does NOT modify the model."
)

print(
    "AST vs ATAF-NET Diagnostic identifies the weaknesses "
    "that should guide Classwise Cross-Model Comparison."
)

print()

print(
    f"Output directory:\n{AST_VS_ATAF_NET_DIAGNOSTIC_DIR}"
)

print()

banner("AST vs ATAF-NET Diagnostic COMPLETE")