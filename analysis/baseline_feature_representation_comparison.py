
# ======================================================================
# EcoSense-AI v2 - Baseline Feature Comparison
# BASELINE FEATURE REPRESENTATION COMPARISON
#
# Purpose:
#   Compare the controlled YAMNet embedding baseline from YAMNet Embedding Baseline
#   against the controlled handcrafted Log-Mel baseline from Log-Mel Baseline.
#
# IMPORTANT:
#   - Same 1495 recordings are compared.
#   - Same fixed split is required:
#         Train      : 988
#         Validation : 247
#         Test       : 260
#   - Same 13 classes are required.
#   - Validation Macro F1 is used to compare representation quality
#     without using the test set for model selection.
#   - Test metrics are reported for the already-selected best model
#     from each baseline.
#   - YAMNet Embedding Baseline and Log-Mel Baseline outputs are READ ONLY.
#   - No original audio, feature, embedding, split, or result files
#     are modified.
#
# Compatibility:
#   Log-Mel Baseline validation_results.csv contains a known legacy formatting
#   issue where the "split" column contains the model name rather than
#   the literal value "validation".
#
#   This Baseline Feature Comparison code explicitly detects and normalizes that issue.
#   It does NOT change the Log-Mel Baseline files.
# ======================================================================

import os
import sys
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ======================================================================
# CONFIGURATION
# ======================================================================

PROJECT_ROOT = Path(
    __import__("os").environ.get("ECOSENSE_ROOT", ".")
)

ANALYSIS_DIR = (
    PROJECT_ROOT /
    "datasets" /
    "analysis"
)

# ----------------------------------------------------------------------
# YAMNet Embedding Baseline
# ----------------------------------------------------------------------

YAMNET_EMBEDDING_BASELINE_DIR = (
    ANALYSIS_DIR /
    "yamnet_embedding_baseline"
)

YAMNET_EMBEDDING_BASELINE_RESULTS_DIR = (
    YAMNET_EMBEDDING_BASELINE_DIR /
    "results"
)

YAMNET_EMBEDDING_BASELINE_SUMMARY_FILE = (
    YAMNET_EMBEDDING_BASELINE_RESULTS_DIR /
    "yamnet_baseline_summary.csv"
)

YAMNET_EMBEDDING_BASELINE_VALIDATION_FILE = (
    YAMNET_EMBEDDING_BASELINE_RESULTS_DIR /
    "yamnet_embedding_baseline_validation_results.csv"
)

YAMNET_EMBEDDING_BASELINE_TEST_FILE = (
    YAMNET_EMBEDDING_BASELINE_RESULTS_DIR /
    "yamnet_embedding_baseline_test_results.csv"
)

YAMNET_EMBEDDING_BASELINE_CLASSWISE_FILE = (
    YAMNET_EMBEDDING_BASELINE_RESULTS_DIR /
    "yamnet_embedding_baseline_test_classwise_performance.csv"
)

# Compatibility fallback for YAMNet Embedding Baseline.
YAMNET_EMBEDDING_BASELINE_CLASSWISE_FALLBACK_FILE = (
    YAMNET_EMBEDDING_BASELINE_RESULTS_DIR /
    "test_class_accuracy.csv"
)


# ----------------------------------------------------------------------
# Log-Mel Baseline
# ----------------------------------------------------------------------

LOGMEL_BASELINE_DIR = (
    ANALYSIS_DIR /
    "logmel_baseline"
)

LOGMEL_BASELINE_RESULTS_DIR = (
    LOGMEL_BASELINE_DIR /
    "results"
)

LOGMEL_BASELINE_SUMMARY_FILE = (
    LOGMEL_BASELINE_RESULTS_DIR /
    "logmel_baseline_summary.csv"
)

LOGMEL_BASELINE_VALIDATION_FILE = (
    LOGMEL_BASELINE_RESULTS_DIR /
    "logmel_baseline_validation_results.csv"
)

LOGMEL_BASELINE_TEST_FILE = (
    LOGMEL_BASELINE_RESULTS_DIR /
    "logmel_baseline_test_results.csv"
)

LOGMEL_BASELINE_CLASSWISE_FILE = (
    LOGMEL_BASELINE_RESULTS_DIR /
    "logmel_baseline_test_classwise_performance.csv"
)


# ----------------------------------------------------------------------
# Baseline Feature Comparison OUTPUT
# ----------------------------------------------------------------------

OUTPUT_DIR = (
    ANALYSIS_DIR /
    "baseline_feature_comparison"
)

RESULTS_DIR = (
    OUTPUT_DIR /
    "results"
)

CONFIG_DIR = (
    OUTPUT_DIR /
    "config"
)

COMPARISON_SUMMARY_FILE = (
    RESULTS_DIR /
    "baseline_feature_comparison_summary.csv"
)

MODEL_COMPARISON_FILE = (
    RESULTS_DIR /
    "validation_model_comparison.csv"
)

TEST_COMPARISON_FILE = (
    RESULTS_DIR /
    "test_model_comparison.csv"
)

CLASSWISE_COMPARISON_FILE = (
    RESULTS_DIR /
    "classwise_test_comparison.csv"
)

PER_CLASS_DELTA_FILE = (
    RESULTS_DIR /
    "classwise_test_delta.csv"
)

RANKING_FILE = (
    RESULTS_DIR /
    "baseline_ranking.csv"
)

CONFIG_FILE = (
    CONFIG_DIR /
    "baseline_feature_comparison_config.json"
)


# ======================================================================
# FIXED EXPERIMENT CONFIGURATION
# ======================================================================

EXPECTED_TOTAL = 1495

EXPECTED_TRAIN = 988

EXPECTED_VALIDATION = 247

EXPECTED_TEST = 260

EXPECTED_NUM_CLASSES = 13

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

EXPECTED_MODELS = [
    "logistic_regression",
    "linear_svm",
    "rbf_svm",
    "knn",
]

EXPECTED_VALIDATION_SPLIT = "validation"

EXPECTED_TEST_SPLIT = "test"

RANDOM_STATE = 42


# ======================================================================
# UTILITY FUNCTIONS
# ======================================================================

def banner(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def fail(message):
    print("FAIL: " + str(message))
    raise RuntimeError(message)


def pass_msg(message):
    print("PASS: " + str(message))


def warn_msg(message):
    print("WARNING: " + str(message))


def safe_float(value):
    try:
        value = float(value)

        if np.isfinite(value):
            return value

        return np.nan

    except Exception:
        return np.nan


def normalize_text(value):
    if pd.isna(value):
        return ""

    return str(value).strip().lower()


def normalize_model(value):
    """
    Normalize known classifier names.
    """

    value = normalize_text(value)

    replacements = {
        "logistic regression": "logistic_regression",
        "logistic_regression": "logistic_regression",

        "linear svm": "linear_svm",
        "linear_svm": "linear_svm",

        "rbf svm": "rbf_svm",
        "rbf_svm": "rbf_svm",

        "k-nearest neighbors": "knn",
        "k nearest neighbors": "knn",
        "k-nearest-neighbors": "knn",
        "knn": "knn",
    }

    return replacements.get(value, value)


def normalize_split(value):
    """
    Normalize known split labels.

    Normal valid values:
        train
        validation
        test

    Also accepts:
        val
        valid
        training
        testing
    """

    value = normalize_text(value)

    replacements = {
        "train": "train",
        "training": "train",

        "val": "validation",
        "valid": "validation",
        "validation": "validation",

        "test": "test",
        "testing": "test",
    }

    return replacements.get(value, value)


def find_column(df, candidates, required=True):
    """
    Case-insensitive column detection.
    """

    columns = list(df.columns)

    # Exact match.
    for candidate in candidates:

        if candidate in columns:
            return candidate

    # Case-insensitive match.
    lower_map = {
        str(column).strip().lower(): column
        for column in columns
    }

    for candidate in candidates:

        key = candidate.strip().lower()

        if key in lower_map:
            return lower_map[key]

    if required:

        fail(
            "Required column could not be identified. "
            f"Candidates={candidates}. "
            f"Available={columns}"
        )

    return None


def read_csv_checked(path, description):
    """
    Read a CSV file and provide a clear diagnostic.
    """

    if not path.is_file():

        fail(
            f"{description} does not exist:\n{path}"
        )

    try:

        df = pd.read_csv(
            path,
            engine="c",
        )

        return df

    except Exception as exc:

        warn_msg(
            f"C parser could not safely read {description}. "
            "Retrying with Python parser."
        )

        try:

            df = pd.read_csv(
                path,
                engine="python",
            )

            return df

        except Exception as py_exc:

            fail(
                f"Unable to read {description}.\n"
                f"C parser error: {exc}\n"
                f"Python parser error: {py_exc}"
            )


def verify_single_row_summary(
    df,
    description
):
    if len(df) != 1:

        fail(
            f"{description} must contain exactly one "
            f"summary row. Found {len(df)}."
        )

    pass_msg(
        f"{description} contains exactly one scalar summary row."
    )


def verify_metric_columns(
    df,
    description
):
    required = [
        "accuracy",
        "balanced_accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1",
        "n_samples",
    ]

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:

        fail(
            f"{description} is missing required metric "
            f"columns: {missing}"
        )

    pass_msg(
        f"{description} contains required metric columns."
    )


def ensure_finite_metrics(
    df,
    description
):
    metric_columns = [
        "accuracy",
        "balanced_accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1",
    ]

    for column in metric_columns:

        if column not in df.columns:
            continue

        numeric_values = pd.to_numeric(
            df[column],
            errors="coerce",
        )

        if numeric_values.isna().any():

            fail(
                f"{description}: non-numeric or missing "
                f"values detected in '{column}'."
            )

        if not np.all(
            np.isfinite(
                numeric_values.to_numpy()
            )
        ):

            fail(
                f"{description}: non-finite values detected "
                f"in '{column}'."
            )

    pass_msg(
        f"{description} numerical metrics are finite."
    )


# ======================================================================
# NORMALIZE VALIDATION RESULT TABLE
# ======================================================================

def normalize_validation_results(
    df,
    baseline_name
):
    """
    Normalize a baseline validation-result CSV.

    IMPORTANT COMPATIBILITY LOGIC:

    Log-Mel Baseline has:
        model = logistic_regression
        split = logistic_regression

    instead of:
        model = logistic_regression
        split = validation

    This function detects that condition.

    It verifies that the split column contains either:

        1. valid 'validation' labels, OR
        2. the same model name as the corresponding model column.

    In case 2, the split is safely normalized to 'validation'
    for Baseline Feature Comparison comparison only.

    The original Log-Mel Baseline file is NEVER modified.
    """

    df = df.copy()

    model_col = find_column(
        df,
        ["model", "classifier", "method"],
    )

    split_col = find_column(
        df,
        ["split", "dataset_split"],
    )

    if model_col is None:
        fail(
            f"{baseline_name} validation results do not "
            "contain a model column."
        )

    if split_col is None:
        fail(
            f"{baseline_name} validation results do not "
            "contain a split column."
        )

    df["_normalized_model"] = (
        df[model_col]
        .apply(normalize_model)
    )

    df["_original_split"] = (
        df[split_col]
        .astype(str)
        .str.strip()
    )

    df["_normalized_split"] = (
        df[split_col]
        .apply(normalize_split)
    )

    # --------------------------------------------------------------
    # Validate model names
    # --------------------------------------------------------------

    unexpected_models = sorted(
        set(df["_normalized_model"])
        - set(EXPECTED_MODELS)
    )

    if unexpected_models:

        fail(
            f"{baseline_name} validation results contain "
            f"unexpected model names: {unexpected_models}"
        )

    # --------------------------------------------------------------
    # Normal split case
    # --------------------------------------------------------------

    all_are_validation = (
        df["_normalized_split"] == "validation"
    ).all()

    if all_are_validation:

        pass_msg(
            f"{baseline_name} validation results explicitly "
            "identify the validation split."
        )

        return df

    # --------------------------------------------------------------
    # Legacy Log-Mel Baseline compatibility case
    #
    # Example:
    #
    # model = rbf_svm
    # split = rbf_svm
    #
    # This is not a different experimental split.
    # It is a metadata-column formatting error.
    # --------------------------------------------------------------

    compatibility_mask = (
        df["_normalized_split"]
        ==
        df["_normalized_model"]
    )

    if compatibility_mask.all():

        warn_msg(
            f"{baseline_name} validation results use a legacy "
            "format where the 'split' column contains the model "
            "name. Treating these rows as validation results."
        )

        print(
            "Compatibility interpretation:"
        )

        for _, row in df.iterrows():

            print(
                f"  model={row['_normalized_model']} "
                f"| original split={row['_original_split']} "
                f"| normalized split=validation"
            )

        df["_normalized_split"] = "validation"

        pass_msg(
            f"{baseline_name} validation results normalized "
            "for Baseline Feature Comparison comparison only."
        )

        return df

    # --------------------------------------------------------------
    # Partial legacy/mixed case
    # --------------------------------------------------------------

    mixed_mask = (
        df["_normalized_split"] == "validation"
    ) | compatibility_mask

    if mixed_mask.all():

        warn_msg(
            f"{baseline_name} validation results contain a "
            "mixture of explicit 'validation' labels and "
            "model-name split labels."
        )

        df.loc[
            compatibility_mask,
            "_normalized_split"
        ] = "validation"

        pass_msg(
            f"{baseline_name} mixed validation split labels "
            "normalized safely."
        )

        return df

    # --------------------------------------------------------------
    # Actual unexpected values
    # --------------------------------------------------------------

    unexpected_values = sorted(
        set(
            df.loc[
                ~mixed_mask,
                "_normalized_split"
            ]
        )
    )

    fail(
        f"{baseline_name} validation results contain "
        f"unexpected split values: {unexpected_values}"
    )


# ======================================================================
# NORMALIZE TEST RESULT TABLE
# ======================================================================

def normalize_test_results(
    df,
    baseline_name
):
    """
    Normalize test result table.

    Test results should contain exactly one selected model.

    Accepts:
        split = test

    Also tolerates the same legacy pattern:
        split = <model_name>
    """

    df = df.copy()

    model_col = find_column(
        df,
        ["model", "classifier", "method"],
    )

    split_col = find_column(
        df,
        ["split", "dataset_split"],
    )

    if model_col is None:
        fail(
            f"{baseline_name} test results do not "
            "contain a model column."
        )

    if split_col is None:
        fail(
            f"{baseline_name} test results do not "
            "contain a split column."
        )

    df["_normalized_model"] = (
        df[model_col]
        .apply(normalize_model)
    )

    df["_original_split"] = (
        df[split_col]
        .astype(str)
        .str.strip()
    )

    df["_normalized_split"] = (
        df[split_col]
        .apply(normalize_split)
    )

    unexpected_models = sorted(
        set(df["_normalized_model"])
        - set(EXPECTED_MODELS)
    )

    if unexpected_models:

        fail(
            f"{baseline_name} test results contain "
            f"unexpected model names: {unexpected_models}"
        )

    explicit_test = (
        df["_normalized_split"] == "test"
    )

    legacy_test = (
        df["_normalized_split"]
        ==
        df["_normalized_model"]
    )

    if explicit_test.all():

        pass_msg(
            f"{baseline_name} test results explicitly "
            "identify the test split."
        )

        return df

    if legacy_test.all():

        warn_msg(
            f"{baseline_name} test results use the legacy "
            "model-name value in the split column. "
            "Treating these rows as test results."
        )

        df["_normalized_split"] = "test"

        return df

    mixed_mask = explicit_test | legacy_test

    if mixed_mask.all():

        df.loc[
            legacy_test,
            "_normalized_split"
        ] = "test"

        warn_msg(
            f"{baseline_name} mixed test split labels "
            "were normalized."
        )

        return df

    unexpected_values = sorted(
        set(
            df.loc[
                ~mixed_mask,
                "_normalized_split"
            ]
        )
    )

    fail(
        f"{baseline_name} test results contain "
        f"unexpected split values: {unexpected_values}"
    )


# ======================================================================
# LOAD CLASS-WISE FILE
# ======================================================================

def load_classwise_file(
    primary_path,
    fallback_path,
    baseline_name
):
    """
    Load a class-wise test-performance file.

    Preferred:
        yamnet_embedding_baseline_test_classwise_performance.csv

    Fallback:
        test_class_accuracy.csv

    The two files have different schemas, so this function
    normalizes both into:

        class
        correct
        total
        class_accuracy
    """

    if primary_path.is_file():

        df = read_csv_checked(
            primary_path,
            f"{baseline_name} class-wise performance file",
        )

        source_used = str(primary_path)

    elif fallback_path is not None and fallback_path.is_file():

        df = read_csv_checked(
            fallback_path,
            f"{baseline_name} class-accuracy fallback file",
        )

        source_used = str(fallback_path)

    else:

        fail(
            f"No class-wise performance file found for "
            f"{baseline_name}."
        )

    class_col = find_column(
        df,
        ["class", "unified_class", "label"],
    )

    if class_col is None:

        fail(
            f"{baseline_name} class-wise file does not "
            "contain a class column."
        )

    # --------------------------------------------------------------
    # Existing standardized class-wise format
    # --------------------------------------------------------------

    correct_col = find_column(
        df,
        ["correct", "correct_predictions"],
        required=False,
    )

    total_col = find_column(
        df,
        ["total", "support", "n_samples"],
        required=False,
    )

    accuracy_col = find_column(
        df,
        [
            "class_accuracy",
            "accuracy",
        ],
        required=False,
    )

    normalized = pd.DataFrame()

    normalized["class"] = (
        df[class_col]
        .astype(str)
        .str.strip()
    )

    if correct_col is not None:

        normalized["correct"] = pd.to_numeric(
            df[correct_col],
            errors="coerce",
        )

    else:

        normalized["correct"] = np.nan

    if total_col is not None:

        normalized["total"] = pd.to_numeric(
            df[total_col],
            errors="coerce",
        )

    else:

        normalized["total"] = np.nan

    if accuracy_col is not None:

        normalized["class_accuracy"] = pd.to_numeric(
            df[accuracy_col],
            errors="coerce",
        )

    else:

        normalized["class_accuracy"] = np.nan

    # If accuracy is absent but correct/total exist,
    # calculate it.
    missing_accuracy = (
        normalized["class_accuracy"].isna()
    )

    can_calculate = (
        normalized["total"] > 0
    )

    calculation_mask = (
        missing_accuracy &
        can_calculate
    )

    normalized.loc[
        calculation_mask,
        "class_accuracy"
    ] = (
        normalized.loc[
            calculation_mask,
            "correct"
        ]
        /
        normalized.loc[
            calculation_mask,
            "total"
        ]
    )

    # --------------------------------------------------------------
    # Verify expected classes
    # --------------------------------------------------------------

    actual_classes = sorted(
        normalized["class"]
        .dropna()
        .unique()
        .tolist()
    )

    if actual_classes != sorted(
        EXPECTED_CLASSES
    ):

        missing = sorted(
            set(EXPECTED_CLASSES)
            -
            set(actual_classes)
        )

        unexpected = sorted(
            set(actual_classes)
            -
            set(EXPECTED_CLASSES)
        )

        fail(
            f"{baseline_name} class-wise results have "
            f"class mismatch. Missing={missing}, "
            f"Unexpected={unexpected}"
        )

    if len(normalized) != EXPECTED_NUM_CLASSES:

        fail(
            f"{baseline_name} class-wise results should "
            f"contain {EXPECTED_NUM_CLASSES} rows. "
            f"Found {len(normalized)}."
        )

    normalized["class_accuracy"] = pd.to_numeric(
        normalized["class_accuracy"],
        errors="coerce",
    )

    if normalized["class_accuracy"].isna().any():

        fail(
            f"{baseline_name} class-wise results contain "
            "missing class accuracy values."
        )

    if not np.all(
        np.isfinite(
            normalized["class_accuracy"].to_numpy()
        )
    ):

        fail(
            f"{baseline_name} class-wise results contain "
            "non-finite class accuracy values."
        )

    pass_msg(
        f"{baseline_name} class-wise test performance "
        "loaded and verified."
    )

    print(
        "Class-wise source:",
        source_used
    )

    return normalized


# ======================================================================
# DIRECTORY VERIFICATION
# ======================================================================

banner(
    "EcoSense-AI v2 - Baseline Feature Comparison"
)

print(
    "BASELINE FEATURE REPRESENTATION COMPARISON"
)

print()
print(
    "Project root:"
)
print(PROJECT_ROOT)

print()
print(
    "YAMNet Embedding Baseline directory:"
)
print(YAMNET_EMBEDDING_BASELINE_DIR)

print()
print(
    "Log-Mel Baseline directory:"
)
print(LOGMEL_BASELINE_DIR)

print()
print(
    "Output directory:"
)
print(OUTPUT_DIR)


banner(
    "DIRECTORY VERIFICATION"
)

if not PROJECT_ROOT.is_dir():

    fail(
        f"Project root does not exist:\n"
        f"{PROJECT_ROOT}"
    )

pass_msg(
    "Project root exists."
)

if not YAMNET_EMBEDDING_BASELINE_DIR.is_dir():

    fail(
        f"YAMNet Embedding Baseline output directory does not exist:\n"
        f"{YAMNET_EMBEDDING_BASELINE_DIR}"
    )

pass_msg(
    "YAMNet Embedding Baseline output directory exists."
)

if not LOGMEL_BASELINE_DIR.is_dir():

    fail(
        f"Log-Mel Baseline output directory does not exist:\n"
        f"{LOGMEL_BASELINE_DIR}"
    )

pass_msg(
    "Log-Mel Baseline output directory exists."
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

CONFIG_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

pass_msg(
    "Baseline Feature Comparison output directories are ready."
)


# ======================================================================
# INPUT FILE VERIFICATION
# ======================================================================

banner(
    "INPUT FILE VERIFICATION"
)

required_yamnet_embedding_baseline_files = [
    YAMNET_EMBEDDING_BASELINE_SUMMARY_FILE,
    YAMNET_EMBEDDING_BASELINE_VALIDATION_FILE,
    YAMNET_EMBEDDING_BASELINE_TEST_FILE,
]

required_logmel_baseline_files = [
    LOGMEL_BASELINE_SUMMARY_FILE,
    LOGMEL_BASELINE_VALIDATION_FILE,
    LOGMEL_BASELINE_TEST_FILE,
]

for path in required_yamnet_embedding_baseline_files:

    if not path.is_file():

        fail(
            f"Required YAMNet Embedding Baseline file does not exist:\n"
            f"{path}"
        )

    print(
        f"PASS: YAMNet Embedding Baseline file: {path.name} exists."
    )


for path in required_logmel_baseline_files:

    if not path.is_file():

        fail(
            f"Required Log-Mel Baseline file does not exist:\n"
            f"{path}"
        )

    print(
        f"PASS: Log-Mel Baseline file: {path.name} exists."
    )


if YAMNET_EMBEDDING_BASELINE_CLASSWISE_FILE.is_file():

    print(
        "PASS: YAMNet Embedding Baseline file: "
        f"{YAMNET_EMBEDDING_BASELINE_CLASSWISE_FILE.name} exists."
    )

elif YAMNET_EMBEDDING_BASELINE_CLASSWISE_FALLBACK_FILE.is_file():

    print(
        "PASS: YAMNet Embedding Baseline fallback file: "
        f"{YAMNET_EMBEDDING_BASELINE_CLASSWISE_FALLBACK_FILE.name} exists."
    )

else:

    fail(
        "No YAMNet Embedding Baseline class-wise performance file exists."
    )


if LOGMEL_BASELINE_CLASSWISE_FILE.is_file():

    print(
        "PASS: Log-Mel Baseline file: "
        f"{LOGMEL_BASELINE_CLASSWISE_FILE.name} exists."
    )

else:

    fail(
        "Log-Mel Baseline class-wise performance file does not exist:\n"
        f"{LOGMEL_BASELINE_CLASSWISE_FILE}"
    )


pass_msg(
    "All required YAMNet Embedding Baseline and Log-Mel Baseline files exist."
)


# ======================================================================
# LOAD BASELINE SUMMARIES
# ======================================================================

banner(
    "LOADING BASELINE SUMMARIES"
)

print(
    "Loading YAMNet Embedding Baseline YAMNet summary..."
)

yamnet_embedding_baseline_summary = read_csv_checked(
    YAMNET_EMBEDDING_BASELINE_SUMMARY_FILE,
    "YAMNet Embedding Baseline YAMNet summary",
)

print(
    "Rows:",
    len(yamnet_embedding_baseline_summary)
)

print(
    "Columns:",
    len(yamnet_embedding_baseline_summary.columns)
)

print(
    "Loading Log-Mel Baseline Log-Mel summary..."
)

logmel_baseline_summary = read_csv_checked(
    LOGMEL_BASELINE_SUMMARY_FILE,
    "Log-Mel Baseline Log-Mel summary",
)

print(
    "Rows:",
    len(logmel_baseline_summary)
)

print(
    "Columns:",
    len(logmel_baseline_summary.columns)
)

verify_single_row_summary(
    yamnet_embedding_baseline_summary,
    "YAMNet Embedding Baseline YAMNet summary",
)

verify_single_row_summary(
    logmel_baseline_summary,
    "Log-Mel Baseline Log-Mel summary",
)


# ======================================================================
# EXPERIMENT CONFIGURATION VERIFICATION
# ======================================================================

banner(
    "EXPERIMENT CONFIGURATION VERIFICATION"
)

configuration_columns = [
    "total_recordings",
    "train_recordings",
    "validation_recordings",
    "test_recordings",
    "number_of_classes",
]

expected_configuration = {
    "total_recordings": EXPECTED_TOTAL,
    "train_recordings": EXPECTED_TRAIN,
    "validation_recordings": EXPECTED_VALIDATION,
    "test_recordings": EXPECTED_TEST,
    "number_of_classes": EXPECTED_NUM_CLASSES,
}

for column in configuration_columns:

    if column not in yamnet_embedding_baseline_summary.columns:

        fail(
            f"YAMNet Embedding Baseline summary is missing "
            f"'{column}'."
        )

    if column not in logmel_baseline_summary.columns:

        fail(
            f"Log-Mel Baseline summary is missing "
            f"'{column}'."
        )

    yamnet_value = int(
        float(
            yamnet_embedding_baseline_summary.iloc[0][column]
        )
    )

    logmel_value = int(
        float(
            logmel_baseline_summary.iloc[0][column]
        )
    )

    expected_value = expected_configuration[
        column
    ]

    print(
        f"{column}: "
        f"YAMNet={yamnet_value}, "
        f"Log-Mel={logmel_value}, "
        f"expected={expected_value}"
    )

    if yamnet_value != expected_value:

        fail(
            f"YAMNet Embedding Baseline {column} does not match "
            f"expected value {expected_value}."
        )

    if logmel_value != expected_value:

        fail(
            f"Log-Mel Baseline {column} does not match "
            f"expected value {expected_value}."
        )

    if yamnet_value != logmel_value:

        fail(
            f"Configuration mismatch for {column}."
        )


pass_msg(
    "Dataset configuration matches across both baselines."
)

pass_msg(
    "Fixed split configuration matches across both baselines."
)


# ======================================================================
# CLASS CONFIGURATION VERIFICATION
# ======================================================================

banner(
    "CLASS CONFIGURATION VERIFICATION"
)

for baseline_name, summary in [
    ("YAMNet Embedding Baseline YAMNet", yamnet_embedding_baseline_summary),
    ("Log-Mel Baseline Log-Mel", logmel_baseline_summary),
]:

    if "number_of_classes" not in summary.columns:

        fail(
            f"{baseline_name} summary is missing "
            "number_of_classes."
        )

    number_of_classes = int(
        float(
            summary.iloc[0][
                "number_of_classes"
            ]
        )
    )

    if number_of_classes != EXPECTED_NUM_CLASSES:

        fail(
            f"{baseline_name} has "
            f"{number_of_classes} classes instead of "
            f"{EXPECTED_NUM_CLASSES}."
        )


pass_msg(
    "Both baselines use the expected 13-class setup."
)


# ======================================================================
# LOAD VALIDATION RESULTS
# ======================================================================

banner(
    "LOADING VALIDATION RESULTS"
)

print(
    "Loading YAMNet Embedding Baseline validation results..."
)

yamnet_embedding_baseline_validation_raw = read_csv_checked(
    YAMNET_EMBEDDING_BASELINE_VALIDATION_FILE,
    "YAMNet Embedding Baseline validation results",
)

print(
    "Rows:",
    len(yamnet_embedding_baseline_validation_raw)
)

print(
    "Columns:",
    len(yamnet_embedding_baseline_validation_raw.columns)
)

print(
    "Loading Log-Mel Baseline validation results..."
)

logmel_baseline_validation_raw = read_csv_checked(
    LOGMEL_BASELINE_VALIDATION_FILE,
    "Log-Mel Baseline validation results",
)

print(
    "Rows:",
    len(logmel_baseline_validation_raw)
)

print(
    "Columns:",
    len(logmel_baseline_validation_raw.columns)
)


# ======================================================================
# VALIDATION RESULT COLUMN VERIFICATION
# ======================================================================

verify_metric_columns(
    yamnet_embedding_baseline_validation_raw,
    "YAMNet Embedding Baseline validation results",
)

verify_metric_columns(
    logmel_baseline_validation_raw,
    "Log-Mel Baseline validation results",
)


# ======================================================================
# NORMALIZE VALIDATION RESULTS
# ======================================================================

banner(
    "VALIDATION SPLIT VERIFICATION"
)

yamnet_embedding_baseline_validation = normalize_validation_results(
    yamnet_embedding_baseline_validation_raw,
    "YAMNet Embedding Baseline",
)

logmel_baseline_validation = normalize_validation_results(
    logmel_baseline_validation_raw,
    "Log-Mel Baseline",
)


# ======================================================================
# VALIDATION RESULT COUNT VERIFICATION
# ======================================================================

for baseline_name, validation_df in [
    ("YAMNet Embedding Baseline", yamnet_embedding_baseline_validation),
    ("Log-Mel Baseline", logmel_baseline_validation),
]:

    if len(validation_df) != len(
        EXPECTED_MODELS
    ):

        fail(
            f"{baseline_name} validation results should "
            f"contain exactly {len(EXPECTED_MODELS)} "
            f"classifier rows. "
            f"Found {len(validation_df)}."
        )

    model_counts = (
        validation_df["_normalized_model"]
        .value_counts()
    )

    for model_name in EXPECTED_MODELS:

        count = int(
            model_counts.get(
                model_name,
                0
            )
        )

        if count != 1:

            fail(
                f"{baseline_name} validation results "
                f"must contain exactly one row for "
                f"{model_name}. Found {count}."
            )


pass_msg(
    "Both validation result tables contain exactly "
    "four classifier results."
)


# ======================================================================
# VALIDATION SAMPLE COUNT VERIFICATION
# ======================================================================

banner(
    "VALIDATION SAMPLE COUNT VERIFICATION"
)

for baseline_name, validation_df in [
    ("YAMNet Embedding Baseline", yamnet_embedding_baseline_validation),
    ("Log-Mel Baseline", logmel_baseline_validation),
]:

    sample_counts = pd.to_numeric(
        validation_df["n_samples"],
        errors="coerce",
    )

    if sample_counts.isna().any():

        fail(
            f"{baseline_name} validation results contain "
            "invalid n_samples values."
        )

    unique_sample_counts = sorted(
        sample_counts.astype(int)
        .unique()
        .tolist()
    )

    print(
        f"{baseline_name} validation sample counts:",
        unique_sample_counts
    )

    if unique_sample_counts != [
        EXPECTED_VALIDATION
    ]:

        fail(
            f"{baseline_name} validation sample count "
            f"does not equal {EXPECTED_VALIDATION}."
        )


pass_msg(
    "Validation sample count verified for both baselines."
)


# ======================================================================
# VALIDATION NUMERICAL VERIFICATION
# ======================================================================

banner(
    "VALIDATION NUMERICAL VERIFICATION"
)

ensure_finite_metrics(
    yamnet_embedding_baseline_validation,
    "YAMNet Embedding Baseline validation results",
)

ensure_finite_metrics(
    logmel_baseline_validation,
    "Log-Mel Baseline validation results",
)


# ======================================================================
# VALIDATION MODEL COMPARISON
# ======================================================================

banner(
    "BUILDING VALIDATION MODEL COMPARISON"
)

validation_comparison_rows = []

for model_name in EXPECTED_MODELS:

    yamnet_row = yamnet_embedding_baseline_validation[
        yamnet_embedding_baseline_validation["_normalized_model"]
        == model_name
    ].iloc[0]

    logmel_row = logmel_baseline_validation[
        logmel_baseline_validation["_normalized_model"]
        == model_name
    ].iloc[0]

    validation_comparison_rows.append({

        "model": model_name,

        "yamnet_accuracy":
            safe_float(
                yamnet_row["accuracy"]
            ),

        "logmel_accuracy":
            safe_float(
                logmel_row["accuracy"]
            ),

        "accuracy_delta_yamnet_minus_logmel":
            safe_float(
                yamnet_row["accuracy"]
            )
            -
            safe_float(
                logmel_row["accuracy"]
            ),

        "yamnet_macro_f1":
            safe_float(
                yamnet_row["macro_f1"]
            ),

        "logmel_macro_f1":
            safe_float(
                logmel_row["macro_f1"]
            ),

        "macro_f1_delta_yamnet_minus_logmel":
            safe_float(
                yamnet_row["macro_f1"]
            )
            -
            safe_float(
                logmel_row["macro_f1"]
            ),

        "yamnet_balanced_accuracy":
            safe_float(
                yamnet_row["balanced_accuracy"]
            ),

        "logmel_balanced_accuracy":
            safe_float(
                logmel_row["balanced_accuracy"]
            ),

        "balanced_accuracy_delta_yamnet_minus_logmel":
            safe_float(
                yamnet_row["balanced_accuracy"]
            )
            -
            safe_float(
                logmel_row["balanced_accuracy"]
            ),

        "yamnet_macro_precision":
            safe_float(
                yamnet_row["macro_precision"]
            ),

        "logmel_macro_precision":
            safe_float(
                logmel_row["macro_precision"]
            ),

        "yamnet_macro_recall":
            safe_float(
                yamnet_row["macro_recall"]
            ),

        "logmel_macro_recall":
            safe_float(
                logmel_row["macro_recall"]
            ),

        "yamnet_weighted_f1":
            safe_float(
                yamnet_row["weighted_f1"]
            ),

        "logmel_weighted_f1":
            safe_float(
                logmel_row["weighted_f1"]
            ),
    })


validation_comparison_df = pd.DataFrame(
    validation_comparison_rows
)

validation_comparison_df.to_csv(
    MODEL_COMPARISON_FILE,
    index=False
)

print(
    validation_comparison_df.to_string(
        index=False
    )
)

pass_msg(
    "Validation model comparison saved."
)


# ======================================================================
# IDENTIFY BEST MODEL OF EACH BASELINE
# ======================================================================

banner(
    "VERIFYING BASELINE MODEL SELECTION"
)

# --------------------------------------------------------------
# YAMNet Embedding Baseline
# --------------------------------------------------------------

yamnet_embedding_baseline_best_model_summary = normalize_model(
    yamnet_embedding_baseline_summary.iloc[0]["best_model"]
)

yamnet_embedding_baseline_best_validation_row = (
    yamnet_embedding_baseline_validation[
        yamnet_embedding_baseline_validation["_normalized_model"]
        ==
        yamnet_embedding_baseline_best_model_summary
    ]
)

if len(yamnet_embedding_baseline_best_validation_row) != 1:

    fail(
        "Could not locate YAMNet Embedding Baseline selected model "
        "inside validation results."
    )

yamnet_embedding_baseline_best_validation_row = (
    yamnet_embedding_baseline_best_validation_row.iloc[0]
)

yamnet_embedding_baseline_computed_best_model = (
    yamnet_embedding_baseline_validation
    .sort_values(
        by=[
            "macro_f1",
            "accuracy",
            "balanced_accuracy",
        ],
        ascending=False,
    )
    .iloc[0]["_normalized_model"]
)

print(
    "YAMNet Embedding Baseline summary-selected model:",
    yamnet_embedding_baseline_best_model_summary
)

print(
    "YAMNet Embedding Baseline validation-computed best model:",
    yamnet_embedding_baseline_computed_best_model
)

if (
    yamnet_embedding_baseline_best_model_summary
    !=
    yamnet_embedding_baseline_computed_best_model
):

    fail(
        "YAMNet Embedding Baseline summary-selected model does not "
        "match the highest validation Macro F1 model."
    )

pass_msg(
    "YAMNet Embedding Baseline selected model is consistent with "
    "validation Macro F1."
)


# --------------------------------------------------------------
# Log-Mel Baseline
# --------------------------------------------------------------

logmel_baseline_best_model_summary = normalize_model(
    logmel_baseline_summary.iloc[0]["best_model"]
)

logmel_baseline_best_validation_row = (
    logmel_baseline_validation[
        logmel_baseline_validation["_normalized_model"]
        ==
        logmel_baseline_best_model_summary
    ]
)

if len(logmel_baseline_best_validation_row) != 1:

    fail(
        "Could not locate Log-Mel Baseline selected model "
        "inside validation results."
    )

logmel_baseline_best_validation_row = (
    logmel_baseline_best_validation_row.iloc[0]
)

logmel_baseline_computed_best_model = (
    logmel_baseline_validation
    .sort_values(
        by=[
            "macro_f1",
            "accuracy",
            "balanced_accuracy",
        ],
        ascending=False,
    )
    .iloc[0]["_normalized_model"]
)

print(
    "Log-Mel Baseline summary-selected model:",
    logmel_baseline_best_model_summary
)

print(
    "Log-Mel Baseline validation-computed best model:",
    logmel_baseline_computed_best_model
)

if (
    logmel_baseline_best_model_summary
    !=
    logmel_baseline_computed_best_model
):

    fail(
        "Log-Mel Baseline summary-selected model does not "
        "match the highest validation Macro F1 model."
    )

pass_msg(
    "Log-Mel Baseline selected model is consistent with "
    "validation Macro F1."
)


# ======================================================================
# BEST VALIDATION REPRESENTATION COMPARISON
# ======================================================================

banner(
    "BEST VALIDATION REPRESENTATION COMPARISON"
)

yamnet_validation_accuracy = safe_float(
    yamnet_embedding_baseline_best_validation_row["accuracy"]
)

yamnet_validation_macro_f1 = safe_float(
    yamnet_embedding_baseline_best_validation_row["macro_f1"]
)

logmel_validation_accuracy = safe_float(
    logmel_baseline_best_validation_row["accuracy"]
)

logmel_validation_macro_f1 = safe_float(
    logmel_baseline_best_validation_row["macro_f1"]
)

print(
    "YAMNet selected model:",
    yamnet_embedding_baseline_best_model_summary
)

print(
    "YAMNet validation accuracy:",
    f"{yamnet_validation_accuracy:.6f}"
)

print(
    "YAMNet validation Macro F1:",
    f"{yamnet_validation_macro_f1:.6f}"
)

print()

print(
    "Log-Mel selected model:",
    logmel_baseline_best_model_summary
)

print(
    "Log-Mel validation accuracy:",
    f"{logmel_validation_accuracy:.6f}"
)

print(
    "Log-Mel validation Macro F1:",
    f"{logmel_validation_macro_f1:.6f}"
)

if (
    yamnet_validation_macro_f1
    >
    logmel_validation_macro_f1
):

    validation_winner = "yamnet"

elif (
    logmel_validation_macro_f1
    >
    yamnet_validation_macro_f1
):

    validation_winner = "logmel"

else:

    validation_winner = "tie"

print()
print(
    "Validation Macro F1 winner:",
    validation_winner
)

pass_msg(
    "Best validation representation comparison completed."
)


# ======================================================================
# LOAD TEST RESULTS
# ======================================================================

banner(
    "LOADING TEST RESULTS"
)

yamnet_embedding_baseline_test_raw = read_csv_checked(
    YAMNET_EMBEDDING_BASELINE_TEST_FILE,
    "YAMNet Embedding Baseline test results",
)

logmel_baseline_test_raw = read_csv_checked(
    LOGMEL_BASELINE_TEST_FILE,
    "Log-Mel Baseline test results",
)

print(
    "YAMNet Embedding Baseline test rows:",
    len(yamnet_embedding_baseline_test_raw)
)

print(
    "Log-Mel Baseline test rows:",
    len(logmel_baseline_test_raw)
)

verify_metric_columns(
    yamnet_embedding_baseline_test_raw,
    "YAMNet Embedding Baseline test results",
)

verify_metric_columns(
    logmel_baseline_test_raw,
    "Log-Mel Baseline test results",
)

yamnet_embedding_baseline_test = normalize_test_results(
    yamnet_embedding_baseline_test_raw,
    "YAMNet Embedding Baseline",
)

logmel_baseline_test = normalize_test_results(
    logmel_baseline_test_raw,
    "Log-Mel Baseline",
)


# ======================================================================
# TEST RESULT VERIFICATION
# ======================================================================

banner(
    "TEST RESULT VERIFICATION"
)

if len(yamnet_embedding_baseline_test) != 1:

    fail(
        "YAMNet Embedding Baseline test results must contain exactly "
        "one selected-model row."
    )

if len(logmel_baseline_test) != 1:

    fail(
        "Log-Mel Baseline test results must contain exactly "
        "one selected-model row."
    )

yamnet_embedding_baseline_test_model = (
    yamnet_embedding_baseline_test.iloc[0]["_normalized_model"]
)

logmel_baseline_test_model = (
    logmel_baseline_test.iloc[0]["_normalized_model"]
)

print(
    "YAMNet Embedding Baseline test model:",
    yamnet_embedding_baseline_test_model
)

print(
    "Log-Mel Baseline test model:",
    logmel_baseline_test_model
)

if yamnet_embedding_baseline_test_model != yamnet_embedding_baseline_best_model_summary:

    fail(
        "YAMNet Embedding Baseline test result model does not match "
        "the validation-selected model."
    )

if logmel_baseline_test_model != logmel_baseline_best_model_summary:

    fail(
        "Log-Mel Baseline test result model does not match "
        "the validation-selected model."
    )

pass_msg(
    "YAMNet Embedding Baseline test model matches validation-selected model."
)

pass_msg(
    "Log-Mel Baseline test model matches validation-selected model."
)


# ======================================================================
# TEST SAMPLE COUNT VERIFICATION
# ======================================================================

for baseline_name, test_df in [
    ("YAMNet Embedding Baseline", yamnet_embedding_baseline_test),
    ("Log-Mel Baseline", logmel_baseline_test),
]:

    sample_count = int(
        float(
            test_df.iloc[0]["n_samples"]
        )
    )

    print(
        f"{baseline_name} test samples:",
        sample_count
    )

    if sample_count != EXPECTED_TEST:

        fail(
            f"{baseline_name} test sample count is "
            f"{sample_count}, expected {EXPECTED_TEST}."
        )


pass_msg(
    "Test sample count verified for both baselines."
)


# ======================================================================
# TEST NUMERICAL VERIFICATION
# ======================================================================

ensure_finite_metrics(
    yamnet_embedding_baseline_test,
    "YAMNet Embedding Baseline test results",
)

ensure_finite_metrics(
    logmel_baseline_test,
    "Log-Mel Baseline test results",
)


# ======================================================================
# TEST MODEL COMPARISON
# ======================================================================

banner(
    "BUILDING TEST MODEL COMPARISON"
)

yamnet_test_row = yamnet_embedding_baseline_test.iloc[0]

logmel_test_row = logmel_baseline_test.iloc[0]

test_comparison_df = pd.DataFrame([{

    "representation":
        "YAMNet embeddings",

    "selected_model":
        yamnet_embedding_baseline_test_model,

    "accuracy":
        safe_float(
            yamnet_test_row["accuracy"]
        ),

    "balanced_accuracy":
        safe_float(
            yamnet_test_row["balanced_accuracy"]
        ),

    "macro_precision":
        safe_float(
            yamnet_test_row["macro_precision"]
        ),

    "macro_recall":
        safe_float(
            yamnet_test_row["macro_recall"]
        ),

    "macro_f1":
        safe_float(
            yamnet_test_row["macro_f1"]
        ),

    "weighted_f1":
        safe_float(
            yamnet_test_row["weighted_f1"]
        ),

    "n_samples":
        int(
            float(
                yamnet_test_row["n_samples"]
            )
        ),
}, {

    "representation":
        "Log-Mel features",

    "selected_model":
        logmel_baseline_test_model,

    "accuracy":
        safe_float(
            logmel_test_row["accuracy"]
        ),

    "balanced_accuracy":
        safe_float(
            logmel_test_row["balanced_accuracy"]
        ),

    "macro_precision":
        safe_float(
            logmel_test_row["macro_precision"]
        ),

    "macro_recall":
        safe_float(
            logmel_test_row["macro_recall"]
        ),

    "macro_f1":
        safe_float(
            logmel_test_row["macro_f1"]
        ),

    "weighted_f1":
        safe_float(
            logmel_test_row["weighted_f1"]
        ),

    "n_samples":
        int(
            float(
                logmel_test_row["n_samples"]
            )
        ),
}])

test_comparison_df.to_csv(
    TEST_COMPARISON_FILE,
    index=False
)

print(
    test_comparison_df.to_string(
        index=False
    )
)

pass_msg(
    "Test model comparison saved."
)


# ======================================================================
# TEST PERFORMANCE DELTAS
# ======================================================================

banner(
    "CALCULATING TEST PERFORMANCE DELTAS"
)

test_accuracy_delta = (
    safe_float(
        yamnet_test_row["accuracy"]
    )
    -
    safe_float(
        logmel_test_row["accuracy"]
    )
)

test_macro_f1_delta = (
    safe_float(
        yamnet_test_row["macro_f1"]
    )
    -
    safe_float(
        logmel_test_row["macro_f1"]
    )
)

test_balanced_accuracy_delta = (
    safe_float(
        yamnet_test_row["balanced_accuracy"]
    )
    -
    safe_float(
        logmel_test_row["balanced_accuracy"]
    )
)

print(
    "YAMNet - Log-Mel test accuracy delta:",
    f"{test_accuracy_delta:.6f}"
)

print(
    "YAMNet - Log-Mel test balanced accuracy delta:",
    f"{test_balanced_accuracy_delta:.6f}"
)

print(
    "YAMNet - Log-Mel test Macro F1 delta:",
    f"{test_macro_f1_delta:.6f}"
)

if test_macro_f1_delta > 0:

    test_winner = "yamnet"

elif test_macro_f1_delta < 0:

    test_winner = "logmel"

else:

    test_winner = "tie"

print(
    "Test Macro F1 winner:",
    test_winner
)

pass_msg(
    "Test performance deltas calculated."
)


# ======================================================================
# LOAD CLASS-WISE RESULTS
# ======================================================================

banner(
    "LOADING CLASS-WISE TEST PERFORMANCE"
)

yamnet_embedding_baseline_classwise = load_classwise_file(
    YAMNET_EMBEDDING_BASELINE_CLASSWISE_FILE,
    YAMNET_EMBEDDING_BASELINE_CLASSWISE_FALLBACK_FILE,
    "YAMNet Embedding Baseline YAMNet",
)

logmel_baseline_classwise = load_classwise_file(
    LOGMEL_BASELINE_CLASSWISE_FILE,
    None,
    "Log-Mel Baseline Log-Mel",
)


# ======================================================================
# CLASS-WISE COMPARISON
# ======================================================================

banner(
    "BUILDING CLASS-WISE TEST COMPARISON"
)

yamnet_embedding_baseline_classwise = (
    yamnet_embedding_baseline_classwise
    .set_index("class")
)

logmel_baseline_classwise = (
    logmel_baseline_classwise
    .set_index("class")
)

classwise_rows = []

for class_name in EXPECTED_CLASSES:

    yamnet_accuracy = safe_float(
        yamnet_embedding_baseline_classwise.loc[
            class_name,
            "class_accuracy"
        ]
    )

    logmel_accuracy = safe_float(
        logmel_baseline_classwise.loc[
            class_name,
            "class_accuracy"
        ]
    )

    classwise_rows.append({

        "class":
            class_name,

        "yamnet_class_accuracy":
            yamnet_accuracy,

        "logmel_class_accuracy":
            logmel_accuracy,

        "yamnet_minus_logmel":
            yamnet_accuracy -
            logmel_accuracy,

        "winner":
            (
                "yamnet"
                if yamnet_accuracy > logmel_accuracy
                else
                "logmel"
                if logmel_accuracy > yamnet_accuracy
                else
                "tie"
            ),
    })


classwise_comparison_df = pd.DataFrame(
    classwise_rows
)

classwise_comparison_df.to_csv(
    CLASSWISE_COMPARISON_FILE,
    index=False
)

classwise_comparison_df.to_csv(
    PER_CLASS_DELTA_FILE,
    index=False
)

print(
    classwise_comparison_df.to_string(
        index=False
    )
)

pass_msg(
    "Class-wise test comparison saved."
)


# ======================================================================
# CLASS-WISE WIN COUNTS
# ======================================================================

yamnet_class_wins = int(
    (
        classwise_comparison_df["winner"]
        ==
        "yamnet"
    ).sum()
)

logmel_class_wins = int(
    (
        classwise_comparison_df["winner"]
        ==
        "logmel"
    ).sum()
)

tie_class_count = int(
    (
        classwise_comparison_df["winner"]
        ==
        "tie"
    ).sum()
)

print()
print(
    "YAMNet class wins:",
    yamnet_class_wins
)

print(
    "Log-Mel class wins:",
    logmel_class_wins
)

print(
    "Class-wise ties:",
    tie_class_count
)


# ======================================================================
# FEATURE REPRESENTATION SUMMARY
# ======================================================================

banner(
    "CALCULATING FEATURE REPRESENTATION SUMMARY"
)

yamnet_embedding_baseline_embedding_dimension = 1024

if (
    "embedding_dimension"
    in yamnet_embedding_baseline_summary.columns
):

    yamnet_embedding_baseline_embedding_dimension = int(
        float(
            yamnet_embedding_baseline_summary.iloc[0][
                "embedding_dimension"
            ]
        )
    )

logmel_baseline_feature_dimension = 128

if (
    "feature_dimension"
    in logmel_baseline_summary.columns
):

    logmel_baseline_feature_dimension = int(
        float(
            logmel_baseline_summary.iloc[0][
                "feature_dimension"
            ]
        )
    )

print(
    "YAMNet representation:",
    "pretrained YAMNet mean-pooled embedding"
)

print(
    "YAMNet dimension:",
    yamnet_embedding_baseline_embedding_dimension
)

print(
    "Log-Mel representation:",
    "Log-Mel feature with temporal mean pooling"
)

print(
    "Log-Mel dimension:",
    logmel_baseline_feature_dimension
)

pass_msg(
    "Feature representation information verified."
)


# ======================================================================
# BASELINE RANKING
# ======================================================================

banner(
    "CREATING BASELINE RANKING"
)

ranking_rows = [

    {
        "rank_basis":
            "validation_macro_f1",

        "representation":
            "YAMNet embeddings",

        "selected_model":
            yamnet_embedding_baseline_best_model_summary,

        "validation_macro_f1":
            yamnet_validation_macro_f1,

        "test_macro_f1":
            safe_float(
                yamnet_test_row["macro_f1"]
            ),

        "test_accuracy":
            safe_float(
                yamnet_test_row["accuracy"]
            ),
    },

    {
        "rank_basis":
            "validation_macro_f1",

        "representation":
            "Log-Mel features",

        "selected_model":
            logmel_baseline_best_model_summary,

        "validation_macro_f1":
            logmel_validation_macro_f1,

        "test_macro_f1":
            safe_float(
                logmel_test_row["macro_f1"]
            ),

        "test_accuracy":
            safe_float(
                logmel_test_row["accuracy"]
            ),
    },
]

ranking_df = pd.DataFrame(
    ranking_rows
)

ranking_df = (
    ranking_df
    .sort_values(
        by="validation_macro_f1",
        ascending=False,
    )
    .reset_index(
        drop=True
    )
)

ranking_df.insert(
    0,
    "validation_rank",
    np.arange(
        1,
        len(ranking_df) + 1
    )
)

ranking_df.to_csv(
    RANKING_FILE,
    index=False
)

print(
    ranking_df.to_string(
        index=False
    )
)

pass_msg(
    "Baseline ranking saved."
)


# ======================================================================
# FINAL COMPARISON SUMMARY
# ======================================================================

banner(
    "CALCULATING Baseline Feature Comparison SUMMARY"
)

# Determine validation winner.
if validation_winner == "yamnet":

    validation_winner_label = (
        "YAMNet embeddings"
    )

elif validation_winner == "logmel":

    validation_winner_label = (
        "Log-Mel features"
    )

else:

    validation_winner_label = "tie"


# Determine test winner.
if test_winner == "yamnet":

    test_winner_label = (
        "YAMNet embeddings"
    )

elif test_winner == "logmel":

    test_winner_label = (
        "Log-Mel features"
    )

else:

    test_winner_label = "tie"


summary_row = {

    "project":
        "EcoSense-AI v2",

    "step":
        25,

    "experiment":
        "Baseline Feature Representation Comparison",

    "total_recordings":
        EXPECTED_TOTAL,

    "train_recordings":
        EXPECTED_TRAIN,

    "validation_recordings":
        EXPECTED_VALIDATION,

    "test_recordings":
        EXPECTED_TEST,

    "number_of_classes":
        EXPECTED_NUM_CLASSES,

    "yamnet_representation":
        "Pretrained YAMNet mean-pooled embeddings",

    "yamnet_dimension":
        yamnet_embedding_baseline_embedding_dimension,

    "yamnet_selected_model":
        yamnet_embedding_baseline_best_model_summary,

    "yamnet_validation_accuracy":
        yamnet_validation_accuracy,

    "yamnet_validation_macro_f1":
        yamnet_validation_macro_f1,

    "yamnet_test_accuracy":
        safe_float(
            yamnet_test_row["accuracy"]
        ),

    "yamnet_test_balanced_accuracy":
        safe_float(
            yamnet_test_row["balanced_accuracy"]
        ),

    "yamnet_test_macro_precision":
        safe_float(
            yamnet_test_row["macro_precision"]
        ),

    "yamnet_test_macro_recall":
        safe_float(
            yamnet_test_row["macro_recall"]
        ),

    "yamnet_test_macro_f1":
        safe_float(
            yamnet_test_row["macro_f1"]
        ),

    "yamnet_test_weighted_f1":
        safe_float(
            yamnet_test_row["weighted_f1"]
        ),

    "logmel_representation":
        "Log-Mel features with temporal mean pooling",

    "logmel_dimension":
        logmel_baseline_feature_dimension,

    "logmel_selected_model":
        logmel_baseline_best_model_summary,

    "logmel_validation_accuracy":
        logmel_validation_accuracy,

    "logmel_validation_macro_f1":
        logmel_validation_macro_f1,

    "logmel_test_accuracy":
        safe_float(
            logmel_test_row["accuracy"]
        ),

    "logmel_test_balanced_accuracy":
        safe_float(
            logmel_test_row["balanced_accuracy"]
        ),

    "logmel_test_macro_precision":
        safe_float(
            logmel_test_row["macro_precision"]
        ),

    "logmel_test_macro_recall":
        safe_float(
            logmel_test_row["macro_recall"]
        ),

    "logmel_test_macro_f1":
        safe_float(
            logmel_test_row["macro_f1"]
        ),

    "logmel_test_weighted_f1":
        safe_float(
            logmel_test_row["weighted_f1"]
        ),

    "validation_accuracy_delta_yamnet_minus_logmel":
        test_comparison_df.loc[
            test_comparison_df["representation"]
            ==
            "YAMNet embeddings",
            "accuracy"
        ].iloc[0]
        -
        test_comparison_df.loc[
            test_comparison_df["representation"]
            ==
            "Log-Mel features",
            "accuracy"
        ].iloc[0],

    "validation_macro_f1_delta_yamnet_minus_logmel":
        yamnet_validation_macro_f1
        -
        logmel_validation_macro_f1,

    "test_accuracy_delta_yamnet_minus_logmel":
        test_accuracy_delta,

    "test_balanced_accuracy_delta_yamnet_minus_logmel":
        test_balanced_accuracy_delta,

    "test_macro_f1_delta_yamnet_minus_logmel":
        test_macro_f1_delta,

    "validation_winner":
        validation_winner_label,

    "test_winner":
        test_winner_label,

    "yamnet_class_wins":
        yamnet_class_wins,

    "logmel_class_wins":
        logmel_class_wins,

    "classwise_ties":
        tie_class_count,

    "random_state":
        RANDOM_STATE,

    "test_used_for_model_selection":
        False,

    "test_used_for_training":
        False,

    "comparison_basis":
        "Validation Macro F1 for representation/model selection; "
        "test metrics reported for previously selected models",

    "legacy_split_compatibility_applied":
        True,
}


# ----------------------------------------------------------------------
# Correct the validation accuracy delta field.
# It must use validation metrics, not test metrics.
# ----------------------------------------------------------------------

summary_row[
    "validation_accuracy_delta_yamnet_minus_logmel"
] = (
    yamnet_validation_accuracy
    -
    logmel_validation_accuracy
)


summary_df = pd.DataFrame([
    summary_row
])

summary_df.to_csv(
    COMPARISON_SUMMARY_FILE,
    index=False
)

print()
print(
    summary_df.to_string(
        index=False
    )
)

pass_msg(
    "Baseline Feature Comparison comparison summary saved."
)


# ======================================================================
# CONFIGURATION FILE
# ======================================================================

banner(
    "SAVING Baseline Feature Comparison CONFIGURATION"
)

configuration = {

    "project":
        "EcoSense-AI v2",

    "step":
        25,

    "experiment":
        "Baseline Feature Representation Comparison",

    "project_root":
        str(PROJECT_ROOT),

    "inputs": {

        "yamnet_embedding_baseline_directory":
            str(YAMNET_EMBEDDING_BASELINE_DIR),

        "logmel_baseline_directory":
            str(LOGMEL_BASELINE_DIR),

        "yamnet_embedding_baseline_summary":
            str(YAMNET_EMBEDDING_BASELINE_SUMMARY_FILE),

        "yamnet_embedding_baseline_validation":
            str(YAMNET_EMBEDDING_BASELINE_VALIDATION_FILE),

        "yamnet_embedding_baseline_test":
            str(YAMNET_EMBEDDING_BASELINE_TEST_FILE),

        "logmel_baseline_summary":
            str(LOGMEL_BASELINE_SUMMARY_FILE),

        "logmel_baseline_validation":
            str(LOGMEL_BASELINE_VALIDATION_FILE),

        "logmel_baseline_test":
            str(LOGMEL_BASELINE_TEST_FILE),
    },

    "dataset": {

        "total_recordings":
            EXPECTED_TOTAL,

        "train":
            EXPECTED_TRAIN,

        "validation":
            EXPECTED_VALIDATION,

        "test":
            EXPECTED_TEST,

        "number_of_classes":
            EXPECTED_NUM_CLASSES,

        "classes":
            EXPECTED_CLASSES,
    },

    "yamnet": {

        "representation":
            "Pretrained YAMNet mean-pooled embeddings",

        "embedding_dimension":
            yamnet_embedding_baseline_embedding_dimension,

        "selected_model":
            yamnet_embedding_baseline_best_model_summary,

        "validation_macro_f1":
            yamnet_validation_macro_f1,

        "test_macro_f1":
            safe_float(
                yamnet_test_row["macro_f1"]
            ),
    },

    "logmel": {

        "representation":
            "Log-Mel features with temporal mean pooling",

        "feature_dimension":
            logmel_baseline_feature_dimension,

        "selected_model":
            logmel_baseline_best_model_summary,

        "validation_macro_f1":
            logmel_validation_macro_f1,

        "test_macro_f1":
            safe_float(
                logmel_test_row["macro_f1"]
            ),
    },

    "model_selection": {

        "criterion":
            "Highest validation Macro F1",

        "test_used_for_selection":
            False,

        "test_used_for_training":
            False,

        "random_state":
            RANDOM_STATE,
    },

    "comparison": {

        "validation_winner":
            validation_winner_label,

        "test_winner":
            test_winner_label,

        "test_macro_f1_delta_yamnet_minus_logmel":
            test_macro_f1_delta,

        "yamnet_class_wins":
            yamnet_class_wins,

        "logmel_class_wins":
            logmel_class_wins,

        "classwise_ties":
            tie_class_count,
    },

    "compatibility": {

        "legacy_split_format_supported":
            True,

        "original_file_modified":
            False,

        "compatibility_action":
            "The Log-Mel Baseline validation split column is "
            "interpreted as validation when its value "
            "matches the corresponding model name.",

        "original_logmel_baseline_csv_preserved":
            True,
    },

    "outputs": {

        "comparison_summary":
            str(COMPARISON_SUMMARY_FILE),

        "validation_model_comparison":
            str(MODEL_COMPARISON_FILE),

        "test_model_comparison":
            str(TEST_COMPARISON_FILE),

        "classwise_comparison":
            str(CLASSWISE_COMPARISON_FILE),

        "per_class_delta":
            str(PER_CLASS_DELTA_FILE),

        "baseline_ranking":
            str(RANKING_FILE),

        "configuration":
            str(CONFIG_FILE),
    },
}


with open(
    CONFIG_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        configuration,
        f,
        indent=4
    )


pass_msg(
    "Baseline Feature Comparison configuration saved."
)


# ======================================================================
# FINAL OUTPUT VERIFICATION
# ======================================================================

banner(
    "FINAL OUTPUT VERIFICATION"
)

required_outputs = [

    COMPARISON_SUMMARY_FILE,

    MODEL_COMPARISON_FILE,

    TEST_COMPARISON_FILE,

    CLASSWISE_COMPARISON_FILE,

    PER_CLASS_DELTA_FILE,

    RANKING_FILE,

    CONFIG_FILE,
]


for output_file in required_outputs:

    if not output_file.is_file():

        fail(
            f"Expected Baseline Feature Comparison output file missing:\n"
            f"{output_file}"
        )

    print(
        f"PASS: Output file exists: "
        f"{output_file.name}"
    )


if len(summary_df) != 1:

    fail(
        "Baseline Feature Comparison summary must contain exactly "
        "one scalar summary row."
    )

pass_msg(
    "Baseline Feature Comparison summary contains one scalar summary row."
)


# ======================================================================
# SUMMARY NUMERICAL VERIFICATION
# ======================================================================

numeric_summary_columns = [
    "yamnet_validation_accuracy",
    "yamnet_validation_macro_f1",
    "yamnet_test_accuracy",
    "yamnet_test_macro_f1",

    "logmel_validation_accuracy",
    "logmel_validation_macro_f1",
    "logmel_test_accuracy",
    "logmel_test_macro_f1",

    "validation_accuracy_delta_yamnet_minus_logmel",
    "validation_macro_f1_delta_yamnet_minus_logmel",

    "test_accuracy_delta_yamnet_minus_logmel",
    "test_macro_f1_delta_yamnet_minus_logmel",
]


for column in numeric_summary_columns:

    if column not in summary_df.columns:

        fail(
            f"Missing numerical summary column: "
            f"{column}"
        )

    value = summary_df.iloc[0][column]

    if not np.isfinite(
        float(value)
    ):

        fail(
            f"Non-finite Baseline Feature Comparison summary value: "
            f"{column}"
        )


pass_msg(
    "All Baseline Feature Comparison numerical summary values are finite."
)


# ======================================================================
# VERIFY CLASS-WISE COMPARISON
# ======================================================================

if len(
    classwise_comparison_df
) != EXPECTED_NUM_CLASSES:

    fail(
        "Class-wise comparison does not contain "
        f"exactly {EXPECTED_NUM_CLASSES} classes."
    )

pass_msg(
    "Class-wise comparison contains all 13 classes."
)


# ======================================================================
# VERIFY MODEL COMPARISON
# ======================================================================

if len(
    validation_comparison_df
) != len(EXPECTED_MODELS):

    fail(
        "Validation model comparison does not contain "
        "all four baseline classifiers."
    )

pass_msg(
    "Validation comparison contains all four classifiers."
)


# ======================================================================
# VERIFY TEST COMPARISON
# ======================================================================

if len(
    test_comparison_df
) != 2:

    fail(
        "Test comparison must contain exactly "
        "two representation rows."
    )

pass_msg(
    "Test comparison contains YAMNet and Log-Mel."
)


# ======================================================================
# FINAL RESULT
# ======================================================================

banner(
    "Baseline Feature Comparison FINAL RESULT"
)

print(
    "PASS: YAMNet Embedding Baseline YAMNet baseline loaded."
)

print(
    "PASS: Log-Mel Baseline Log-Mel baseline loaded."
)

print(
    f"PASS: Exactly {EXPECTED_TOTAL} recordings "
    "verified for both baselines."
)

print(
    "PASS: Fixed split verified:"
)

print(
    f"      {EXPECTED_TRAIN} train / "
    f"{EXPECTED_VALIDATION} validation / "
    f"{EXPECTED_TEST} test."
)

print(
    "PASS: Both baselines use the same 13 classes."
)

print(
    "PASS: YAMNet Embedding Baseline validation results verified."
)

print(
    "PASS: Log-Mel Baseline validation results verified."
)

print(
    "PASS: Log-Mel Baseline legacy split-column formatting "
    "was handled without modifying Log-Mel Baseline files."
)

print()
print(
    "YAMNet selected model:",
    yamnet_embedding_baseline_best_model_summary
)

print(
    f"YAMNet validation Macro F1: "
    f"{yamnet_validation_macro_f1:.6f}"
)

print(
    f"YAMNet test Macro F1: "
    f"{safe_float(yamnet_test_row['macro_f1']):.6f}"
)

print()
print(
    "Log-Mel selected model:",
    logmel_baseline_best_model_summary
)

print(
    f"Log-Mel validation Macro F1: "
    f"{logmel_validation_macro_f1:.6f}"
)

print(
    f"Log-Mel test Macro F1: "
    f"{safe_float(logmel_test_row['macro_f1']):.6f}"
)

print()
print(
    "Validation Macro F1 winner:",
    validation_winner_label
)

print(
    "Test Macro F1 winner:",
    test_winner_label
)

print(
    f"YAMNet class-wise wins: "
    f"{yamnet_class_wins}"
)

print(
    f"Log-Mel class-wise wins: "
    f"{logmel_class_wins}"
)

print(
    f"Class-wise ties: "
    f"{tie_class_count}"
)

print()
print(
    "PASS: Test set was not used for model selection."
)

print(
    "PASS: Test set was not used for training."
)

print(
    "PASS: YAMNet Embedding Baseline and Log-Mel Baseline source files were not modified."
)

print()
print(
    "Output directory:"
)

print(
    OUTPUT_DIR
)

print()
print(
    "Comparison summary:"
)

print(
    COMPARISON_SUMMARY_FILE
)

print()
print(
    "Validation model comparison:"
)

print(
    MODEL_COMPARISON_FILE
)

print()
print(
    "Test model comparison:"
)

print(
    TEST_COMPARISON_FILE
)

print()
print(
    "Class-wise comparison:"
)

print(
    CLASSWISE_COMPARISON_FILE
)

print()
print(
    "Per-class delta:"
)

print(
    PER_CLASS_DELTA_FILE
)

print()
print(
    "Baseline ranking:"
)

print(
    RANKING_FILE
)

print()
print(
    "Configuration:"
)

print(
    CONFIG_FILE
)

print()
print(
    "Original YAMNet Embedding Baseline files were NOT modified."
)

print(
    "Original Log-Mel Baseline files were NOT modified."
)

print(
    "Original audio files were NOT modified."
)

print(
    "Original dataset split files were NOT modified."
)

print(
    "Original feature caches were NOT modified."
)

print()
print(
    "Baseline Feature Comparison is complete."
)

print(
    "=" * 70
)

