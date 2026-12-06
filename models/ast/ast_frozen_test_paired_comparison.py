from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

# IMPORTANT:
# Keep sklearn/scipy imports after the standard Python imports.
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from scipy.stats import binomtest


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

AST_BASELINE_DIR = (
    ANALYSIS_ROOT
    / "ast_baseline"
)

AST_BASELINE_RESULTS_DIR = (
    AST_BASELINE_DIR
    / "results"
)

ATAF_NET_V2_ABLATION_TEST_DIR = (
    ANALYSIS_ROOT
    / "ataf_net_v2_ablation_test"
)

ATAF_NET_V2_ABLATION_TEST_RESULTS_DIR = (
    ATAF_NET_V2_ABLATION_TEST_DIR
    / "results"
)

OUTPUT_DIR = (
    ANALYSIS_ROOT
    / "priority1_ast_paired_comparison"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ======================================================================
# FROZEN EXPERIMENT CONSTANTS
# ======================================================================

EXPECTED_TOTAL = 1495
EXPECTED_TRAIN = 988
EXPECTED_VALIDATION = 247
EXPECTED_TEST = 260
EXPECTED_CLASSES = 13
EXPECTED_AST_DIM = 768

RANDOM_STATE = 42
BOOTSTRAP_ITERATIONS = 10000

EXPECTED_AST_CHECKPOINT = (
    "MIT/ast-finetuned-audioset-10-10-0.4593"
)

EXPECTED_CLASSES_ORDER = [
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


# ======================================================================
# INPUT ARTIFACTS
# ======================================================================

AST_BASELINE_MANIFEST_PATH = (
    AST_BASELINE_RESULTS_DIR
    / "ast_feature_manifest.csv"
)

AST_BASELINE_VALIDATION_PATH = (
    AST_BASELINE_RESULTS_DIR
    / "validation_results.csv"
)

AST_BASELINE_TEST_RESULTS_PATH = (
    AST_BASELINE_RESULTS_DIR
    / "test_results.csv"
)

AST_BASELINE_SUMMARY_PATH = (
    AST_BASELINE_RESULTS_DIR
    / "ast_baseline_summary.csv"
)

AST_BASELINE_CONFIG_PATH = (
    AST_BASELINE_DIR
    / "config"
    / "ast_baseline_config.json"
)

ATAF_NET_V2_ABLATION_TEST_PREDICTIONS_PATH = (
    ATAF_NET_V2_ABLATION_TEST_RESULTS_DIR
    / "ataf_net_v2_ablation_test_ataf_net_test_predictions.csv"
)

ATAF_NET_V2_ABLATION_TEST_SUMMARY_PATH = (
    ATAF_NET_V2_ABLATION_TEST_RESULTS_DIR
    / "ataf_net_test_summary.csv"
)


# ======================================================================
# OUTPUT ARTIFACTS
# ======================================================================

AST_PREDICTIONS_PATH = (
    OUTPUT_DIR
    / "priority1_ast_test_predictions.csv"
)

PAIRED_SUMMARY_PATH = (
    OUTPUT_DIR
    / "priority1_ast_vs_ataf_paired_summary.csv"
)

MCNEMAR_PATH = (
    OUTPUT_DIR
    / "priority1_mcnemar_test.csv"
)

BOOTSTRAP_ACCURACY_PATH = (
    OUTPUT_DIR
    / "priority1_bootstrap_accuracy.csv"
)

BOOTSTRAP_MACRO_F1_PATH = (
    OUTPUT_DIR
    / "priority1_bootstrap_macro_f1.csv"
)

BOOTSTRAP_FINAL_METRICS_PATH = (
    OUTPUT_DIR
    / "priority1_bootstrap_final_metrics.csv"
)

VERIFICATION_PATH = (
    OUTPUT_DIR
    / "priority1_verification.csv"
)

CONFIG_PATH = (
    OUTPUT_DIR
    / "priority1_config.json"
)

REPORT_PATH = (
    OUTPUT_DIR
    / "priority1_ast_paired_comparison_report.txt"
)


# ======================================================================
# HELPERS
# ======================================================================

def section(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def fail(message: str) -> None:
    raise RuntimeError(message)


def passed(message: str) -> None:
    print(f"PASS: {message}")


def finite_check(values, name: str) -> None:
    array = np.asarray(values, dtype=np.float64)

    if not np.all(np.isfinite(array)):
        fail(f"{name} contains non-finite values.")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def load_csv(path: Path, name: str) -> pd.DataFrame:
    if not path.exists():
        fail(
            f"Required artifact does not exist:\n"
            f"{name}: {path}"
        )

    return pd.read_csv(path)


def load_embedding(path_value: str) -> np.ndarray:
    path = Path(str(path_value))

    if not path.exists():
        fail(
            f"AST embedding file does not exist:\n{path}"
        )

    embedding = np.load(path)

    embedding = np.asarray(
        embedding,
        dtype=np.float32
    ).reshape(-1)

    if embedding.shape != (
        EXPECTED_AST_DIM,
    ):
        fail(
            f"Unexpected AST embedding dimension at "
            f"{path}: {embedding.shape}"
        )

    finite_check(
        embedding,
        f"AST embedding {path.name}"
    )

    return embedding


def load_feature_matrix(
    dataframe: pd.DataFrame,
    path_column: str,
    split_name: str,
) -> np.ndarray:

    matrix = np.empty(
        (
            len(dataframe),
            EXPECTED_AST_DIM,
        ),
        dtype=np.float32,
    )

    for index, row in dataframe.iterrows():

        embedding = load_embedding(
            row[path_column]
        )

        matrix[index] = embedding

        if (
            (index + 1) % 100 == 0
            or index + 1 == len(dataframe)
        ):
            print(
                f"{split_name} AST features: "
                f"{index + 1}/{len(dataframe)}"
            )

    finite_check(
        matrix,
        f"{split_name} AST feature matrix"
    )

    return matrix


def encode_labels(
    values: pd.Series,
) -> np.ndarray:

    class_to_index = {
        class_name: index
        for index, class_name in enumerate(
            EXPECTED_CLASSES_ORDER
        )
    }

    labels = []

    for value in values.astype(str):

        if value not in class_to_index:
            fail(
                f"Unknown class label: {value}"
            )

        labels.append(
            class_to_index[value]
        )

    return np.asarray(
        labels,
        dtype=np.int64
    )


def macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:

    return float(
        f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        )
    )


def bootstrap_metric_difference(
    y_true: np.ndarray,
    ast_predictions: np.ndarray,
    ataf_predictions: np.ndarray,
    metric_name: str,
    iterations: int,
    seed: int,
) -> tuple[float, float, float, float]:

    rng = np.random.default_rng(seed)

    n = len(y_true)

    observed_ast = (
        accuracy_score(y_true, ast_predictions)
        if metric_name == "accuracy"
        else macro_f1(y_true, ast_predictions)
    )

    observed_ataf = (
        accuracy_score(y_true, ataf_predictions)
        if metric_name == "accuracy"
        else macro_f1(y_true, ataf_predictions)
    )

    observed_delta = (
        observed_ataf
        - observed_ast
    )

    bootstrap_deltas = np.empty(
        iterations,
        dtype=np.float64,
    )

    for iteration in range(iterations):

        indices = rng.integers(
            0,
            n,
            size=n,
        )

        sampled_true = y_true[indices]
        sampled_ast = ast_predictions[indices]
        sampled_ataf = ataf_predictions[indices]

        if metric_name == "accuracy":

            ast_metric = accuracy_score(
                sampled_true,
                sampled_ast,
            )

            ataf_metric = accuracy_score(
                sampled_true,
                sampled_ataf,
            )

        elif metric_name == "macro_f1":

            ast_metric = macro_f1(
                sampled_true,
                sampled_ast,
            )

            ataf_metric = macro_f1(
                sampled_true,
                sampled_ataf,
            )

        else:
            fail(
                f"Unsupported bootstrap metric: "
                f"{metric_name}"
            )

        bootstrap_deltas[iteration] = (
            ataf_metric - ast_metric
        )

    ci_low, ci_high = np.percentile(
        bootstrap_deltas,
        [2.5, 97.5],
    )

    # Two-sided percentile-based bootstrap p estimate.
    if observed_delta == 0.0:
        p_value = 1.0
    else:
        extreme = np.sum(
            np.abs(bootstrap_deltas)
            >= abs(observed_delta)
        )

        p_value = (
            (extreme + 1)
            / (iterations + 1)
        )

    return (
        float(observed_ast),
        float(observed_ataf),
        float(observed_delta),
        float(ci_low),
    ), float(ci_high), float(p_value), bootstrap_deltas


def exact_mcnemar(
    ast_correct: np.ndarray,
    ataf_correct: np.ndarray,
) -> tuple[int, int, int, int, int, float]:

    both_correct = int(
        np.sum(
            ast_correct & ataf_correct
        )
    )

    ast_correct_ataf_wrong = int(
        np.sum(
            ast_correct & ~ataf_correct
        )
    )

    ast_wrong_ataf_correct = int(
        np.sum(
            ~ast_correct & ataf_correct
        )
    )

    both_wrong = int(
        np.sum(
            ~ast_correct & ~ataf_correct
        )
    )

    discordant = (
        ast_correct_ataf_wrong
        + ast_wrong_ataf_correct
    )

    if discordant == 0:
        p_value = 1.0

    else:
        smaller = min(
            ast_correct_ataf_wrong,
            ast_wrong_ataf_correct,
        )

        result = binomtest(
            smaller,
            discordant,
            0.5,
            alternative="two-sided",
        )

        p_value = float(
            result.pvalue
        )

    return (
        both_correct,
        ast_correct_ataf_wrong,
        ast_wrong_ataf_correct,
        both_wrong,
        discordant,
        p_value,
    )


# ======================================================================
# START
# ======================================================================

section(
    "EcoSense-AI v2 - PRIORITY 1"
)

print(
    "AST frozen-test prediction reconstruction "
    "and paired AST-vs-ATAF statistical comparison"
)

print()
print(
    "No AST fine-tuning is performed."
)

print(
    "No new model selection is performed using test data."
)

print(
    "The AST Baseline validation-based classifier selection "
    "protocol is reconstructed exactly."
)

print(
    "The final ATAF test predictions are read from the "
    "frozen ATAF-NET v2 Ablation Test artifact."
)


# ======================================================================
# DIRECTORY / ARTIFACT VERIFICATION
# ======================================================================

section(
    "SOURCE ARTIFACT VERIFICATION"
)

required_paths = [
    (
        "AST Baseline AST manifest",
        AST_BASELINE_MANIFEST_PATH,
    ),
    (
        "AST Baseline validation results",
        AST_BASELINE_VALIDATION_PATH,
    ),
    (
        "AST Baseline test results",
        AST_BASELINE_TEST_RESULTS_PATH,
    ),
    (
        "AST Baseline summary",
        AST_BASELINE_SUMMARY_PATH,
    ),
    (
        "AST Baseline config",
        AST_BASELINE_CONFIG_PATH,
    ),
    (
        "ATAF-NET v2 Ablation Test final ATAF predictions",
        ATAF_NET_V2_ABLATION_TEST_PREDICTIONS_PATH,
    ),
    (
        "ATAF-NET v2 Ablation Test final ATAF summary",
        ATAF_NET_V2_ABLATION_TEST_SUMMARY_PATH,
    ),
]

for name, path in required_paths:

    if not path.exists():
        fail(
            f"{name} not found:\n{path}"
        )

    passed(
        f"{name} located."
    )


# ======================================================================
# LOAD FROZEN CONFIGURATION
# ======================================================================

section(
    "LOADING FROZEN AST Baseline CONFIGURATION"
)

with open(
    AST_BASELINE_CONFIG_PATH,
    "r",
    encoding="utf-8",
) as file:

    ast_baseline_config = json.load(file)

ast_baseline_checkpoint = (
    ast_baseline_config.get(
        "ast_checkpoint"
    )
)

if (
    ast_baseline_checkpoint
    != EXPECTED_AST_CHECKPOINT
):
    fail(
        "AST Baseline AST checkpoint does not match "
        "the frozen checkpoint."
    )

if (
    int(
        ast_baseline_config.get(
            "test_recordings",
            -1
        )
    )
    != EXPECTED_TEST
):
    fail(
        "AST Baseline configuration does not "
        "contain the expected test count."
    )

passed(
    f"Frozen AST checkpoint verified: "
    f"{EXPECTED_AST_CHECKPOINT}"
)


# ======================================================================
# LOAD AST Baseline ARTIFACTS
# ======================================================================

section(
    "LOADING AST Baseline ARTIFACTS"
)

ast_manifest = load_csv(
    AST_BASELINE_MANIFEST_PATH,
    "AST Baseline AST manifest",
)

validation_results = load_csv(
    AST_BASELINE_VALIDATION_PATH,
    "AST Baseline validation results",
)

ast_baseline_test_results = load_csv(
    AST_BASELINE_TEST_RESULTS_PATH,
    "AST Baseline test results",
)

ast_baseline_summary = load_csv(
    AST_BASELINE_SUMMARY_PATH,
    "AST Baseline summary",
)

ataf_predictions = load_csv(
    ATAF_NET_V2_ABLATION_TEST_PREDICTIONS_PATH,
    "ATAF-NET v2 Ablation Test ATAF predictions",
)

ataf_summary = load_csv(
    ATAF_NET_V2_ABLATION_TEST_SUMMARY_PATH,
    "ATAF-NET v2 Ablation Test ATAF summary",
)

print(
    f"AST Baseline manifest rows: "
    f"{len(ast_manifest)}"
)

print(
    f"ATAF-NET v2 Ablation Test prediction rows: "
    f"{len(ataf_predictions)}"
)


# ======================================================================
# AST Baseline MANIFEST VERIFICATION
# ======================================================================

section(
    "AST Baseline MANIFEST VERIFICATION"
)

required_manifest_columns = [
    "recording_id",
    "unified_class",
    "split",
    "ast_embedding_path",
]

for column in required_manifest_columns:

    if column not in ast_manifest.columns:

        fail(
            f"Required AST Baseline manifest column missing: "
            f"{column}"
        )

if len(ast_manifest) != EXPECTED_TOTAL:
    fail(
        f"Expected {EXPECTED_TOTAL} manifest rows; "
        f"found {len(ast_manifest)}."
    )

if not ast_manifest[
    "recording_id"
].astype(str).is_unique:

    fail(
        "AST Baseline recording IDs are not unique."
    )

manifest_classes = sorted(
    ast_manifest[
        "unified_class"
    ].astype(str).unique()
)

if manifest_classes != sorted(
    EXPECTED_CLASSES_ORDER
):

    fail(
        "AST Baseline class configuration does not "
        "match the frozen 13-class protocol."
    )

split_counts = (
    ast_manifest[
        "split"
    ].value_counts()
    .to_dict()
)

expected_counts = {
    "train": EXPECTED_TRAIN,
    "validation": EXPECTED_VALIDATION,
    "test": EXPECTED_TEST,
}

for split_name, expected_count in (
    expected_counts.items()
):

    actual_count = int(
        split_counts.get(
            split_name,
            0,
        )
    )

    if actual_count != expected_count:

        fail(
            f"AST Baseline {split_name} count is "
            f"{actual_count}; expected "
            f"{expected_count}."
        )

passed(
    "Fixed 988 / 247 / 260 split verified."
)


# ======================================================================
# CREATE SPLIT TABLES
# ======================================================================

section(
    "PREPARING FROZEN AST FEATURES"
)

train_df = (
    ast_manifest[
        ast_manifest["split"] == "train"
    ]
    .reset_index(drop=True)
)

validation_df = (
    ast_manifest[
        ast_manifest["split"] == "validation"
    ]
    .reset_index(drop=True)
)

test_df = (
    ast_manifest[
        ast_manifest["split"] == "test"
    ]
    .reset_index(drop=True)
)

print(
    f"Train recordings: {len(train_df)}"
)

print(
    f"Validation recordings: "
    f"{len(validation_df)}"
)

print(
    f"Test recordings: {len(test_df)}"
)


# ======================================================================
# LOAD 768-D AST REPRESENTATIONS
# ======================================================================

section(
    "LOADING EXISTING AST REPRESENTATIONS"
)

X_train = load_feature_matrix(
    train_df,
    "ast_embedding_path",
    "Training",
)

X_validation = load_feature_matrix(
    validation_df,
    "ast_embedding_path",
    "Validation",
)

X_test = load_feature_matrix(
    test_df,
    "ast_embedding_path",
    "Test",
)

if X_train.shape != (
    EXPECTED_TRAIN,
    EXPECTED_AST_DIM,
):
    fail(
        f"Unexpected training matrix shape: "
        f"{X_train.shape}"
    )

if X_validation.shape != (
    EXPECTED_VALIDATION,
    EXPECTED_AST_DIM,
):
    fail(
        f"Unexpected validation matrix shape: "
        f"{X_validation.shape}"
    )

if X_test.shape != (
    EXPECTED_TEST,
    EXPECTED_AST_DIM,
):
    fail(
        f"Unexpected test matrix shape: "
        f"{X_test.shape}"
    )

passed(
    "Existing 768-D AST features loaded."
)


# ======================================================================
# LABEL ENCODING
# ======================================================================

section(
    "ENCODING FROZEN CLASS LABELS"
)

y_train = encode_labels(
    train_df["unified_class"]
)

y_validation = encode_labels(
    validation_df["unified_class"]
)

y_test = encode_labels(
    test_df["unified_class"]
)

passed(
    "Class labels encoded using the frozen "
    "13-class order."
)


# ======================================================================
# TRAINING-ONLY STANDARDIZATION
# ======================================================================

section(
    "TRAINING-ONLY STANDARDIZATION"
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(
    X_train
)

X_validation_scaled = scaler.transform(
    X_validation
)

X_test_scaled = scaler.transform(
    X_test
)

finite_check(
    X_train_scaled,
    "Scaled training AST features",
)

finite_check(
    X_validation_scaled,
    "Scaled validation AST features",
)

finite_check(
    X_test_scaled,
    "Scaled test AST features",
)

passed(
    "StandardScaler fitted on training data only."
)


# ======================================================================
# RECONSTRUCT EXACT AST Baseline CLASSIFIERS
# ======================================================================

section(
    "RECONSTRUCTING FROZEN AST Baseline CLASSIFIER PROTOCOL"
)

models = {
    "logistic_regression": LogisticRegression(
        max_iter=3000,
        random_state=RANDOM_STATE,
    ),

    "linear_svm": LinearSVC(
        max_iter=10000,
        random_state=RANDOM_STATE,
    ),

    "rbf_svm": SVC(
        kernel="rbf",
        random_state=RANDOM_STATE,
    ),

    "knn": KNeighborsClassifier(
        n_neighbors=5,
    ),
}


# ======================================================================
# VALIDATION MODEL SELECTION
# ======================================================================

section(
    "VALIDATION-ONLY AST MODEL SELECTION"
)

validation_rows = []
trained_models = {}

for model_name, model in models.items():

    start_time = time.perf_counter()

    model.fit(
        X_train_scaled,
        y_train,
    )

    training_seconds = (
        time.perf_counter()
        - start_time
    )

    trained_models[
        model_name
    ] = model

    predictions = model.predict(
        X_validation_scaled
    )

    row = {
        "model": model_name,
        "accuracy": float(
            accuracy_score(
                y_validation,
                predictions,
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_validation,
                predictions,
            )
        ),
        "macro_precision": float(
            precision_score(
                y_validation,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_recall": float(
            recall_score(
                y_validation,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_f1": float(
            f1_score(
                y_validation,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                y_validation,
                predictions,
                average="weighted",
                zero_division=0,
            )
        ),
        "training_seconds": float(
            training_seconds
        ),
    }

    validation_rows.append(
        row
    )

validation_recomputed = (
    pd.DataFrame(validation_rows)
    .sort_values(
        "macro_f1",
        ascending=False,
    )
    .reset_index(drop=True)
)

print(
    validation_recomputed.to_string(
        index=False
    )
)

selected_model_name = str(
    validation_recomputed.iloc[0]["model"]
)

selected_model = trained_models[
    selected_model_name
]

print()
print(
    f"Selected AST classifier: "
    f"{selected_model_name}"
)

print(
    f"Validation Macro-F1: "
    f"{validation_recomputed.iloc[0]['macro_f1']:.6f}"
)

passed(
    "AST classifier selection was performed "
    "using validation Macro-F1 only."
)


# ======================================================================
# CROSS-CHECK AGAINST FROZEN AST Baseline RESULTS
# ======================================================================

section(
    "AST Baseline REPRODUCTION CROSS-CHECK"
)

stored_selected_model = str(
    ast_baseline_summary.iloc[0]["selected_model"]
)

if (
    selected_model_name
    != stored_selected_model
):

    fail(
        "Reconstructed AST selected classifier does not "
        "match the frozen AST Baseline selected classifier.\n"
        f"Reconstructed: {selected_model_name}\n"
        f"Stored: {stored_selected_model}"
    )

stored_validation_macro_f1 = float(
    ast_baseline_summary.iloc[0][
        "validation_macro_f1"
    ]
)

recomputed_validation_macro_f1 = float(
    validation_recomputed.iloc[0][
        "macro_f1"
    ]
)

if not np.isclose(
    recomputed_validation_macro_f1,
    stored_validation_macro_f1,
    atol=1e-10,
):

    fail(
        "Reconstructed validation Macro-F1 does not "
        "match frozen AST Baseline."
    )

passed(
    "Selected AST classifier matches AST Baseline."
)

passed(
    "Validation Macro-F1 matches AST Baseline."
)


# ======================================================================
# FROZEN AST TEST PREDICTIONS
# ======================================================================

section(
    "RECONSTRUCTING AST TEST PREDICTIONS"
)

print(
    "The classifier is now frozen after validation selection."
)

start_time = time.perf_counter()

ast_test_predictions = selected_model.predict(
    X_test_scaled
)

ast_prediction_seconds = (
    time.perf_counter()
    - start_time
)

ast_test_accuracy = float(
    accuracy_score(
        y_test,
        ast_test_predictions,
    )
)

ast_test_balanced_accuracy = float(
    balanced_accuracy_score(
        y_test,
        ast_test_predictions,
    )
)

ast_test_macro_precision = float(
    precision_score(
        y_test,
        ast_test_predictions,
        average="macro",
        zero_division=0,
    )
)

ast_test_macro_recall = float(
    recall_score(
        y_test,
        ast_test_predictions,
        average="macro",
        zero_division=0,
    )
)

ast_test_macro_f1 = float(
    f1_score(
        y_test,
        ast_test_predictions,
        average="macro",
        zero_division=0,
    )
)

ast_test_weighted_f1 = float(
    f1_score(
        y_test,
        ast_test_predictions,
        average="weighted",
        zero_division=0,
    )
)

print(
    f"AST test accuracy: "
    f"{ast_test_accuracy:.6f}"
)

print(
    f"AST test Macro-F1: "
    f"{ast_test_macro_f1:.6f}"
)

# Frozen historical result from AST Baseline.
stored_test_accuracy = float(
    ast_baseline_test_results.iloc[0][
        "accuracy"
    ]
)

stored_test_macro_f1 = float(
    ast_baseline_test_results.iloc[0][
        "macro_f1"
    ]
)

if not np.isclose(
    ast_test_accuracy,
    stored_test_accuracy,
    atol=1e-10,
):

    fail(
        "Reconstructed AST test accuracy does not "
        "match the frozen AST Baseline result.\n"
        f"Recomputed: {ast_test_accuracy:.12f}\n"
        f"Stored: {stored_test_accuracy:.12f}"
    )

if not np.isclose(
    ast_test_macro_f1,
    stored_test_macro_f1,
    atol=1e-10,
):

    fail(
        "Reconstructed AST test Macro-F1 does not "
        "match the frozen AST Baseline result.\n"
        f"Recomputed: {ast_test_macro_f1:.12f}\n"
        f"Stored: {stored_test_macro_f1:.12f}"
    )

passed(
    "Reconstructed AST test accuracy matches AST Baseline."
)

passed(
    "Reconstructed AST test Macro-F1 matches AST Baseline."
)


# ======================================================================
# SAVE AST PER-RECORDING TEST PREDICTIONS
# ======================================================================

section(
    "SAVING AST PER-RECORDING TEST PREDICTIONS"
)

ast_prediction_df = pd.DataFrame(
    {
        "recording_id": test_df[
            "recording_id"
        ].astype(str),

        "split": "test",

        "true_class": test_df[
            "unified_class"
        ].astype(str),

        "predicted_class": [
            EXPECTED_CLASSES_ORDER[index]
            for index in ast_test_predictions
        ],

        "true_index": y_test,

        "predicted_index": ast_test_predictions,

        "correct": (
            y_test == ast_test_predictions
        ).astype(int),
    }
)

if len(ast_prediction_df) != EXPECTED_TEST:
    fail(
        "AST prediction table does not contain "
        "exactly 260 recordings."
    )

if not ast_prediction_df[
    "recording_id"
].is_unique:

    fail(
        "AST prediction table contains duplicate IDs."
    )

ast_prediction_df.to_csv(
    AST_PREDICTIONS_PATH,
    index=False,
)

passed(
    f"AST per-recording predictions saved:\n"
    f"{AST_PREDICTIONS_PATH}"
)


# ======================================================================
# LOAD AND VERIFY ATAF PREDICTIONS
# ======================================================================

section(
    "VERIFYING FINAL ATAF TEST PREDICTIONS"
)

required_ataf_columns = [
    "recording_id",
    "split",
    "true_class",
    "predicted_class",
    "true_index",
    "predicted_index",
    "correct",
]

for column in required_ataf_columns:

    if column not in ataf_predictions.columns:

        fail(
            f"ATAF-NET v2 Ablation Test ATAF prediction column missing: "
            f"{column}"
        )

if len(ataf_predictions) != EXPECTED_TEST:

    fail(
        f"Expected 260 ATAF predictions; "
        f"found {len(ataf_predictions)}."
    )

ataf_predictions = ataf_predictions.copy()

ataf_predictions[
    "recording_id"
] = ataf_predictions[
    "recording_id"
].astype(str)

if not ataf_predictions[
    "recording_id"
].is_unique:

    fail(
        "ATAF-NET v2 Ablation Test ATAF predictions contain duplicate "
        "recording IDs."
    )

ataf_ids = set(
    ataf_predictions[
        "recording_id"
    ]
)

ast_ids = set(
    ast_prediction_df[
        "recording_id"
    ]
)

if ast_ids != ataf_ids:

    missing_from_ataf = sorted(
        ast_ids - ataf_ids
    )

    missing_from_ast = sorted(
        ataf_ids - ast_ids
    )

    fail(
        "AST and ATAF test recording identities do "
        "not match.\n"
        f"Missing from ATAF: {missing_from_ataf[:10]}\n"
        f"Missing from AST: {missing_from_ast[:10]}"
    )

passed(
    "AST and ATAF use exactly the same 260 test recordings."
)


# ======================================================================
# MERGE PREDICTIONS IN THE SAME RECORDING ORDER
# ======================================================================

section(
    "ALIGNING PAIRED TEST PREDICTIONS"
)

paired = (
    ast_prediction_df[
        [
            "recording_id",
            "true_class",
            "predicted_class",
            "true_index",
            "predicted_index",
            "correct",
        ]
    ]
    .rename(
        columns={
            "predicted_class":
                "ast_predicted_class",

            "predicted_index":
                "ast_predicted_index",

            "correct":
                "ast_correct",
        }
    )
)

ataf_subset = (
    ataf_predictions[
        [
            "recording_id",
            "true_class",
            "predicted_class",
            "true_index",
            "predicted_index",
            "correct",
        ]
    ]
    .rename(
        columns={
            "predicted_class":
                "ataf_predicted_class",

            "predicted_index":
                "ataf_predicted_index",

            "correct":
                "ataf_correct",
        }
    )
)

paired = paired.merge(
    ataf_subset,
    on="recording_id",
    how="inner",
    suffixes=(
        "_ast",
        "_ataf",
    ),
)

if len(paired) != EXPECTED_TEST:
    fail(
        "Paired prediction table does not contain "
        "260 recordings."
    )

if not np.array_equal(
    paired["true_index_ast"].to_numpy(),
    paired["true_index_ataf"].to_numpy(),
):

    fail(
        "AST and ATAF true labels are not identical "
        "for every paired recording."
    )

passed(
    "True labels align exactly for all 260 recordings."
)


# ======================================================================
# PAIRED CONTINGENCY TABLE / MCNEMAR
# ======================================================================

section(
    "EXACT MCNEMAR TEST"
)

ast_correct = (
    paired["ast_correct"]
    .to_numpy(dtype=bool)
)

ataf_correct = (
    paired["ataf_correct"]
    .to_numpy(dtype=bool)
)

(
    both_correct,
    ast_correct_ataf_wrong,
    ast_wrong_ataf_correct,
    both_wrong,
    discordant,
    mcnemar_p,
) = exact_mcnemar(
    ast_correct,
    ataf_correct,
)

mcnemar_df = pd.DataFrame(
    [
        {
            "both_correct": both_correct,
            "ast_correct_ataf_wrong":
                ast_correct_ataf_wrong,
            "ast_wrong_ataf_correct":
                ast_wrong_ataf_correct,
            "both_wrong": both_wrong,
            "discordant_pairs": discordant,
            "exact_mcnemar_p_value":
                mcnemar_p,
        }
    ]
)

mcnemar_df.to_csv(
    MCNEMAR_PATH,
    index=False,
)

print(
    mcnemar_df.to_string(
        index=False
    )
)

passed(
    f"Exact McNemar p-value: "
    f"{mcnemar_p:.6f}"
)


# ======================================================================
# PAIRED BOOTSTRAP
# ======================================================================

section(
    "PAIRED BOOTSTRAP TEST"
)

true_labels = (
    paired[
        "true_index_ast"
    ].to_numpy(
        dtype=np.int64
    )
)

ast_labels = (
    paired[
        "ast_predicted_index"
    ].to_numpy(
        dtype=np.int64
    )
)

ataf_labels = (
    paired[
        "ataf_predicted_index"
    ].to_numpy(
        dtype=np.int64
    )
)

(
    ast_accuracy,
    ataf_accuracy,
    accuracy_delta,
    accuracy_ci_low,
), accuracy_ci_high, accuracy_p_accuracy, accuracy_bootstrap = (
    bootstrap_metric_difference(
        true_labels,
        ast_labels,
        ataf_labels,
        "accuracy",
        BOOTSTRAP_ITERATIONS,
        RANDOM_STATE,
    )
)

(
    ast_macro_f1,
    ataf_macro_f1,
    macro_f1_delta,
    macro_f1_ci_low,
), macro_f1_ci_high, macro_f1_p, macro_f1_bootstrap = (
    bootstrap_metric_difference(
        true_labels,
        ast_labels,
        ataf_labels,
        "macro_f1",
        BOOTSTRAP_ITERATIONS,
        RANDOM_STATE + 1,
    )
)

print(
    f"AST accuracy: "
    f"{ast_accuracy:.6f}"
)

print(
    f"ATAF accuracy: "
    f"{ataf_accuracy:.6f}"
)

print(
    f"ATAF - AST accuracy delta: "
    f"{accuracy_delta:.6f}"
)

print(
    f"95% CI: "
    f"[{accuracy_ci_low:.6f}, "
    f"{accuracy_ci_high:.6f}]"
)

print(
    f"Paired bootstrap p-value: "
    f"{accuracy_p_accuracy:.6f}"
)

print()

print(
    f"AST Macro-F1: "
    f"{ast_macro_f1:.6f}"
)

print(
    f"ATAF Macro-F1: "
    f"{ataf_macro_f1:.6f}"
)

print(
    f"ATAF - AST Macro-F1 delta: "
    f"{macro_f1_delta:.6f}"
)

print(
    f"95% CI: "
    f"[{macro_f1_ci_low:.6f}, "
    f"{macro_f1_ci_high:.6f}]"
)

print(
    f"Paired bootstrap p-value: "
    f"{macro_f1_p:.6f}"
)


# ======================================================================
# SAVE BOOTSTRAP RESULTS
# ======================================================================

accuracy_bootstrap_df = pd.DataFrame(
    {
        "metric": "accuracy",
        "ast_metric": ast_accuracy,
        "ataf_metric": ataf_accuracy,
        "delta_ataf_minus_ast": accuracy_delta,
        "ci_lower_95": accuracy_ci_low,
        "ci_upper_95": accuracy_ci_high,
        "paired_bootstrap_p_value":
            accuracy_p_accuracy,
        "bootstrap_iterations":
            BOOTSTRAP_ITERATIONS,
    },
    index=[0],
)

accuracy_bootstrap_df.to_csv(
    BOOTSTRAP_ACCURACY_PATH,
    index=False,
)

macro_f1_bootstrap_df = pd.DataFrame(
    {
        "metric": "macro_f1",
        "ast_metric": ast_macro_f1,
        "ataf_metric": ataf_macro_f1,
        "delta_ataf_minus_ast":
            macro_f1_delta,
        "ci_lower_95":
            macro_f1_ci_low,
        "ci_upper_95":
            macro_f1_ci_high,
        "paired_bootstrap_p_value":
            macro_f1_p,
        "bootstrap_iterations":
            BOOTSTRAP_ITERATIONS,
    },
    index=[0],
)

macro_f1_bootstrap_df.to_csv(
    BOOTSTRAP_MACRO_F1_PATH,
    index=False,
)


# ======================================================================
# FINAL MODEL BOOTSTRAP CONFIDENCE INTERVALS
# ======================================================================

section(
    "FINAL MODEL BOOTSTRAP CONFIDENCE INTERVALS"
)

rng_final = np.random.default_rng(
    RANDOM_STATE + 2
)

n = len(true_labels)

accuracy_bootstrap_final = np.empty(
    BOOTSTRAP_ITERATIONS,
    dtype=np.float64,
)

macro_f1_bootstrap_final = np.empty(
    BOOTSTRAP_ITERATIONS,
    dtype=np.float64,
)

for iteration in range(
    BOOTSTRAP_ITERATIONS
):

    indices = rng_final.integers(
        0,
        n,
        size=n,
    )

    sampled_true = (
        true_labels[indices]
    )

    sampled_ataf = (
        ataf_labels[indices]
    )

    accuracy_bootstrap_final[
        iteration
    ] = accuracy_score(
        sampled_true,
        sampled_ataf,
    )

    macro_f1_bootstrap_final[
        iteration
    ] = macro_f1(
        sampled_true,
        sampled_ataf,
    )

final_accuracy_ci = np.percentile(
    accuracy_bootstrap_final,
    [2.5, 97.5],
)

final_macro_f1_ci = np.percentile(
    macro_f1_bootstrap_final,
    [2.5, 97.5],
)

final_bootstrap_df = pd.DataFrame(
    [
        {
            "metric": "accuracy",
            "point_estimate": ataf_accuracy,
            "ci_lower_95":
                float(final_accuracy_ci[0]),
            "ci_upper_95":
                float(final_accuracy_ci[1]),
            "bootstrap_iterations":
                BOOTSTRAP_ITERATIONS,
        },
        {
            "metric": "macro_f1",
            "point_estimate": ataf_macro_f1,
            "ci_lower_95":
                float(final_macro_f1_ci[0]),
            "ci_upper_95":
                float(final_macro_f1_ci[1]),
            "bootstrap_iterations":
                BOOTSTRAP_ITERATIONS,
        },
    ]
)

final_bootstrap_df.to_csv(
    BOOTSTRAP_FINAL_METRICS_PATH,
    index=False,
)


# ======================================================================
# COMBINED SUMMARY
# ======================================================================

section(
    "CREATING PAIRED COMPARISON SUMMARY"
)

final_accuracy = float(
    ataf_summary.iloc[0][
        "test_accuracy"
    ]
)

final_macro_f1 = float(
    ataf_summary.iloc[0][
        "test_macro_f1"
    ]
)

if not np.isclose(
    final_accuracy,
    ataf_accuracy,
    atol=1e-10,
):

    fail(
        "ATAF accuracy from predictions does not "
        "match the frozen ATAF-NET v2 Ablation Test summary."
    )

if not np.isclose(
    final_macro_f1,
    ataf_macro_f1,
    atol=1e-10,
):

    fail(
        "ATAF Macro-F1 from predictions does not "
        "match the frozen ATAF-NET v2 Ablation Test summary."
    )

summary_df = pd.DataFrame(
    [
        {
            "comparison":
                "Final ATAF-NET vs AST baseline",

            "n_test":
                EXPECTED_TEST,

            "ast_accuracy":
                ast_accuracy,

            "ataf_accuracy":
                ataf_accuracy,

            "ataf_minus_ast_accuracy":
                accuracy_delta,

            "ataf_minus_ast_accuracy_ci_lower_95":
                accuracy_ci_low,

            "ataf_minus_ast_accuracy_ci_upper_95":
                accuracy_ci_high,

            "ataf_minus_ast_accuracy_p":
                accuracy_p_accuracy,

            "ast_macro_f1":
                ast_macro_f1,

            "ataf_macro_f1":
                ataf_macro_f1,

            "ataf_minus_ast_macro_f1":
                macro_f1_delta,

            "ataf_minus_ast_macro_f1_ci_lower_95":
                macro_f1_ci_low,

            "ataf_minus_ast_macro_f1_ci_upper_95":
                macro_f1_ci_high,

            "ataf_minus_ast_macro_f1_p":
                macro_f1_p,

            "exact_mcnemar_p":
                mcnemar_p,

            "both_correct":
                both_correct,

            "ast_correct_ataf_wrong":
                ast_correct_ataf_wrong,

            "ast_wrong_ataf_correct":
                ast_wrong_ataf_correct,

            "both_wrong":
                both_wrong,

            "discordant_pairs":
                discordant,

            "bootstrap_iterations":
                BOOTSTRAP_ITERATIONS,

            "test_used_for_model_selection":
                False,

            "ast_checkpoint":
                EXPECTED_AST_CHECKPOINT,

            "ast_representation":
                "768-D mean-pooled last hidden state",

            "ast_classifier_selection":
                "highest validation Macro-F1",

            "standardization":
                "training data only",
        }
    ]
)

summary_df.to_csv(
    PAIRED_SUMMARY_PATH,
    index=False,
)


# ======================================================================
# VERIFICATION TABLE
# ======================================================================

section(
    "FINAL VERIFICATION"
)

verification_rows = []

def record_check(
    check_name: str,
    status: str,
    detail: str,
) -> None:

    verification_rows.append(
        {
            "check": check_name,
            "status": status,
            "detail": detail,
        }
    )


record_check(
    "manifest_rows",
    "PASS" if len(ast_manifest) == EXPECTED_TOTAL else "FAIL",
    f"{len(ast_manifest)}",
)

record_check(
    "train_count",
    "PASS" if len(train_df) == EXPECTED_TRAIN else "FAIL",
    f"{len(train_df)}",
)

record_check(
    "validation_count",
    "PASS"
    if len(validation_df) == EXPECTED_VALIDATION
    else "FAIL",
    f"{len(validation_df)}",
)

record_check(
    "test_count",
    "PASS" if len(test_df) == EXPECTED_TEST else "FAIL",
    f"{len(test_df)}",
)

record_check(
    "ast_embedding_dimension",
    "PASS",
    str(EXPECTED_AST_DIM),
)

record_check(
    "selected_classifier_matches_ast_baseline",
    "PASS"
    if selected_model_name == stored_selected_model
    else "FAIL",
    selected_model_name,
)

record_check(
    "ast_test_accuracy_reproduced",
    "PASS"
    if np.isclose(
        ast_test_accuracy,
        stored_test_accuracy,
        atol=1e-10,
    )
    else "FAIL",
    f"{ast_test_accuracy:.12f}",
)

record_check(
    "ast_test_macro_f1_reproduced",
    "PASS"
    if np.isclose(
        ast_test_macro_f1,
        stored_test_macro_f1,
        atol=1e-10,
    )
    else "FAIL",
    f"{ast_test_macro_f1:.12f}",
)

record_check(
    "ast_prediction_count",
    "PASS"
    if len(ast_prediction_df) == EXPECTED_TEST
    else "FAIL",
    f"{len(ast_prediction_df)}",
)

record_check(
    "ataf_prediction_count",
    "PASS"
    if len(ataf_predictions) == EXPECTED_TEST
    else "FAIL",
    f"{len(ataf_predictions)}",
)

record_check(
    "ast_ataf_test_ids_identical",
    "PASS"
    if ast_ids == ataf_ids
    else "FAIL",
    f"{len(ast_ids & ataf_ids)} shared IDs",
)

record_check(
    "paired_rows",
    "PASS"
    if len(paired) == EXPECTED_TEST
    else "FAIL",
    f"{len(paired)}",
)

record_check(
    "true_labels_identical",
    "PASS"
    if np.array_equal(
        paired["true_index_ast"].to_numpy(),
        paired["true_index_ataf"].to_numpy(),
    )
    else "FAIL",
    "AST / ATAF true labels aligned",
)

record_check(
    "ataf_summary_accuracy_matches_predictions",
    "PASS"
    if np.isclose(
        ataf_accuracy,
        final_accuracy,
        atol=1e-10,
    )
    else "FAIL",
    f"{ataf_accuracy:.12f}",
)

record_check(
    "ataf_summary_macro_f1_matches_predictions",
    "PASS"
    if np.isclose(
        ataf_macro_f1,
        final_macro_f1,
        atol=1e-10,
    )
    else "FAIL",
    f"{ataf_macro_f1:.12f}",
)

verification_df = pd.DataFrame(
    verification_rows
)

verification_df.to_csv(
    VERIFICATION_PATH,
    index=False,
)

print(
    verification_df.to_string(
        index=False
    )
)

if (
    verification_df["status"]
    == "FAIL"
).any():

    fail(
        "One or more Priority 1 verification "
        "checks failed."
    )

passed(
    "All Priority 1 verification checks passed."
)


# ======================================================================
# CONFIGURATION
# ======================================================================

configuration = {
    "project":
        "EcoSense-AI v2",

    "experiment":
        "Priority 1 AST frozen-test predictions "
        "and paired AST-vs-ATAF comparison",

    "ast_baseline_directory":
        str(AST_BASELINE_DIR),

    "ataf_net_v2_ablation_test_directory":
        str(ATAF_NET_V2_ABLATION_TEST_DIR),

    "output_directory":
        str(OUTPUT_DIR),

    "ast_checkpoint":
        EXPECTED_AST_CHECKPOINT,

    "ast_dimension":
        EXPECTED_AST_DIM,

    "ast_pooling":
        "mean_pool_last_hidden_state",

    "ast_classifier_selection":
        "highest validation macro F1",

    "classifiers_reconstructed": [
        "logistic_regression",
        "linear_svm",
        "rbf_svm",
        "knn",
    ],

    "standardization":
        "StandardScaler fitted on training data only",

    "test_recordings":
        EXPECTED_TEST,

    "bootstrap_iterations":
        BOOTSTRAP_ITERATIONS,

    "random_state":
        RANDOM_STATE,

    "paired_difference_definition":
        "ATAF minus AST",

    "test_used_for_model_selection":
        False,

    "ast_parameters_trained":
        False,

    "new_ast_training":
        False,

    "new_ast_finetuning":
        False,

    "new_ataf_training":
        False,
}

with open(
    CONFIG_PATH,
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        configuration,
        file,
        indent=2,
    )


# ======================================================================
# REPORT
# ======================================================================

report_lines = [
    "EcoSense-AI v2 - Priority 1",
    "AST frozen-test predictions and paired AST-vs-ATAF comparison",
    "",
    "EXPERIMENT STATUS",
    "-----------------",
    "The AST representation and classifier-selection protocol were",
    "reconstructed from the frozen AST Baseline artifacts.",
    "No AST fine-tuning was performed.",
    "The AST classifier was selected using validation Macro-F1 only.",
    "The final ATAF predictions were loaded from the frozen ATAF-NET v2 Ablation Test",
    "held-out test evaluation artifact.",
    "",
    "FROZEN AST CONFIGURATION",
    "-------------------------",
    f"Checkpoint: {EXPECTED_AST_CHECKPOINT}",
    f"Representation dimension: {EXPECTED_AST_DIM}",
    "Pooling: mean_pool_last_hidden_state",
    f"Test recordings: {EXPECTED_TEST}",
    "",
    "AST RESULT REPRODUCTION",
    "-----------------------",
    f"Selected classifier: {selected_model_name}",
    f"AST test accuracy: {ast_accuracy:.6f}",
    f"AST test Macro-F1: {ast_macro_f1:.6f}",
    "",
    "FINAL ATAF RESULT",
    "-----------------",
    f"ATAF test accuracy: {ataf_accuracy:.6f}",
    f"ATAF test Macro-F1: {ataf_macro_f1:.6f}",
    "",
    "PAIRED TEST COMPARISON",
    "----------------------",
    f"ATAF - AST accuracy delta: {accuracy_delta:.6f}",
    f"Accuracy 95% CI: [{accuracy_ci_low:.6f}, {accuracy_ci_high:.6f}]",
    f"Accuracy paired bootstrap p: {accuracy_p_accuracy:.6f}",
    "",
    f"ATAF - AST Macro-F1 delta: {macro_f1_delta:.6f}",
    f"Macro-F1 95% CI: [{macro_f1_ci_low:.6f}, {macro_f1_ci_high:.6f}]",
    f"Macro-F1 paired bootstrap p: {macro_f1_p:.6f}",
    "",
    f"Exact McNemar p: {mcnemar_p:.6f}",
    f"Both correct: {both_correct}",
    f"AST correct / ATAF wrong: {ast_correct_ataf_wrong}",
    f"AST wrong / ATAF correct: {ast_wrong_ataf_correct}",
    f"Both wrong: {both_wrong}",
    f"Discordant pairs: {discordant}",
    "",
    "INTERPRETATION",
    "--------------",
    "These paired statistics compare predictions on the same frozen",
    "260-recording test set. They do not change model selection,",
    "training, tuning, or the previously reported held-out results.",
]

with open(
    REPORT_PATH,
    "w",
    encoding="utf-8",
) as file:

    file.write(
        "\n".join(report_lines)
        + "\n"
    )


# ======================================================================
# FINAL OUTPUT
# ======================================================================

section(
    "PRIORITY 1 COMPLETE"
)

print(
    f"AST predictions:\n"
    f"{AST_PREDICTIONS_PATH}"
)

print(
    f"Paired summary:\n"
    f"{PAIRED_SUMMARY_PATH}"
)

print(
    f"McNemar result:\n"
    f"{MCNEMAR_PATH}"
)

print(
    f"Accuracy bootstrap:\n"
    f"{BOOTSTRAP_ACCURACY_PATH}"
)

print(
    f"Macro-F1 bootstrap:\n"
    f"{BOOTSTRAP_MACRO_F1_PATH}"
)

print(
    f"Verification:\n"
    f"{VERIFICATION_PATH}"
)

print(
    f"Report:\n"
    f"{REPORT_PATH}"
)

print()
print(
    "Priority 1 is complete only if every verification check "
    "reports PASS."
)