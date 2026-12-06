
"""
EcoSense-AI v2 - Statistical Significance
STATISTICAL SIGNIFICANCE AND CONFIDENCE ANALYSIS

Purpose
-------
Quantify uncertainty and paired performance differences using ONLY
already-generated frozen test predictions.

This step does NOT:
    - retrain any model
    - tune any hyperparameter
    - perform model selection
    - regenerate model predictions
    - access raw audio
    - modify any previous experiment

Primary statistical comparison:
    ATAF-NET v2 Ablation Test final selected ATAF-NET model
    vs
    ATAF-NET v1 Test original ATAF-NET v1 model

Both predictions are paired because they correspond to the same
260 fixed test recordings.

Tests:
    1. McNemar exact test for paired accuracy difference.
    2. Paired nonparametric bootstrap for Macro-F1 difference.
    3. Paired nonparametric bootstrap for accuracy difference.
    4. Bootstrap 95% CI for final model accuracy.
    5. Bootstrap 95% CI for final model Macro-F1.
    6. Exact binomial test of final accuracy against 1/13 random chance.
    7. Descriptive reference to the previously reported AST baseline.

Important
---------
No new model predictions are generated in Statistical Significance.
"""

from pathlib import Path
import hashlib
import json
import random

import numpy as np
import pandas as pd

from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score


# ======================================================================
# CONFIGURATION
# ======================================================================

SEED = 42
N_BOOTSTRAP = 10000
ALPHA = 0.05

PROJECT_ROOT = Path(
    __import__("os").environ.get("ECOSENSE_ROOT", ".")
)

ANALYSIS_ROOT = PROJECT_ROOT / "datasets" / "analysis"

AST_BASELINE_DIR = ANALYSIS_ROOT / "ast_baseline"
ATAF_NET_V1_TEST_DIR = ANALYSIS_ROOT / "ataf_net_v1_test"
ATAF_NET_V2_ABLATION_TEST_DIR = (
    ANALYSIS_ROOT
    / "ataf_net_v2_ablation_test"
)

STATISTICAL_SIGNIFICANCE_DIR = (
    ANALYSIS_ROOT
    / "statistical_significance"
)

RESULT_DIR = STATISTICAL_SIGNIFICANCE_DIR / "results"
CONFIG_DIR = STATISTICAL_SIGNIFICANCE_DIR / "config"
LOG_DIR = STATISTICAL_SIGNIFICANCE_DIR / "logs"

for directory in [
    RESULT_DIR,
    CONFIG_DIR,
    LOG_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)


ATAF_NET_V1_TEST_PREDICTIONS = (
    ATAF_NET_V1_TEST_DIR
    / "results"
    / "ataf_net_v1_test_ataf_net_test_predictions.csv"
)

ATAF_NET_V2_ABLATION_TEST_PREDICTIONS = (
    ATAF_NET_V2_ABLATION_TEST_DIR
    / "results"
    / "ataf_net_v2_ablation_test_ataf_net_test_predictions.csv"
)

AST_BASELINE_SUMMARY = (
    AST_BASELINE_DIR
    / "results"
    / "ast_baseline_summary.csv"
)

AST_BASELINE_CLASSWISE = (
    AST_BASELINE_DIR
    / "results"
    / "test_classwise_performance.csv"
)

PAIRWISE_RESULTS = (
    RESULT_DIR
    / "paired_model_significance.csv"
)

BOOTSTRAP_RESULTS = (
    RESULT_DIR
    / "bootstrap_confidence_intervals.csv"
)

BOOTSTRAP_DISTRIBUTION = (
    RESULT_DIR
    / "bootstrap_distribution_summary.csv"
)

FINAL_CONFIDENCE = (
    RESULT_DIR
    / "final_model_confidence.csv"
)

AST_REFERENCE = (
    RESULT_DIR
    / "ast_reference_metrics.csv"
)

TEST_ALIGNMENT = (
    RESULT_DIR
    / "test_prediction_alignment.csv"
)

SOURCE_HASHES = (
    RESULT_DIR
    / "source_artifact_hashes.csv"
)

ARTIFACT_HASHES = (
    RESULT_DIR
    / "artifact_hashes.csv"
)

CONFIG_PATH = (
    CONFIG_DIR
    / "statistical_significance_config.json"
)

REPORT_PATH = (
    RESULT_DIR
    / "statistical_significance_report.txt"
)

EXPECTED_TEST = 260
NUM_CLASSES = 13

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


# ======================================================================
# UTILITIES
# ======================================================================

def banner(title):
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def passed(message):
    print(f"PASS: {message}")


def fail(message):
    raise RuntimeError(message)


def require(condition, message):
    if not condition:
        fail(message)


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_prediction_file(path, model_name):
    require(
        path.exists() and path.is_file(),
        f"{model_name} prediction file does not exist: {path}",
    )

    df = pd.read_csv(path)

    required = {
        "recording_id",
        "true_class",
        "predicted_class",
    }

    missing = sorted(required - set(df.columns))

    require(
        not missing,
        f"{model_name} prediction file missing columns: {missing}",
    )

    df = df[
        [
            "recording_id",
            "true_class",
            "predicted_class",
        ]
    ].copy()

    df["recording_id"] = df["recording_id"].astype(str)
    df["true_class"] = df["true_class"].astype(str)
    df["predicted_class"] = df["predicted_class"].astype(str)

    require(
        len(df) == EXPECTED_TEST,
        f"{model_name} prediction rows = {len(df)}, "
        f"expected {EXPECTED_TEST}.",
    )

    require(
        not df["recording_id"].duplicated().any(),
        f"{model_name} contains duplicate recording IDs.",
    )

    require(
        set(df["true_class"]) == set(EXPECTED_CLASSES),
        f"{model_name} true-class set does not match the expected 13 classes.",
    )

    return df


def metric_macro_f1(y_true, y_pred):
    return f1_score(
        y_true,
        y_pred,
        labels=EXPECTED_CLASSES,
        average="macro",
        zero_division=0,
    )


def paired_bootstrap_metric(
    merged,
    metric_fn,
    observed_delta,
    n_bootstrap,
    rng,
):
    n = len(merged)
    deltas = np.empty(n_bootstrap, dtype=np.float64)

    y_true = merged["true_class"].to_numpy()
    pred_a = merged["pred_a"].to_numpy()
    pred_b = merged["pred_b"].to_numpy()

    for i in range(n_bootstrap):
        indices = rng.integers(
            0,
            n,
            size=n,
        )

        yt = y_true[indices]
        pa = pred_a[indices]
        pb = pred_b[indices]

        deltas[i] = (
            metric_fn(yt, pb)
            - metric_fn(yt, pa)
        )

    lower = float(
        np.quantile(
            deltas,
            ALPHA / 2,
        )
    )

    upper = float(
        np.quantile(
            deltas,
            1 - ALPHA / 2,
        )
    )

    # Two-sided empirical bootstrap tail probability.
    extreme = np.sum(
        np.abs(deltas) >= abs(observed_delta)
    )

    p_value = float(
        (extreme + 1)
        / (n_bootstrap + 1)
    )

    return deltas, lower, upper, p_value


def bootstrap_single_metric(
    y_true,
    y_pred,
    metric_fn,
    n_bootstrap,
    rng,
):
    n = len(y_true)
    values = np.empty(
        n_bootstrap,
        dtype=np.float64,
    )

    for i in range(n_bootstrap):
        indices = rng.integers(
            0,
            n,
            size=n,
        )
        values[i] = metric_fn(
            y_true[indices],
            y_pred[indices],
        )

    lower = float(
        np.quantile(
            values,
            ALPHA / 2,
        )
    )

    upper = float(
        np.quantile(
            values,
            1 - ALPHA / 2,
        )
    )

    return values, lower, upper


# ======================================================================
# DIRECTORY / SOURCE VERIFICATION
# ======================================================================

banner("EcoSense-AI v2 - Statistical Significance")
print(
    "STATISTICAL SIGNIFICANCE AND CONFIDENCE ANALYSIS"
)
print(
    "No retraining, tuning, model selection, or new model inference is performed."
)
print(
    "The analysis uses already-frozen per-recording test predictions."
)

banner("SOURCE ARTIFACT VERIFICATION")

for path, description in [
    (
        ATAF_NET_V1_TEST_PREDICTIONS,
        "ATAF-NET v1 Test ATAF-NET v1 test predictions",
    ),
    (
        ATAF_NET_V2_ABLATION_TEST_PREDICTIONS,
        "ATAF-NET v2 Ablation Test final ATAF-NET test predictions",
    ),
    (
        AST_BASELINE_SUMMARY,
        "AST Baseline AST summary",
    ),
]:
    require(
        path.exists() and path.is_file(),
        f"{description} missing: {path}",
    )
    passed(
        f"{description} located."
    )

if AST_BASELINE_CLASSWISE.exists():
    passed(
        "AST Baseline AST class-wise test file located."
    )
else:
    print(
        "WARNING: AST Baseline AST class-wise file not found; "
        "AST reference will use the saved summary only."
    )


# ======================================================================
# SOURCE HASHING
# ======================================================================

banner("SOURCE ARTIFACT HASHING")

source_hash_rows = []

for name, path in [
    (
        "ataf_net_v1_test_test_predictions",
        ATAF_NET_V1_TEST_PREDICTIONS,
    ),
    (
        "ataf_net_v2_ablation_test_test_predictions",
        ATAF_NET_V2_ABLATION_TEST_PREDICTIONS,
    ),
    (
        "ast_summary",
        AST_BASELINE_SUMMARY,
    ),
]:
    source_hash_rows.append(
        {
            "artifact": name,
            "path": str(path),
            "sha256": sha256_file(path),
        }
    )

if AST_BASELINE_CLASSWISE.exists():
    source_hash_rows.append(
        {
            "artifact": "ast_classwise",
            "path": str(AST_BASELINE_CLASSWISE),
            "sha256": sha256_file(AST_BASELINE_CLASSWISE),
        }
    )

pd.DataFrame(source_hash_rows).to_csv(
    SOURCE_HASHES,
    index=False,
)

passed(
    f"Source hashes saved:\n{SOURCE_HASHES}"
)


# ======================================================================
# LOAD PREDICTIONS
# ======================================================================

banner("LOADING FROZEN TEST PREDICTIONS")

v1_df = load_prediction_file(
    ATAF_NET_V1_TEST_PREDICTIONS,
    "ATAF-NET v1 Test ATAF-NET v1",
)

final_df = load_prediction_file(
    ATAF_NET_V2_ABLATION_TEST_PREDICTIONS,
    "ATAF-NET v2 Ablation Test final ATAF-NET",
)

passed(
    "ATAF-NET v1 Test prediction file contains exactly 260 recordings."
)
passed(
    "ATAF-NET v2 Ablation Test prediction file contains exactly 260 recordings."
)


# ======================================================================
# TEST IDENTITY ALIGNMENT
# ======================================================================

banner("TEST PREDICTION IDENTITY ALIGNMENT")

v1_ids = set(v1_df["recording_id"])
final_ids = set(final_df["recording_id"])

require(
    v1_ids == final_ids,
    "ATAF-NET v1 Test and ATAF-NET v2 Ablation Test recording IDs are not identical.",
)

merged = v1_df.merge(
    final_df,
    on="recording_id",
    suffixes=("_v1", "_final"),
    how="inner",
    validate="one_to_one",
)

require(
    len(merged) == EXPECTED_TEST,
    "Paired prediction table does not contain all 260 recordings.",
)

require(
    np.all(
        merged["true_class_v1"].to_numpy()
        == merged["true_class_final"].to_numpy()
    ),
    "Ground-truth labels differ between the two prediction files.",
)

require(
    set(merged["true_class_v1"])
    == set(EXPECTED_CLASSES),
    "Paired test set does not contain the expected 13 classes.",
)

passed(
    "ATAF-NET v1 Test and ATAF-NET v2 Ablation Test contain exactly the same 260 test recording IDs."
)
passed(
    "Ground-truth labels are identical for all paired recordings."
)


# Save a compact alignment record.
alignment_df = pd.DataFrame(
    {
        "test_recordings": [EXPECTED_TEST],
        "ataf_net_v1_test_unique_ids": [len(v1_ids)],
        "ataf_net_v2_ablation_test_unique_ids": [len(final_ids)],
        "paired_recordings": [len(merged)],
        "ground_truth_mismatches": [
            int(
                np.sum(
                    merged["true_class_v1"].to_numpy()
                    != merged["true_class_final"].to_numpy()
                )
            )
        ],
    }
)

alignment_df.to_csv(
    TEST_ALIGNMENT,
    index=False,
)

passed(
    f"Prediction alignment saved:\n{TEST_ALIGNMENT}"
)


# ======================================================================
# OBSERVED PAIRED PERFORMANCE
# ======================================================================

banner("OBSERVED PAIRED PERFORMANCE")

y_true = merged["true_class_v1"].to_numpy()
pred_v1 = merged["predicted_class_v1"].to_numpy()
pred_final = merged["predicted_class_final"].to_numpy()

acc_v1 = float(
    accuracy_score(
        y_true,
        pred_v1,
    )
)

acc_final = float(
    accuracy_score(
        y_true,
        pred_final,
    )
)

f1_v1 = float(
    metric_macro_f1(
        y_true,
        pred_v1,
    )
)

f1_final = float(
    metric_macro_f1(
        y_true,
        pred_final,
    )
)

accuracy_delta = acc_final - acc_v1
macro_f1_delta = f1_final - f1_v1

print(
    f"ATAF-NET v1 Test ATAF-NET v1 accuracy: {acc_v1:.6f}"
)
print(
    f"ATAF-NET v2 Ablation Test final ATAF-NET accuracy: {acc_final:.6f}"
)
print(
    f"Accuracy delta (final - v1): {accuracy_delta:.6f}"
)

print(
    f"ATAF-NET v1 Test ATAF-NET v1 Macro-F1: {f1_v1:.6f}"
)
print(
    f"ATAF-NET v2 Ablation Test final ATAF-NET Macro-F1: {f1_final:.6f}"
)
print(
    f"Macro-F1 delta (final - v1): {macro_f1_delta:.6f}"
)


# ======================================================================
# MCNEMAR EXACT TEST
# ======================================================================

banner("MCNEMAR EXACT TEST - PAIRED ACCURACY")

v1_correct = (
    pred_v1 == y_true
)

final_correct = (
    pred_final == y_true
)

both_correct = int(
    np.sum(
        v1_correct
        & final_correct
    )
)

v1_only_correct = int(
    np.sum(
        v1_correct
        & ~final_correct
    )
)

final_only_correct = int(
    np.sum(
        ~v1_correct
        & final_correct
    )
)

both_wrong = int(
    np.sum(
        ~v1_correct
        & ~final_correct
    )
)

discordant = (
    v1_only_correct
    + final_only_correct
)

if discordant == 0:
    mcnemar_p = 1.0
else:
    exact_binom = binomtest(
        min(
            v1_only_correct,
            final_only_correct,
        ),
        n=discordant,
        p=0.5,
        alternative="two-sided",
    )
    mcnemar_p = float(
        exact_binom.pvalue
    )

print(
    f"Both models correct: {both_correct}"
)
print(
    f"v1 correct / final wrong: {v1_only_correct}"
)
print(
    f"v1 wrong / final correct: {final_only_correct}"
)
print(
    f"Both models wrong: {both_wrong}"
)
print(
    f"Discordant pairs: {discordant}"
)
print(
    f"McNemar exact p-value: {mcnemar_p:.6f}"
)

mcnemar_interpretation = (
    "statistically significant paired accuracy difference"
    if mcnemar_p < ALPHA
    else
    "no statistically significant paired accuracy difference"
)

print(
    f"Interpretation: {mcnemar_interpretation} at alpha={ALPHA:.2f}."
)


# ======================================================================
# PAIRED BOOTSTRAP
# ======================================================================

banner("PAIRED NONPARAMETRIC BOOTSTRAP")

rng = np.random.default_rng(SEED)

acc_metric = lambda yt, yp: accuracy_score(
    yt,
    yp,
)

accuracy_bootstrap, acc_ci_low, acc_ci_high, acc_bootstrap_p = (
    paired_bootstrap_metric(
        merged.rename(
            columns={
                "true_class_v1": "true_class",
                "predicted_class_v1": "pred_a",
                "predicted_class_final": "pred_b",
            }
        ),
        acc_metric,
        accuracy_delta,
        N_BOOTSTRAP,
        rng,
    )
)

f1_bootstrap, f1_ci_low, f1_ci_high, f1_bootstrap_p = (
    paired_bootstrap_metric(
        merged.rename(
            columns={
                "true_class_v1": "true_class",
                "predicted_class_v1": "pred_a",
                "predicted_class_final": "pred_b",
            }
        ),
        metric_macro_f1,
        macro_f1_delta,
        N_BOOTSTRAP,
        rng,
    )
)

print(
    f"Paired bootstrap replicates: {N_BOOTSTRAP}"
)
print(
    f"Accuracy delta 95% CI: "
    f"[{acc_ci_low:.6f}, {acc_ci_high:.6f}]"
)
print(
    f"Paired bootstrap accuracy p-value: "
    f"{acc_bootstrap_p:.6f}"
)
print(
    f"Macro-F1 delta 95% CI: "
    f"[{f1_ci_low:.6f}, {f1_ci_high:.6f}]"
)
print(
    f"Paired bootstrap Macro-F1 p-value: "
    f"{f1_bootstrap_p:.6f}"
)


# ======================================================================
# FINAL MODEL BOOTSTRAP CONFIDENCE INTERVALS
# ======================================================================

banner("FINAL MODEL BOOTSTRAP CONFIDENCE INTERVALS")

final_accuracy_bootstrap, final_acc_ci_low, final_acc_ci_high = (
    bootstrap_single_metric(
        y_true,
        pred_final,
        acc_metric,
        N_BOOTSTRAP,
        rng,
    )
)

final_f1_bootstrap, final_f1_ci_low, final_f1_ci_high = (
    bootstrap_single_metric(
        y_true,
        pred_final,
        metric_macro_f1,
        N_BOOTSTRAP,
        rng,
    )
)

print(
    f"Final accuracy: {acc_final:.6f}"
)
print(
    f"Final accuracy 95% bootstrap CI: "
    f"[{final_acc_ci_low:.6f}, {final_acc_ci_high:.6f}]"
)
print(
    f"Final Macro-F1: {f1_final:.6f}"
)
print(
    f"Final Macro-F1 95% bootstrap CI: "
    f"[{final_f1_ci_low:.6f}, {final_f1_ci_high:.6f}]"
)


# ======================================================================
# EXACT TEST AGAINST RANDOM-CHANCE ACCURACY
# ======================================================================

banner("EXACT BINOMIAL TEST AGAINST RANDOM-CHANCE ACCURACY")

chance_accuracy = 1.0 / NUM_CLASSES
correct_final = int(
    np.sum(final_correct)
)

chance_test = binomtest(
    correct_final,
    n=EXPECTED_TEST,
    p=chance_accuracy,
    alternative="greater",
)

chance_p = float(
    chance_test.pvalue
)

print(
    f"Final correct predictions: {correct_final}/{EXPECTED_TEST}"
)
print(
    f"Random-chance accuracy for {NUM_CLASSES} classes: "
    f"{chance_accuracy:.6f}"
)
print(
    f"Exact binomial p-value: {chance_p:.12g}"
)

if chance_p < ALPHA:
    print(
        f"Interpretation: final accuracy is significantly above "
        f"random chance at alpha={ALPHA:.2f}."
    )
else:
    print(
        f"Interpretation: final accuracy is not significantly above "
        f"random chance at alpha={ALPHA:.2f}."
    )


# ======================================================================
# AST DESCRIPTIVE REFERENCE
# ======================================================================

banner("AST BASELINE DESCRIPTIVE REFERENCE")

ast_summary = pd.read_csv(
    AST_BASELINE_SUMMARY
)

require(
    len(ast_summary) == 1,
    "AST Baseline AST summary must contain exactly one row.",
)

ast_row = ast_summary.iloc[0]

ast_reference_accuracy = float(
    ast_row["test_accuracy"]
)

ast_reference_macro_f1 = float(
    ast_row["test_macro_f1"]
)

print(
    f"AST test accuracy (saved AST Baseline result): "
    f"{ast_reference_accuracy:.6f}"
)
print(
    f"AST test Macro-F1 (saved AST Baseline result): "
    f"{ast_reference_macro_f1:.6f}"
)
print(
    "NOTE: Statistical Significance does not rerun AST inference."
)
print(
    "A paired AST-vs-ATAF significance test is not performed here "
    "because AST Baseline did not persist per-recording AST predictions."
)

ast_reference_df = pd.DataFrame(
    [
        {
            "model": "AST",
            "source_step": 27,
            "test_accuracy": ast_reference_accuracy,
            "test_macro_f1": ast_reference_macro_f1,
            "paired_significance_test_performed": False,
            "reason": (
                "Per-recording AST predictions were not persisted in AST Baseline."
            ),
        },
        {
            "model": "ATAF-NET final",
            "source_step": 46,
            "test_accuracy": acc_final,
            "test_macro_f1": f1_final,
            "paired_significance_test_performed": True,
            "reason": (
                "ATAF-NET v2 Ablation Test per-recording predictions are available."
            ),
        },
    ]
)

ast_reference_df.to_csv(
    AST_REFERENCE,
    index=False,
)


# ======================================================================
# SAVE NUMERICAL RESULTS
# ======================================================================

banner("SAVING STATISTICAL RESULTS")

pairwise_df = pd.DataFrame(
    [
        {
            "comparison": "Final_vs_ataf_net_v1_test_v1",
            "n_test": EXPECTED_TEST,
            "accuracy_ataf_net_v1_test_v1": acc_v1,
            "accuracy_ataf_net_v2_ablation_test_final": acc_final,
            "accuracy_delta_final_minus_v1": accuracy_delta,
            "macro_f1_ataf_net_v1_test_v1": f1_v1,
            "macro_f1_ataf_net_v2_ablation_test_final": f1_final,
            "macro_f1_delta_final_minus_v1": macro_f1_delta,
            "both_correct": both_correct,
            "v1_only_correct": v1_only_correct,
            "final_only_correct": final_only_correct,
            "both_wrong": both_wrong,
            "mcnemar_exact_p": mcnemar_p,
            "mcnemar_alpha": ALPHA,
            "mcnemar_significant": bool(
                mcnemar_p < ALPHA
            ),
            "paired_bootstrap_accuracy_p": acc_bootstrap_p,
            "paired_bootstrap_accuracy_ci_low": acc_ci_low,
            "paired_bootstrap_accuracy_ci_high": acc_ci_high,
            "paired_bootstrap_macro_f1_p": f1_bootstrap_p,
            "paired_bootstrap_macro_f1_ci_low": f1_ci_low,
            "paired_bootstrap_macro_f1_ci_high": f1_ci_high,
            "bootstrap_replicates": N_BOOTSTRAP,
        }
    ]
)

pairwise_df.to_csv(
    PAIRWISE_RESULTS,
    index=False,
)

bootstrap_df = pd.DataFrame(
    [
        {
            "metric": "accuracy_final",
            "observed": acc_final,
            "ci_lower_95": final_acc_ci_low,
            "ci_upper_95": final_acc_ci_high,
            "bootstrap_replicates": N_BOOTSTRAP,
        },
        {
            "metric": "macro_f1_final",
            "observed": f1_final,
            "ci_lower_95": final_f1_ci_low,
            "ci_upper_95": final_f1_ci_high,
            "bootstrap_replicates": N_BOOTSTRAP,
        },
        {
            "metric": "accuracy_delta_final_minus_v1",
            "observed": accuracy_delta,
            "ci_lower_95": acc_ci_low,
            "ci_upper_95": acc_ci_high,
            "bootstrap_replicates": N_BOOTSTRAP,
        },
        {
            "metric": "macro_f1_delta_final_minus_v1",
            "observed": macro_f1_delta,
            "ci_lower_95": f1_ci_low,
            "ci_upper_95": f1_ci_high,
            "bootstrap_replicates": N_BOOTSTRAP,
        },
    ]
)

bootstrap_df.to_csv(
    BOOTSTRAP_RESULTS,
    index=False,
)

distribution_df = pd.DataFrame(
    {
        "bootstrap_sample": np.arange(
            1,
            N_BOOTSTRAP + 1,
        ),
        "accuracy_delta_final_minus_v1": accuracy_bootstrap,
        "macro_f1_delta_final_minus_v1": f1_bootstrap,
        "final_accuracy": final_accuracy_bootstrap,
        "final_macro_f1": final_f1_bootstrap,
    }
)

distribution_df.to_csv(
    BOOTSTRAP_DISTRIBUTION,
    index=False,
)

final_confidence_df = pd.DataFrame(
    [
        {
            "model": "ATAF-NET final",
            "n_test": EXPECTED_TEST,
            "correct": correct_final,
            "accuracy": acc_final,
            "accuracy_ci95_lower": final_acc_ci_low,
            "accuracy_ci95_upper": final_acc_ci_high,
            "macro_f1": f1_final,
            "macro_f1_ci95_lower": final_f1_ci_low,
            "macro_f1_ci95_upper": final_f1_ci_high,
            "chance_accuracy": chance_accuracy,
            "exact_binomial_chance_p": chance_p,
            "bootstrap_replicates": N_BOOTSTRAP,
        }
    ]
)

final_confidence_df.to_csv(
    FINAL_CONFIDENCE,
    index=False,
)


# ======================================================================
# REPORT
# ======================================================================

report_lines = [
    "EcoSense-AI v2 - Statistical Significance",
    "STATISTICAL SIGNIFICANCE AND CONFIDENCE ANALYSIS",
    "",
    "Primary paired comparison:",
    "ATAF-NET v2 Ablation Test final ATAF-NET vs ATAF-NET v1 Test ATAF-NET v1",
    "",
    f"Test recordings: {EXPECTED_TEST}",
    f"ATAF-NET v1 Test v1 accuracy: {acc_v1:.6f}",
    f"ATAF-NET v2 Ablation Test final accuracy: {acc_final:.6f}",
    f"Accuracy delta: {accuracy_delta:.6f}",
    f"ATAF-NET v1 Test v1 Macro-F1: {f1_v1:.6f}",
    f"ATAF-NET v2 Ablation Test final Macro-F1: {f1_final:.6f}",
    f"Macro-F1 delta: {macro_f1_delta:.6f}",
    "",
    "McNemar exact test:",
    f"Both correct: {both_correct}",
    f"v1 correct/final wrong: {v1_only_correct}",
    f"v1 wrong/final correct: {final_only_correct}",
    f"Both wrong: {both_wrong}",
    f"McNemar p-value: {mcnemar_p:.12g}",
    f"McNemar significant at alpha=0.05: {mcnemar_p < ALPHA}",
    "",
    "Paired bootstrap:",
    f"Replicates: {N_BOOTSTRAP}",
    f"Accuracy delta 95% CI: [{acc_ci_low:.6f}, {acc_ci_high:.6f}]",
    f"Accuracy bootstrap p-value: {acc_bootstrap_p:.12g}",
    f"Macro-F1 delta 95% CI: [{f1_ci_low:.6f}, {f1_ci_high:.6f}]",
    f"Macro-F1 bootstrap p-value: {f1_bootstrap_p:.12g}",
    "",
    "Final ATAF-NET confidence intervals:",
    f"Accuracy 95% CI: [{final_acc_ci_low:.6f}, {final_acc_ci_high:.6f}]",
    f"Macro-F1 95% CI: [{final_f1_ci_low:.6f}, {final_f1_ci_high:.6f}]",
    "",
    "Exact binomial test against random chance:",
    f"Chance accuracy: {chance_accuracy:.6f}",
    f"Correct: {correct_final}/{EXPECTED_TEST}",
    f"P-value: {chance_p:.12g}",
    "",
    "AST descriptive reference:",
    f"AST test accuracy: {ast_reference_accuracy:.6f}",
    f"AST test Macro-F1: {ast_reference_macro_f1:.6f}",
    "No AST paired significance test was performed because",
    "AST Baseline did not persist per-recording AST predictions.",
    "",
    "Test data policy:",
    "No new inference was performed.",
    "No retraining was performed.",
    "No tuning was performed.",
    "No model selection was performed.",
    "Only already-saved test predictions were statistically analyzed.",
]

REPORT_PATH.write_text(
    "\n".join(report_lines),
    encoding="utf-8",
)

passed(
    f"Statistical report saved:\n{REPORT_PATH}"
)


# ======================================================================
# CONFIGURATION
# ======================================================================

config = {
    "step": 47,
    "experiment": (
        "Statistical Significance and Confidence Analysis"
    ),
    "seed": SEED,
    "bootstrap_replicates": N_BOOTSTRAP,
    "alpha": ALPHA,
    "test_recordings": EXPECTED_TEST,
    "primary_comparison": {
        "model_a": "ATAF-NET v1 Test ATAF-NET v1",
        "model_b": "ATAF-NET v2 Ablation Test final ATAF-NET",
        "paired_test": "McNemar exact test",
        "macro_f1_test": "paired nonparametric bootstrap",
        "accuracy_test": "paired nonparametric bootstrap",
    },
    "final_model": {
        "test_accuracy": acc_final,
        "test_macro_f1": f1_final,
        "accuracy_bootstrap_ci95": [
            final_acc_ci_low,
            final_acc_ci_high,
        ],
        "macro_f1_bootstrap_ci95": [
            final_f1_ci_low,
            final_f1_ci_high,
        ],
    },
    "chance_test": {
        "classes": NUM_CLASSES,
        "chance_accuracy": chance_accuracy,
        "exact_binomial_p": chance_p,
    },
    "test_policy": {
        "new_inference": False,
        "retraining": False,
        "tuning": False,
        "model_selection": False,
    },
    "artifacts": {
        "paired_results": str(PAIRWISE_RESULTS),
        "bootstrap_results": str(BOOTSTRAP_RESULTS),
        "final_confidence": str(FINAL_CONFIDENCE),
        "ast_reference": str(AST_REFERENCE),
        "alignment": str(TEST_ALIGNMENT),
        "report": str(REPORT_PATH),
    },
}

with open(
    CONFIG_PATH,
    "w",
    encoding="utf-8",
) as handle:
    json.dump(
        config,
        handle,
        indent=4,
    )

passed(
    f"Statistical Significance configuration saved:\n{CONFIG_PATH}"
)


# ======================================================================
# ARTIFACT HASHING
# ======================================================================

banner("Statistical Significance ARTIFACT HASHING")

artifact_paths = [
    ("paired_results", PAIRWISE_RESULTS),
    ("bootstrap_results", BOOTSTRAP_RESULTS),
    ("bootstrap_distribution", BOOTSTRAP_DISTRIBUTION),
    ("final_confidence", FINAL_CONFIDENCE),
    ("ast_reference", AST_REFERENCE),
    ("alignment", TEST_ALIGNMENT),
    ("report", REPORT_PATH),
    ("configuration", CONFIG_PATH),
]

artifact_hash_rows = []

for name, path in artifact_paths:
    require(
        path.exists(),
        f"Expected Statistical Significance artifact missing: {path}",
    )
    artifact_hash_rows.append(
        {
            "artifact": name,
            "path": str(path),
            "sha256": sha256_file(path),
        }
    )

pd.DataFrame(artifact_hash_rows).to_csv(
    ARTIFACT_HASHES,
    index=False,
)

passed(
    f"Artifact hashes saved:\n{ARTIFACT_HASHES}"
)


# ======================================================================
# FINAL VERIFICATION
# ======================================================================

banner("FINAL Statistical Significance VERIFICATION")

require(
    len(merged) == EXPECTED_TEST,
    "Final paired prediction count is not 260.",
)

require(
    abs(acc_final - (correct_final / EXPECTED_TEST))
    < 1e-12,
    "Final accuracy consistency check failed.",
)

require(
    np.isfinite(
        [
            acc_v1,
            acc_final,
            f1_v1,
            f1_final,
            mcnemar_p,
            acc_bootstrap_p,
            f1_bootstrap_p,
            final_acc_ci_low,
            final_acc_ci_high,
            final_f1_ci_low,
            final_f1_ci_high,
            chance_p,
        ]
    ).all(),
    "Non-finite statistical result detected.",
)

passed(
    "Exactly 260 paired test predictions verified."
)
passed(
    "Ground-truth labels aligned exactly."
)
passed(
    "McNemar exact test completed."
)
passed(
    "Paired bootstrap analysis completed."
)
passed(
    "Final-model bootstrap confidence intervals completed."
)
passed(
    "Exact binomial chance test completed."
)
passed(
    "No new model inference was performed."
)
passed(
    "No retraining, tuning, or model selection was performed."
)

print()
print("=" * 78)
print("Statistical Significance FINAL RESULT")
print("=" * 78)
print(
    "STATISTICAL SIGNIFICANCE AND CONFIDENCE ANALYSIS COMPLETE"
)
print()
print(
    f"Final ATAF-NET test accuracy: {acc_final:.6f}"
)
print(
    f"Final ATAF-NET test Macro-F1: {f1_final:.6f}"
)
print(
    f"Accuracy delta vs v1: {accuracy_delta:.6f}"
)
print(
    f"Macro-F1 delta vs v1: {macro_f1_delta:.6f}"
)
print(
    f"McNemar exact p-value: {mcnemar_p:.6f}"
)
print(
    f"Paired bootstrap Macro-F1 p-value: {f1_bootstrap_p:.6f}"
)
print(
    f"Final accuracy 95% CI: "
    f"[{final_acc_ci_low:.6f}, {final_acc_ci_high:.6f}]"
)
print(
    f"Final Macro-F1 95% CI: "
    f"[{final_f1_ci_low:.6f}, {final_f1_ci_high:.6f}]"
)
print()
print(
    f"Output directory:\n{STATISTICAL_SIGNIFICANCE_DIR}"
)
print()
print("=" * 78)
print("Statistical Significance COMPLETE")
print("=" * 78)
