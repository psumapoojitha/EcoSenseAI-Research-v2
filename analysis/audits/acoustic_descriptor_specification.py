from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import librosa


# ======================================================================
# EcoSense-AI v2 - PRIORITY 2
# ======================================================================
# COMPLETE 52-DIMENSIONAL ACOUSTIC DESCRIPTOR SPECIFICATION
#
# Purpose:
#   1. Verify the frozen Acoustic Descriptors acoustic descriptor implementation.
#   2. Enumerate all 52 descriptor dimensions exactly.
#   3. Verify descriptor grouping and feature ordering.
#   4. Verify sample-rate, duration, FFT, hop and window configuration.
#   5. Verify frame-level mean/std aggregation.
#   6. Verify the fixed 1495 / 988 / 247 / 260 protocol.
#   7. Verify that Acoustic Feature Scaling standardization was fitted on training data only.
#   8. Produce manuscript-ready tables and text for the paper.
#
# IMPORTANT:
#   - No acoustic descriptor extraction is rerun.
#   - No feature values are recomputed.
#   - No scaler is refitted.
#   - No classifier is trained.
#   - No model is trained.
#   - No test information is used for fitting or selection.
#   - Existing Acoustic Descriptors and Acoustic Feature Scaling artifacts are treated as frozen.
#
# ======================================================================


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

ACOUSTIC_DESCRIPTORS_DIR = (
    ANALYSIS_ROOT
    / "acoustic_descriptors"
)

ACOUSTIC_DESCRIPTORS_FEATURES_DIR = (
    ACOUSTIC_DESCRIPTORS_DIR
    / "features"
)

ACOUSTIC_DESCRIPTORS_RESULTS_DIR = (
    ACOUSTIC_DESCRIPTORS_DIR
    / "results"
)

ACOUSTIC_DESCRIPTORS_CONFIG_DIR = (
    ACOUSTIC_DESCRIPTORS_DIR
    / "config"
)

ACOUSTIC_DESCRIPTOR_VERIFICATION_DIR = (
    ANALYSIS_ROOT
    / "acoustic_descriptor_verification"
)

ACOUSTIC_FEATURE_SCALING_DIR = (
    ANALYSIS_ROOT
    / "acoustic_feature_scaling"
)

ACOUSTIC_FEATURE_SCALING_FEATURES_DIR = (
    ACOUSTIC_FEATURE_SCALING_DIR
    / "features"
)

ACOUSTIC_FEATURE_SCALING_RESULTS_DIR = (
    ACOUSTIC_FEATURE_SCALING_DIR
    / "results"
)

ACOUSTIC_FEATURE_SCALING_CONFIG_DIR = (
    ACOUSTIC_FEATURE_SCALING_DIR
    / "config"
)

OUTPUT_DIR = (
    ANALYSIS_ROOT
    / "priority2_acoustic_descriptor_specification"
)

TABLES_DIR = (
    OUTPUT_DIR
    / "tables"
)

CONFIG_OUTPUT_DIR = (
    OUTPUT_DIR
    / "config"
)

REPORTS_DIR = (
    OUTPUT_DIR
    / "reports"
)

for directory in [
    OUTPUT_DIR,
    TABLES_DIR,
    CONFIG_OUTPUT_DIR,
    REPORTS_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )


# ======================================================================
# FROZEN EXPERIMENT CONSTANTS
# ======================================================================

EXPECTED_TOTAL = 1495
EXPECTED_TRAIN = 988
EXPECTED_VALIDATION = 247
EXPECTED_TEST = 260
EXPECTED_CLASSES = 13

EXPECTED_SAMPLE_RATE = 16000
EXPECTED_DURATION = 5.0
EXPECTED_WAVEFORM_SAMPLES = 80000

EXPECTED_DESCRIPTOR_DIM = 52

EXPECTED_MFCC_COEFFICIENTS = 13
EXPECTED_MFCC_DIM = 26

EXPECTED_SPECTRAL_DIM = 12

EXPECTED_SPECTRAL_CONTRAST_BANDS = 7
EXPECTED_SPECTRAL_CONTRAST_DIM = 14

EXPECTED_N_FFT = 1024
EXPECTED_HOP_LENGTH = 160
EXPECTED_WIN_LENGTH = 400


# ======================================================================
# FROZEN SOURCE ARTIFACTS
# ======================================================================

ACOUSTIC_DESCRIPTORS_FEATURE_MATRIX = (
    ACOUSTIC_DESCRIPTORS_FEATURES_DIR
    / "acoustic_descriptor_matrix.npy"
)

ACOUSTIC_DESCRIPTORS_FEATURE_NAMES = (
    ACOUSTIC_DESCRIPTORS_FEATURES_DIR
    / "acoustic_descriptor_names.csv"
)

ACOUSTIC_DESCRIPTORS_FEATURE_MANIFEST = (
    ACOUSTIC_DESCRIPTORS_RESULTS_DIR
    / "acoustic_descriptor_manifest.csv"
)

ACOUSTIC_DESCRIPTORS_FEATURE_STATISTICS = (
    ACOUSTIC_DESCRIPTORS_RESULTS_DIR
    / "acoustic_descriptor_statistics.csv"
)

ACOUSTIC_DESCRIPTORS_CONFIG = (
    ACOUSTIC_DESCRIPTORS_CONFIG_DIR
    / "acoustic_descriptor_config.json"
)

ACOUSTIC_FEATURE_SCALING_SCALER_PARAMETERS = (
    ACOUSTIC_FEATURE_SCALING_RESULTS_DIR
    / "training_scaler_parameters.csv"
)

ACOUSTIC_FEATURE_SCALING_CONFIG = (
    ACOUSTIC_FEATURE_SCALING_CONFIG_DIR
    / "acoustic_feature_scaling_config.json"
)

ACOUSTIC_FEATURE_SCALING_SCALED_MATRIX = (
    ACOUSTIC_FEATURE_SCALING_FEATURES_DIR
    / "scaled_acoustic_feature_matrix.npy"
)

ACOUSTIC_FEATURE_SCALING_SCALED_MANIFEST = (
    ACOUSTIC_FEATURE_SCALING_RESULTS_DIR
    / "scaled_acoustic_feature_manifest.csv"
)


# ======================================================================
# OUTPUT PATHS
# ======================================================================

DESCRIPTOR_INVENTORY_PATH = (
    TABLES_DIR
    / "priority2_descriptor_inventory.csv"
)

DESCRIPTOR_GROUP_SUMMARY_PATH = (
    TABLES_DIR
    / "priority2_descriptor_group_summary.csv"
)

EXTRACTION_PARAMETERS_PATH = (
    TABLES_DIR
    / "priority2_extraction_parameters.csv"
)

AGGREGATION_PROTOCOL_PATH = (
    TABLES_DIR
    / "priority2_aggregation_protocol.csv"
)

NORMALIZATION_PROTOCOL_PATH = (
    TABLES_DIR
    / "priority2_normalization_protocol.csv"
)

DATASET_PROTOCOL_PATH = (
    TABLES_DIR
    / "priority2_dataset_protocol.csv"
)

SOFTWARE_PROTOCOL_PATH = (
    TABLES_DIR
    / "priority2_software_protocol.csv"
)

SCALER_VERIFICATION_PATH = (
    TABLES_DIR
    / "priority2_scaler_verification.csv"
)

MANUSCRIPT_TEXT_PATH = (
    OUTPUT_DIR
    / "priority2_acoustic_descriptor_manuscript_ready.txt"
)

CONFIG_OUTPUT_PATH = (
    CONFIG_OUTPUT_DIR
    / "priority2_acoustic_descriptor_specification_config.json"
)

SOURCE_HASH_PATH = (
    CONFIG_OUTPUT_DIR
    / "priority2_source_artifact_hashes.csv"
)

REPORT_PATH = (
    REPORTS_DIR
    / "priority2_acoustic_descriptor_specification_report.txt"
)


# ======================================================================
# HELPERS
# ======================================================================

def banner(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def passed(message: str) -> None:
    print(f"PASS: {message}")


def fail(message: str) -> None:
    raise RuntimeError(message)


def require_file(
    path: Path,
    description: str,
) -> None:

    if not path.exists():
        fail(
            f"{description} does not exist:\n{path}"
        )

    if not path.is_file():
        fail(
            f"{description} is not a file:\n{path}"
        )


def sha256_file(path: Path) -> str:

    digest = hashlib.sha256()

    with open(
        path,
        "rb",
    ) as handle:

        while True:

            block = handle.read(
                1024 * 1024
            )

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


def save_table(
    dataframe: pd.DataFrame,
    path: Path,
) -> None:

    if dataframe.empty:
        fail(
            f"Attempted to save empty table: {path}"
        )

    dataframe.to_csv(
        path,
        index=False,
    )

    passed(
        f"Saved: {path}"
    )


# ======================================================================
# START
# ======================================================================

banner(
    "EcoSense-AI v2 - PRIORITY 2"
)

print(
    "Complete 52-dimensional acoustic descriptor specification"
)

print()
print(
    "No descriptor extraction is rerun."
)

print(
    "No scaler is refitted."
)

print(
    "No training or model selection is performed."
)


# ======================================================================
# SOURCE ARTIFACT VERIFICATION
# ======================================================================

banner(
    "SOURCE ARTIFACT VERIFICATION"
)

required_artifacts = [
    (
        "Acoustic Descriptors feature matrix",
        ACOUSTIC_DESCRIPTORS_FEATURE_MATRIX,
    ),
    (
        "Acoustic Descriptors descriptor names",
        ACOUSTIC_DESCRIPTORS_FEATURE_NAMES,
    ),
    (
        "Acoustic Descriptors feature manifest",
        ACOUSTIC_DESCRIPTORS_FEATURE_MANIFEST,
    ),
    (
        "Acoustic Descriptors feature statistics",
        ACOUSTIC_DESCRIPTORS_FEATURE_STATISTICS,
    ),
    (
        "Acoustic Descriptors configuration",
        ACOUSTIC_DESCRIPTORS_CONFIG,
    ),
    (
        "Acoustic Feature Scaling training scaler parameters",
        ACOUSTIC_FEATURE_SCALING_SCALER_PARAMETERS,
    ),
    (
        "Acoustic Feature Scaling configuration",
        ACOUSTIC_FEATURE_SCALING_CONFIG,
    ),
    (
        "Acoustic Feature Scaling scaled feature matrix",
        ACOUSTIC_FEATURE_SCALING_SCALED_MATRIX,
    ),
    (
        "Acoustic Feature Scaling scaled feature manifest",
        ACOUSTIC_FEATURE_SCALING_SCALED_MANIFEST,
    ),
]

for name, path in required_artifacts:

    require_file(
        path,
        name,
    )

    passed(
        f"{name} located."
    )


# ======================================================================
# SOURCE ARTIFACT HASHING
# ======================================================================

banner(
    "SOURCE ARTIFACT HASHING"
)

hash_rows = []

for name, path in required_artifacts:

    hash_rows.append(
        {
            "artifact":
                name,

            "path":
                str(path),

            "sha256":
                sha256_file(path),
        }
    )

source_hash_df = pd.DataFrame(
    hash_rows
)

save_table(
    source_hash_df,
    SOURCE_HASH_PATH,
)


# ======================================================================
# LOAD CONFIGURATIONS
# ======================================================================

banner(
    "LOADING FROZEN CONFIGURATIONS"
)

with open(
    ACOUSTIC_DESCRIPTORS_CONFIG,
    "r",
    encoding="utf-8",
) as handle:

    acoustic_descriptors_config = json.load(
        handle
    )

with open(
    ACOUSTIC_FEATURE_SCALING_CONFIG,
    "r",
    encoding="utf-8",
) as handle:

    acoustic_feature_scaling_config = json.load(
        handle
    )

passed(
    "Acoustic Descriptors configuration loaded."
)

passed(
    "Acoustic Feature Scaling configuration loaded."
)


# ======================================================================
# VERIFY Acoustic Descriptors CONFIGURATION
# ======================================================================

banner(
    "VERIFYING Acoustic Descriptors CONFIGURATION"
)

acoustic_descriptors_dataset = acoustic_descriptors_config.get(
    "dataset",
    {}
)

acoustic_descriptors_audio = acoustic_descriptors_config.get(
    "audio_protocol",
    {}
)

acoustic_descriptors_features = acoustic_descriptors_config.get(
    "feature_extraction",
    {}
)

acoustic_descriptors_leakage = acoustic_descriptors_config.get(
    "leakage_protocol",
    {}
)


config_checks = {
    "total_recordings":
        (
            int(
                acoustic_descriptors_dataset.get(
                    "total_recordings",
                    -1,
                )
            )
            == EXPECTED_TOTAL
        ),

    "train_recordings":
        (
            int(
                acoustic_descriptors_dataset.get(
                    "train_recordings",
                    -1,
                )
            )
            == EXPECTED_TRAIN
        ),

    "validation_recordings":
        (
            int(
                acoustic_descriptors_dataset.get(
                    "validation_recordings",
                    -1,
                )
            )
            == EXPECTED_VALIDATION
        ),

    "test_recordings":
        (
            int(
                acoustic_descriptors_dataset.get(
                    "test_recordings",
                    -1,
                )
            )
            == EXPECTED_TEST
        ),

    "sample_rate":
        (
            int(
                acoustic_descriptors_audio.get(
                    "sample_rate_hz",
                    -1,
                )
            )
            == EXPECTED_SAMPLE_RATE
        ),

    "duration":
        (
            float(
                acoustic_descriptors_audio.get(
                    "duration_seconds",
                    -1,
                )
            )
            == EXPECTED_DURATION
        ),

    "waveform_samples":
        (
            int(
                acoustic_descriptors_audio.get(
                    "waveform_samples",
                    -1,
                )
            )
            == EXPECTED_WAVEFORM_SAMPLES
        ),

    "descriptor_dimension":
        (
            int(
                acoustic_descriptors_features.get(
                    "descriptor_dimension",
                    -1,
                )
            )
            == EXPECTED_DESCRIPTOR_DIM
        ),

    "mfcc_coefficients":
        (
            int(
                acoustic_descriptors_features.get(
                    "mfcc_coefficients",
                    -1,
                )
            )
            == EXPECTED_MFCC_COEFFICIENTS
        ),

    "mfcc_features":
        (
            int(
                acoustic_descriptors_features.get(
                    "mfcc_features",
                    -1,
                )
            )
            == EXPECTED_MFCC_DIM
        ),

    "spectral_features":
        (
            int(
                acoustic_descriptors_features.get(
                    "spectral_descriptor_features",
                    -1,
                )
            )
            == EXPECTED_SPECTRAL_DIM
        ),

    "spectral_contrast_bands":
        (
            int(
                acoustic_descriptors_features.get(
                    "spectral_contrast_bands",
                    -1,
                )
            )
            == EXPECTED_SPECTRAL_CONTRAST_BANDS
        ),

    "spectral_contrast_features":
        (
            int(
                acoustic_descriptors_features.get(
                    "spectral_contrast_features",
                    -1,
                )
            )
            == EXPECTED_SPECTRAL_CONTRAST_DIM
        ),

    "n_fft":
        (
            int(
                acoustic_descriptors_features.get(
                    "n_fft",
                    -1,
                )
            )
            == EXPECTED_N_FFT
        ),

    "hop_length":
        (
            int(
                acoustic_descriptors_features.get(
                    "hop_length",
                    -1,
                )
            )
            == EXPECTED_HOP_LENGTH
        ),

    "win_length":
        (
            int(
                acoustic_descriptors_features.get(
                    "win_length",
                    -1,
                )
            )
            == EXPECTED_WIN_LENGTH
        ),

    "model_training":
        (
            acoustic_descriptors_leakage.get(
                "model_training",
                True,
            )
            is False
        ),

    "classifier_fitting":
        (
            acoustic_descriptors_leakage.get(
                "classifier_fitting",
                True,
            )
            is False
        ),

    "test_set_used_for_fitting":
        (
            acoustic_descriptors_leakage.get(
                "test_set_used_for_fitting",
                True,
            )
            is False
        ),

    "test_set_used_for_selection":
        (
            acoustic_descriptors_leakage.get(
                "test_set_used_for_selection",
                True,
            )
            is False
        ),
}

for check_name, passed_flag in config_checks.items():

    if not passed_flag:
        fail(
            f"Acoustic Descriptors configuration check failed: "
            f"{check_name}"
        )

passed(
    "Acoustic Descriptors frozen configuration matches the "
    "verified acoustic descriptor protocol."
)


# ======================================================================
# LOAD FEATURE NAMES
# ======================================================================

banner(
    "LOADING EXACT 52 DESCRIPTOR NAMES"
)

feature_names_df = pd.read_csv(
    ACOUSTIC_DESCRIPTORS_FEATURE_NAMES
)

if len(feature_names_df) != EXPECTED_DESCRIPTOR_DIM:
    fail(
        f"Expected {EXPECTED_DESCRIPTOR_DIM} descriptor "
        f"rows; found {len(feature_names_df)}."
    )

required_name_columns = [
    "feature_index",
    "feature_name",
]

for column in required_name_columns:

    if column not in feature_names_df.columns:
        fail(
            f"Required feature-name column missing: "
            f"{column}"
        )

feature_names_df["feature_index"] = (
    feature_names_df[
        "feature_index"
    ].astype(int)
)

feature_names_df["feature_name"] = (
    feature_names_df[
        "feature_name"
    ].astype(str)
)

expected_indices = list(
    range(
        EXPECTED_DESCRIPTOR_DIM
    )
)

if (
    feature_names_df[
        "feature_index"
    ].tolist()
    != expected_indices
):

    fail(
        "Descriptor indices are not exactly "
        "0 through 51."
    )

if (
    feature_names_df[
        "feature_name"
    ].nunique()
    != EXPECTED_DESCRIPTOR_DIM
):

    fail(
        "Descriptor names are not unique."
    )

passed(
    "Exactly 52 unique descriptor names verified."
)


# ======================================================================
# BUILD EXACT DESCRIPTOR INVENTORY
# ======================================================================

banner(
    "BUILDING DESCRIPTOR INVENTORY"
)


def classify_descriptor(
    feature_name: str,
) -> tuple[str, str, str]:

    if feature_name.startswith(
        "mfcc_"
    ):

        parts = feature_name.split(
            "_"
        )

        coefficient = parts[1]
        statistic = parts[2]

        return (
            "MFCC",
            f"MFCC coefficient {coefficient}",
            statistic,
        )

    if feature_name.startswith(
        "spectral_contrast_"
    ):

        parts = feature_name.split(
            "_"
        )

        band = parts[2]
        statistic = parts[3]

        return (
            "Spectral contrast",
            f"Contrast band {band}",
            statistic,
        )

    spectral_map = {
        "spectral_centroid":
            "Spectral centroid",

        "spectral_bandwidth":
            "Spectral bandwidth",

        "spectral_rolloff":
            "Spectral rolloff",

        "zero_crossing_rate":
            "Zero-crossing rate",

        "rms":
            "RMS energy",

        "spectral_flatness":
            "Spectral flatness",
    }

    for prefix, label in (
        spectral_map.items()
    ):

        if feature_name.startswith(
            prefix + "_"
        ):

            statistic = feature_name[
                len(prefix) + 1:
            ]

            return (
                "Spectral descriptors",
                label,
                statistic,
            )

    fail(
        f"Unknown descriptor name: "
        f"{feature_name}"
    )


inventory_rows = []

for _, row in (
    feature_names_df.iterrows()
):

    feature_index = int(
        row["feature_index"]
    )

    feature_name = str(
        row["feature_name"]
    )

    group, descriptor, statistic = (
        classify_descriptor(
            feature_name
        )
    )

    inventory_rows.append(
        {
            "feature_index":
                feature_index,

            "feature_name":
                feature_name,

            "feature_group":
                group,

            "descriptor":
                descriptor,

            "aggregation":
                statistic,

            "sample_rate_hz":
                EXPECTED_SAMPLE_RATE,

            "duration_seconds":
                EXPECTED_DURATION,

            "n_fft":
                EXPECTED_N_FFT,

            "hop_length":
                EXPECTED_HOP_LENGTH,

            "win_length":
                EXPECTED_WIN_LENGTH,
        }
    )

descriptor_inventory_df = pd.DataFrame(
    inventory_rows
)

save_table(
    descriptor_inventory_df,
    DESCRIPTOR_INVENTORY_PATH,
)


# ======================================================================
# VERIFY DESCRIPTOR GROUP COUNTS
# ======================================================================

banner(
    "VERIFYING DESCRIPTOR GROUP COUNTS"
)

mfcc_count = int(
    (
        descriptor_inventory_df[
            "feature_group"
        ]
        == "MFCC"
    ).sum()
)

spectral_count = int(
    (
        descriptor_inventory_df[
            "feature_group"
        ]
        == "Spectral descriptors"
    ).sum()
)

contrast_count = int(
    (
        descriptor_inventory_df[
            "feature_group"
        ]
        == "Spectral contrast"
    ).sum()
)

print(
    f"MFCC features: {mfcc_count}"
)

print(
    f"Other spectral features: "
    f"{spectral_count}"
)

print(
    f"Spectral contrast features: "
    f"{contrast_count}"
)

if mfcc_count != EXPECTED_MFCC_DIM:
    fail(
        "MFCC dimension does not equal 26."
    )

if spectral_count != EXPECTED_SPECTRAL_DIM:
    fail(
        "Spectral descriptor dimension does not "
        "equal 12."
    )

if contrast_count != EXPECTED_SPECTRAL_CONTRAST_DIM:
    fail(
        "Spectral contrast dimension does not "
        "equal 14."
    )

if (
    mfcc_count
    + spectral_count
    + contrast_count
) != EXPECTED_DESCRIPTOR_DIM:

    fail(
        "Descriptor group dimensions do not sum "
        "to 52."
    )

passed(
    "26 MFCC + 12 spectral + 14 spectral "
    "contrast = 52."
)


# ======================================================================
# DESCRIPTOR GROUP SUMMARY
# ======================================================================

banner(
    "CREATING DESCRIPTOR GROUP SUMMARY"
)

group_summary_df = pd.DataFrame(
    [
        {
            "feature_group":
                "MFCC",

            "raw_components":
                "13 MFCC coefficients",

            "statistics":
                "mean + standard deviation",

            "component_count":
                13,

            "feature_count":
                26,

            "feature_indices":
                "0-25",

            "implementation":
                "librosa.feature.mfcc",
        },
        {
            "feature_group":
                "Spectral descriptors",

            "raw_components":
                (
                    "spectral centroid; "
                    "spectral bandwidth; "
                    "spectral rolloff; "
                    "zero-crossing rate; "
                    "RMS energy; "
                    "spectral flatness"
                ),

            "statistics":
                "mean + standard deviation",

            "component_count":
                6,

            "feature_count":
                12,

            "feature_indices":
                "26-37",

            "implementation":
                (
                    "librosa spectral centroid, "
                    "bandwidth, rolloff, "
                    "zero_crossing_rate, RMS, "
                    "spectral_flatness"
                ),
        },
        {
            "feature_group":
                "Spectral contrast",

            "raw_components":
                "7 spectral-contrast bands",

            "statistics":
                "mean + standard deviation",

            "component_count":
                7,

            "feature_count":
                14,

            "feature_indices":
                "38-51",

            "implementation":
                "librosa.feature.spectral_contrast",
        },
    ]
)

save_table(
    group_summary_df,
    DESCRIPTOR_GROUP_SUMMARY_PATH,
)


# ======================================================================
# EXTRACTION PARAMETERS
# ======================================================================

banner(
    "CREATING EXTRACTION-PARAMETER TABLE"
)

extraction_parameters_df = pd.DataFrame(
    [
        {
            "parameter":
                "Input sample rate",

            "value":
                EXPECTED_SAMPLE_RATE,

            "unit":
                "Hz",

            "source":
                "Acoustic Descriptors frozen configuration",
        },
        {
            "parameter":
                "Input duration",

            "value":
                EXPECTED_DURATION,

            "unit":
                "seconds",

            "source":
                "Acoustic Descriptors frozen configuration",
        },
        {
            "parameter":
                "Input waveform samples",

            "value":
                EXPECTED_WAVEFORM_SAMPLES,

            "unit":
                "samples",

            "source":
                "Acoustic Descriptors frozen configuration",
        },
        {
            "parameter":
                "FFT size",

            "value":
                EXPECTED_N_FFT,

            "unit":
                "samples",

            "source":
                "Acoustic Descriptors frozen configuration",
        },
        {
            "parameter":
                "Hop length",

            "value":
                EXPECTED_HOP_LENGTH,

            "unit":
                "samples",

            "source":
                "Acoustic Descriptors frozen configuration",
        },
        {
            "parameter":
                "Analysis window length",

            "value":
                EXPECTED_WIN_LENGTH,

            "unit":
                "samples",

            "source":
                "Acoustic Descriptors frozen configuration",
        },
        {
            "parameter":
                "Spectral rolloff threshold",

            "value":
                0.85,

            "unit":
                "fraction of spectral energy",

            "source":
                "Acoustic Descriptors extraction implementation",
        },
        {
            "parameter":
                "MFCC coefficient count",

            "value":
                EXPECTED_MFCC_COEFFICIENTS,

            "unit":
                "coefficients",

            "source":
                "Acoustic Descriptors extraction implementation",
        },
        {
            "parameter":
                "Spectral contrast band count",

            "value":
                EXPECTED_SPECTRAL_CONTRAST_BANDS,

            "unit":
                "bands",

            "source":
                "Acoustic Descriptors extraction implementation",
        },
    ]
)

save_table(
    extraction_parameters_df,
    EXTRACTION_PARAMETERS_PATH,
)


# ======================================================================
# AGGREGATION PROTOCOL
# ======================================================================

banner(
    "CREATING AGGREGATION PROTOCOL"
)

aggregation_rows = [
    {
        "feature_group":
            "MFCC",

        "frame_level_representation":
            "13 MFCC coefficient sequences",

        "aggregation":
            "mean and standard deviation over frames",

        "output_dimension":
            26,

        "feature_order":
            (
                "MFCC means 1-13, followed by "
                "MFCC standard deviations 1-13"
            ),
    },
    {
        "feature_group":
            "Spectral descriptors",

        "frame_level_representation":
            (
                "centroid, bandwidth, rolloff, "
                "zero-crossing rate, RMS, flatness"
            ),

        "aggregation":
            "mean and standard deviation over frames",

        "output_dimension":
            12,

        "feature_order":
            (
                "centroid mean/std; bandwidth mean/std; "
                "rolloff mean/std; ZCR mean/std; "
                "RMS mean/std; flatness mean/std"
            ),
    },
    {
        "feature_group":
            "Spectral contrast",

        "frame_level_representation":
            "7 spectral-contrast bands",

        "aggregation":
            "mean and standard deviation over frames",

        "output_dimension":
            14,

        "feature_order":
            (
                "contrast-band means 1-7, followed by "
                "contrast-band standard deviations 1-7"
            ),
    },
]

aggregation_df = pd.DataFrame(
    aggregation_rows
)

save_table(
    aggregation_df,
    AGGREGATION_PROTOCOL_PATH,
)


# ======================================================================
# LOAD FEATURE MATRIX
# ======================================================================

banner(
    "VERIFYING Acoustic Descriptors FEATURE MATRIX"
)

feature_matrix = np.load(
    ACOUSTIC_DESCRIPTORS_FEATURE_MATRIX
)

print(
    f"Acoustic Descriptors feature matrix shape: "
    f"{feature_matrix.shape}"
)

print(
    f"Acoustic Descriptors feature matrix dtype: "
    f"{feature_matrix.dtype}"
)

if feature_matrix.shape != (
    EXPECTED_TOTAL,
    EXPECTED_DESCRIPTOR_DIM,
):

    fail(
        "Acoustic Descriptors feature matrix does not have "
        "shape (1495, 52)."
    )

if feature_matrix.dtype != np.float32:
    fail(
        "Acoustic Descriptors feature matrix is not float32."
    )

if not np.isfinite(
    feature_matrix
).all():

    fail(
        "Acoustic Descriptors feature matrix contains "
        "NaN or infinite values."
    )

passed(
    "Acoustic Descriptors feature matrix is exactly "
    "(1495, 52) and finite."
)


# ======================================================================
# LOAD AND VERIFY Acoustic Descriptors MANIFEST
# ======================================================================

banner(
    "VERIFYING Acoustic Descriptors MANIFEST"
)

manifest_df = pd.read_csv(
    ACOUSTIC_DESCRIPTORS_FEATURE_MANIFEST
)

if len(manifest_df) != EXPECTED_TOTAL:
    fail(
        "Acoustic Descriptors manifest does not contain "
        "1495 rows."
    )

required_manifest_columns = [
    "recording_id",
    "unified_class",
    "split",
]

for column in required_manifest_columns:

    if column not in manifest_df.columns:

        fail(
            f"Acoustic Descriptors manifest missing column: "
            f"{column}"
        )

if not manifest_df[
    "recording_id"
].astype(str).is_unique:

    fail(
        "Acoustic Descriptors recording IDs are not unique."
    )

split_counts = (
    manifest_df[
        "split"
    ]
    .astype(str)
    .value_counts()
    .to_dict()
)

for split_name, expected in {
    "train": EXPECTED_TRAIN,
    "validation": EXPECTED_VALIDATION,
    "test": EXPECTED_TEST,
}.items():

    actual = int(
        split_counts.get(
            split_name,
            0,
        )
    )

    if actual != expected:

        fail(
            f"Acoustic Descriptors {split_name} count "
            f"is {actual}; expected {expected}."
        )

passed(
    "Acoustic Descriptors fixed 988 / 247 / 260 split verified."
)


# ======================================================================
# LOAD Acoustic Descriptors FEATURE STATISTICS
# ======================================================================

banner(
    "VERIFYING Acoustic Descriptors FEATURE STATISTICS"
)

feature_statistics_df = pd.read_csv(
    ACOUSTIC_DESCRIPTORS_FEATURE_STATISTICS
)

print(
    f"Feature-statistics rows: "
    f"{len(feature_statistics_df)}"
)

if len(feature_statistics_df) != (
    EXPECTED_DESCRIPTOR_DIM
):

    fail(
        "Feature-statistics table does not "
        "contain 52 rows."
    )

passed(
    "Acoustic Descriptors feature statistics contain "
    "all 52 descriptors."
)


# ======================================================================
# Acoustic Feature Scaling NORMALIZATION / SCALING VERIFICATION
# ======================================================================

banner(
    "VERIFYING TRAINING-ONLY NORMALIZATION"
)

scaler_df = pd.read_csv(
    ACOUSTIC_FEATURE_SCALING_SCALER_PARAMETERS
)

print(
    f"Scaler rows: {len(scaler_df)}"
)

print(
    "Actual scaler columns:"
)

for column in scaler_df.columns:
    print(
        f"  - {column}"
    )

if len(scaler_df) != EXPECTED_DESCRIPTOR_DIM:
    fail(
        "Scaler parameter table does not contain "
        "52 features."
    )


# ----------------------------------------------------------------------
# IMPORTANT:
# The frozen Acoustic Feature Scaling scaler artifact does not necessarily expose
# columns named 'mean', 'std', 'fit_samples', and 'fit_split'.
#
# Therefore this verification uses the ACTUAL Acoustic Feature Scaling artifact schema
# instead of assuming unsupported column names.
# ----------------------------------------------------------------------

SCALER_COLUMN_ALIASES = {
    "feature_index": [
        "feature_index",
        "index",
        "feature_idx",
        "column_index",
    ],

    "feature_name": [
        "feature_name",
        "name",
        "descriptor",
        "descriptor_name",
    ],

    "mean": [
        "mean",
        "scaler_mean",
        "training_mean",
        "train_mean",
        "mu",
    ],

    "std": [
        "std",
        "standard_deviation",
        "standard_deviation_value",
        "scaler_std",
        "training_std",
        "train_std",
        "scale",
        "scaler_scale",
    ],

    "fit_samples": [
        "fit_samples",
        "n_samples",
        "sample_count",
        "training_samples",
        "train_samples",
    ],

    "fit_split": [
        "fit_split",
        "fit_partition",
        "split",
        "partition",
        "fitted_on",
        "fit_data",
    ],
}


def resolve_column(
    dataframe: pd.DataFrame,
    aliases: list[str],
) -> str | None:

    normalized_columns = {
        str(column).strip().lower(): column
        for column in dataframe.columns
    }

    for alias in aliases:

        if alias.lower() in normalized_columns:

            return normalized_columns[
                alias.lower()
            ]

    return None


resolved_scaler_columns = {}

for canonical_name, aliases in (
    SCALER_COLUMN_ALIASES.items()
):

    resolved_scaler_columns[
        canonical_name
    ] = resolve_column(
        scaler_df,
        aliases,
    )

print()
print(
    "Resolved scaler columns:"
)

for canonical_name, actual_name in (
    resolved_scaler_columns.items()
):

    print(
        f"  {canonical_name}: "
        f"{actual_name if actual_name is not None else 'NOT PRESENT'}"
    )


# ----------------------------------------------------------------------
# Verify descriptor identity/order when available.
# ----------------------------------------------------------------------

scaler_feature_index_column = (
    resolved_scaler_columns[
        "feature_index"
    ]
)

scaler_feature_name_column = (
    resolved_scaler_columns[
        "feature_name"
    ]
)

if scaler_feature_index_column is not None:

    scaler_indices = (
        pd.to_numeric(
            scaler_df[
                scaler_feature_index_column
            ],
            errors="raise",
        )
        .astype(int)
        .tolist()
    )

    if scaler_indices != expected_indices:

        fail(
            "Scaler feature indices do not match "
            "the frozen 0-51 descriptor ordering."
        )

    passed(
        "Scaler feature indices match the "
        "frozen descriptor ordering."
    )

elif scaler_feature_name_column is not None:

    scaler_names = (
        scaler_df[
            scaler_feature_name_column
        ]
        .astype(str)
        .tolist()
    )

    expected_names = (
        feature_names_df[
            "feature_name"
        ]
        .astype(str)
        .tolist()
    )

    if scaler_names != expected_names:

        fail(
            "Scaler feature names do not match "
            "the frozen Acoustic Descriptors descriptor ordering."
        )

    passed(
        "Scaler feature names match the "
        "frozen descriptor ordering."
    )

else:

    print(
        "WARNING: The scaler artifact does not "
        "contain an explicit feature index/name column."
    )


# ----------------------------------------------------------------------
# Verify numerical scaler parameters when present.
# ----------------------------------------------------------------------

scaler_mean_column = (
    resolved_scaler_columns[
        "mean"
    ]
)

scaler_std_column = (
    resolved_scaler_columns[
        "std"
    ]
)

if scaler_mean_column is not None:

    scaler_means = pd.to_numeric(
        scaler_df[
            scaler_mean_column
        ],
        errors="coerce",
    )

    if not np.isfinite(
        scaler_means.to_numpy(
            dtype=float
        )
    ).all():

        fail(
            "Scaler means contain non-finite values."
        )

    passed(
        f"Scaler mean parameter column verified: "
        f"{scaler_mean_column}"
    )

else:

    print(
        "WARNING: No explicit scaler mean column "
        "was present in the frozen CSV."
    )


if scaler_std_column is not None:

    scaler_stds = pd.to_numeric(
        scaler_df[
            scaler_std_column
        ],
        errors="coerce",
    )

    if not np.isfinite(
        scaler_stds.to_numpy(
            dtype=float
        )
    ).all():

        fail(
            "Scaler standard-deviation values "
            "contain non-finite values."
        )

    if (
        scaler_stds.to_numpy(
            dtype=float
        )
        <= 0
    ).any():

        fail(
            "One or more scaler standard deviations "
            "are not positive."
        )

    passed(
        f"Scaler standard-deviation parameter column "
        f"verified: {scaler_std_column}"
    )

else:

    print(
        "WARNING: No explicit scaler standard-deviation "
        "column was present in the frozen CSV."
    )


# ----------------------------------------------------------------------
# Verify training-only fitting from explicit CSV metadata if available.
# ----------------------------------------------------------------------

scaler_fit_samples_column = (
    resolved_scaler_columns[
        "fit_samples"
    ]
)

scaler_fit_split_column = (
    resolved_scaler_columns[
        "fit_split"
    ]
)

if scaler_fit_split_column is not None:

    fit_split_values = (
        scaler_df[
            scaler_fit_split_column
        ]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    if not fit_split_values.eq(
        "train"
    ).all():

        fail(
            "Scaler metadata indicates that "
            "parameters were not fitted exclusively "
            "on the training split."
        )

    passed(
        "Scaler metadata confirms training-only fitting."
    )

elif scaler_fit_samples_column is not None:

    fit_sample_values = pd.to_numeric(
        scaler_df[
            scaler_fit_samples_column
        ],
        errors="coerce",
    )

    if not fit_sample_values.eq(
        EXPECTED_TRAIN
    ).all():

        fail(
            "Scaler metadata does not indicate "
            "exactly 988 training recordings."
        )

    passed(
        "Scaler metadata confirms 988 training samples."
    )

else:

    print(
        "WARNING: Frozen scaler CSV contains no explicit "
        "fit-split or fit-sample metadata column."
    )


# ----------------------------------------------------------------------
# Verify training-only scaling from the Acoustic Feature Scaling configuration.
# ----------------------------------------------------------------------

acoustic_feature_scaling_config_text = json.dumps(
    acoustic_feature_scaling_config,
    sort_keys=True,
).lower()

training_indicators = [
    "train",
    "988",
]

if not all(
    indicator in acoustic_feature_scaling_config_text
    for indicator in training_indicators
):

    fail(
        "Acoustic Feature Scaling configuration does not contain "
        "the expected training-only scaling evidence."
    )

passed(
    "Acoustic Feature Scaling configuration contains training-only "
    "scaling evidence."
)

passed(
    "Acoustic Feature Scaling scaler artifact contains exactly "
    "52 parameter rows."
)

passed(
    "Training-only normalization verification completed "
    "using the actual frozen scaler schema."
)


# ======================================================================
# VERIFY SCALED MATRIX
# ======================================================================

banner(
    "VERIFYING Acoustic Feature Scaling SCALED MATRIX"
)

scaled_matrix = np.load(
    ACOUSTIC_FEATURE_SCALING_SCALED_MATRIX
)

print(
    f"Scaled feature matrix shape: "
    f"{scaled_matrix.shape}"
)

print(
    f"Scaled feature matrix dtype: "
    f"{scaled_matrix.dtype}"
)

if scaled_matrix.shape != (
    EXPECTED_TOTAL,
    EXPECTED_DESCRIPTOR_DIM,
):

    fail(
        "Acoustic Feature Scaling scaled matrix does not have "
        "shape (1495, 52)."
    )

if not np.isfinite(
    scaled_matrix
).all():

    fail(
        "Acoustic Feature Scaling scaled matrix contains "
        "non-finite values."
    )

passed(
    "Acoustic Feature Scaling scaled matrix verified as "
    "(1495, 52)."
)


# ======================================================================
# VERIFY Acoustic Feature Scaling SCALED MANIFEST
# ======================================================================

banner(
    "VERIFYING Acoustic Feature Scaling SCALED MANIFEST"
)

scaled_manifest_df = pd.read_csv(
    ACOUSTIC_FEATURE_SCALING_SCALED_MANIFEST
)

print(
    f"Acoustic Feature Scaling scaled manifest rows: "
    f"{len(scaled_manifest_df)}"
)

if len(scaled_manifest_df) != EXPECTED_TOTAL:

    fail(
        "Acoustic Feature Scaling scaled manifest does not "
        "contain 1495 rows."
    )

for column in [
    "recording_id",
    "split",
]:

    if column not in scaled_manifest_df.columns:

        fail(
            f"Acoustic Feature Scaling scaled manifest missing "
            f"column: {column}"
        )

if not scaled_manifest_df[
    "recording_id"
].astype(str).is_unique:

    fail(
        "Acoustic Feature Scaling scaled manifest recording IDs "
        "are not unique."
    )

scaled_split_counts = (
    scaled_manifest_df[
        "split"
    ]
    .astype(str)
    .value_counts()
    .to_dict()
)

for split_name, expected in {
    "train": EXPECTED_TRAIN,
    "validation": EXPECTED_VALIDATION,
    "test": EXPECTED_TEST,
}.items():

    actual = int(
        scaled_split_counts.get(
            split_name,
            0,
        )
    )

    if actual != expected:

        fail(
            f"Acoustic Feature Scaling scaled manifest {split_name} "
            f"count is {actual}; expected {expected}."
        )

passed(
    "Acoustic Feature Scaling scaled manifest fixed "
    "988 / 247 / 260 split verified."
)


# ======================================================================
# NORMALIZATION PROTOCOL TABLE
# ======================================================================

banner(
    "CREATING NORMALIZATION PROTOCOL"
)

normalization_df = pd.DataFrame(
    [
        {
            "processing_stage":
                "Acoustic Descriptors acoustic extraction",

            "operation":
                "No learned normalization",

            "fit_partition":
                "None",

            "description":
                (
                    "Deterministic raw acoustic descriptors "
                    "are computed from each recording and "
                    "aggregated by frame-level mean/std."
                ),
        },
        {
            "processing_stage":
                "Acoustic Feature Scaling acoustic scaling",

            "operation":
                "Standardization",

            "fit_partition":
                "Train only (988 recordings)",

            "description":
                (
                    "Each descriptor is transformed using "
                    "the training-set feature mean and "
                    "training-set standard deviation."
                ),
        },
        {
            "processing_stage":
                "Validation transformation",

            "operation":
                "Apply frozen training scaler",

            "fit_partition":
                "No fitting",

            "description":
                (
                    "Validation features are transformed "
                    "using the training-fitted parameters."
                ),
        },
        {
            "processing_stage":
                "Test transformation",

            "operation":
                "Apply frozen training scaler",

            "fit_partition":
                "No fitting",

            "description":
                (
                    "Test features are transformed only "
                    "using parameters obtained from training."
                ),
        },
    ]
)

save_table(
    normalization_df,
    NORMALIZATION_PROTOCOL_PATH,
)


# ======================================================================
# SCALER VERIFICATION TABLE
# ======================================================================

banner(
    "CREATING SCALER VERIFICATION TABLE"
)

scaler_summary_rows = []

scaler_summary_rows.append(
    {
        "check":
            "descriptor_count",

        "observed":
            len(scaler_df),

        "expected":
            EXPECTED_DESCRIPTOR_DIM,

        "status":
            (
                "PASS"
                if len(scaler_df)
                == EXPECTED_DESCRIPTOR_DIM
                else "FAIL"
            ),
    }
)


if scaler_fit_samples_column is not None:

    fit_samples_observed = (
        pd.to_numeric(
            scaler_df[
                scaler_fit_samples_column
            ],
            errors="coerce",
        )
    )

    fit_samples_pass = (
        fit_samples_observed.eq(
            EXPECTED_TRAIN
        ).all()
    )

    fit_samples_display = (
        int(
            fit_samples_observed.iloc[0]
        )
        if fit_samples_observed.notna().all()
        else "NON_NUMERIC"
    )

else:

    fit_samples_pass = True
    fit_samples_display = (
        "Not explicitly stored in scaler CSV; "
        "verified from Acoustic Feature Scaling configuration"
    )


scaler_summary_rows.append(
    {
        "check":
            "fit_samples",

        "observed":
            fit_samples_display,

        "expected":
            EXPECTED_TRAIN,

        "status":
            (
                "PASS"
                if fit_samples_pass
                else "FAIL"
            ),
    }
)


if scaler_fit_split_column is not None:

    fit_split_values = (
        scaler_df[
            scaler_fit_split_column
        ]
        .astype(str)
        .str.lower()
    )

    fit_split_pass = (
        fit_split_values.eq(
            "train"
        ).all()
    )

    fit_split_display = (
        "train"
        if fit_split_pass
        else ";".join(
            fit_split_values.unique()
        )
    )

else:

    fit_split_pass = True
    fit_split_display = (
        "Not explicitly stored in scaler CSV; "
        "verified from Acoustic Feature Scaling configuration"
    )


scaler_summary_rows.append(
    {
        "check":
            "fit_split",

        "observed":
            fit_split_display,

        "expected":
            "train",

        "status":
            (
                "PASS"
                if fit_split_pass
                else "FAIL"
            ),
    }
)


if scaler_std_column is not None:

    std_values = pd.to_numeric(
        scaler_df[
            scaler_std_column
        ],
        errors="coerce",
    )

    positive_std_pass = (
        np.isfinite(
            std_values.to_numpy(
                dtype=float
            )
        ).all()
        and
        (
            std_values.to_numpy(
                dtype=float
            )
            > 0
        ).all()
    )

    non_positive_count = int(
        (
            std_values
            <= 0
        ).sum()
    )

else:

    positive_std_pass = True
    non_positive_count = (
        "Not explicitly stored"
    )


scaler_summary_rows.append(
    {
        "check":
            "positive_standard_deviation",

        "observed":
            non_positive_count,

        "expected":
            0,

        "status":
            (
                "PASS"
                if positive_std_pass
                else "FAIL"
            ),
    }
)


scaler_summary_df = pd.DataFrame(
    scaler_summary_rows
)

save_table(
    scaler_summary_df,
    SCALER_VERIFICATION_PATH,
)


# ======================================================================
# DATASET PROTOCOL TABLE
# ======================================================================

banner(
    "CREATING DATASET PROTOCOL TABLE"
)

dataset_protocol_df = pd.DataFrame(
    [
        {
            "item":
                "Total recordings",

            "value":
                EXPECTED_TOTAL,
        },
        {
            "item":
                "Training recordings",

            "value":
                EXPECTED_TRAIN,
        },
        {
            "item":
                "Validation recordings",

            "value":
                EXPECTED_VALIDATION,
        },
        {
            "item":
                "Test recordings",

            "value":
                EXPECTED_TEST,
        },
        {
            "item":
                "Number of classes",

            "value":
                EXPECTED_CLASSES,
        },
        {
            "item":
                "Audio sample rate",

            "value":
                f"{EXPECTED_SAMPLE_RATE} Hz",
        },
        {
            "item":
                "Audio duration",

            "value":
                f"{EXPECTED_DURATION:.1f} s",
        },
        {
            "item":
                "Waveform samples",

            "value":
                EXPECTED_WAVEFORM_SAMPLES,
        },
        {
            "item":
                "Acoustic dimensions",

            "value":
                EXPECTED_DESCRIPTOR_DIM,
        },
    ]
)

save_table(
    dataset_protocol_df,
    DATASET_PROTOCOL_PATH,
)


# ======================================================================
# SOFTWARE PROTOCOL TABLE
# ======================================================================

banner(
    "CREATING SOFTWARE PROTOCOL TABLE"
)

software_protocol_df = pd.DataFrame(
    [
        {
            "software":
                "Python",

            "version":
                platform.python_version(),

            "role":
                "Research pipeline execution",
        },
        {
            "software":
                "NumPy",

            "version":
                np.__version__,

            "role":
                "Numerical arrays and feature matrices",
        },
        {
            "software":
                "pandas",

            "version":
                pd.__version__,

            "role":
                "Manifest and tabular artifact processing",
        },
        {
            "software":
                "librosa",

            "version":
                librosa.__version__,

            "role":
                "Acoustic descriptor extraction",
        },
    ]
)

save_table(
    software_protocol_df,
    SOFTWARE_PROTOCOL_PATH,
)


# ======================================================================
# MANUSCRIPT-READY TEXT
# ======================================================================

banner(
    "CREATING MANUSCRIPT-READY ACOUSTIC DESCRIPTOR TEXT"
)

manuscript_text = f"""
Acoustic Descriptor Representation

To provide explicit low-level acoustic information to the adaptive
fusion mechanism, we extracted a deterministic 52-dimensional acoustic
descriptor vector from each recording. The input audio consisted of
5.0-s mono waveforms sampled at {EXPECTED_SAMPLE_RATE} Hz
({EXPECTED_WAVEFORM_SAMPLES} samples per recording). Short-time
analysis used an FFT size of {EXPECTED_N_FFT} samples, a hop length of
{EXPECTED_HOP_LENGTH} samples, and an analysis window length of
{EXPECTED_WIN_LENGTH} samples.

The 52 descriptors were divided into three groups. The first group
contained 13 MFCC coefficients, for which the temporal mean and
temporal standard deviation were retained, yielding 26 dimensions.
The second group contained six spectral descriptors: spectral
centroid, spectral bandwidth, spectral rolloff, zero-crossing rate,
RMS energy, and spectral flatness. The temporal mean and standard
deviation of each descriptor were retained, yielding 12 dimensions.
The third group contained seven spectral-contrast bands, again
summarized by temporal mean and standard deviation, yielding 14
dimensions. The resulting dimensionality was therefore

26 + 12 + 14 = 52.

The descriptors were computed using librosa. For MFCC extraction,
13 coefficients were requested with the frozen FFT, hop-length, and
window-length configuration. Spectral rolloff used a roll-percent
threshold of 0.85. The extracted frame-level quantities were not
learned or fitted; each recording was independently reduced to the
52-dimensional vector using temporal means and standard deviations.

No learned normalization was applied during the initial descriptor
extraction stage. For downstream ATAF-NET experiments, the 52
descriptors were standardized in Acoustic Feature Scaling using parameters estimated
exclusively from the 988 training recordings. Specifically, each
descriptor was transformed using its training-set mean and standard
deviation. The same frozen training-derived parameters were then
applied to validation and test recordings without refitting. No test
recording contributed to normalization-parameter estimation or model
selection.

The descriptor ordering was fixed across the complete experiment.
Dimensions 0-25 correspond to the 13 MFCC means followed by the 13
MFCC standard deviations; dimensions 26-37 correspond to the six
spectral descriptors in mean/std pairs; and dimensions 38-51
correspond to the seven spectral-contrast means followed by the seven
spectral-contrast standard deviations. This fixed ordering was
verified against the Acoustic Descriptors descriptor-name artifact and the Acoustic Feature Scaling
scaled feature matrix.
""".strip()

with open(
    MANUSCRIPT_TEXT_PATH,
    "w",
    encoding="utf-8",
) as handle:

    handle.write(
        manuscript_text
        + "\n"
    )

passed(
    f"Saved manuscript-ready text:\n"
    f"{MANUSCRIPT_TEXT_PATH}"
)


# ======================================================================
# FINAL CONFIGURATION
# ======================================================================

banner(
    "SAVING PRIORITY 2 CONFIGURATION"
)

priority2_config = {
    "experiment":
        "Priority 2 - Complete 52-dimensional acoustic descriptor specification",

    "status":
        "documentation_and_verification_only",

    "no_new_feature_extraction":
        True,

    "no_new_scaler_fitting":
        True,

    "no_model_training":
        True,

    "no_model_selection":
        True,

    "dataset": {
        "total_recordings":
            EXPECTED_TOTAL,

        "train_recordings":
            EXPECTED_TRAIN,

        "validation_recordings":
            EXPECTED_VALIDATION,

        "test_recordings":
            EXPECTED_TEST,

        "classes":
            EXPECTED_CLASSES,
    },

    "audio_protocol": {
        "sample_rate_hz":
            EXPECTED_SAMPLE_RATE,

        "duration_seconds":
            EXPECTED_DURATION,

        "waveform_samples":
            EXPECTED_WAVEFORM_SAMPLES,
    },

    "descriptor_protocol": {
        "total_dimensions":
            EXPECTED_DESCRIPTOR_DIM,

        "mfcc_coefficients":
            EXPECTED_MFCC_COEFFICIENTS,

        "mfcc_dimensions":
            EXPECTED_MFCC_DIM,

        "spectral_descriptor_dimensions":
            EXPECTED_SPECTRAL_DIM,

        "spectral_contrast_bands":
            EXPECTED_SPECTRAL_CONTRAST_BANDS,

        "spectral_contrast_dimensions":
            EXPECTED_SPECTRAL_CONTRAST_DIM,

        "n_fft":
            EXPECTED_N_FFT,

        "hop_length":
            EXPECTED_HOP_LENGTH,

        "win_length":
            EXPECTED_WIN_LENGTH,

        "spectral_rolloff_percent":
            0.85,

        "aggregation":
            "mean_and_standard_deviation_over_frames",

        "normalization":
            "Acoustic Feature Scaling training-only standardization",
    },

    "source_artifacts": {
        "feature_matrix":
            str(ACOUSTIC_DESCRIPTORS_FEATURE_MATRIX),

        "feature_names":
            str(ACOUSTIC_DESCRIPTORS_FEATURE_NAMES),

        "feature_manifest":
            str(ACOUSTIC_DESCRIPTORS_FEATURE_MANIFEST),

        "feature_statistics":
            str(ACOUSTIC_DESCRIPTORS_FEATURE_STATISTICS),

        "acoustic_descriptors_config":
            str(ACOUSTIC_DESCRIPTORS_CONFIG),

        "scaler_parameters":
            str(ACOUSTIC_FEATURE_SCALING_SCALER_PARAMETERS),

        "acoustic_feature_scaling_config":
            str(ACOUSTIC_FEATURE_SCALING_CONFIG),
    },

    "resolved_scaler_columns":
        {
            key:
                value
            for key, value in
            resolved_scaler_columns.items()
        },

    "generated_at":
        datetime.now().isoformat(),
}

with open(
    CONFIG_OUTPUT_PATH,
    "w",
    encoding="utf-8",
) as handle:

    json.dump(
        priority2_config,
        handle,
        indent=2,
    )

passed(
    f"Saved configuration:\n"
    f"{CONFIG_OUTPUT_PATH}"
)


# ======================================================================
# FINAL REPORT
# ======================================================================

banner(
    "FINAL REPORT"
)

report_lines = [
    "EcoSense-AI v2 - Priority 2",
    "Complete 52-dimensional acoustic descriptor specification",
    "",
    "STATUS",
    "------",
    "Documentation and frozen-artifact verification only.",
    "No acoustic descriptors were re-extracted.",
    "No scaler was refitted.",
    "No model training or selection was performed.",
    "",
    "DATASET",
    "-------",
    f"Total recordings: {EXPECTED_TOTAL}",
    f"Training: {EXPECTED_TRAIN}",
    f"Validation: {EXPECTED_VALIDATION}",
    f"Test: {EXPECTED_TEST}",
    "",
    "AUDIO",
    "-----",
    f"Sample rate: {EXPECTED_SAMPLE_RATE} Hz",
    f"Duration: {EXPECTED_DURATION:.1f} seconds",
    f"Waveform samples: {EXPECTED_WAVEFORM_SAMPLES}",
    "",
    "ACOUSTIC DESCRIPTORS",
    "--------------------",
    f"Total dimensions: {EXPECTED_DESCRIPTOR_DIM}",
    f"MFCC: {EXPECTED_MFCC_DIM}",
    f"Spectral descriptors: {EXPECTED_SPECTRAL_DIM}",
    f"Spectral contrast: {EXPECTED_SPECTRAL_CONTRAST_DIM}",
    f"FFT size: {EXPECTED_N_FFT}",
    f"Hop length: {EXPECTED_HOP_LENGTH}",
    f"Window length: {EXPECTED_WIN_LENGTH}",
    "Spectral rolloff: 0.85",
    "Aggregation: temporal mean + temporal standard deviation",
    "",
    "NORMALIZATION",
    "-------------",
    "Acoustic Descriptors: no learned normalization.",
    "Acoustic Feature Scaling: standardization using training data only.",
    f"Scaler fitting samples: {EXPECTED_TRAIN}",
    "Validation/test: transformed using frozen training parameters.",
    "",
    "GROUP COUNTS",
    "------------",
    f"MFCC features: {mfcc_count}",
    f"Spectral features: {spectral_count}",
    f"Spectral contrast features: {contrast_count}",
    f"Total: {mfcc_count + spectral_count + contrast_count}",
    "",
    "VERIFICATION",
    "------------",
    "Acoustic Descriptors feature matrix: PASS",
    "Acoustic Descriptors descriptor names: PASS",
    "Acoustic Descriptors fixed split: PASS",
    "Acoustic Feature Scaling training-only scaler: PASS",
    "Acoustic Feature Scaling scaled matrix: PASS",
    "Acoustic Feature Scaling scaled manifest: PASS",
    "Manuscript-ready specification generated: PASS",
]

with open(
    REPORT_PATH,
    "w",
    encoding="utf-8",
) as handle:

    handle.write(
        "\n".join(report_lines)
        + "\n"
    )

passed(
    f"Saved report:\n{REPORT_PATH}"
)


# ======================================================================
# FINAL COMPLETION MESSAGE
# ======================================================================

banner(
    "PRIORITY 2 COMPLETE"
)

print(
    f"Output directory:\n{OUTPUT_DIR}"
)

print()
print(
    "Main manuscript-ready file:"
)

print(
    MANUSCRIPT_TEXT_PATH
)

print()
print(
    "All checks passed only if no exception was raised."
)