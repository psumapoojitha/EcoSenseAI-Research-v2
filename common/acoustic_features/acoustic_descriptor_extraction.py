# ======================================================================
# EcoSense-AI v2 - Acoustic Descriptors
# ======================================================================
# ACOUSTIC DESCRIPTOR EXTRACTION
#
# Purpose:
#   1. Extract handcrafted acoustic descriptors from the fixed
#      1495-recording EcoSense-AI v2 dataset.
#   2. Use the already verified 16 kHz mono, 5-second audio cache.
#   3. Preserve the fixed 988 / 247 / 260 train/validation/test split.
#   4. Generate deterministic acoustic feature vectors.
#   5. Save a feature matrix and corresponding manifest.
#   6. Provide descriptor statistics for Acoustic Descriptor Verification verification.
#
# IMPORTANT:
#   - No model is trained.
#   - No classifier is fitted.
#   - No test data is used for feature fitting.
#   - No dataset split is modified.
#   - No original audio is modified.
#   - The fixed 1495-recording dataset is preserved.
#
# Acoustic descriptor design:
#
#   MFCC:
#       13 coefficients
#       mean + standard deviation
#       = 26 features
#
#   Spectral descriptors:
#       Spectral centroid
#       Spectral bandwidth
#       Spectral rolloff
#       Zero-crossing rate
#       RMS energy
#       Spectral flatness
#
#       mean + standard deviation
#       = 12 features
#
#   Spectral contrast:
#       7 coefficients
#       mean + standard deviation
#       = 14 features
#
#   TOTAL:
#       26 + 12 + 14 = 52 acoustic descriptors
#
# ======================================================================

from pathlib import Path
import json
import hashlib
import platform
from datetime import datetime

import numpy as np
import pandas as pd
import librosa


# ======================================================================
# CONFIGURATION
# ======================================================================

PROJECT_ROOT = Path(
    __import__("os").environ.get("ECOSENSE_ROOT", ".")
)

DATASETS_ANALYSIS = (
    PROJECT_ROOT / "datasets" / "analysis"
)

# Fixed preprocessed audio cache
AUDIO_CACHE_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "audio_16k_mono"
)

# Source manifest
#
# YAMNet Embeddings YAMNet manifest is used because it contains the verified
# recording identity, class and fixed split information for all
# 1495 recordings.
YAMNET_EMBEDDINGS_DIR = (
    DATASETS_ANALYSIS / "yamnet_embeddings"
)

SOURCE_MANIFEST = (
    YAMNET_EMBEDDINGS_DIR / "yamnet_embedding_manifest.csv"
)

# Acoustic Descriptors output
ACOUSTIC_DESCRIPTORS_DIR = (
    DATASETS_ANALYSIS
    / "acoustic_descriptors"
)

ACOUSTIC_DESCRIPTORS_RESULTS = (
    ACOUSTIC_DESCRIPTORS_DIR / "results"
)

ACOUSTIC_DESCRIPTORS_FEATURES = (
    ACOUSTIC_DESCRIPTORS_DIR / "features"
)

ACOUSTIC_DESCRIPTORS_CONFIG = (
    ACOUSTIC_DESCRIPTORS_DIR / "config"
)

ACOUSTIC_DESCRIPTORS_RESULTS.mkdir(
    parents=True,
    exist_ok=True
)

ACOUSTIC_DESCRIPTORS_FEATURES.mkdir(
    parents=True,
    exist_ok=True
)

ACOUSTIC_DESCRIPTORS_CONFIG.mkdir(
    parents=True,
    exist_ok=True
)


# ======================================================================
# EXPECTED EXPERIMENT CONFIGURATION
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

EXPECTED_SAMPLE_RATE = 16000
EXPECTED_DURATION = 5.0
EXPECTED_WAVEFORM_SAMPLES = 80000

# Feature dimensions
N_MFCC = 13
N_SPECTRAL_CONTRAST = 7

EXPECTED_MFCC_DIM = 26
EXPECTED_SPECTRAL_DIM = 12
EXPECTED_CONTRAST_DIM = 14

EXPECTED_DESCRIPTOR_DIM = (
    EXPECTED_MFCC_DIM
    + EXPECTED_SPECTRAL_DIM
    + EXPECTED_CONTRAST_DIM
)

# Audio analysis parameters
N_FFT = 1024
HOP_LENGTH = 160
WIN_LENGTH = 400

EXPECTED_DESCRIPTOR_DIM = 52


# ======================================================================
# UTILITY FUNCTIONS
# ======================================================================

def banner(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def section(title):
    print()
    print("-" * 70)
    print(title)
    print("-" * 70)


def pass_msg(message):
    print(f"PASS: {message}")


def fail_msg(message):
    print(f"FAIL: {message}")


def warning_msg(message):
    print(f"WARNING: {message}")


def require_file(path, description):

    if not path.exists():

        raise FileNotFoundError(
            f"{description} not found:\n{path}"
        )

    if not path.is_file():

        raise RuntimeError(
            f"{description} exists but is not a file:\n{path}"
        )

    pass_msg(
        f"{description} located."
    )


def require_directory(path, description):

    if not path.exists():

        raise FileNotFoundError(
            f"{description} does not exist:\n{path}"
        )

    if not path.is_dir():

        raise RuntimeError(
            f"{description} exists but is not a directory:\n{path}"
        )

    pass_msg(
        f"{description} exists."
    )


def normalize_id(value):
    return str(value).strip()


def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        while True:

            block = f.read(1024 * 1024)

            if not block:
                break

            h.update(block)

    return h.hexdigest()


def find_column(df, candidates, description):

    for col in candidates:

        if col in df.columns:
            return col

    raise RuntimeError(
        f"Could not identify {description}. "
        f"Available columns: {list(df.columns)}"
    )


# ======================================================================
# DESCRIPTOR EXTRACTION FUNCTION
# ======================================================================

def extract_acoustic_descriptors(
    waveform,
    sample_rate
):
    """
    Extract deterministic 52-dimensional acoustic descriptor.

    Structure:

        0-12    : MFCC means
        13-25   : MFCC standard deviations

        26      : spectral centroid mean
        27      : spectral centroid std

        28      : spectral bandwidth mean
        29      : spectral bandwidth std

        30      : spectral rolloff mean
        31      : spectral rolloff std

        32      : zero-crossing rate mean
        33      : zero-crossing rate std

        34      : RMS mean
        35      : RMS std

        36      : spectral flatness mean
        37      : spectral flatness std

        38-44   : spectral contrast means
        45-51   : spectral contrast stds
    """

    waveform = np.asarray(
        waveform,
        dtype=np.float32
    )

    # --------------------------------------------------------------
    # Basic waveform validation
    # --------------------------------------------------------------

    if waveform.ndim != 1:

        raise ValueError(
            f"Expected 1-D waveform, got shape "
            f"{waveform.shape}"
        )

    if len(waveform) != EXPECTED_WAVEFORM_SAMPLES:

        raise ValueError(
            f"Expected {EXPECTED_WAVEFORM_SAMPLES} samples, "
            f"got {len(waveform)}"
        )

    if not np.isfinite(waveform).all():

        raise ValueError(
            "Waveform contains NaN or infinite values."
        )

    # --------------------------------------------------------------
    # MFCC
    # --------------------------------------------------------------

    mfcc = librosa.feature.mfcc(
        y=waveform,
        sr=sample_rate,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH
    )

    mfcc_mean = np.mean(
        mfcc,
        axis=1
    )

    mfcc_std = np.std(
        mfcc,
        axis=1
    )

    # --------------------------------------------------------------
    # Spectral centroid
    # --------------------------------------------------------------

    spectral_centroid = (
        librosa.feature.spectral_centroid(
            y=waveform,
            sr=sample_rate,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH
        )
    )

    centroid_mean = float(
        np.mean(spectral_centroid)
    )

    centroid_std = float(
        np.std(spectral_centroid)
    )

    # --------------------------------------------------------------
    # Spectral bandwidth
    # --------------------------------------------------------------

    spectral_bandwidth = (
        librosa.feature.spectral_bandwidth(
            y=waveform,
            sr=sample_rate,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH
        )
    )

    bandwidth_mean = float(
        np.mean(spectral_bandwidth)
    )

    bandwidth_std = float(
        np.std(spectral_bandwidth)
    )

    # --------------------------------------------------------------
    # Spectral rolloff
    # --------------------------------------------------------------

    spectral_rolloff = (
        librosa.feature.spectral_rolloff(
            y=waveform,
            sr=sample_rate,
            roll_percent=0.85,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH
        )
    )

    rolloff_mean = float(
        np.mean(spectral_rolloff)
    )

    rolloff_std = float(
        np.std(spectral_rolloff)
    )

    # --------------------------------------------------------------
    # Zero crossing rate
    # --------------------------------------------------------------

    zero_crossing = (
        librosa.feature.zero_crossing_rate(
            waveform,
            frame_length=N_FFT,
            hop_length=HOP_LENGTH
        )
    )

    zcr_mean = float(
        np.mean(zero_crossing)
    )

    zcr_std = float(
        np.std(zero_crossing)
    )

    # --------------------------------------------------------------
    # RMS energy
    # --------------------------------------------------------------

    rms = librosa.feature.rms(
        y=waveform,
        frame_length=N_FFT,
        hop_length=HOP_LENGTH
    )

    rms_mean = float(
        np.mean(rms)
    )

    rms_std = float(
        np.std(rms)
    )

    # --------------------------------------------------------------
    # Spectral flatness
    # --------------------------------------------------------------

    flatness = (
        librosa.feature.spectral_flatness(
            y=waveform,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH
        )
    )

    flatness_mean = float(
        np.mean(flatness)
    )

    flatness_std = float(
        np.std(flatness)
    )

    # --------------------------------------------------------------
    # Spectral contrast
    # --------------------------------------------------------------

    contrast = (
        librosa.feature.spectral_contrast(
            y=waveform,
            sr=sample_rate,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH
        )
    )

    contrast_mean = np.mean(
        contrast,
        axis=1
    )

    contrast_std = np.std(
        contrast,
        axis=1
    )

    # --------------------------------------------------------------
    # Concatenate final descriptor
    # --------------------------------------------------------------

    descriptor = np.concatenate(
        [
            mfcc_mean,
            mfcc_std,

            np.array(
                [
                    centroid_mean,
                    centroid_std,

                    bandwidth_mean,
                    bandwidth_std,

                    rolloff_mean,
                    rolloff_std,

                    zcr_mean,
                    zcr_std,

                    rms_mean,
                    rms_std,

                    flatness_mean,
                    flatness_std,
                ],
                dtype=np.float32
            ),

            contrast_mean,
            contrast_std,
        ]
    ).astype(
        np.float32
    )

    if descriptor.shape != (
        EXPECTED_DESCRIPTOR_DIM,
    ):

        raise RuntimeError(
            f"Unexpected descriptor shape: "
            f"{descriptor.shape}; "
            f"expected ({EXPECTED_DESCRIPTOR_DIM},)"
        )

    if not np.isfinite(descriptor).all():

        raise RuntimeError(
            "Extracted descriptor contains NaN or infinite values."
        )

    return descriptor


# ======================================================================
# START
# ======================================================================

banner(
    "EcoSense-AI v2 - Acoustic Descriptors"
)

print(
    "ACOUSTIC DESCRIPTOR EXTRACTION"
)

print()
print(
    "Acoustic Descriptors extracts deterministic handcrafted acoustic "
    "descriptors from the fixed preprocessed audio cache."
)

print(
    "No model training or dataset modification is performed."
)


# ======================================================================
# DIRECTORY VERIFICATION
# ======================================================================

banner("DIRECTORY VERIFICATION")

if not PROJECT_ROOT.exists():

    raise FileNotFoundError(
        f"Project root does not exist:\n"
        f"{PROJECT_ROOT}"
    )

pass_msg(
    "Project root directory exists."
)

require_directory(
    AUDIO_CACHE_DIR,
    "Preprocessed 16 kHz mono audio cache"
)

require_directory(
    YAMNET_EMBEDDINGS_DIR,
    "YAMNet Embeddings directory"
)

pass_msg(
    "Acoustic Descriptors output directories are ready."
)


# ======================================================================
# DEPENDENCY VERIFICATION
# ======================================================================

banner("DEPENDENCY VERIFICATION")

print(
    f"Python version: {platform.python_version()}"
)

print(
    f"NumPy version: {np.__version__}"
)

print(
    f"pandas version: {pd.__version__}"
)

print(
    f"librosa version: {librosa.__version__}"
)

pass_msg(
    "Required Acoustic Descriptors dependencies are available."
)


# ======================================================================
# SOURCE MANIFEST VERIFICATION
# ======================================================================

banner("SOURCE MANIFEST VERIFICATION")

require_file(
    SOURCE_MANIFEST,
    "YAMNet Embeddings YAMNet manifest"
)

manifest_df = pd.read_csv(
    SOURCE_MANIFEST
)

print(
    f"Manifest rows: {len(manifest_df)}"
)

if len(manifest_df) != EXPECTED_TOTAL:

    raise RuntimeError(
        f"Expected {EXPECTED_TOTAL} manifest rows, "
        f"found {len(manifest_df)}."
    )

pass_msg(
    f"Manifest contains exactly {EXPECTED_TOTAL} recordings."
)


# ======================================================================
# IDENTIFY MANIFEST COLUMNS
# ======================================================================

banner("IDENTIFYING SOURCE MANIFEST COLUMNS")

recording_id_col = find_column(
    manifest_df,
    ["recording_id"],
    "recording ID column"
)

class_col = find_column(
    manifest_df,
    ["unified_class", "class"],
    "class column"
)

split_col = find_column(
    manifest_df,
    ["split"],
    "split column"
)

print(
    f"Recording ID column: {recording_id_col}"
)

print(
    f"Class column: {class_col}"
)

print(
    f"Split column: {split_col}"
)

pass_msg(
    "Required source manifest columns identified."
)


# ======================================================================
# SOURCE MANIFEST INTEGRITY
# ======================================================================

banner("SOURCE MANIFEST INTEGRITY")

recording_ids = (
    manifest_df[recording_id_col]
    .map(normalize_id)
)

if recording_ids.nunique() != EXPECTED_TOTAL:

    raise RuntimeError(
        "Recording IDs are not unique."
    )

pass_msg(
    "All recording IDs are unique."
)

manifest_classes = sorted(
    manifest_df[class_col]
    .astype(str)
    .unique()
    .tolist()
)

if manifest_classes != sorted(EXPECTED_CLASSES):

    raise RuntimeError(
        "Source manifest classes do not match "
        "the expected 13-class configuration."
    )

pass_msg(
    "Exactly 13 expected classes verified."
)


# ======================================================================
# FIXED SPLIT VERIFICATION
# ======================================================================

banner("FIXED SPLIT VERIFICATION")

split_counts = (
    manifest_df[split_col]
    .astype(str)
    .value_counts()
    .to_dict()
)

print(
    f"Split counts: {split_counts}"
)

expected_split_counts = {
    "train": EXPECTED_TRAIN,
    "validation": EXPECTED_VALIDATION,
    "test": EXPECTED_TEST,
}

for split_name, expected_count in (
    expected_split_counts.items()
):

    actual_count = split_counts.get(
        split_name,
        0
    )

    print(
        f"{split_name}: "
        f"{actual_count} "
        f"(expected {expected_count})"
    )

    if actual_count != expected_count:

        raise RuntimeError(
            f"Unexpected {split_name} count."
        )

pass_msg(
    "Fixed 988 / 247 / 260 split verified."
)


# ======================================================================
# AUDIO CACHE VERIFICATION
# ======================================================================

banner("PREPROCESSED AUDIO CACHE VERIFICATION")

cache_files = sorted(
    AUDIO_CACHE_DIR.glob("*.npy")
)

print(
    f"Cached .npy files found: "
    f"{len(cache_files)}"
)

if len(cache_files) != EXPECTED_TOTAL:

    raise RuntimeError(
        f"Expected {EXPECTED_TOTAL} cached audio arrays, "
        f"found {len(cache_files)}."
    )

pass_msg(
    f"Exactly {EXPECTED_TOTAL} cached audio arrays located."
)


# ======================================================================
# VERIFY AUDIO ARRAYS
# ======================================================================

banner("AUDIO ARRAY INTEGRITY VERIFICATION")

invalid_audio = []

audio_lengths = []
audio_dtypes = []

for index, audio_path in enumerate(
    cache_files,
    start=1
):

    try:

        waveform = np.load(
            audio_path,
            allow_pickle=False
        )

        if waveform.ndim != 1:

            invalid_audio.append(
                {
                    "file": audio_path.name,
                    "reason":
                        f"Expected 1-D array, "
                        f"got {waveform.ndim}-D"
                }
            )

            continue

        if len(waveform) != EXPECTED_WAVEFORM_SAMPLES:

            invalid_audio.append(
                {
                    "file": audio_path.name,
                    "reason":
                        f"Expected {EXPECTED_WAVEFORM_SAMPLES} "
                        f"samples, got {len(waveform)}"
                }
            )

            continue

        if not np.isfinite(waveform).all():

            invalid_audio.append(
                {
                    "file": audio_path.name,
                    "reason":
                        "NaN or infinite values"
                }
            )

            continue

        audio_lengths.append(
            len(waveform)
        )

        audio_dtypes.append(
            str(waveform.dtype)
        )

    except Exception as exc:

        invalid_audio.append(
            {
                "file": audio_path.name,
                "reason": str(exc)
            }
        )

    if index % 250 == 0:

        print(
            f"Verified {index}/{EXPECTED_TOTAL} "
            f"audio arrays..."
        )


if invalid_audio:

    invalid_df = pd.DataFrame(
        invalid_audio
    )

    invalid_path = (
        ACOUSTIC_DESCRIPTORS_RESULTS
        / "invalid_audio_arrays.csv"
    )

    invalid_df.to_csv(
        invalid_path,
        index=False
    )

    raise RuntimeError(
        f"{len(invalid_audio)} invalid audio arrays found.\n"
        f"Details: {invalid_path}"
    )

pass_msg(
    "All cached audio arrays are valid."
)

print(
    f"Verified waveform length: "
    f"{sorted(set(audio_lengths))}"
)

print(
    f"Verified dtype(s): "
    f"{sorted(set(audio_dtypes))}"
)


# ======================================================================
# CACHE ID MAPPING
# ======================================================================

banner("AUDIO CACHE ID MAPPING")

cache_map = {
    path.stem: path
    for path in cache_files
}

manifest_ids = set(
    recording_ids.tolist()
)

cache_ids = set(
    cache_map.keys()
)

missing_cache_ids = (
    manifest_ids - cache_ids
)

extra_cache_ids = (
    cache_ids - manifest_ids
)

print(
    f"Manifest IDs: {len(manifest_ids)}"
)

print(
    f"Cache IDs: {len(cache_ids)}"
)

if missing_cache_ids:

    raise RuntimeError(
        f"Missing cached audio for "
        f"{len(missing_cache_ids)} recordings."
    )

if extra_cache_ids:

    warning_msg(
        f"{len(extra_cache_ids)} extra cache files "
        f"not referenced by the manifest."
    )

pass_msg(
    "All manifest recordings have corresponding "
    "preprocessed audio."
)


# ======================================================================
# DESCRIPTOR EXTRACTION
# ======================================================================

banner("ACOUSTIC DESCRIPTOR EXTRACTION")

print(
    f"Expected descriptor dimension: "
    f"{EXPECTED_DESCRIPTOR_DIM}"
)

print(
    "Descriptor composition:"
)

print(
    f"  MFCC mean/std: "
    f"{EXPECTED_MFCC_DIM}"
)

print(
    f"  Spectral descriptors mean/std: "
    f"{EXPECTED_SPECTRAL_DIM}"
)

print(
    f"  Spectral contrast mean/std: "
    f"{EXPECTED_CONTRAST_DIM}"
)

print(
    f"  Total: "
    f"{EXPECTED_DESCRIPTOR_DIM}"
)


feature_rows = []

manifest_order = manifest_df.copy()

for index, row in manifest_order.iterrows():

    recording_id = normalize_id(
        row[recording_id_col]
    )

    class_name = str(
        row[class_col]
    )

    split_name = str(
        row[split_col]
    )

    if recording_id not in cache_map:

        raise RuntimeError(
            f"No cached audio found for "
            f"recording: {recording_id}"
        )

    audio_path = cache_map[
        recording_id
    ]

    waveform = np.load(
        audio_path,
        allow_pickle=False
    )

    descriptor = (
        extract_acoustic_descriptors(
            waveform,
            EXPECTED_SAMPLE_RATE
        )
    )

    feature_rows.append(
        descriptor
    )

    if (index + 1) % 100 == 0:

        print(
            f"Extracted descriptors: "
            f"{index + 1}/{EXPECTED_TOTAL}"
        )


feature_matrix = np.vstack(
    feature_rows
).astype(
    np.float32
)

print()
print(
    f"Final feature matrix shape: "
    f"{feature_matrix.shape}"
)

expected_shape = (
    EXPECTED_TOTAL,
    EXPECTED_DESCRIPTOR_DIM
)

if feature_matrix.shape != expected_shape:

    raise RuntimeError(
        f"Unexpected feature matrix shape: "
        f"{feature_matrix.shape}; "
        f"expected {expected_shape}"
    )

if not np.isfinite(
    feature_matrix
).all():

    raise RuntimeError(
        "Feature matrix contains NaN or infinite values."
    )

pass_msg(
    f"Successfully extracted "
    f"{EXPECTED_DESCRIPTOR_DIM}-D descriptors for "
    f"{EXPECTED_TOTAL} recordings."
)


# ======================================================================
# SAVE FEATURE MATRIX
# ======================================================================

banner("SAVING ACOUSTIC FEATURE MATRIX")

feature_matrix_path = (
    ACOUSTIC_DESCRIPTORS_FEATURES
    / "acoustic_descriptor_matrix.npy"
)

np.save(
    feature_matrix_path,
    feature_matrix
)

pass_msg(
    f"Feature matrix saved:\n"
    f"{feature_matrix_path}"
)


# ======================================================================
# DESCRIPTOR NAMES
# ======================================================================

descriptor_names = []

# MFCC
for i in range(
    1,
    N_MFCC + 1
):

    descriptor_names.append(
        f"mfcc_{i}_mean"
    )

for i in range(
    1,
    N_MFCC + 1
):

    descriptor_names.append(
        f"mfcc_{i}_std"
    )

# Spectral descriptors
descriptor_names.extend(
    [
        "spectral_centroid_mean",
        "spectral_centroid_std",

        "spectral_bandwidth_mean",
        "spectral_bandwidth_std",

        "spectral_rolloff_mean",
        "spectral_rolloff_std",

        "zero_crossing_rate_mean",
        "zero_crossing_rate_std",

        "rms_mean",
        "rms_std",

        "spectral_flatness_mean",
        "spectral_flatness_std",
    ]
)

# Spectral contrast
for i in range(
    1,
    N_SPECTRAL_CONTRAST + 1
):

    descriptor_names.append(
        f"spectral_contrast_{i}_mean"
    )

for i in range(
    1,
    N_SPECTRAL_CONTRAST + 1
):

    descriptor_names.append(
        f"spectral_contrast_{i}_std"
    )

if len(descriptor_names) != EXPECTED_DESCRIPTOR_DIM:

    raise RuntimeError(
        f"Expected {EXPECTED_DESCRIPTOR_DIM} "
        f"descriptor names, found "
        f"{len(descriptor_names)}."
    )

descriptor_names_path = (
    ACOUSTIC_DESCRIPTORS_FEATURES
    / "acoustic_descriptor_names.csv"
)

pd.DataFrame(
    {
        "feature_index":
            range(EXPECTED_DESCRIPTOR_DIM),
        "feature_name":
            descriptor_names,
    }
).to_csv(
    descriptor_names_path,
    index=False
)

pass_msg(
    "Descriptor names saved."
)


# ======================================================================
# BUILD FEATURE MANIFEST
# ======================================================================

banner("CREATING ACOUSTIC FEATURE MANIFEST")

feature_manifest = manifest_df[
    [
        recording_id_col,
        class_col,
        split_col,
    ]
].copy()

feature_manifest.columns = [
    "recording_id",
    "unified_class",
    "split",
]

feature_manifest[
    "acoustic_feature_index"
] = np.arange(
    EXPECTED_TOTAL
)

feature_manifest[
    "acoustic_feature_dimension"
] = EXPECTED_DESCRIPTOR_DIM

feature_manifest[
    "acoustic_feature_matrix"
] = str(
    feature_matrix_path
)

feature_manifest[
    "sample_rate_hz"
] = EXPECTED_SAMPLE_RATE

feature_manifest[
    "duration_seconds"
] = EXPECTED_DURATION

feature_manifest[
    "waveform_samples"
] = EXPECTED_WAVEFORM_SAMPLES

feature_manifest_path = (
    ACOUSTIC_DESCRIPTORS_RESULTS
    / "acoustic_descriptor_manifest.csv"
)

feature_manifest.to_csv(
    feature_manifest_path,
    index=False
)

pass_msg(
    f"Acoustic descriptor manifest saved:\n"
    f"{feature_manifest_path}"
)


# ======================================================================
# DESCRIPTOR STATISTICS
# ======================================================================

banner("ACOUSTIC DESCRIPTOR STATISTICS")

statistics_rows = []

for feature_index, feature_name in enumerate(
    descriptor_names
):

    values = feature_matrix[
        :,
        feature_index
    ]

    statistics_rows.append(
        {
            "feature_index":
                feature_index,

            "feature_name":
                feature_name,

            "mean":
                float(np.mean(values)),

            "std":
                float(np.std(values)),

            "min":
                float(np.min(values)),

            "max":
                float(np.max(values)),

            "median":
                float(np.median(values)),
        }
    )

statistics_df = pd.DataFrame(
    statistics_rows
)

statistics_path = (
    ACOUSTIC_DESCRIPTORS_RESULTS
    / "acoustic_descriptor_statistics.csv"
)

statistics_df.to_csv(
    statistics_path,
    index=False
)

print(
    statistics_df.to_string(
        index=False
    )
)

pass_msg(
    "Descriptor statistics saved."
)


# ======================================================================
# SPLIT-WISE FEATURE STATISTICS
# ======================================================================

banner("SPLIT-WISE DESCRIPTOR STATISTICS")

split_statistics_rows = []

for split_name in [
    "train",
    "validation",
    "test",
]:

    indices = (
        feature_manifest[
            feature_manifest["split"]
            == split_name
        ]["acoustic_feature_index"]
        .astype(int)
        .to_numpy()
    )

    split_features = (
        feature_matrix[indices]
    )

    split_statistics_rows.append(
        {
            "split":
                split_name,

            "n_samples":
                len(indices),

            "feature_dimension":
                split_features.shape[1],

            "global_mean":
                float(
                    np.mean(split_features)
                ),

            "global_std":
                float(
                    np.std(split_features)
                ),

            "global_min":
                float(
                    np.min(split_features)
                ),

            "global_max":
                float(
                    np.max(split_features)
                ),
        }
    )

split_statistics_df = pd.DataFrame(
    split_statistics_rows
)

split_statistics_path = (
    ACOUSTIC_DESCRIPTORS_RESULTS
    / "split_descriptor_statistics.csv"
)

split_statistics_df.to_csv(
    split_statistics_path,
    index=False
)

print(
    split_statistics_df.to_string(
        index=False
    )
)

pass_msg(
    "Split-wise descriptor statistics saved."
)


# ======================================================================
# CLASS-WISE FEATURE STATISTICS
# ======================================================================

banner("CLASS-WISE DESCRIPTOR STATISTICS")

class_statistics_rows = []

for class_name in EXPECTED_CLASSES:

    indices = (
        feature_manifest[
            feature_manifest["unified_class"]
            == class_name
        ]["acoustic_feature_index"]
        .astype(int)
        .to_numpy()
    )

    class_features = (
        feature_matrix[indices]
    )

    class_statistics_rows.append(
        {
            "class":
                class_name,

            "n_samples":
                len(indices),

            "feature_dimension":
                class_features.shape[1],

            "global_mean":
                float(
                    np.mean(class_features)
                ),

            "global_std":
                float(
                    np.std(class_features)
                ),
        }
    )

class_statistics_df = pd.DataFrame(
    class_statistics_rows
)

class_statistics_path = (
    ACOUSTIC_DESCRIPTORS_RESULTS
    / "class_descriptor_statistics.csv"
)

class_statistics_df.to_csv(
    class_statistics_path,
    index=False
)

print(
    class_statistics_df.to_string(
        index=False
    )
)

pass_msg(
    "Class-wise descriptor statistics saved."
)


# ======================================================================
# FEATURE MATRIX HASH
# ======================================================================

banner("FEATURE MATRIX INTEGRITY HASH")

feature_hash = sha256_file(
    feature_matrix_path
)

print(
    f"Feature matrix SHA-256:\n"
    f"{feature_hash}"
)

hash_df = pd.DataFrame(
    [
        {
            "artifact":
                "acoustic_descriptor_matrix.npy",

            "path":
                str(feature_matrix_path),

            "sha256":
                feature_hash,

            "size_bytes":
                feature_matrix_path.stat().st_size,
        },

        {
            "artifact":
                "acoustic_descriptor_manifest.csv",

            "path":
                str(feature_manifest_path),

            "sha256":
                sha256_file(
                    feature_manifest_path
                ),

            "size_bytes":
                feature_manifest_path.stat().st_size,
        },

        {
            "artifact":
                "acoustic_descriptor_names.csv",

            "path":
                str(descriptor_names_path),

            "sha256":
                sha256_file(
                    descriptor_names_path
                ),

            "size_bytes":
                descriptor_names_path.stat().st_size,
        },
    ]
)

hash_path = (
    ACOUSTIC_DESCRIPTORS_RESULTS
    / "artifact_hashes.csv"
)

hash_df.to_csv(
    hash_path,
    index=False
)

pass_msg(
    f"Artifact hashes saved:\n"
    f"{hash_path}"
)


# ======================================================================
# FINAL DATASET ALIGNMENT VERIFICATION
# ======================================================================

banner("FINAL Acoustic Descriptors ALIGNMENT VERIFICATION")

if len(feature_manifest) != EXPECTED_TOTAL:

    raise RuntimeError(
        "Feature manifest row count mismatch."
    )

if (
    feature_manifest["recording_id"]
    .nunique()
    != EXPECTED_TOTAL
):

    raise RuntimeError(
        "Feature manifest contains duplicate recording IDs."
    )

if (
    feature_manifest["split"]
    .value_counts()
    .to_dict()
    != expected_split_counts
):

    raise RuntimeError(
        "Feature manifest split counts changed."
    )

if (
    sorted(
        feature_manifest[
            "unified_class"
        ]
        .unique()
        .tolist()
    )
    != sorted(EXPECTED_CLASSES)
):

    raise RuntimeError(
        "Feature manifest class configuration changed."
    )

pass_msg(
    "Recording identity preserved."
)

pass_msg(
    "Class configuration preserved."
)

pass_msg(
    "Fixed train/validation/test split preserved."
)

pass_msg(
    "Feature dimensionality preserved."
)


# ======================================================================
# Acoustic Descriptors CONFIGURATION
# ======================================================================

banner("SAVING Acoustic Descriptors CONFIGURATION")

acoustic_descriptors_config = {

    "step": 31,

    "experiment":
        "Acoustic Descriptor Extraction",

    "project_root":
        str(PROJECT_ROOT),

    "dataset": {

        "total_recordings":
            EXPECTED_TOTAL,

        "train_recordings":
            EXPECTED_TRAIN,

        "validation_recordings":
            EXPECTED_VALIDATION,

        "test_recordings":
            EXPECTED_TEST,

        "number_of_classes":
            len(EXPECTED_CLASSES),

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

    "feature_extraction": {

        "descriptor_dimension":
            EXPECTED_DESCRIPTOR_DIM,

        "mfcc_coefficients":
            N_MFCC,

        "mfcc_features":
            EXPECTED_MFCC_DIM,

        "spectral_descriptor_features":
            EXPECTED_SPECTRAL_DIM,

        "spectral_contrast_bands":
            N_SPECTRAL_CONTRAST,

        "spectral_contrast_features":
            EXPECTED_CONTRAST_DIM,

        "n_fft":
            N_FFT,

        "hop_length":
            HOP_LENGTH,

        "win_length":
            WIN_LENGTH,
    },

    "leakage_protocol": {

        "model_training":
            False,

        "classifier_fitting":
            False,

        "test_set_used_for_fitting":
            False,

        "test_set_used_for_selection":
            False,

        "dataset_split_modified":
            False,

        "source_audio_modified":
            False,
    },

    "outputs": {

        "feature_matrix":
            str(feature_matrix_path),

        "feature_manifest":
            str(feature_manifest_path),

        "descriptor_names":
            str(descriptor_names_path),

        "descriptor_statistics":
            str(statistics_path),

        "split_statistics":
            str(split_statistics_path),

        "class_statistics":
            str(class_statistics_path),

        "artifact_hashes":
            str(hash_path),
    },

    "created_at":
        datetime.now().isoformat(),
}


acoustic_descriptors_config_path = (
    ACOUSTIC_DESCRIPTORS_CONFIG
    / "acoustic_descriptor_config.json"
)

with open(
    acoustic_descriptors_config_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        acoustic_descriptors_config,
        f,
        indent=2
    )

pass_msg(
    f"Acoustic Descriptors configuration saved:\n"
    f"{acoustic_descriptors_config_path}"
)


# ======================================================================
# FINAL OUTPUT VERIFICATION
# ======================================================================

banner("FINAL OUTPUT VERIFICATION")

output_files = [

    feature_matrix_path,

    feature_manifest_path,

    descriptor_names_path,

    statistics_path,

    split_statistics_path,

    class_statistics_path,

    hash_path,

    acoustic_descriptors_config_path,
]

for path in output_files:

    if path.exists() and path.is_file():

        pass_msg(
            f"Output file exists: {path.name}"
        )

    else:

        raise RuntimeError(
            f"Required output file missing:\n"
            f"{path}"
        )

pass_msg(
    "All Acoustic Descriptors output files verified."
)


# ======================================================================
# FINAL RESULT
# ======================================================================

banner("Acoustic Descriptors FINAL RESULT")

print(
    f"PASS: Exactly {EXPECTED_TOTAL} recordings processed."
)

print(
    f"PASS: Fixed split preserved: "
    f"{EXPECTED_TRAIN} train / "
    f"{EXPECTED_VALIDATION} validation / "
    f"{EXPECTED_TEST} test."
)

print(
    f"PASS: Exactly {len(EXPECTED_CLASSES)} classes preserved."
)

print(
    f"PASS: Audio protocol verified: "
    f"{EXPECTED_SAMPLE_RATE} Hz / "
    f"{EXPECTED_DURATION:.1f} seconds / "
    f"{EXPECTED_WAVEFORM_SAMPLES} samples."
)

print(
    f"PASS: Acoustic descriptor dimension: "
    f"{EXPECTED_DESCRIPTOR_DIM}."
)

print(
    f"PASS: Feature matrix shape: "
    f"{feature_matrix.shape}."
)

print(
    "PASS: All acoustic descriptors are finite."
)

print(
    "PASS: Recording identities preserved."
)

print(
    "PASS: Class labels preserved."
)

print(
    "PASS: Train/validation/test assignments preserved."
)

print(
    "PASS: No model training performed."
)

print(
    "PASS: No classifier fitting performed."
)

print(
    "PASS: Test data was not used for fitting or selection."
)

print(
    "PASS: Original audio was not modified."
)

print()
print(
    "Acoustic descriptor matrix:"
)

print(
    feature_matrix_path
)

print()
print(
    "Acoustic descriptor manifest:"
)

print(
    feature_manifest_path
)

print()
print(
    "Output directory:"
)

print(
    ACOUSTIC_DESCRIPTORS_DIR
)

print()
print("=" * 70)
print("Acoustic Descriptors COMPLETE")
print("=" * 70)
