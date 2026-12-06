"""
EcoSense-AI v2 - Feature Cache Builder
BUILD LOG-MEL FEATURE CACHE

Purpose:
    Convert the verified 16 kHz mono audio cache into normalized
    Log-Mel spectrogram features for model training.

Input:
    datasets/processed/audio_16k_mono/*.npy

Output:
    datasets/processed/features_logmel/*.npy

Manifest:
    datasets/analysis/logmel_feature_manifest.csv

No original audio files are modified.
No dataset split files are modified.
The existing audio cache is NOT modified.
"""

from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
import librosa
from tqdm import tqdm


# ================================================================
# CONFIGURATION
# ================================================================

PROJECT_ROOT = Path(
    __import__("os").environ.get("ECOSENSE_ROOT", ".")
)

SPLIT_DIR = PROJECT_ROOT / "datasets" / "splits"

CACHE_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "audio_16k_mono"
)

FEATURE_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "features_logmel"
)

ANALYSIS_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "analysis"
)

CACHE_MANIFEST = (
    ANALYSIS_DIR
    / "audio_cache_manifest.csv"
)

OUTPUT_MANIFEST = (
    ANALYSIS_DIR
    / "logmel_feature_manifest.csv"
)

ERROR_FILE = (
    ANALYSIS_DIR
    / "logmel_feature_errors.csv"
)


# ================================================================
# AUDIO / FEATURE CONFIGURATION
# ================================================================

SAMPLE_RATE = 16000

DURATION = 5.0

TARGET_SAMPLES = 80000

N_FFT = 1024

HOP_LENGTH = 256

N_MELS = 128

EXPECTED_FEATURE_SHAPE = (
    128,
    313
)

FEATURE_DTYPE = np.float32


# ================================================================
# EXPECTED CLASSES
# ================================================================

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


# ================================================================
# HELPER
# ================================================================

def create_feature_filename(row):
    """
    Generate a stable feature filename from the original
    source filepath.

    SHA1 is used only as a filename identifier.
    It is not being used for data-leakage verification.
    """

    source_path = str(row["filepath"])

    identifier = hashlib.sha1(
        source_path.encode("utf-8")
    ).hexdigest()

    return identifier + ".npy"


# ================================================================
# FEATURE EXTRACTION
# ================================================================

def extract_logmel(audio):

    if audio.dtype != np.float32:
        audio = audio.astype(
            np.float32
        )

    if audio.shape != (
        TARGET_SAMPLES,
    ):

        raise ValueError(
            f"Expected audio shape "
            f"{(TARGET_SAMPLES,)}, "
            f"got {audio.shape}"
        )

    if not np.all(
        np.isfinite(audio)
    ):

        raise ValueError(
            "Audio contains NaN or infinite values."
        )


    # ------------------------------------------------------------
    # MEL SPECTROGRAM
    # ------------------------------------------------------------

    mel = librosa.feature.melspectrogram(

        y=audio,

        sr=SAMPLE_RATE,

        n_fft=N_FFT,

        hop_length=HOP_LENGTH,

        n_mels=N_MELS,

        power=2.0
    )


    if mel.shape != EXPECTED_FEATURE_SHAPE:

        raise ValueError(
            f"Unexpected Mel shape: "
            f"{mel.shape}; "
            f"expected {EXPECTED_FEATURE_SHAPE}"
        )


    # ------------------------------------------------------------
    # LOG-MEL
    # ------------------------------------------------------------

    log_mel = librosa.power_to_db(

        mel,

        ref=np.max
    )


    log_mel = log_mel.astype(
        np.float32
    )


    if not np.all(
        np.isfinite(log_mel)
    ):

        raise ValueError(
            "Log-Mel contains NaN or infinite values."
        )


    # ------------------------------------------------------------
    # PER-RECORDING NORMALIZATION
    # ------------------------------------------------------------

    feature_mean = float(
        log_mel.mean()
    )

    feature_std = float(
        log_mel.std()
    )


    normalized = (

        log_mel - feature_mean

    ) / (

        feature_std + 1e-8
    )


    normalized = normalized.astype(
        np.float32
    )


    if not np.all(
        np.isfinite(normalized)
    ):

        raise ValueError(
            "Normalized feature contains "
            "NaN or infinite values."
        )


    if normalized.shape != EXPECTED_FEATURE_SHAPE:

        raise ValueError(
            f"Unexpected normalized shape: "
            f"{normalized.shape}"
        )


    return (
        normalized,
        feature_mean,
        feature_std,
        float(normalized.mean()),
        float(normalized.std())
    )


# ================================================================
# START
# ================================================================

print("=" * 70)
print("EcoSense-AI v2 - Feature Cache Builder")
print("=" * 70)
print("BUILD LOG-MEL FEATURE CACHE")
print()

print("Project root:")
print(PROJECT_ROOT)

print()

print("Audio cache:")
print(CACHE_DIR)

print()

print("Feature cache:")
print(FEATURE_DIR)

print()

print("Audio cache manifest:")
print(CACHE_MANIFEST)

print()


# ================================================================
# DIRECTORY VERIFICATION
# ================================================================

print("=" * 70)
print("DIRECTORY VERIFICATION")
print("=" * 70)

if not PROJECT_ROOT.exists():

    raise FileNotFoundError(
        f"Project root not found: {PROJECT_ROOT}"
    )

print("PASS: Project root exists.")


if not SPLIT_DIR.exists():

    raise FileNotFoundError(
        f"Split directory not found: {SPLIT_DIR}"
    )

print("PASS: Split directory exists.")


if not CACHE_DIR.exists():

    raise FileNotFoundError(
        f"Audio cache not found: {CACHE_DIR}"
    )

print("PASS: Audio cache exists.")


if not ANALYSIS_DIR.exists():

    ANALYSIS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

print("PASS: Analysis directory exists.")


if not CACHE_MANIFEST.exists():

    raise FileNotFoundError(
        f"Cache manifest not found: "
        f"{CACHE_MANIFEST}"
    )

print("PASS: Audio Cache Build cache manifest exists.")

print()


# ================================================================
# CREATE FEATURE DIRECTORY
# ================================================================

FEATURE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

print(
    f"Feature cache directory ready:"
)

print(FEATURE_DIR)

print()


# ================================================================
# FEATURE CONFIGURATION
# ================================================================

print("=" * 70)
print("FEATURE CONFIGURATION")
print("=" * 70)

print(
    f"Sample rate: {SAMPLE_RATE} Hz"
)

print(
    f"Duration: {DURATION} seconds"
)

print(
    f"Target samples: {TARGET_SAMPLES}"
)

print(
    f"N_FFT: {N_FFT}"
)

print(
    f"Hop length: {HOP_LENGTH}"
)

print(
    f"Number of Mel bins: {N_MELS}"
)

print(
    f"Expected feature shape: "
    f"{EXPECTED_FEATURE_SHAPE}"
)

print(
    f"Feature dtype: {FEATURE_DTYPE}"
)

print()


# ================================================================
# LOAD CACHE MANIFEST
# ================================================================

print("=" * 70)
print("LOADING AUDIO CACHE MANIFEST")
print("=" * 70)

manifest = pd.read_csv(
    CACHE_MANIFEST
)

print(
    f"Cache manifest rows: "
    f"{len(manifest)}"
)

required_columns = [
    "filepath",
    "unified_class",
    "dataset",
    "source_filename",
    "cache_path",
]


for column in required_columns:

    if column not in manifest.columns:

        raise ValueError(
            f"Required column missing: "
            f"{column}"
        )


print(
    "PASS: Required manifest columns present."
)

print()


# ================================================================
# MANIFEST VERIFICATION
# ================================================================

print("=" * 70)
print("MANIFEST VERIFICATION")
print("=" * 70)

if len(manifest) != 1495:

    raise ValueError(
        f"Expected 1495 recordings, "
        f"found {len(manifest)}"
    )

print(
    "PASS: Manifest contains exactly 1495 recordings."
)


invalid_classes = set(
    manifest["unified_class"].dropna().unique()
) - set(EXPECTED_CLASSES)


if invalid_classes:

    raise ValueError(
        f"Unexpected classes found: "
        f"{invalid_classes}"
    )


print(
    "PASS: All manifest labels belong "
    "to the expected 13 classes."
)


# ================================================================
# VERIFY CACHE FILES
# ================================================================

print()

print("=" * 70)
print("VERIFYING AUDIO CACHE FILES")
print("=" * 70)

missing_cache = []

for _, row in tqdm(
    manifest.iterrows(),
    total=len(manifest),
    desc="Checking audio cache"
):

    cache_path = Path(
        str(row["cache_path"])
    )

    if not cache_path.exists():

        missing_cache.append(
            str(cache_path)
        )


if missing_cache:

    print(
        f"FAIL: Missing cache files: "
        f"{len(missing_cache)}"
    )

    raise FileNotFoundError(
        missing_cache[:10]
    )


print(
    "PASS: All 1495 audio cache files exist."
)

print()


# ================================================================
# CHECK EXISTING FEATURE CACHE
# ================================================================

print("=" * 70)
print("CHECKING EXISTING FEATURE CACHE")
print("=" * 70)

existing_files = list(
    FEATURE_DIR.glob("*.npy")
)

print(
    f"Existing feature files: "
    f"{len(existing_files)}"
)

print()


# ================================================================
# BUILD FEATURE CACHE
# ================================================================

print("=" * 70)
print("BUILDING LOG-MEL FEATURE CACHE")
print("=" * 70)

results = []

errors = []

newly_processed = 0

already_cached = 0


for _, row in tqdm(
    manifest.iterrows(),
    total=len(manifest),
    desc="Extracting features"
):

    cache_path = Path(
        str(row["cache_path"])
    )

    feature_filename = create_feature_filename(
        row
    )

    feature_path = (
        FEATURE_DIR
        / feature_filename
    )


    # ------------------------------------------------------------
    # EXISTING FEATURE
    # ------------------------------------------------------------

    if feature_path.exists():

        try:

            existing = np.load(
                feature_path
            )

            if (
                existing.shape
                == EXPECTED_FEATURE_SHAPE
                and
                existing.dtype
                == FEATURE_DTYPE
                and
                np.all(
                    np.isfinite(existing)
                )
            ):

                already_cached += 1

                results.append({

                    "dataset":
                        row["dataset"],

                    "source_filename":
                        row["source_filename"],

                    "filepath":
                        row["filepath"],

                    "unified_class":
                        row["unified_class"],

                    "split":
                        row["split"],

                    "cache_path":
                        str(cache_path),

                    "feature_path":
                        str(feature_path),

                    "feature_shape":
                        str(existing.shape),

                    "feature_dtype":
                        str(existing.dtype),

                    "status":
                        "EXISTING"

                })

                continue

            else:

                feature_path.unlink()

        except Exception:

            try:
                feature_path.unlink()
            except Exception:
                pass


    # ------------------------------------------------------------
    # LOAD AUDIO
    # ------------------------------------------------------------

    try:

        audio = np.load(
            cache_path
        )

        # --------------------------------------------------------
        # EXTRACT FEATURES
        # --------------------------------------------------------

        (
            normalized,
            feature_mean,
            feature_std,
            normalized_mean,
            normalized_std
        ) = extract_logmel(
            audio
        )


        # --------------------------------------------------------
        # SAVE FEATURE
        # --------------------------------------------------------

        np.save(
            feature_path,
            normalized.astype(
                np.float32
            )
        )


        # --------------------------------------------------------
        # VERIFY SAVED FILE
        # --------------------------------------------------------

        saved = np.load(
            feature_path
        )


        if saved.shape != EXPECTED_FEATURE_SHAPE:

            raise ValueError(
                f"Saved feature has shape "
                f"{saved.shape}"
            )


        if saved.dtype != FEATURE_DTYPE:

            raise ValueError(
                f"Saved feature has dtype "
                f"{saved.dtype}"
            )


        if not np.all(
            np.isfinite(saved)
        ):

            raise ValueError(
                "Saved feature contains "
                "invalid numerical values."
            )


        newly_processed += 1


        results.append({

            "dataset":
                row["dataset"],

            "source_filename":
                row["source_filename"],

            "filepath":
                row["filepath"],

            "unified_class":
                row["unified_class"],

            "split":
                row["split"],

            "cache_path":
                str(cache_path),

            "feature_path":
                str(feature_path),

            "feature_shape":
                str(saved.shape),

            "feature_dtype":
                str(saved.dtype),

            "feature_mean":
                feature_mean,

            "feature_std":
                feature_std,

            "normalized_mean":
                normalized_mean,

            "normalized_std":
                normalized_std,

            "status":
                "PASS"

        })


    except Exception as e:

        errors.append({

            "dataset":
                row["dataset"],

            "source_filename":
                row["source_filename"],

            "filepath":
                row["filepath"],

            "unified_class":
                row["unified_class"],

            "split":
                row["split"],

            "cache_path":
                str(cache_path),

            "feature_path":
                str(feature_path),

            "error":
                str(e)

        })


# ================================================================
# SAVE MANIFEST
# ================================================================

results_df = pd.DataFrame(
    results
)

results_df.to_csv(
    OUTPUT_MANIFEST,
    index=False
)


errors_df = pd.DataFrame(
    errors
)

errors_df.to_csv(
    ERROR_FILE,
    index=False
)


# ================================================================
# FINAL FEATURE CACHE VERIFICATION
# ================================================================

print()

print("=" * 70)
print("FINAL FEATURE CACHE VERIFICATION")
print("=" * 70)

all_feature_files = list(
    FEATURE_DIR.glob("*.npy")
)

print(
    f"Feature files found: "
    f"{len(all_feature_files)}"
)


valid_features = 0

invalid_features = 0

shape_counts = {}

dtype_counts = {}


for feature_path in tqdm(
    all_feature_files,
    desc="Verifying features"
):

    try:

        feature = np.load(
            feature_path
        )


        if (
            feature.shape
            != EXPECTED_FEATURE_SHAPE
        ):

            invalid_features += 1
            continue


        if feature.dtype != FEATURE_DTYPE:

            invalid_features += 1
            continue


        if not np.all(
            np.isfinite(feature)
        ):

            invalid_features += 1
            continue


        valid_features += 1


        shape_counts[
            str(feature.shape)
        ] = (
            shape_counts.get(
                str(feature.shape),
                0
            ) + 1
        )


        dtype_counts[
            str(feature.dtype)
        ] = (
            dtype_counts.get(
                str(feature.dtype),
                0
            ) + 1
        )


    except Exception:

        invalid_features += 1


print()

print(
    f"Valid feature files: "
    f"{valid_features}"
)

print(
    f"Invalid feature files: "
    f"{invalid_features}"
)

print()

print(
    "Feature shape distribution:"
)

for shape, count in shape_counts.items():

    print(
        f"{shape} -> {count}"
    )

print()

print(
    "Feature dtype distribution:"
)

for dtype, count in dtype_counts.items():

    print(
        f"{dtype} -> {count}"
    )


# ================================================================
# CLASS DISTRIBUTION
# ================================================================

print()

print("=" * 70)
print("FEATURE DATASET DISTRIBUTION")
print("=" * 70)

if len(results_df) > 0:

    print(
        results_df[
            "unified_class"
        ].value_counts().sort_index()
    )


# ================================================================
# SPLIT DISTRIBUTION
# ================================================================

print()

print("=" * 70)
print("FEATURE SPLIT DISTRIBUTION")
print("=" * 70)

if len(results_df) > 0:

    print(
        results_df[
            "split"
        ].value_counts()
    )


# ================================================================
# FINAL RESULT
# ================================================================

print()

print("=" * 70)
print("Feature Cache Builder FINAL RESULT")
print("=" * 70)

print(
    f"Total recordings: {len(manifest)}"
)

print(
    f"Newly processed: {newly_processed}"
)

print(
    f"Already cached: {already_cached}"
)

print(
    f"Processing failures: {len(errors)}"
)

print(
    f"Feature files found: "
    f"{len(all_feature_files)}"
)

print(
    f"Valid feature files: "
    f"{valid_features}"
)

print(
    f"Invalid feature files: "
    f"{invalid_features}"
)

print()


if (
    len(errors) == 0
    and
    valid_features == len(manifest)
    and
    len(all_feature_files) == len(manifest)
):

    print(
        "PASS: All 1495 Log-Mel feature files "
        "were successfully built and verified."
    )

    print()

    print(
        "Verified:"
    )

    print(
        "PASS: 1495 recordings processed"
    )

    print(
        "PASS: 128 Mel bins"
    )

    print(
        "PASS: 313 time frames"
    )

    print(
        "PASS: Feature shape (128, 313)"
    )

    print(
        "PASS: Float32 feature representation"
    )

    print(
        "PASS: Finite numerical values"
    )

    print(
        "PASS: Feature cache integrity"
    )

    print(
        "PASS: Feature manifest generated"
    )

else:

    print(
        "FAIL: Feature cache verification "
        "did not pass."
    )

    print(
        "Review the errors before proceeding."
    )


print()

print(
    "Feature cache directory:"
)

print(
    FEATURE_DIR
)

print()

print(
    "Feature manifest:"
)

print(
    OUTPUT_MANIFEST
)

print()

print(
    "Error report:"
)

print(
    ERROR_FILE
)

print()

print(
    "Original audio files were NOT modified."
)

print(
    "Original dataset split files were NOT modified."
)

print(
    "Original audio cache files were NOT modified."
)

print()

print("=" * 70)
print("Feature Cache Builder COMPLETE")
print("=" * 70)