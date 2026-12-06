"""
EcoSense-AI v2 - YAMNet Embeddings
YAMNET EMBEDDING EXTRACTION FOR ALL 1495 RECORDINGS

Purpose
-------
Extract pretrained YAMNet embeddings for every recording in the fixed
EcoSense-AI v2 experimental dataset.

Important design decisions
---------------------------
1. The unique recording identity is based on the cached audio path,
   NOT source_filename.

2. This is necessary because FSC22 and ESC-50 can contain recordings
   with identical source filenames.

3. YAMNet produces frame-level embeddings of shape:
       (number_of_frames, 1024)

   For the 5-second recordings used here, YAMNet normally produces
   approximately 10 frames.

4. One recording-level embedding is created by mean pooling the
   frame-level embeddings:
       (10, 1024) -> (1024,)

5. All 1495 recordings are processed.

6. The fixed experimental split remains:
       train      = 988
       validation = 247
       test       = 260

7. Test recordings are not used for training or model selection.
"""

import os
import sys
import json
import hashlib
import traceback
from pathlib import Path

import numpy as np
import pandas as pd


# ======================================================================
# CONFIGURATION
# ======================================================================

PROJECT_ROOT = Path(
    __import__("os").environ.get("ECOSENSE_ROOT", ".")
)

AUDIO_CACHE_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "audio_16k_mono"
)

ANALYSIS_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "analysis"
)

FEATURE_MANIFEST = (
    ANALYSIS_DIR
    / "logmel_feature_manifest.csv"
)

YAMNET_EMBEDDINGS_DIR = (
    ANALYSIS_DIR
    / "yamnet_embeddings"
)

EMBEDDING_DIR = (
    YAMNET_EMBEDDINGS_DIR
    / "embeddings"
)

RESULT_MANIFEST = (
    YAMNET_EMBEDDINGS_DIR
    / "yamnet_embedding_manifest.csv"
)

SUMMARY_FILE = (
    YAMNET_EMBEDDINGS_DIR
    / "yamnet_embedding_summary.csv"
)

CONFIG_FILE = (
    YAMNET_EMBEDDINGS_DIR
    / "yamnet_embedding_config.json"
)


YAMNET_MODEL_URL = "https://tfhub.dev/google/yamnet/1"

EXPECTED_TOTAL = 1495
EXPECTED_TRAIN = 988
EXPECTED_VALIDATION = 247
EXPECTED_TEST = 260

EXPECTED_SAMPLE_RATE = 16000
EXPECTED_DURATION = 5.0
EXPECTED_SAMPLES = 80000

EXPECTED_EMBEDDING_DIMENSION = 1024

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
# UTILITY FUNCTIONS
# ======================================================================

def banner(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def fail(message):
    print(f"FAIL: {message}")
    raise RuntimeError(message)


def passed(message):
    print(f"PASS: {message}")


def normalize_split(value):
    if pd.isna(value):
        return ""

    text = str(value).strip().lower()

    if text in {"train", "training"}:
        return "train"

    if text in {"val", "valid", "validation"}:
        return "validation"

    if text in {"test", "testing"}:
        return "test"

    return text


def normalize_path_string(value):
    """
    Normalize a path for reliable comparison on Windows.
    """
    if value is None:
        return ""

    text = str(value).strip()

    if not text:
        return ""

    text = text.replace("/", "\\")

    try:
        return os.path.normcase(os.path.normpath(text))
    except Exception:
        return text.lower()


def resolve_cache_path(value):
    """
    Resolve a cache path stored in the manifest.

    Handles:
    - absolute paths
    - relative paths
    - paths containing forward slashes
    - paths containing the audio-cache directory
    """

    if pd.isna(value):
        return None

    text = str(value).strip()

    if not text:
        return None

    # --------------------------------------------------------------
    # Absolute path
    # --------------------------------------------------------------
    candidate = Path(text)

    if candidate.is_absolute() and candidate.exists():
        return candidate

    # --------------------------------------------------------------
    # Relative path
    # --------------------------------------------------------------
    relative_candidate = PROJECT_ROOT / text

    if relative_candidate.exists():
        return relative_candidate

    # --------------------------------------------------------------
    # If only a filename was stored
    # --------------------------------------------------------------
    filename_candidate = AUDIO_CACHE_DIR / Path(text).name

    if filename_candidate.exists():
        return filename_candidate

    # --------------------------------------------------------------
    # Search directly in audio cache by filename
    # --------------------------------------------------------------
    basename = Path(text).name

    matches = list(AUDIO_CACHE_DIR.glob(basename))

    if len(matches) == 1:
        return matches[0]

    return None


def get_unique_recording_id(cache_path):
    """
    The cache filename is already generated from a unique recording hash
    in the EcoSense-AI preprocessing pipeline.

    We therefore use the complete cache filename stem as the primary
    recording identity.

    Example:
        75e4cd07d8788f55e12acd1f108943f002bb506e.npy

    becomes:
        75e4cd07d8788f55e12acd1f108943f002bb506e
    """

    return Path(cache_path).stem


def safe_float(value):
    value = float(value)

    if not np.isfinite(value):
        return None

    return value


# ======================================================================
# START
# ======================================================================

banner("EcoSense-AI v2 - YAMNet Embeddings")
print("YAMNET EMBEDDING EXTRACTION FOR ALL 1495 RECORDINGS")

print()
print("Project root:")
print(PROJECT_ROOT)

print()
print("Audio cache:")
print(AUDIO_CACHE_DIR)

print()
print("Feature manifest:")
print(FEATURE_MANIFEST)

print()
print("YAMNet model URL:")
print(YAMNET_MODEL_URL)


# ======================================================================
# DIRECTORY VERIFICATION
# ======================================================================

banner("DIRECTORY VERIFICATION")

if not PROJECT_ROOT.exists():
    fail("Project root does not exist.")

passed("Project root exists.")

if not AUDIO_CACHE_DIR.exists():
    fail("Preprocessed audio cache does not exist.")

passed("Preprocessed audio cache exists.")

if not ANALYSIS_DIR.exists():
    fail("Analysis directory does not exist.")

passed("Analysis directory exists.")

YAMNET_EMBEDDINGS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

EMBEDDING_DIR.mkdir(
    parents=True,
    exist_ok=True
)

passed("YAMNet Embeddings output directory ready.")


# ======================================================================
# DEPENDENCY VERIFICATION
# ======================================================================

banner("DEPENDENCY VERIFICATION")

try:
    import tensorflow as tf
except Exception as exc:
    fail(
        "TensorFlow could not be imported.\n"
        f"Original error: {exc}"
    )

try:
    import tensorflow_hub as hub
except Exception as exc:
    fail(
        "tensorflow-hub could not be imported.\n"
        f"Original error: {exc}"
    )

try:
    import soundfile as sf
except Exception as exc:
    fail(
        "SoundFile could not be imported.\n"
        f"Original error: {exc}"
    )


print(f"TensorFlow version: {tf.__version__}")
print(f"TensorFlow Hub version: {hub.__version__}")
print(f"SoundFile version: {sf.__version__}")

passed("Required YAMNet dependencies are available.")


# ======================================================================
# LOADING FEATURE MANIFEST
# ======================================================================

banner("LOADING FEATURE MANIFEST")

if not FEATURE_MANIFEST.exists():
    fail(
        f"Feature manifest not found:\n{FEATURE_MANIFEST}"
    )

df = pd.read_csv(FEATURE_MANIFEST)

print(f"Manifest rows: {len(df)}")

if len(df) != EXPECTED_TOTAL:
    fail(
        f"Expected {EXPECTED_TOTAL} manifest rows, "
        f"but found {len(df)}."
    )

passed(
    f"Manifest contains exactly {EXPECTED_TOTAL} recordings."
)


# ======================================================================
# MANIFEST VERIFICATION
# ======================================================================

banner("MANIFEST VERIFICATION")

required_columns = [
    "source_filename",
    "unified_class",
    "split",
]

missing = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing:
    fail(
        "Missing required manifest columns: "
        + ", ".join(missing)
    )


source_column = "source_filename"
class_column = "unified_class"
split_column = "split"

print(f"Source filename column: {source_column}")
print(f"Class column: {class_column}")
print(f"Split column: {split_column}")


# Detect cache column
cache_candidates = [
    "cache_path",
    "audio_cache_path",
    "audio_cache",
    "cache_file",
]

cache_column = None

for candidate in cache_candidates:
    if candidate in df.columns:
        cache_column = candidate
        break

if cache_column is None:
    fail(
        "No audio cache column found in the manifest. "
        "Expected one of: "
        + ", ".join(cache_candidates)
    )

print(
    f"Audio cache column detected: {cache_column}"
)

passed("Required manifest columns verified.")


# ======================================================================
# CLASS VERIFICATION
# ======================================================================

banner("CLASS VERIFICATION")

classes = sorted(
    df[class_column]
    .dropna()
    .astype(str)
    .unique()
    .tolist()
)

print(f"Number of classes: {len(classes)}")
print(f"Classes: {classes}")

if len(classes) != 13:
    fail(
        f"Expected 13 classes, found {len(classes)}."
    )

if classes != sorted(EXPECTED_CLASSES):
    fail(
        "Class list does not match the expected 13-class "
        "experimental configuration."
    )

passed("Exactly the expected 13 classes.")


# ======================================================================
# SPLIT NORMALIZATION
# ======================================================================

df["_normalized_split"] = (
    df[split_column]
    .apply(normalize_split)
)


# ======================================================================
# SPLIT VERIFICATION
# ======================================================================

banner("SPLIT VERIFICATION")

split_counts = (
    df["_normalized_split"]
    .value_counts()
    .sort_index()
)

print(split_counts)

actual_train = int(
    split_counts.get("train", 0)
)

actual_validation = int(
    split_counts.get("validation", 0)
)

actual_test = int(
    split_counts.get("test", 0)
)

print(
    f"train: actual={actual_train}, "
    f"expected={EXPECTED_TRAIN}"
)

print(
    f"validation: actual={actual_validation}, "
    f"expected={EXPECTED_VALIDATION}"
)

print(
    f"test: actual={actual_test}, "
    f"expected={EXPECTED_TEST}"
)

if actual_train != EXPECTED_TRAIN:
    fail("Training split count is incorrect.")

if actual_validation != EXPECTED_VALIDATION:
    fail("Validation split count is incorrect.")

if actual_test != EXPECTED_TEST:
    fail("Test split count is incorrect.")

passed("Fixed experimental split verified.")


# ======================================================================
# RESOLVE AUDIO CACHE PATHS
# ======================================================================

banner("RESOLVING AUDIO CACHE PATHS")

resolved_paths = []

missing_cache = []

for index, value in enumerate(df[cache_column]):

    resolved = resolve_cache_path(value)

    if resolved is None:
        missing_cache.append(
            (
                index,
                str(value)
            )
        )
        resolved_paths.append(None)
    else:
        resolved_paths.append(resolved)


if missing_cache:

    print()
    print(
        f"Missing cache files: {len(missing_cache)}"
    )

    for item in missing_cache[:10]:
        print(
            f"  Row {item[0]}: {item[1]}"
        )

    fail(
        f"{len(missing_cache)} audio cache files "
        "could not be resolved."
    )

df["_resolved_cache_path"] = resolved_paths

passed(
    f"All {EXPECTED_TOTAL} audio cache paths resolved."
)


# ======================================================================
# UNIQUE RECORDING ID CREATION
# ======================================================================

banner("CREATING UNIQUE RECORDING IDENTIFIERS")

df["_recording_id"] = (
    df["_resolved_cache_path"]
    .apply(get_unique_recording_id)
)

unique_recording_count = (
    df["_recording_id"]
    .nunique()
)

print(
    f"Unique recording IDs: {unique_recording_count}"
)

if unique_recording_count != EXPECTED_TOTAL:
    duplicates = (
        df[df["_recording_id"].duplicated(
            keep=False
        )]
        [
            [
                source_column,
                class_column,
                "_normalized_split",
                "_resolved_cache_path",
                "_recording_id",
            ]
        ]
        .sort_values("_recording_id")
    )

    print()
    print("Duplicate recording IDs detected:")
    print(duplicates.to_string(index=False))

    fail(
        "Recording IDs are not unique."
    )

passed(
    f"All {EXPECTED_TOTAL} recordings have unique IDs."
)


# ======================================================================
# RECORDING ISOLATION VERIFICATION
# ======================================================================

banner("RECORDING ISOLATION VERIFICATION")

train_ids = set(
    df.loc[
        df["_normalized_split"] == "train",
        "_recording_id"
    ]
)

validation_ids = set(
    df.loc[
        df["_normalized_split"] == "validation",
        "_recording_id"
    ]
)

test_ids = set(
    df.loc[
        df["_normalized_split"] == "test",
        "_recording_id"
    ]
)

train_validation_overlap = (
    train_ids & validation_ids
)

train_test_overlap = (
    train_ids & test_ids
)

validation_test_overlap = (
    validation_ids & test_ids
)

if train_validation_overlap:
    fail(
        "Unique recording overlap detected between "
        "train and validation."
    )

if train_test_overlap:
    fail(
        "Unique recording overlap detected between "
        "train and test."
    )

if validation_test_overlap:
    fail(
        "Unique recording overlap detected between "
        "validation and test."
    )

passed(
    "No unique recording overlap between train, "
    "validation and test."
)

passed(
    "Recording isolation verified using unique "
    "audio-cache identities."
)


# ======================================================================
# IMPORTANT FILENAME DUPLICATE DIAGNOSTIC
# ======================================================================

banner("SOURCE FILENAME DUPLICATE DIAGNOSTIC")

duplicate_filename_count = (
    df[source_column]
    .astype(str)
    .duplicated(keep=False)
    .sum()
)

unique_filename_count = (
    df[source_column]
    .astype(str)
    .nunique()
)

print(
    f"Unique source filenames: {unique_filename_count}"
)

print(
    f"Rows participating in duplicate source filenames: "
    f"{duplicate_filename_count}"
)

if duplicate_filename_count > 0:

    print()
    print(
        "IMPORTANT: Duplicate source filenames exist."
    )

    print(
        "This is expected when multiple datasets contain "
        "files with the same filename."
    )

    print(
        "YAMNet Embeddings therefore uses the unique audio-cache "
        "identity instead of source_filename."
    )

    passed(
        "Duplicate filenames do not affect recording isolation."
    )
else:
    passed(
        "No duplicate source filenames detected."
    )


# ======================================================================
# YAMNET MODEL LOADING
# ======================================================================

banner("YAMNET PRETRAINED MODEL LOADING")

print("Loading pretrained YAMNet model...")

try:
    yamnet_model = hub.load(
        YAMNET_MODEL_URL
    )
except Exception as exc:
    fail(
        "Failed to load pretrained YAMNet model.\n"
        f"Original error: {exc}"
    )

passed("Pretrained YAMNet model loaded.")


# ======================================================================
# MODEL OUTPUT TEST
# ======================================================================

banner("YAMNET MODEL OUTPUT TEST")

test_row = df.iloc[0]

test_cache_path = Path(
    test_row["_resolved_cache_path"]
)

print(
    f"Test recording: {test_row[source_column]}"
)

print(
    f"Test cache: {test_cache_path}"
)

try:
    test_waveform = np.load(
        test_cache_path
    )
except Exception as exc:
    fail(
        "Could not load test waveform.\n"
        f"Original error: {exc}"
    )

test_waveform = np.asarray(
    test_waveform,
    dtype=np.float32
)

if test_waveform.ndim != 1:
    fail(
        f"Expected 1-D waveform, got "
        f"{test_waveform.shape}."
    )

if len(test_waveform) != EXPECTED_SAMPLES:
    fail(
        f"Expected {EXPECTED_SAMPLES} samples, "
        f"got {len(test_waveform)}."
    )

try:
    test_scores, test_embeddings, test_spectrogram = (
        yamnet_model(test_waveform)
    )
except Exception as exc:
    fail(
        "YAMNet inference failed.\n"
        f"Original error: {exc}"
    )

test_scores_np = (
    test_scores.numpy()
)

test_embeddings_np = (
    test_embeddings.numpy()
)

test_spectrogram_np = (
    test_spectrogram.numpy()
)

print(
    f"YAMNet scores shape: "
    f"{test_scores_np.shape}"
)

print(
    f"YAMNet embeddings shape: "
    f"{test_embeddings_np.shape}"
)

print(
    f"YAMNet spectrogram shape: "
    f"{test_spectrogram_np.shape}"
)


# ======================================================================
# YAMNET OUTPUT VERIFICATION
# ======================================================================

banner("YAMNET OUTPUT VERIFICATION")

if test_scores_np.ndim != 2:
    fail("YAMNet scores are not 2-D.")

if test_scores_np.shape[1] != 521:
    fail(
        "YAMNet did not produce 521 AudioSet class scores."
    )

passed("YAMNet outputs 521 AudioSet class scores.")


if test_embeddings_np.ndim != 2:
    fail("YAMNet embeddings are not 2-D.")

if test_embeddings_np.shape[1] != EXPECTED_EMBEDDING_DIMENSION:
    fail(
        "YAMNet embedding dimension is not 1024."
    )

passed(
    "YAMNet embedding dimension is 1024."
)


if test_spectrogram_np.ndim != 2:
    fail(
        "YAMNet spectrogram output is not 2-D."
    )

passed(
    "YAMNet spectrogram output is 2-D."
)


# ======================================================================
# YAMNET NUMERICAL VALIDITY
# ======================================================================

banner("YAMNET OUTPUT NUMERICAL VALIDITY")

if not np.all(
    np.isfinite(test_scores_np)
):
    fail(
        "YAMNet scores contain non-finite values."
    )

if not np.all(
    np.isfinite(test_embeddings_np)
):
    fail(
        "YAMNet embeddings contain non-finite values."
    )

if not np.all(
    np.isfinite(test_spectrogram_np)
):
    fail(
        "YAMNet spectrogram contains non-finite values."
    )

print(
    f"Scores minimum: "
    f"{np.min(test_scores_np):.6f}"
)

print(
    f"Scores maximum: "
    f"{np.max(test_scores_np):.6f}"
)

print(
    f"Embedding minimum: "
    f"{np.min(test_embeddings_np):.6f}"
)

print(
    f"Embedding maximum: "
    f"{np.max(test_embeddings_np):.6f}"
)

passed(
    "YAMNet outputs contain finite numerical values."
)


# ======================================================================
# YAMNET SCORE RANGE
# ======================================================================

banner("YAMNET CLASS SCORE RANGE TEST")

score_min = float(
    np.min(test_scores_np)
)

score_max = float(
    np.max(test_scores_np)
)

print(
    "IMPORTANT: YAMNet class scores are independent "
    "AudioSet scores, not a softmax probability distribution."
)

print(
    "Therefore, the 521 class scores are NOT expected "
    "to sum to 1."
)

print(
    f"Observed score range: "
    f"{score_min:.6f} to {score_max:.6f}"
)

if score_min < -1e-6 or score_max > 1.0 + 1e-6:
    fail(
        "YAMNet class scores fall outside the expected [0, 1] range."
    )

passed(
    "YAMNet class scores are within the expected [0, 1] range."
)

passed(
    "YAMNet scores correctly treated as independent "
    "AudioSet class scores."
)


# ======================================================================
# YAMNET FRAME CONSISTENCY
# ======================================================================

banner("YAMNET FRAME CONSISTENCY")

score_frames = test_scores_np.shape[0]

embedding_frames = test_embeddings_np.shape[0]

print(
    f"Score frames: {score_frames}"
)

print(
    f"Embedding frames: {embedding_frames}"
)

if score_frames != embedding_frames:
    fail(
        "YAMNet score and embedding frame counts do not match."
    )

passed(
    "YAMNet score and embedding frame counts match."
)


# ======================================================================
# PREPARE OUTPUT DIRECTORIES
# ======================================================================

banner("PREPARING EMBEDDING OUTPUT")

YAMNET_EMBEDDINGS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

EMBEDDING_DIR.mkdir(
    parents=True,
    exist_ok=True
)

passed(
    "Embedding output directory is ready."
)


# ======================================================================
# EXTRACT EMBEDDINGS FOR ALL RECORDINGS
# ======================================================================

banner("EXTRACTING YAMNET EMBEDDINGS")

print(
    f"Total recordings to process: {len(df)}"
)

print()
print(
    "Embedding strategy:"
)

print(
    "YAMNet frame embeddings -> mean pooling -> "
    "one 1024-dimensional recording embedding"
)

print()

results = []

processed_count = 0
skipped_existing_count = 0
failed_count = 0


for index, row in df.iterrows():

    recording_id = row["_recording_id"]

    cache_path = Path(
        row["_resolved_cache_path"]
    )

    output_file = (
        EMBEDDING_DIR
        / f"{recording_id}.npy"
    )

    try:

        # ----------------------------------------------------------
        # Resume support
        # ----------------------------------------------------------

        if output_file.exists():

            existing_embedding = np.load(
                output_file
            )

            existing_embedding = np.asarray(
                existing_embedding
            )

            if (
                existing_embedding.shape
                == (EXPECTED_EMBEDDING_DIMENSION,)
                and
                np.all(
                    np.isfinite(existing_embedding)
                )
            ):

                skipped_existing_count += 1

                pooled_embedding = (
                    existing_embedding.astype(
                        np.float32
                    )
                )

                results.append(
                    {
                        "recording_id": recording_id,
                        "source_filename": str(
                            row[source_column]
                        ),
                        "unified_class": str(
                            row[class_column]
                        ),
                        "split": str(
                            row["_normalized_split"]
                        ),
                        "cache_path": str(
                            cache_path
                        ),
                        "embedding_path": str(
                            output_file
                        ),
                        "yamnet_embedding_frames": np.nan,
                        "yamnet_embedding_dimension": EXPECTED_EMBEDDING_DIMENSION,
                        "embedding_pooling": "mean",
                        "embedding_min": safe_float(
                            np.min(existing_embedding)
                        ),
                        "embedding_max": safe_float(
                            np.max(existing_embedding)
                        ),
                        "embedding_mean": safe_float(
                            np.mean(existing_embedding)
                        ),
                        "embedding_std": safe_float(
                            np.std(existing_embedding)
                        ),
                        "status": "existing",
                    }
                )

                processed_count += 1

                if (
                    processed_count % 50 == 0
                    or processed_count == len(df)
                ):
                    print(
                        f"Progress: "
                        f"{processed_count}/{len(df)}"
                    )

                continue

        # ----------------------------------------------------------
        # Load waveform
        # ----------------------------------------------------------

        waveform = np.load(
            cache_path
        )

        waveform = np.asarray(
            waveform,
            dtype=np.float32
        )

        if waveform.ndim != 1:
            raise ValueError(
                f"Waveform is not 1-D: "
                f"{waveform.shape}"
            )

        if len(waveform) != EXPECTED_SAMPLES:
            raise ValueError(
                f"Expected {EXPECTED_SAMPLES} samples, "
                f"got {len(waveform)}"
            )

        if not np.all(
            np.isfinite(waveform)
        ):
            raise ValueError(
                "Waveform contains non-finite values."
            )

        # ----------------------------------------------------------
        # YAMNet inference
        # ----------------------------------------------------------

        scores, embeddings, spectrogram = (
            yamnet_model(waveform)
        )

        embeddings_np = (
            embeddings.numpy()
        )

        # ----------------------------------------------------------
        # Validate frame embeddings
        # ----------------------------------------------------------

        if embeddings_np.ndim != 2:
            raise ValueError(
                f"Unexpected embedding shape: "
                f"{embeddings_np.shape}"
            )

        if (
            embeddings_np.shape[1]
            != EXPECTED_EMBEDDING_DIMENSION
        ):
            raise ValueError(
                f"Expected embedding dimension "
                f"{EXPECTED_EMBEDDING_DIMENSION}, "
                f"got {embeddings_np.shape[1]}"
            )

        if not np.all(
            np.isfinite(embeddings_np)
        ):
            raise ValueError(
                "YAMNet embeddings contain "
                "non-finite values."
            )

        # ----------------------------------------------------------
        # Mean pooling
        # ----------------------------------------------------------

        pooled_embedding = np.mean(
            embeddings_np,
            axis=0
        ).astype(
            np.float32
        )

        if pooled_embedding.shape != (
            EXPECTED_EMBEDDING_DIMENSION,
        ):
            raise ValueError(
                "Pooled embedding does not have "
                "shape (1024,)."
            )

        if not np.all(
            np.isfinite(pooled_embedding)
        ):
            raise ValueError(
                "Pooled embedding contains "
                "non-finite values."
            )

        # ----------------------------------------------------------
        # Save embedding
        # ----------------------------------------------------------

        np.save(
            output_file,
            pooled_embedding
        )

        # ----------------------------------------------------------
        # Store metadata
        # ----------------------------------------------------------

        results.append(
            {
                "recording_id": recording_id,
                "source_filename": str(
                    row[source_column]
                ),
                "unified_class": str(
                    row[class_column]
                ),
                "split": str(
                    row["_normalized_split"]
                ),
                "cache_path": str(
                    cache_path
                ),
                "embedding_path": str(
                    output_file
                ),
                "yamnet_embedding_frames": int(
                    embeddings_np.shape[0]
                ),
                "yamnet_embedding_dimension": int(
                    embeddings_np.shape[1]
                ),
                "embedding_pooling": "mean",
                "embedding_min": safe_float(
                    np.min(pooled_embedding)
                ),
                "embedding_max": safe_float(
                    np.max(pooled_embedding)
                ),
                "embedding_mean": safe_float(
                    np.mean(pooled_embedding)
                ),
                "embedding_std": safe_float(
                    np.std(pooled_embedding)
                ),
                "status": "extracted",
            }
        )

        processed_count += 1

        if (
            processed_count % 25 == 0
            or processed_count == len(df)
        ):
            print(
                f"Progress: "
                f"{processed_count}/{len(df)}"
            )

    except Exception as exc:

        failed_count += 1

        print()
        print(
            f"ERROR processing recording "
            f"{index + 1}/{len(df)}"
        )

        print(
            f"Source filename: "
            f"{row[source_column]}"
        )

        print(
            f"Recording ID: "
            f"{recording_id}"
        )

        print(
            f"Cache path: "
            f"{cache_path}"
        )

        print(
            f"Error: {exc}"
        )

        results.append(
            {
                "recording_id": recording_id,
                "source_filename": str(
                    row[source_column]
                ),
                "unified_class": str(
                    row[class_column]
                ),
                "split": str(
                    row["_normalized_split"]
                ),
                "cache_path": str(
                    cache_path
                ),
                "embedding_path": str(
                    output_file
                ),
                "yamnet_embedding_frames": np.nan,
                "yamnet_embedding_dimension": np.nan,
                "embedding_pooling": "mean",
                "embedding_min": np.nan,
                "embedding_max": np.nan,
                "embedding_mean": np.nan,
                "embedding_std": np.nan,
                "status": f"failed: {exc}",
            }
        )


# ======================================================================
# EXTRACTION COMPLETION VERIFICATION
# ======================================================================

banner("EXTRACTION COMPLETION VERIFICATION")

print(
    f"Total manifest recordings: "
    f"{EXPECTED_TOTAL}"
)

print(
    f"Successfully processed/existing: "
    f"{processed_count}"
)

print(
    f"Existing embeddings reused: "
    f"{skipped_existing_count}"
)

print(
    f"Failed recordings: "
    f"{failed_count}"
)

if failed_count != 0:
    fail(
        f"YAMNet embedding extraction failed for "
        f"{failed_count} recordings."
    )

if processed_count != EXPECTED_TOTAL:
    fail(
        f"Expected {EXPECTED_TOTAL} processed recordings, "
        f"got {processed_count}."
    )

passed(
    f"All {EXPECTED_TOTAL} recordings processed successfully."
)


# ======================================================================
# BUILD RESULT MANIFEST
# ======================================================================

banner("CREATING YAMNET EMBEDDING MANIFEST")

result_df = pd.DataFrame(
    results
)

# Reorder columns
result_columns = [
    "recording_id",
    "source_filename",
    "unified_class",
    "split",
    "cache_path",
    "embedding_path",
    "yamnet_embedding_frames",
    "yamnet_embedding_dimension",
    "embedding_pooling",
    "embedding_min",
    "embedding_max",
    "embedding_mean",
    "embedding_std",
    "status",
]

result_df = result_df[
    result_columns
]


print(
    f"Result manifest rows: "
    f"{len(result_df)}"
)

print(
    f"Result manifest columns: "
    f"{len(result_df.columns)}"
)


if len(result_df) != EXPECTED_TOTAL:
    fail(
        "Result manifest does not contain "
        "all 1495 recordings."
    )

passed(
    "Result manifest contains all 1495 recordings."
)


# ======================================================================
# RESULT MANIFEST UNIQUE-ID CHECK
# ======================================================================

result_unique_ids = (
    result_df["recording_id"]
    .nunique()
)

if result_unique_ids != EXPECTED_TOTAL:
    fail(
        "Result manifest contains duplicate "
        "recording IDs."
    )

passed(
    "Result manifest recording IDs are unique."
)


# ======================================================================
# EMBEDDING FILE VERIFICATION
# ======================================================================

banner("EMBEDDING FILE VERIFICATION")

missing_embedding_files = []

invalid_embedding_files = []

for _, row in result_df.iterrows():

    embedding_path = Path(
        row["embedding_path"]
    )

    if not embedding_path.exists():

        missing_embedding_files.append(
            str(embedding_path)
        )

        continue

    try:

        embedding = np.load(
            embedding_path
        )

        if embedding.shape != (
            EXPECTED_EMBEDDING_DIMENSION,
        ):
            invalid_embedding_files.append(
                (
                    str(embedding_path),
                    embedding.shape,
                )
            )

        elif not np.all(
            np.isfinite(embedding)
        ):
            invalid_embedding_files.append(
                (
                    str(embedding_path),
                    "non-finite values",
                )
            )

    except Exception as exc:

        invalid_embedding_files.append(
            (
                str(embedding_path),
                str(exc),
            )
        )


if missing_embedding_files:

    print(
        f"Missing embedding files: "
        f"{len(missing_embedding_files)}"
    )

    for item in missing_embedding_files[:10]:
        print(item)

    fail(
        "One or more embedding files are missing."
    )


if invalid_embedding_files:

    print(
        f"Invalid embedding files: "
        f"{len(invalid_embedding_files)}"
    )

    for item in invalid_embedding_files[:10]:
        print(item)

    fail(
        "One or more embedding files are invalid."
    )


passed(
    f"All {EXPECTED_TOTAL} embedding files exist."
)

passed(
    "All embeddings have shape (1024,)."
)

passed(
    "All embedding values are finite."
)


# ======================================================================
# SPLIT DISTRIBUTION VERIFICATION
# ======================================================================

banner("EMBEDDING SPLIT VERIFICATION")

embedding_split_counts = (
    result_df["split"]
    .value_counts()
    .sort_index()
)

print(
    embedding_split_counts
)

if int(
    embedding_split_counts.get("train", 0)
) != EXPECTED_TRAIN:
    fail(
        "Embedding train count is incorrect."
    )

if int(
    embedding_split_counts.get("validation", 0)
) != EXPECTED_VALIDATION:
    fail(
        "Embedding validation count is incorrect."
    )

if int(
    embedding_split_counts.get("test", 0)
) != EXPECTED_TEST:
    fail(
        "Embedding test count is incorrect."
    )

passed(
    "Embedding split counts match the fixed experimental split."
)


# ======================================================================
# CLASS DISTRIBUTION VERIFICATION
# ======================================================================

banner("EMBEDDING CLASS VERIFICATION")

embedding_classes = sorted(
    result_df["unified_class"]
    .unique()
    .tolist()
)

if embedding_classes != sorted(
    EXPECTED_CLASSES
):
    fail(
        "Embedding manifest class list does not "
        "match the expected classes."
    )

passed(
    "All expected 13 classes are represented."
)


# ======================================================================
# RECORDING ISOLATION VERIFICATION ON OUTPUT
# ======================================================================

banner("OUTPUT RECORDING ISOLATION VERIFICATION")

output_train_ids = set(
    result_df.loc[
        result_df["split"] == "train",
        "recording_id"
    ]
)

output_validation_ids = set(
    result_df.loc[
        result_df["split"] == "validation",
        "recording_id"
    ]
)

output_test_ids = set(
    result_df.loc[
        result_df["split"] == "test",
        "recording_id"
    ]
)

if (
    output_train_ids
    & output_validation_ids
):
    fail(
        "Output embedding overlap detected "
        "between train and validation."
    )

if (
    output_train_ids
    & output_test_ids
):
    fail(
        "Output embedding overlap detected "
        "between train and test."
    )

if (
    output_validation_ids
    & output_test_ids
):
    fail(
        "Output embedding overlap detected "
        "between validation and test."
    )

passed(
    "Output embeddings are isolated across all splits."
)


# ======================================================================
# SAVE RESULT MANIFEST
# ======================================================================

banner("SAVING YAMNet Embeddings RESULT MANIFEST")

result_df.to_csv(
    RESULT_MANIFEST,
    index=False
)

print(
    f"Result manifest saved:"
)

print(
    RESULT_MANIFEST
)

passed(
    "YAMNet embedding manifest saved successfully."
)


# ======================================================================
# SUMMARY STATISTICS
# ======================================================================

banner("CALCULATING YAMNet Embeddings SUMMARY")

all_embeddings = []

for _, row in result_df.iterrows():

    embedding = np.load(
        Path(row["embedding_path"])
    )

    all_embeddings.append(
        embedding
    )

all_embeddings = np.stack(
    all_embeddings,
    axis=0
)

if all_embeddings.shape != (
    EXPECTED_TOTAL,
    EXPECTED_EMBEDDING_DIMENSION,
):
    fail(
        "Combined embedding matrix has an unexpected shape."
    )

if not np.all(
    np.isfinite(all_embeddings)
):
    fail(
        "Combined embedding matrix contains "
        "non-finite values."
    )

combined_mean = float(
    np.mean(all_embeddings)
)

combined_std = float(
    np.std(all_embeddings)
)

combined_min = float(
    np.min(all_embeddings)
)

combined_max = float(
    np.max(all_embeddings)
)

summary = {
    "total_recordings": EXPECTED_TOTAL,
    "train_recordings": EXPECTED_TRAIN,
    "validation_recordings": EXPECTED_VALIDATION,
    "test_recordings": EXPECTED_TEST,
    "number_of_classes": len(EXPECTED_CLASSES),
    "sample_rate_hz": EXPECTED_SAMPLE_RATE,
    "duration_seconds": EXPECTED_DURATION,
    "waveform_samples": EXPECTED_SAMPLES,
    "yamnet_model_url": YAMNET_MODEL_URL,
    "embedding_dimension": EXPECTED_EMBEDDING_DIMENSION,
    "embedding_pooling": "mean",
    "combined_embedding_matrix_rows": int(
        all_embeddings.shape[0]
    ),
    "combined_embedding_matrix_columns": int(
        all_embeddings.shape[1]
    ),
    "combined_embedding_min": combined_min,
    "combined_embedding_max": combined_max,
    "combined_embedding_mean": combined_mean,
    "combined_embedding_std": combined_std,
    "failed_recordings": failed_count,
}

summary_df = pd.DataFrame(
    [summary]
)

summary_df.to_csv(
    SUMMARY_FILE,
    index=False
)

print(
    f"Summary saved:"
)

print(
    SUMMARY_FILE
)

passed(
    "YAMNet Embeddings summary saved successfully."
)


# ======================================================================
# SAVE CONFIGURATION
# ======================================================================

config = {
    "project": "EcoSense-AI v2",
    "step": 22,
    "purpose": "YAMNet pretrained embedding extraction",
    "yamnet_model_url": YAMNET_MODEL_URL,
    "total_recordings": EXPECTED_TOTAL,
    "split_counts": {
        "train": EXPECTED_TRAIN,
        "validation": EXPECTED_VALIDATION,
        "test": EXPECTED_TEST,
    },
    "classes": EXPECTED_CLASSES,
    "sample_rate_hz": EXPECTED_SAMPLE_RATE,
    "duration_seconds": EXPECTED_DURATION,
    "waveform_samples": EXPECTED_SAMPLES,
    "embedding_dimension": EXPECTED_EMBEDDING_DIMENSION,
    "embedding_pooling": "mean",
    "recording_identity": (
        "unique audio-cache filename stem"
    ),
    "test_data_used_for_training": False,
    "test_data_used_for_model_selection": False,
}

with open(
    CONFIG_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        config,
        f,
        indent=4
    )


# ======================================================================
# FINAL OUTPUT VERIFICATION
# ======================================================================

banner("FINAL OUTPUT VERIFICATION")

if not RESULT_MANIFEST.exists():
    fail(
        "Result manifest does not exist."
    )

if not SUMMARY_FILE.exists():
    fail(
        "Summary file does not exist."
    )

if not CONFIG_FILE.exists():
    fail(
        "Configuration file does not exist."
    )

if len(result_df) != EXPECTED_TOTAL:
    fail(
        "Final result manifest row count is incorrect."
    )

if (
    result_df["recording_id"]
    .nunique()
    != EXPECTED_TOTAL
):
    fail(
        "Final result manifest contains duplicate IDs."
    )

if not np.all(
    np.isfinite(all_embeddings)
):
    fail(
        "Final embeddings contain non-finite values."
    )

passed(
    "YAMNet Embeddings result manifest exists."
)

passed(
    "YAMNet Embeddings summary exists."
)

passed(
    "YAMNet Embeddings configuration exists."
)

passed(
    f"All {EXPECTED_TOTAL} recordings have valid embeddings."
)

passed(
    "All embeddings have 1024 dimensions."
)

passed(
    "All embeddings contain finite numerical values."
)


# ======================================================================
# FINAL RESULT
# ======================================================================

banner("YAMNet Embeddings FINAL RESULT")

print(
    "PASS: Feature manifest contained exactly 1495 recordings."
)

print(
    "PASS: Fixed split verified: "
    "988 train / 247 validation / 260 test."
)

print(
    "PASS: Recording identity uses unique audio-cache "
    "identity rather than source filename."
)

print(
    "PASS: No recording overlap between train, "
    "validation and test."
)

print(
    "PASS: Pretrained YAMNet model loaded."
)

print(
    "PASS: YAMNet inference pipeline verified."
)

print(
    "PASS: All 1495 recordings processed."
)

print(
    "PASS: YAMNet frame-level embeddings extracted."
)

print(
    "PASS: Frame-level embeddings mean-pooled "
    "into 1024-dimensional recording embeddings."
)

print(
    "PASS: All 1495 embedding files verified."
)

print(
    "PASS: All embeddings contain finite values."
)

print(
    "PASS: Test recordings were not used for training."
)

print(
    "PASS: Test recordings were not used for model selection."
)

print()
print(
    "Output directory:"
)

print(
    YAMNET_EMBEDDINGS_DIR
)

print()
print(
    "Embedding manifest:"
)

print(
    RESULT_MANIFEST
)

print()
print(
    "Summary:"
)

print(
    SUMMARY_FILE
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
    "Original audio files were NOT modified."
)

print(
    "Original dataset split files were NOT modified."
)

print(
    "Original audio cache files were NOT modified."
)

print(
    "Original Log-Mel feature cache files were NOT modified."
)

print(
    "YAMNet Embeddings is complete."
)

print()
print("=" * 70)