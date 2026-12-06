"""
EcoSense-AI v2 - ATAF-NET v1 Test
ATAF-NET FINAL TEST EVALUATION

Purpose:
    Final held-out test evaluation of the ATAF-NET model trained in ATAF-NET v1 Training.

IMPORTANT:
    - the stages from YAMNet Embeddings to ATAF-NET v1 Training are NOT rerun.
    - The ATAF-NET v1 Training best checkpoint is loaded.
    - The 260-recording test partition is evaluated only once.
    - No model parameters are fitted using test data.
    - No model selection is performed using test data.
    - The test set remains completely isolated until this step.

Inputs:
    YAMNet Embeddings - YAMNet manifest
    AST Baseline - AST manifest
    Acoustic Feature Scaling - scaled acoustic feature matrix
    Acoustic Adaptive Fusion - adaptive-fusion manifest
    ATAF-NET v1 Training - ATAF-NET best model checkpoint
    Processed 16-kHz mono audio

Outputs:
    ATAF-NET v1 Test test predictions
    Test metrics
    Per-class metrics
    Confusion matrix
    Classification report
    Test feature manifest
    Configuration
    Artifact hashes
"""

import os
import json
import hashlib
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader

import tensorflow as tf
import tensorflow_hub as hub

from transformers import (
    AutoFeatureExtractor,
    ASTModel,
)

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


# ======================================================================
# CONFIGURATION
# ======================================================================

SEED = 42

PROJECT_ROOT = Path(
    __import__("os").environ.get("ECOSENSE_ROOT", ".")
)

ANALYSIS_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "analysis"
)

YAMNET_EMBEDDINGS_DIR = (
    ANALYSIS_ROOT
    / "yamnet_embeddings"
)

AST_BASELINE_DIR = (
    ANALYSIS_ROOT
    / "ast_baseline"
)

ACOUSTIC_FEATURE_SCALING_DIR = (
    ANALYSIS_ROOT
    / "acoustic_feature_scaling"
)

ACOUSTIC_ADAPTIVE_FUSION_DIR = (
    ANALYSIS_ROOT
    / "acoustic_adaptive_fusion"
)

ATAF_NET_V1_TRAINING_DIR = (
    ANALYSIS_ROOT
    / "ataf_net_v1_training"
)

ATAF_NET_V1_TEST_DIR = (
    ANALYSIS_ROOT
    / "ataf_net_v1_test"
)

FEATURE_DIR = (
    ATAF_NET_V1_TEST_DIR
    / "features"
)

MODEL_DIR = (
    ATAF_NET_V1_TRAINING_DIR
    / "models"
)

RESULT_DIR = (
    ATAF_NET_V1_TEST_DIR
    / "results"
)

CONFIG_DIR = (
    ATAF_NET_V1_TEST_DIR
    / "config"
)

LOG_DIR = (
    ATAF_NET_V1_TEST_DIR
    / "logs"
)

for directory in [
    FEATURE_DIR,
    RESULT_DIR,
    CONFIG_DIR,
    LOG_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )


# ======================================================================
# EXPERIMENT CONSTANTS
# ======================================================================

EXPECTED_TOTAL = 1495
EXPECTED_TRAIN = 988
EXPECTED_VALIDATION = 247
EXPECTED_TEST = 260

EXPECTED_YAMNET_DIM = 1024
EXPECTED_AST_DIM = 768
EXPECTED_ACOUSTIC_DIM = 52

EXPECTED_FUSION_DIM = (
    EXPECTED_YAMNET_DIM
    + EXPECTED_AST_DIM
)

TEMPORAL_LENGTH = 10

ACOUSTIC_PROJECTION_DIM = 128
GATE_HIDDEN_DIM = 128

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

CLASS_TO_INDEX = {
    class_name: index
    for index, class_name
    in enumerate(EXPECTED_CLASSES)
}

INDEX_TO_CLASS = {
    index: class_name
    for class_name, index
    in CLASS_TO_INDEX.items()
}


# ======================================================================
# SOURCE PATHS
# ======================================================================

YAMNET_MANIFEST = (
    YAMNET_EMBEDDINGS_DIR
    / "yamnet_embedding_manifest.csv"
)

AST_MANIFEST = (
    AST_BASELINE_DIR
    / "results"
    / "ast_feature_manifest.csv"
)

ACOUSTIC_ADAPTIVE_FUSION_MANIFEST = (
    ACOUSTIC_ADAPTIVE_FUSION_DIR
    / "results"
    / "acoustic_adaptive_fusion_manifest.csv"
)

ACOUSTIC_MATRIX = (
    ACOUSTIC_FEATURE_SCALING_DIR
    / "features"
    / "scaled_acoustic_feature_matrix.npy"
)

BEST_MODEL = (
    MODEL_DIR
    / "ataf_net_v1_training_best_ataf_net_model.pt"
)


# ======================================================================
# PROCESSED AUDIO
# ======================================================================

PROCESSED_AUDIO_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "audio_16k_mono"
)


# ======================================================================
# MODEL PARAMETERS
# ======================================================================

BATCH_SIZE = 16


# ======================================================================
# UTILITY FUNCTIONS
# ======================================================================

def print_header(title):

    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def fail(message):

    print(
        f"FAIL: {message}"
    )

    raise RuntimeError(
        message
    )


def sha256_file(path):

    sha256 = hashlib.sha256()

    with open(
        path,
        "rb",
    ) as file:

        while True:

            block = file.read(
                1024 * 1024
            )

            if not block:
                break

            sha256.update(
                block
            )

    return sha256.hexdigest()


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            seed
        )

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_path(path_value):

    path = Path(
        str(path_value)
    )

    if (
        path.is_absolute()
        and path.exists()
    ):

        return path

    candidates = [

        PROJECT_ROOT / path,

        YAMNET_EMBEDDINGS_DIR / path,

        AST_BASELINE_DIR / path,

        PROCESSED_AUDIO_DIR / path,

    ]

    for candidate in candidates:

        if candidate.exists():

            return candidate

    normalized = (
        str(path_value)
        .replace("\\", "/")
    )

    candidate = (
        PROJECT_ROOT
        / normalized
    )

    if candidate.exists():

        return candidate

    return None


# ======================================================================
# DIRECTORY VERIFICATION
# ======================================================================

print_header(
    "EcoSense-AI v2 - ATAF-NET v1 Test"
)

print(
    "ATAF-NET FINAL TEST EVALUATION"
)

print()

print(
    "The ATAF-NET v1 Training best ATAF-NET checkpoint "
    "will be evaluated on the untouched "
    "260-recording test partition."
)

print(
    "No training or model selection will "
    "be performed in ATAF-NET v1 Test."
)


print_header(
    "DIRECTORY VERIFICATION"
)

if not PROJECT_ROOT.exists():

    fail(
        "Project root does not exist."
    )

print(
    "PASS: Project root exists."
)

for name, directory in [

    (
        "YAMNet Embeddings",
        YAMNET_EMBEDDINGS_DIR,
    ),

    (
        "AST Baseline",
        AST_BASELINE_DIR,
    ),

    (
        "Acoustic Feature Scaling",
        ACOUSTIC_FEATURE_SCALING_DIR,
    ),

    (
        "Acoustic Adaptive Fusion",
        ACOUSTIC_ADAPTIVE_FUSION_DIR,
    ),

    (
        "ATAF-NET v1 Training",
        ATAF_NET_V1_TRAINING_DIR,
    ),

]:

    if not directory.exists():

        fail(
            f"{name} directory does not exist: "
            f"{directory}"
        )

    print(
        f"PASS: {name} directory exists."
    )


if not PROCESSED_AUDIO_DIR.exists():

    fail(
        "Processed audio directory does not exist: "
        f"{PROCESSED_AUDIO_DIR}"
    )

print(
    "PASS: Processed audio directory exists."
)

print(
    "PASS: ATAF-NET v1 Test output directories are ready."
)


# ======================================================================
# DEPENDENCY VERIFICATION
# ======================================================================

print_header(
    "DEPENDENCY VERIFICATION"
)

print(
    f"Python: "
    f"{__import__('sys').version.split()[0]}"
)

print(
    f"NumPy: {np.__version__}"
)

print(
    f"pandas: {pd.__version__}"
)

print(
    f"PyTorch: {torch.__version__}"
)

print(
    f"TensorFlow: {tf.__version__}"
)

print(
    f"Device: "
    f"{'cuda' if torch.cuda.is_available() else 'cpu'}"
)

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(
    "PASS: Required dependencies are available."
)


# ======================================================================
# REPRODUCIBILITY
# ======================================================================

print_header(
    "REPRODUCIBILITY CONFIGURATION"
)

print(
    f"Seed: {SEED}"
)

print(
    f"Batch size: {BATCH_SIZE}"
)

print(
    f"Temporal length: {TEMPORAL_LENGTH}"
)

set_seed(
    SEED
)

print(
    "PASS: Random seeds configured."
)


# ======================================================================
# SOURCE ARTIFACT VERIFICATION
# ======================================================================

print_header(
    "SOURCE ARTIFACT VERIFICATION"
)

required_sources = [

    (
        "YAMNet Embeddings YAMNet manifest",
        YAMNET_MANIFEST,
    ),

    (
        "AST Baseline AST manifest",
        AST_MANIFEST,
    ),

    (
        "Acoustic Feature Scaling acoustic matrix",
        ACOUSTIC_MATRIX,
    ),

    (
        "Acoustic Adaptive Fusion fusion manifest",
        ACOUSTIC_ADAPTIVE_FUSION_MANIFEST,
    ),

    (
        "ATAF-NET v1 Training best ATAF-NET model",
        BEST_MODEL,
    ),

]

for name, path in required_sources:

    if not path.exists():

        fail(
            f"{name} not found:\n{path}"
        )

    print(
        f"PASS: {name} located."
    )


# ======================================================================
# SOURCE HASHING
# ======================================================================

print_header(
    "SOURCE ARTIFACT HASHING"
)

source_hashes = []

for name, path in required_sources:

    print(
        f"Hashing: {name}"
    )

    source_hashes.append(
        {
            "artifact": name,
            "path": str(path),
            "sha256": sha256_file(path),
        }
    )

source_hash_df = pd.DataFrame(
    source_hashes
)

source_hash_path = (
    RESULT_DIR
    / "ataf_net_v1_test_source_artifact_hashes.csv"
)

source_hash_df.to_csv(
    source_hash_path,
    index=False,
)

print(
    f"PASS: Source hashes saved:\n"
    f"{source_hash_path}"
)


# ======================================================================
# LOAD MANIFESTS
# ======================================================================

print_header(
    "LOADING EXISTING MANIFESTS"
)

yamnet_df = pd.read_csv(
    YAMNET_MANIFEST
)

ast_df = pd.read_csv(
    AST_MANIFEST
)

fusion_df = pd.read_csv(
    ACOUSTIC_ADAPTIVE_FUSION_MANIFEST
)

acoustic_matrix = np.load(
    ACOUSTIC_MATRIX
)

print(
    f"YAMNet Embeddings rows: {len(yamnet_df)}"
)

print(
    f"AST Baseline rows: {len(ast_df)}"
)

print(
    f"Acoustic Adaptive Fusion rows: {len(fusion_df)}"
)

print(
    f"Acoustic matrix: "
    f"{acoustic_matrix.shape}"
)


# ======================================================================
# DATASET VERIFICATION
# ======================================================================

print_header(
    "EXISTING DATASET VERIFICATION"
)

for name, df in [

    ("YAMNet Embeddings", yamnet_df),
    ("AST Baseline", ast_df),
    ("Acoustic Adaptive Fusion", fusion_df),

]:

    if len(df) != EXPECTED_TOTAL:

        fail(
            f"{name} expected "
            f"{EXPECTED_TOTAL} recordings, "
            f"found {len(df)}."
        )

print(
    "PASS: All existing source artifacts "
    "contain the expected 1495 recordings."
)

if acoustic_matrix.shape != (
    EXPECTED_TOTAL,
    EXPECTED_ACOUSTIC_DIM,
):

    fail(
        "Acoustic Feature Scaling acoustic matrix shape mismatch."
    )

print(
    "PASS: Acoustic Feature Scaling acoustic matrix is "
    "(1495, 52)."
)


# ======================================================================
# RECORDING IDENTITY ALIGNMENT
# ======================================================================

print_header(
    "RECORDING IDENTITY ALIGNMENT"
)

for name, df in [

    ("YAMNet Embeddings", yamnet_df),
    ("AST Baseline", ast_df),
    ("Acoustic Adaptive Fusion", fusion_df),

]:

    if not df["recording_id"].is_unique:

        fail(
            f"{name} recording IDs are not unique."
        )

yamnet_ids = set(
    yamnet_df["recording_id"]
)

ast_ids = set(
    ast_df["recording_id"]
)

fusion_ids = set(
    fusion_df["recording_id"]
)

if yamnet_ids != ast_ids:

    fail(
        "YAMNet Embeddings and AST Baseline recording IDs "
        "do not align."
    )

if yamnet_ids != fusion_ids:

    fail(
        "YAMNet Embeddings and Acoustic Adaptive Fusion recording IDs "
        "do not align."
    )

print(
    "PASS: YAMNet Embeddings / AST Baseline / Acoustic Adaptive Fusion "
    "recording identities align exactly."
)


# ======================================================================
# CLASS ALIGNMENT
# ======================================================================

print_header(
    "CLASS ALIGNMENT"
)

for recording_id in yamnet_ids:

    yamnet_class = yamnet_df.loc[
        yamnet_df["recording_id"]
        == recording_id,
        "unified_class",
    ].iloc[0]

    ast_class = ast_df.loc[
        ast_df["recording_id"]
        == recording_id,
        "unified_class",
    ].iloc[0]

    fusion_class = fusion_df.loc[
        fusion_df["recording_id"]
        == recording_id,
        "unified_class",
    ].iloc[0]

    if not (
        yamnet_class
        == ast_class
        == fusion_class
    ):

        fail(
            f"Class mismatch for "
            f"{recording_id}"
        )

classes = sorted(
    fusion_df[
        "unified_class"
    ].unique()
)

if classes != sorted(
    EXPECTED_CLASSES
):

    fail(
        "Expected 13-class configuration "
        "was not preserved."
    )

print(
    "PASS: All 13 classes are aligned."
)


# ======================================================================
# FIXED SPLIT VERIFICATION
# ======================================================================

print_header(
    "FIXED SPLIT VERIFICATION"
)

expected_counts = {

    "train":
        EXPECTED_TRAIN,

    "validation":
        EXPECTED_VALIDATION,

    "test":
        EXPECTED_TEST,

}

for name, df in [

    ("YAMNet Embeddings", yamnet_df),
    ("AST Baseline", ast_df),
    ("Acoustic Adaptive Fusion", fusion_df),

]:

    counts = (
        df["split"]
        .value_counts()
        .to_dict()
    )

    print(
        f"{name}: {counts}"
    )

    for split_name, expected in (
        expected_counts.items()
    ):

        actual = counts.get(
            split_name,
            0,
        )

        if actual != expected:

            fail(
                f"{name} {split_name} "
                f"count mismatch. "
                f"Expected {expected}, "
                f"found {actual}."
            )

print(
    "PASS: Fixed 988 / 247 / 260 "
    "split verified."
)


# ======================================================================
# BUILD TEST REFERENCE ORDER
# ======================================================================

print_header(
    "BUILDING TEST RECORDING ORDER"
)

fusion_df = fusion_df.copy()

fusion_df["_class_index"] = (
    fusion_df[
        "unified_class"
    ].map(
        CLASS_TO_INDEX
    )
)

if fusion_df[
    "_class_index"
].isna().any():

    fail(
        "Unable to map all classes "
        "to class indices."
    )

fusion_df[
    "_class_index"
] = (
    fusion_df[
        "_class_index"
    ].astype(int)
)

test_df = fusion_df[
    fusion_df[
        "split"
    ].astype(str)
    == "test"
].copy()

if len(test_df) != EXPECTED_TEST:

    fail(
        f"Test partition contains "
        f"{len(test_df)} recordings; "
        f"expected {EXPECTED_TEST}."
    )

test_df = test_df.reset_index(
    drop=False
)

test_original_indices = (
    test_df[
        "index"
    ].to_numpy(
        dtype=np.int64
    )
)

test_recording_ids = (
    test_df[
        "recording_id"
    ].tolist()
)

test_labels = (
    test_df[
        "_class_index"
    ].to_numpy(
        dtype=np.int64
    )
)

print(
    f"Test recordings: "
    f"{len(test_recording_ids)}"
)

print(
    "PASS: 260-recording test partition "
    "identified."
)


# ======================================================================
# TEST ISOLATION CHECK
# ======================================================================

print_header(
    "TEST ISOLATION CHECK"
)

if len(
    set(test_recording_ids)
) != EXPECTED_TEST:

    fail(
        "Test recording IDs are not unique."
    )

if (
    set(test_recording_ids)
    & set(
        fusion_df[
            fusion_df[
                "split"
            ] != "test"
        ][
            "recording_id"
        ]
    )
):

    fail(
        "Test recordings overlap with "
        "non-test recordings."
    )

print(
    "PASS: Test partition contains exactly "
    "260 unique recordings."
)

print(
    "PASS: Test recordings do not overlap "
    "with training/validation recordings."
)


# ======================================================================
# PROCESSED AUDIO DISCOVERY
# ======================================================================

print_header(
    "PROCESSED AUDIO PATH DISCOVERY"
)

# IMPORTANT:
# YAMNet Embeddings establishes recording identity from the unique processed
# audio-cache filename stem, NOT from source_filename.
#
# YAMNet Embeddings's cache_path is the authoritative processed waveform cache.
# It contains the 16-kHz mono waveform as a NumPy .npy file.
#
# Therefore ATAF-NET v1 Test reuses YAMNet Embeddings's cache_path directly. It does not
# attempt to reconstruct a WAV filename from source_filename.

if "recording_id" not in yamnet_df.columns:
    fail(
        "YAMNet Embeddings YAMNet manifest does not contain recording_id."
    )

if "cache_path" not in yamnet_df.columns:
    fail(
        "YAMNet Embeddings YAMNet manifest does not contain cache_path. "
        f"Available columns: {list(yamnet_df.columns)}"
    )

# Verify the exact YAMNet Embeddings identity convention:
# <unique_hash>.npy -> recording_id = <unique_hash>
cache_stems = (
    yamnet_df["cache_path"]
    .astype(str)
    .map(lambda value: Path(value).stem)
)

manifest_ids = (
    yamnet_df["recording_id"]
    .astype(str)
    .str.strip()
)

if not cache_stems.equals(manifest_ids):
    mismatch = yamnet_df.loc[
        cache_stems != manifest_ids,
        ["recording_id", "cache_path"],
    ].head(10)

    fail(
        "YAMNet Embeddings cache identity does not match recording_id.\n"
        f"Mismatches:\n{mismatch.to_string(index=False)}"
    )

print(
    "PASS: YAMNet Embeddings recording identity uses the "
    "unique audio-cache filename stem."
)

audio_lookup = {}

for _, row in yamnet_df.iterrows():

    recording_id = str(
        row["recording_id"]
    ).strip()

    cache_value = str(
        row["cache_path"]
    ).strip()

    if not cache_value:
        fail(
            f"Empty cache_path for recording: {recording_id}"
        )

    resolved = resolve_path(
        cache_value
    )

    # If the manifest contains only a filename, resolve it directly
    # inside the processed audio cache.
    if resolved is None:
        filename = Path(
            cache_value
        ).name

        candidate = (
            PROCESSED_AUDIO_DIR
            / filename
        )

        if candidate.exists():
            resolved = candidate

    # Final exact-filename recursive fallback.
    if resolved is None:
        filename = Path(
            cache_value
        ).name

        matches = list(
            PROCESSED_AUDIO_DIR.rglob(
                filename
            )
        )

        if len(matches) == 1:
            resolved = matches[0]

        elif len(matches) > 1:
            fail(
                "Multiple processed cache files matched "
                f"{filename} for recording {recording_id}."
            )

    if resolved is None:
        fail(
            "Unable to resolve YAMNet Embeddings processed waveform cache "
            f"for recording: {recording_id}\n"
            f"YAMNet Embeddings cache_path: {cache_value}"
        )

    if resolved.suffix.lower() != ".npy":
        fail(
            "Resolved YAMNet Embeddings cache is not a .npy waveform cache.\n"
            f"Recording ID: {recording_id}\n"
            f"Resolved path: {resolved}"
        )

    if resolved.stem != recording_id:
        fail(
            "Resolved cache filename stem does not match "
            "recording_id.\n"
            f"Recording ID: {recording_id}\n"
            f"Resolved path: {resolved}\n"
            f"Resolved stem: {resolved.stem}"
        )

    audio_lookup[recording_id] = resolved

audio_paths = []

for recording_id in test_recording_ids:

    if recording_id not in audio_lookup:
        fail(
            "Test recording ID missing from YAMNet Embeddings "
            f"cache mapping: {recording_id}"
        )

    resolved = audio_lookup[
        recording_id
    ]

    if not resolved.exists():
        fail(
            "Resolved YAMNet Embeddings cache file does not exist:\n"
            f"{resolved}"
        )

    audio_paths.append(
        resolved
    )

print(
    f"PASS: All {EXPECTED_TEST} test recordings "
    "resolved through the YAMNet Embeddings cache_path."
)

print(
    "Processed waveform cache directory:\n"
    f"{PROCESSED_AUDIO_DIR}"
)

# LOAD PRETRAINED YAMNET
# ======================================================================

print_header(
    "LOADING PRETRAINED YAMNET"
)

YAMNET_MODEL_URL = (
    "https://tfhub.dev/google/yamnet/1"
)

yamnet_model = hub.load(
    YAMNET_MODEL_URL
)

print(
    "PASS: Pretrained YAMNet loaded."
)


# ======================================================================
# LOAD PRETRAINED AST
# ======================================================================

print_header(
    "LOADING PRETRAINED AST"
)

AST_MODEL_NAME = (
    "MIT/ast-finetuned-audioset-10-10-0.4593"
)

ast_feature_extractor = (
    AutoFeatureExtractor.from_pretrained(
        AST_MODEL_NAME
    )
)

ast_model = ASTModel.from_pretrained(
    AST_MODEL_NAME
)

ast_model = ast_model.to(
    DEVICE
)

ast_model.eval()

print(
    "PASS: Pretrained AST model loaded."
)

print(
    f"AST model: {AST_MODEL_NAME}"
)


# ======================================================================
# AUDIO LOADING
# ======================================================================

print_header(
    "PROCESSED WAVEFORM CACHE LOADING"
)

TARGET_SAMPLE_RATE = 16000
EXPECTED_WAVEFORM_SAMPLES = 80000


def load_audio(
    audio_path,
):
    """
    Load the already processed YAMNet Embeddings waveform cache.

    YAMNet Embeddings stores each processed recording as:
        - NumPy .npy
        - 1-D waveform
        - mono
        - 16,000 Hz
        - 5 seconds
        - 80,000 samples

    No WAV decoding, source-filename lookup, or additional resampling
    is performed here.
    """

    waveform = np.load(
        audio_path
    )

    waveform = np.asarray(
        waveform,
        dtype=np.float32,
    )

    if waveform.ndim != 1:
        fail(
            "Processed waveform is not 1-D.\n"
            f"Path: {audio_path}\n"
            f"Shape: {waveform.shape}"
        )

    if len(waveform) != EXPECTED_WAVEFORM_SAMPLES:
        fail(
            "Processed waveform has an unexpected length.\n"
            f"Path: {audio_path}\n"
            f"Expected samples: {EXPECTED_WAVEFORM_SAMPLES}\n"
            f"Found samples: {len(waveform)}"
        )

    if not np.all(
        np.isfinite(waveform)
    ):
        fail(
            "Processed waveform contains non-finite values.\n"
            f"Path: {audio_path}"
        )

    return waveform


print(
    "PASS: YAMNet Embeddings processed waveform loader configured."
)

print(
    f"Sample rate: {TARGET_SAMPLE_RATE} Hz"
)

print(
    f"Expected duration: "
    f"{EXPECTED_WAVEFORM_SAMPLES / TARGET_SAMPLE_RATE:.1f} seconds"
)

# YAMNET TEMPORAL FEATURE EXTRACTION
# ======================================================================

print_header(
    "YAMNET TEMPORAL FEATURE EXTRACTION"
)

print(
    "Extracting YAMNet frame embeddings "
    "for the 260 test recordings."
)

print(
    "These features are generated only "
    "for final test inference."
)


def extract_yamnet_temporal(
    audio,
):

    scores, embeddings, spectrogram = (
        yamnet_model(
            audio
        )
    )

    embeddings = embeddings.numpy()

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    if embeddings.ndim != 2:

        fail(
            "Unexpected YAMNet embedding "
            f"shape: {embeddings.shape}"
        )

    if embeddings.shape[1] != (
        EXPECTED_YAMNET_DIM
    ):

        fail(
            "Unexpected YAMNet embedding "
            f"dimension: {embeddings.shape}"
        )

    return embeddings


def temporal_sample(
    sequence,
    temporal_length=TEMPORAL_LENGTH,
):

    sequence = np.asarray(
        sequence,
        dtype=np.float32,
    )

    number_of_frames = (
        sequence.shape[0]
    )

    if number_of_frames <= 0:

        fail(
            "Empty temporal sequence encountered."
        )

    if number_of_frames == temporal_length:

        return sequence

    indices = np.linspace(
        0,
        number_of_frames - 1,
        temporal_length,
    )

    indices = np.round(
        indices
    ).astype(int)

    return sequence[
        indices
    ]


# ======================================================================
# AST TEMPORAL FEATURE EXTRACTION
# ======================================================================

print_header(
    "AST TEMPORAL FEATURE EXTRACTION"
)


def extract_ast_temporal(
    audio,
):

    audio_np = np.asarray(
        audio,
        dtype=np.float32,
    )

    inputs = ast_feature_extractor(
        audio_np,
        sampling_rate=TARGET_SAMPLE_RATE,
        return_tensors="pt",
    )

    input_values = (
        inputs["input_values"]
        .to(DEVICE)
    )

    with torch.no_grad():

        outputs = ast_model(
            input_values=input_values
        )

    hidden_states = (
        outputs.last_hidden_state
    )

    hidden_states = (
        hidden_states
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32)
    )

    if hidden_states.ndim != 3:

        fail(
            "Unexpected AST hidden-state "
            f"shape: {hidden_states.shape}"
        )

    # AST sequence:
    # batch x tokens x 768
    sequence = hidden_states[0]

    if sequence.shape[1] != (
        EXPECTED_AST_DIM
    ):

        fail(
            "Unexpected AST embedding "
            f"dimension: {sequence.shape}"
        )

    return sequence


# ======================================================================
# TEST TEMPORAL FEATURE EXTRACTION
# ======================================================================

print_header(
    "ATAF-NET v1 Test TEST TEMPORAL FEATURE EXTRACTION"
)

yamnet_test_features = np.zeros(
    (
        EXPECTED_TEST,
        TEMPORAL_LENGTH,
        EXPECTED_YAMNET_DIM,
    ),
    dtype=np.float32,
)

ast_test_features = np.zeros(
    (
        EXPECTED_TEST,
        TEMPORAL_LENGTH,
        EXPECTED_AST_DIM,
    ),
    dtype=np.float32,
)

test_feature_manifest_rows = []


for index, (
    recording_id,
    audio_path,
) in enumerate(
    zip(
        test_recording_ids,
        audio_paths,
    )
):

    audio = load_audio(
        audio_path
    )

    yamnet_sequence = (
        extract_yamnet_temporal(
            audio
        )
    )

    ast_sequence = (
        extract_ast_temporal(
            audio
        )
    )

    yamnet_sequence = (
        temporal_sample(
            yamnet_sequence,
            TEMPORAL_LENGTH,
        )
    )

    ast_sequence = (
        temporal_sample(
            ast_sequence,
            TEMPORAL_LENGTH,
        )
    )

    if yamnet_sequence.shape != (
        TEMPORAL_LENGTH,
        EXPECTED_YAMNET_DIM,
    ):

        fail(
            f"YAMNet temporal shape mismatch "
            f"for {recording_id}: "
            f"{yamnet_sequence.shape}"
        )

    if ast_sequence.shape != (
        TEMPORAL_LENGTH,
        EXPECTED_AST_DIM,
    ):

        fail(
            f"AST temporal shape mismatch "
            f"for {recording_id}: "
            f"{ast_sequence.shape}"
        )

    if not np.all(
        np.isfinite(
            yamnet_sequence
        )
    ):

        fail(
            f"Non-finite YAMNet temporal "
            f"features: {recording_id}"
        )

    if not np.all(
        np.isfinite(
            ast_sequence
        )
    ):

        fail(
            f"Non-finite AST temporal "
            f"features: {recording_id}"
        )

    yamnet_test_features[
        index
    ] = yamnet_sequence

    ast_test_features[
        index
    ] = ast_sequence

    test_feature_manifest_rows.append(
        {
            "recording_id":
                recording_id,
            "unified_class":
                test_df.loc[
                    index,
                    "unified_class",
                ],
            "split":
                "test",
            "processed_audio_path":
                str(audio_path),
            "yamnet_temporal_length":
                TEMPORAL_LENGTH,
            "yamnet_dimension":
                EXPECTED_YAMNET_DIM,
            "ast_temporal_length":
                TEMPORAL_LENGTH,
            "ast_dimension":
                EXPECTED_AST_DIM,
        }
    )

    if (
        (index + 1) % 25 == 0
        or index + 1
        == EXPECTED_TEST
    ):

        print(
            f"Test temporal features: "
            f"{index + 1}/"
            f"{EXPECTED_TEST}"
        )


# ======================================================================
# SAVE TEMPORAL FEATURES
# ======================================================================

print_header(
    "SAVING ATAF-NET v1 Test TEST TEMPORAL FEATURES"
)

yamnet_test_path = (
    FEATURE_DIR
    / "test_yamnet_temporal_features.npy"
)

ast_test_path = (
    FEATURE_DIR
    / "test_ast_temporal_features.npy"
)

np.save(
    yamnet_test_path,
    yamnet_test_features,
)

np.save(
    ast_test_path,
    ast_test_features,
)

test_feature_manifest = pd.DataFrame(
    test_feature_manifest_rows
)

test_feature_manifest_path = (
    RESULT_DIR
    / "test_temporal_feature_manifest.csv"
)

test_feature_manifest.to_csv(
    test_feature_manifest_path,
    index=False,
)

print(
    f"PASS: YAMNet test temporal features saved:\n"
    f"{yamnet_test_path}"
)

print(
    f"PASS: AST test temporal features saved:\n"
    f"{ast_test_path}"
)

print(
    f"PASS: Test temporal manifest saved:\n"
    f"{test_feature_manifest_path}"
)


# ======================================================================
# TEMPORAL FEATURE VERIFICATION
# ======================================================================

print_header(
    "TEST TEMPORAL FEATURE VERIFICATION"
)

if yamnet_test_features.shape != (
    EXPECTED_TEST,
    TEMPORAL_LENGTH,
    EXPECTED_YAMNET_DIM,
):

    fail(
        "YAMNet test temporal matrix "
        "shape mismatch."
    )

if ast_test_features.shape != (
    EXPECTED_TEST,
    TEMPORAL_LENGTH,
    EXPECTED_AST_DIM,
):

    fail(
        "AST test temporal matrix "
        "shape mismatch."
    )

if not np.all(
    np.isfinite(
        yamnet_test_features
    )
):

    fail(
        "Non-finite YAMNet test features."
    )

if not np.all(
    np.isfinite(
        ast_test_features
    )
):

    fail(
        "Non-finite AST test features."
    )

print(
    f"YAMNet temporal shape: "
    f"{yamnet_test_features.shape}"
)

print(
    f"AST temporal shape: "
    f"{ast_test_features.shape}"
)

print(
    "PASS: Test temporal features verified."
)


# ======================================================================
# ACOUSTIC TEST FEATURES
# ======================================================================

print_header(
    "BUILDING TEST ACOUSTIC FEATURES"
)

acoustic_test_features = (
    acoustic_matrix[
        test_original_indices
    ].astype(
        np.float32
    )
)

if acoustic_test_features.shape != (
    EXPECTED_TEST,
    EXPECTED_ACOUSTIC_DIM,
):

    fail(
        "Test acoustic feature matrix "
        "shape mismatch."
    )

if not np.all(
    np.isfinite(
        acoustic_test_features
    )
):

    fail(
        "Non-finite test acoustic "
        "features detected."
    )

print(
    f"Test acoustic matrix: "
    f"{acoustic_test_features.shape}"
)

print(
    "PASS: Existing Acoustic Feature Scaling acoustic "
    "features aligned with the 260 "
    "test recordings."
)


# ======================================================================
# DATASET
# ======================================================================

class ATAFTestDataset(
    Dataset
):

    def __init__(
        self,
        yamnet,
        ast,
        acoustic,
        labels,
    ):

        self.yamnet = torch.tensor(
            yamnet,
            dtype=torch.float32,
        )

        self.ast = torch.tensor(
            ast,
            dtype=torch.float32,
        )

        self.acoustic = torch.tensor(
            acoustic,
            dtype=torch.float32,
        )

        self.labels = torch.tensor(
            labels,
            dtype=torch.long,
        )

    def __len__(
        self
    ):

        return len(
            self.labels
        )

    def __getitem__(
        self,
        index,
    ):

        return (
            self.yamnet[index],
            self.ast[index],
            self.acoustic[index],
            self.labels[index],
        )


test_dataset = ATAFTestDataset(
    yamnet_test_features,
    ast_test_features,
    acoustic_test_features,
    test_labels,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)

print_header(
    "TEST DATA LOADER"
)

print(
    f"Test samples: "
    f"{len(test_dataset)}"
)

print(
    f"Test batches: "
    f"{len(test_loader)}"
)

print(
    "PASS: Test DataLoader created."
)

print(
    "PASS: shuffle=False preserves deterministic "
    "test-recording order."
)


# ======================================================================
# ATAF-NET MODEL
# ======================================================================

print_header(
    "RECONSTRUCTING ATAF-NET"
)


class ATAFNet(
    nn.Module
):
    def __init__(
        self,
        yamnet_dim=EXPECTED_YAMNET_DIM,
        ast_dim=EXPECTED_AST_DIM,
        acoustic_dim=EXPECTED_ACOUSTIC_DIM,
        acoustic_projection_dim=ACOUSTIC_PROJECTION_DIM,
        gate_hidden_dim=GATE_HIDDEN_DIM,
        temporal_hidden_dim=256,
        attention_hidden_dim=128,
        num_classes=NUM_CLASSES,
    ):
        super().__init__()

        self.yamnet_dim = (
            yamnet_dim
        )

        self.ast_dim = (
            ast_dim
        )

        self.acoustic_dim = (
            acoustic_dim
        )

        self.temporal_length = (
            temporal_length
        )

        self.fusion_dim = (
            yamnet_dim
            + ast_dim
        )

        # --------------------------------------------------------------
        # Acoustic projection
        # --------------------------------------------------------------

        self.acoustic_projection = (
            nn.Sequential(

                nn.Linear(
                    acoustic_dim,
                    acoustic_projection_dim,
                ),

                nn.ReLU(),

            )
        )

        # --------------------------------------------------------------
        # Acoustic-conditioned YAMNet gate
        # --------------------------------------------------------------

        self.yamnet_gate = (
            nn.Sequential(

                nn.Linear(
                    acoustic_projection_dim,
                    gate_hidden_dim,
                ),

                nn.ReLU(),

                nn.Linear(
                    gate_hidden_dim,
                    yamnet_dim,
                ),

                nn.Sigmoid(),

            )
        )

        # --------------------------------------------------------------
        # Acoustic-conditioned AST gate
        # --------------------------------------------------------------

        self.ast_gate = (
            nn.Sequential(

                nn.Linear(
                    acoustic_projection_dim,
                    gate_hidden_dim,
                ),

                nn.ReLU(),

                nn.Linear(
                    gate_hidden_dim,
                    ast_dim,
                ),

                nn.Sigmoid(),

            )
        )

        # --------------------------------------------------------------
        # Acoustic-guided temporal attention
        # --------------------------------------------------------------

        self.temporal_attention = (
            nn.Sequential(

                nn.Linear(
                    fusion_dim
                    + acoustic_projection_dim,
                    gate_hidden_dim,
                ),

                nn.Tanh(),

                nn.Linear(
                    gate_hidden_dim,
                    1,
                ),

            )
        )

        # --------------------------------------------------------------
        # Classifier
        # --------------------------------------------------------------

        self.classifier = (
            nn.Sequential(

                nn.Linear(
                    fusion_dim,
                    256,
                ),

                nn.ReLU(),

                nn.Dropout(
                    0.30
                ),

                nn.Linear(
                    256,
                    128,
                ),

                nn.ReLU(),

                nn.Dropout(
                    0.20
                ),

                nn.Linear(
                    128,
                    num_classes,
                ),

            )
        )

    def forward(
        self,
        yamnet,
        ast,
        acoustic,
        return_attention=False,
    ):

        acoustic_projected = (
            self.acoustic_projection(
                acoustic
            )
        )

        yamnet_gate = (
            self.yamnet_gate(
                acoustic_projected
            )
        )

        ast_gate = (
            self.ast_gate(
                acoustic_projected
            )
        )

        weighted_yamnet = (
            yamnet
            * yamnet_gate.unsqueeze(1)
        )

        weighted_ast = (
            ast
            * ast_gate.unsqueeze(1)
        )

        temporal_fused = torch.cat(
            [
                weighted_yamnet,
                weighted_ast,
            ],
            dim=2,
        )

        acoustic_temporal = (
            acoustic_projected
            .unsqueeze(1)
            .expand(
                -1,
                temporal_fused.size(1),
                -1,
            )
        )

        temporal_attention_input = (
            torch.cat(
                [
                    temporal_fused,
                    acoustic_temporal,
                ],
                dim=2,
            )
        )

        temporal_scores = (
            self.temporal_attention(
                temporal_attention_input
            )
            .squeeze(-1)
        )

        temporal_weights = torch.softmax(
            temporal_scores,
            dim=1,
        )

        fused = (
            temporal_fused
            * temporal_weights.unsqueeze(-1)
        ).sum(
            dim=1
        )

        logits = self.classifier(
            fused
        )

        if return_attention:

            return (
                logits,
                temporal_weights,
                yamnet_gate,
                ast_gate,
            )

        return logits


model = ATAFNet(
    yamnet_dim=EXPECTED_YAMNET_DIM,
    ast_dim=EXPECTED_AST_DIM,
    acoustic_dim=EXPECTED_ACOUSTIC_DIM,
    acoustic_projection_dim=ACOUSTIC_PROJECTION_DIM,
    gate_hidden_dim=GATE_HIDDEN_DIM,
    temporal_length=TEMPORAL_LENGTH,
    num_classes=NUM_CLASSES,
).to(
    DEVICE
)


# ======================================================================
# LOAD BEST ATAF-NET v1 Training CHECKPOINT
# ======================================================================

print_header(
    "LOADING BEST ATAF-NET v1 Training ATAF-NET CHECKPOINT"
)

checkpoint = torch.load(
    BEST_MODEL,
    map_location=DEVICE,
)

if (
    "model_state_dict"
    not in checkpoint
):

    fail(
        "ATAF-NET v1 Training checkpoint does not "
        "contain model_state_dict."
    )

model.load_state_dict(
    checkpoint[
        "model_state_dict"
    ]
)

model.eval()

print(
    f"Checkpoint epoch: "
    f"{checkpoint.get('epoch', 'unknown')}"
)

print(
    f"Recorded validation accuracy: "
    f"{checkpoint.get('best_validation_accuracy', 'unknown')}"
)

print(
    f"Recorded validation loss: "
    f"{checkpoint.get('best_validation_loss', 'unknown')}"
)

print(
    "PASS: ATAF-NET v1 Training best ATAF-NET "
    "checkpoint loaded."
)

print(
    "IMPORTANT: Model parameters are "
    "NOT updated in ATAF-NET v1 Test."
)


# ======================================================================
# MODEL PARAMETER VERIFICATION
# ======================================================================

print_header(
    "MODEL PARAMETER VERIFICATION"
)

total_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
)

trainable_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)

print(
    f"Total parameters: "
    f"{total_parameters}"
)

print(
    f"Trainable parameters: "
    f"{trainable_parameters}"
)

print(
    "PASS: ATAF-NET model reconstructed "
    "for inference."
)


# ======================================================================
# FORWARD PASS SANITY CHECK
# ======================================================================

print_header(
    "ATAF-NET FORWARD PASS SANITY CHECK"
)

model.eval()

with torch.no_grad():

    dummy_yamnet = torch.zeros(
        2,
        TEMPORAL_LENGTH,
        EXPECTED_YAMNET_DIM,
        device=DEVICE,
    )

    dummy_ast = torch.zeros(
        2,
        TEMPORAL_LENGTH,
        EXPECTED_AST_DIM,
        device=DEVICE,
    )

    dummy_acoustic = torch.zeros(
        2,
        EXPECTED_ACOUSTIC_DIM,
        device=DEVICE,
    )

    (
        dummy_logits,
        dummy_attention,
        dummy_yamnet_gate,
        dummy_ast_gate,
    ) = model(
        dummy_yamnet,
        dummy_ast,
        dummy_acoustic,
        return_attention=True,
    )

print(
    f"Dummy logits: "
    f"{tuple(dummy_logits.shape)}"
)

print(
    f"Dummy temporal attention: "
    f"{tuple(dummy_attention.shape)}"
)

print(
    f"Dummy YAMNet gates: "
    f"{tuple(dummy_yamnet_gate.shape)}"
)

print(
    f"Dummy AST gates: "
    f"{tuple(dummy_ast_gate.shape)}"
)

if dummy_logits.shape != (
    2,
    NUM_CLASSES,
):

    fail(
        "ATAF-NET dummy output shape "
        "is incorrect."
    )

if dummy_attention.shape != (
    2,
    TEMPORAL_LENGTH,
):

    fail(
        "Temporal attention shape "
        "is incorrect."
    )

print(
    "PASS: ATAF-NET inference forward "
    "pass verified."
)


# ======================================================================
# FINAL TEST EVALUATION
# ======================================================================

print_header(
    "ATAF-NET FINAL TEST EVALUATION"
)

print(
    "WARNING:"
)

print(
    "The following evaluation uses the "
    "previously untouched 260-recording "
    "test partition."
)

print(
    "No training is performed."
)

print(
    "No validation-based model selection "
    "is performed."
)

print(
    "The ATAF-NET v1 Training checkpoint is frozen."
)


criterion = nn.CrossEntropyLoss()

all_predictions = []
all_targets = []
all_probabilities = []

running_loss = 0.0
total_samples = 0

attention_records = []


with torch.no_grad():

    for batch_index, (
        yamnet,
        ast,
        acoustic,
        targets,
    ) in enumerate(
        test_loader
    ):

        yamnet = yamnet.to(
            DEVICE
        )

        ast = ast.to(
            DEVICE
        )

        acoustic = acoustic.to(
            DEVICE
        )

        targets = targets.to(
            DEVICE
        )

        (
            logits,
            temporal_attention,
            yamnet_gate,
            ast_gate,
        ) = model(
            yamnet,
            ast,
            acoustic,
            return_attention=True,
        )

        loss = criterion(
            logits,
            targets,
        )

        probabilities = torch.softmax(
            logits,
            dim=1,
        )

        predictions = torch.argmax(
            logits,
            dim=1,
        )

        batch_size = (
            targets.size(0)
        )

        running_loss += (
            loss.item()
            * batch_size
        )

        total_samples += (
            batch_size
        )

        all_targets.extend(
            targets
            .cpu()
            .numpy()
            .tolist()
        )

        all_predictions.extend(
            predictions
            .cpu()
            .numpy()
            .tolist()
        )

        all_probabilities.extend(
            probabilities
            .cpu()
            .numpy()
            .tolist()
        )

        temporal_attention_np = (
            temporal_attention
            .cpu()
            .numpy()
        )

        yamnet_gate_np = (
            yamnet_gate
            .cpu()
            .numpy()
        )

        ast_gate_np = (
            ast_gate
            .cpu()
            .numpy()
        )

        for local_index in range(
            batch_size
        ):

            global_index = (
                batch_index
                * BATCH_SIZE
                + local_index
            )

            attention_records.append(
                {
                    "recording_id":
                        test_recording_ids[
                            global_index
                        ],

                    "attention_t1":
                        float(
                            temporal_attention_np[
                                local_index,
                                0,
                            ]
                        ),

                    "attention_t2":
                        float(
                            temporal_attention_np[
                                local_index,
                                1,
                            ]
                        ),

                    "attention_t3":
                        float(
                            temporal_attention_np[
                                local_index,
                                2,
                            ]
                        ),

                    "attention_t4":
                        float(
                            temporal_attention_np[
                                local_index,
                                3,
                            ]
                        ),

                    "attention_t5":
                        float(
                            temporal_attention_np[
                                local_index,
                                4,
                            ]
                        ),

                    "attention_t6":
                        float(
                            temporal_attention_np[
                                local_index,
                                5,
                            ]
                        ),

                    "attention_t7":
                        float(
                            temporal_attention_np[
                                local_index,
                                6,
                            ]
                        ),

                    "attention_t8":
                        float(
                            temporal_attention_np[
                                local_index,
                                7,
                            ]
                        ),

                    "attention_t9":
                        float(
                            temporal_attention_np[
                                local_index,
                                8,
                            ]
                        ),

                    "attention_t10":
                        float(
                            temporal_attention_np[
                                local_index,
                                9,
                            ]
                        ),

                    "mean_yamnet_gate":
                        float(
                            yamnet_gate_np[
                                local_index
                            ].mean()
                        ),

                    "mean_ast_gate":
                        float(
                            ast_gate_np[
                                local_index
                            ].mean()
                        ),
                }
            )

        if (
            (batch_index + 1)
            % 5
            == 0
            or batch_index + 1
            == len(test_loader)
        ):

            print(
                f"Test batches evaluated: "
                f"{batch_index + 1}/"
                f"{len(test_loader)}"
            )


# ======================================================================
# TEST METRICS
# ======================================================================

print_header(
    "FINAL ATAF-NET TEST METRICS"
)

all_targets = np.asarray(
    all_targets,
    dtype=np.int64,
)

all_predictions = np.asarray(
    all_predictions,
    dtype=np.int64,
)

all_probabilities = np.asarray(
    all_probabilities,
    dtype=np.float32,
)

if len(all_targets) != EXPECTED_TEST:

    fail(
        "Final target count does not equal "
        "260."
    )

if len(all_predictions) != EXPECTED_TEST:

    fail(
        "Final prediction count does not "
        "equal 260."
    )

test_loss = (
    running_loss
    / total_samples
)

test_accuracy = accuracy_score(
    all_targets,
    all_predictions,
)

test_balanced_accuracy = (
    balanced_accuracy_score(
        all_targets,
        all_predictions,
    )
)

test_precision_macro = (
    precision_score(
        all_targets,
        all_predictions,
        average="macro",
        zero_division=0,
    )
)

test_recall_macro = (
    recall_score(
        all_targets,
        all_predictions,
        average="macro",
        zero_division=0,
    )
)

test_f1_macro = (
    f1_score(
        all_targets,
        all_predictions,
        average="macro",
        zero_division=0,
    )
)

test_precision_weighted = (
    precision_score(
        all_targets,
        all_predictions,
        average="weighted",
        zero_division=0,
    )
)

test_recall_weighted = (
    recall_score(
        all_targets,
        all_predictions,
        average="weighted",
        zero_division=0,
    )
)

test_f1_weighted = (
    f1_score(
        all_targets,
        all_predictions,
        average="weighted",
        zero_division=0,
    )
)


print(
    f"Test loss: "
    f"{test_loss:.6f}"
)

print(
    f"Test accuracy: "
    f"{test_accuracy:.6f}"
)

print(
    f"Test balanced accuracy: "
    f"{test_balanced_accuracy:.6f}"
)

print(
    f"Test macro precision: "
    f"{test_precision_macro:.6f}"
)

print(
    f"Test macro recall: "
    f"{test_recall_macro:.6f}"
)

print(
    f"Test macro F1: "
    f"{test_f1_macro:.6f}"
)

print(
    f"Test weighted precision: "
    f"{test_precision_weighted:.6f}"
)

print(
    f"Test weighted recall: "
    f"{test_recall_weighted:.6f}"
)

print(
    f"Test weighted F1: "
    f"{test_f1_weighted:.6f}"
)


# ======================================================================
# CONFUSION MATRIX
# ======================================================================

print_header(
    "CONFUSION MATRIX"
)

cm = confusion_matrix(
    all_targets,
    all_predictions,
    labels=np.arange(
        NUM_CLASSES
    ),
)

cm_df = pd.DataFrame(
    cm,
    index=EXPECTED_CLASSES,
    columns=EXPECTED_CLASSES,
)

cm_path = (
    RESULT_DIR
    / "ataf_net_confusion_matrix.csv"
)

cm_df.to_csv(
    cm_path
)

print(
    cm_df.to_string()
)

print()

print(
    f"PASS: Confusion matrix saved:\n"
    f"{cm_path}"
)


# ======================================================================
# CLASSIFICATION REPORT
# ======================================================================

print_header(
    "PER-CLASS CLASSIFICATION REPORT"
)

classification_report_dict = (
    classification_report(
        all_targets,
        all_predictions,
        labels=np.arange(
            NUM_CLASSES
        ),
        target_names=EXPECTED_CLASSES,
        output_dict=True,
        zero_division=0,
    )
)

classification_report_df = (
    pd.DataFrame(
        classification_report_dict
    ).transpose()
)

classification_report_path = (
    RESULT_DIR
    / "ataf_net_classification_report.csv"
)

classification_report_df.to_csv(
    classification_report_path
)

print(
    classification_report_df.to_string()
)

print()

print(
    f"PASS: Classification report saved:\n"
    f"{classification_report_path}"
)


# ======================================================================
# PER-RECORDING PREDICTIONS
# ======================================================================

print_header(
    "SAVING PER-RECORDING TEST PREDICTIONS"
)

prediction_rows = []

for index, recording_id in enumerate(
    test_recording_ids
):

    true_index = int(
        all_targets[index]
    )

    predicted_index = int(
        all_predictions[index]
    )

    row = {

        "recording_id":
            recording_id,

        "split":
            "test",

        "true_class":
            INDEX_TO_CLASS[
                true_index
            ],

        "predicted_class":
            INDEX_TO_CLASS[
                predicted_index
            ],

        "correct":
            bool(
                true_index
                == predicted_index
            ),

        "confidence":
            float(
                np.max(
                    all_probabilities[
                        index
                    ]
                )
            ),

    }

    for class_index in range(
        NUM_CLASSES
    ):

        row[
            f"prob_"
            f"{INDEX_TO_CLASS[class_index]}"
        ] = float(
            all_probabilities[
                index,
                class_index,
            ]
        )

    prediction_rows.append(
        row
    )

prediction_df = pd.DataFrame(
    prediction_rows
)

prediction_path = (
    RESULT_DIR
    / "ataf_net_v1_test_ataf_net_test_predictions.csv"
)

prediction_df.to_csv(
    prediction_path,
    index=False,
)

print(
    f"PASS: Test predictions saved:\n"
    f"{prediction_path}"
)


# ======================================================================
# ATTENTION / GATE ANALYSIS
# ======================================================================

print_header(
    "SAVING ATAF-NET ATTENTION AND GATE OUTPUTS"
)

attention_df = pd.DataFrame(
    attention_records
)

attention_path = (
    RESULT_DIR
    / "ataf_net_attention_gate_outputs.csv"
)

attention_df.to_csv(
    attention_path,
    index=False,
)

print(
    f"PASS: Attention/gate outputs saved:\n"
    f"{attention_path}"
)


# ======================================================================
# ATTENTION SANITY CHECK
# ======================================================================

print_header(
    "ATAF-NET TEST ATTENTION SANITY CHECK"
)

attention_columns = [
    f"attention_t{i}"
    for i in range(
        1,
        TEMPORAL_LENGTH + 1,
    )
]

attention_matrix = (
    attention_df[
        attention_columns
    ].to_numpy()
)

attention_sums = (
    attention_matrix.sum(
        axis=1
    )
)

if not np.allclose(
    attention_sums,
    1.0,
    atol=1e-5,
):

    fail(
        "Temporal attention weights "
        "are not normalized."
    )

if (
    attention_matrix.min()
    < -1e-7
):

    fail(
        "Negative temporal attention "
        "weights detected."
    )

yamnet_gate_mean = (
    attention_df[
        "mean_yamnet_gate"
    ].to_numpy()
)

ast_gate_mean = (
    attention_df[
        "mean_ast_gate"
    ].to_numpy()
)

if not (
    np.all(
        (yamnet_gate_mean >= 0)
        & (yamnet_gate_mean <= 1)
    )
):

    fail(
        "YAMNet gate values are outside "
        "the expected [0,1] range."
    )

if not (
    np.all(
        (ast_gate_mean >= 0)
        & (ast_gate_mean <= 1)
    )
):

    fail(
        "AST gate values are outside "
        "the expected [0,1] range."
    )

print(
    "PASS: Temporal attention weights "
    "are normalized."
)

print(
    "PASS: Acoustic-conditioned YAMNet "
    "gates are within [0,1]."
)

print(
    "PASS: Acoustic-conditioned AST "
    "gates are within [0,1]."
)


# ======================================================================
# ERROR ANALYSIS
# ======================================================================

print_header(
    "TEST ERROR ANALYSIS"
)

incorrect_df = (
    prediction_df[
        prediction_df[
            "correct"
        ] == False
    ].copy()
)

correct_count = int(
    prediction_df[
        "correct"
    ].sum()
)

incorrect_count = len(
    incorrect_df
)

print(
    f"Correct predictions: "
    f"{correct_count}"
)

print(
    f"Incorrect predictions: "
    f"{incorrect_count}"
)

print(
    f"Total test recordings: "
    f"{EXPECTED_TEST}"
)

if (
    correct_count
    + incorrect_count
    != EXPECTED_TEST
):

    fail(
        "Correct + incorrect predictions "
        "do not equal 260."
    )

incorrect_path = (
    RESULT_DIR
    / "ataf_net_test_errors.csv"
)

incorrect_df.to_csv(
    incorrect_path,
    index=False,
)

print(
    f"PASS: Test error list saved:\n"
    f"{incorrect_path}"
)


# ======================================================================
# TEST CLASS DISTRIBUTION
# ======================================================================

print_header(
    "TEST CLASS DISTRIBUTION"
)

class_distribution = (
    prediction_df[
        "true_class"
    ]
    .value_counts()
    .reindex(
        EXPECTED_CLASSES,
        fill_value=0,
    )
)

class_distribution_df = (
    class_distribution
    .rename(
        "test_count"
    )
    .reset_index()
    .rename(
        columns={
            "index":
                "class",
        }
    )
)

class_distribution_path = (
    RESULT_DIR
    / "test_class_distribution.csv"
)

class_distribution_df.to_csv(
    class_distribution_path,
    index=False,
)

print(
    class_distribution_df.to_string(
        index=False
    )
)

print(
    f"PASS: Test class distribution saved:\n"
    f"{class_distribution_path}"
)


# ======================================================================
# FINAL TEST ISOLATION VERIFICATION
# ======================================================================

print_header(
    "FINAL TEST ISOLATION VERIFICATION"
)

print(
    "Parameter fitting performed in ATAF-NET v1 Test: NO"
)

print(
    "Optimizer created in ATAF-NET v1 Test: NO"
)

print(
    "Gradient computation performed: NO"
)

print(
    "Backpropagation performed: NO"
)

print(
    "Model selection performed: NO"
)

print(
    "Validation metric used to modify model: NO"
)

print(
    "Test recordings evaluated: "
    f"{EXPECTED_TEST}"
)

print(
    "PASS: ATAF-NET checkpoint remained frozen."
)

print(
    "PASS: Test data was used only for "
    "final held-out evaluation."
)

print(
    "PASS: No test labels were used "
    "to modify model parameters."
)


# ======================================================================
# FINAL TEST SUMMARY
# ======================================================================

print_header(
    "CREATING ATAF-NET v1 Test TEST SUMMARY"
)

summary = {

    "experiment":
        "ATAF-NET Final Test Evaluation",

    "step":
        38,

    "total_recordings":
        EXPECTED_TOTAL,

    "training_recordings":
        EXPECTED_TRAIN,

    "validation_recordings":
        EXPECTED_VALIDATION,

    "test_recordings":
        EXPECTED_TEST,

    "num_classes":
        NUM_CLASSES,

    "classes":
        EXPECTED_CLASSES,

    "yamnet_dimension":
        EXPECTED_YAMNET_DIM,

    "ast_dimension":
        EXPECTED_AST_DIM,

    "acoustic_dimension":
        EXPECTED_ACOUSTIC_DIM,

    "fusion_dimension":
        EXPECTED_FUSION_DIM,

    "temporal_length":
        TEMPORAL_LENGTH,

    "best_epoch":
        checkpoint.get(
            "epoch",
            None,
        ),

    "best_validation_accuracy":
        checkpoint.get(
            "best_validation_accuracy",
            None,
        ),

    "best_validation_loss":
        checkpoint.get(
            "best_validation_loss",
            None,
        ),

    "test_loss":
        float(
            test_loss
        ),

    "test_accuracy":
        float(
            test_accuracy
        ),

    "test_balanced_accuracy":
        float(
            test_balanced_accuracy
        ),

    "test_macro_precision":
        float(
            test_precision_macro
        ),

    "test_macro_recall":
        float(
            test_recall_macro
        ),

    "test_macro_f1":
        float(
            test_f1_macro
        ),

    "test_weighted_precision":
        float(
            test_precision_weighted
        ),

    "test_weighted_recall":
        float(
            test_recall_weighted
        ),

    "test_weighted_f1":
        float(
            test_f1_weighted
        ),

    "correct_predictions":
        correct_count,

    "incorrect_predictions":
        incorrect_count,

    "checkpoint_frozen":
        True,

    "parameter_fitting_performed":
        False,

    "model_selection_performed":
        False,

    "test_evaluation_performed":
        True,

    "seed":
        SEED,

    "device":
        str(
            DEVICE
        ),

}

summary_df = pd.DataFrame(
    [
        {
            "metric":
                key,
            "value":
                value,
        }

        for key, value
        in summary.items()
    ]
)

summary_path = (
    RESULT_DIR
    / "ataf_net_test_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False,
)

print(
    f"PASS: Test summary saved:\n"
    f"{summary_path}"
)


# ======================================================================
# ATAF-NET v1 Test CONFIGURATION
# ======================================================================

print_header(
    "SAVING ATAF-NET v1 Test CONFIGURATION"
)

config = {

    "step":
        38,

    "experiment":
        "ATAF-NET Final Test Evaluation",

    "purpose":
        "Final held-out evaluation of "
        "the ATAF-NET v1 Training best ATAF-NET model.",

    "seed":
        SEED,

    "dataset": {

        "total":
            EXPECTED_TOTAL,

        "train":
            EXPECTED_TRAIN,

        "validation":
            EXPECTED_VALIDATION,

        "test":
            EXPECTED_TEST,

        "classes":
            EXPECTED_CLASSES,

    },

    "model": {

        "yamnet_dimension":
            EXPECTED_YAMNET_DIM,

        "ast_dimension":
            EXPECTED_AST_DIM,

        "acoustic_dimension":
            EXPECTED_ACOUSTIC_DIM,

        "fusion_dimension":
            EXPECTED_FUSION_DIM,

        "temporal_length":
            TEMPORAL_LENGTH,

        "acoustic_projection_dimension":
            ACOUSTIC_PROJECTION_DIM,

        "gate_hidden_dimension":
            GATE_HIDDEN_DIM,

    },

    "evaluation_protocol": {

        "checkpoint":
            str(
                BEST_MODEL
            ),

        "checkpoint_frozen":
            True,

        "training_performed":
            False,

        "parameter_fitting_performed":
            False,

        "model_selection_performed":
            False,

        "test_evaluation_performed":
            True,

        "test_recordings":
            EXPECTED_TEST,

    },

    "results": {

        "test_loss":
            float(
                test_loss
            ),

        "test_accuracy":
            float(
                test_accuracy
            ),

        "test_balanced_accuracy":
            float(
                test_balanced_accuracy
            ),

        "test_macro_precision":
            float(
                test_precision_macro
            ),

        "test_macro_recall":
            float(
                test_recall_macro
            ),

        "test_macro_f1":
            float(
                test_f1_macro
            ),

        "test_weighted_precision":
            float(
                test_precision_weighted
            ),

        "test_weighted_recall":
            float(
                test_recall_weighted
            ),

        "test_weighted_f1":
            float(
                test_f1_weighted
            ),

    },

    "artifacts": {

        "test_yamnet_temporal_features":
            str(
                yamnet_test_path
            ),

        "test_ast_temporal_features":
            str(
                ast_test_path
            ),

        "test_temporal_manifest":
            str(
                test_feature_manifest_path
            ),

        "test_predictions":
            str(
                prediction_path
            ),

        "confusion_matrix":
            str(
                cm_path
            ),

        "classification_report":
            str(
                classification_report_path
            ),

        "attention_gate_outputs":
            str(
                attention_path
            ),

        "test_errors":
            str(
                incorrect_path
            ),

        "test_summary":
            str(
                summary_path
            ),

    },

}


config_path = (
    CONFIG_DIR
    / "ataf_net_test_config.json"
)

with open(
    config_path,
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        config,
        file,
        indent=4,
    )

print(
    f"PASS: ATAF-NET v1 Test configuration saved:\n"
    f"{config_path}"
)


# ======================================================================
# ARTIFACT HASHING
# ======================================================================

print_header(
    "ATAF-NET v1 Test ARTIFACT HASHING"
)

artifact_paths = [

    (
        "test_yamnet_temporal_features",
        yamnet_test_path,
    ),

    (
        "test_ast_temporal_features",
        ast_test_path,
    ),

    (
        "test_temporal_manifest",
        test_feature_manifest_path,
    ),

    (
        "ataf_net_v1_test_test_predictions",
        prediction_path,
    ),

    (
        "confusion_matrix",
        cm_path,
    ),

    (
        "classification_report",
        classification_report_path,
    ),

    (
        "attention_gate_outputs",
        attention_path,
    ),

    (
        "test_errors",
        incorrect_path,
    ),

    (
        "test_class_distribution",
        class_distribution_path,
    ),

    (
        "test_summary",
        summary_path,
    ),

    (
        "configuration",
        config_path,
    ),

]

artifact_hashes = []

for name, path in artifact_paths:

    if not path.exists():

        fail(
            f"Expected ATAF-NET v1 Test artifact "
            f"does not exist: {path}"
        )

    artifact_hashes.append(
        {
            "artifact":
                name,

            "path":
                str(path),

            "sha256":
                sha256_file(path),
        }
    )

artifact_hash_df = pd.DataFrame(
    artifact_hashes
)

artifact_hash_path = (
    RESULT_DIR
    / "artifact_hashes.csv"
)

artifact_hash_df.to_csv(
    artifact_hash_path,
    index=False,
)

print(
    f"PASS: ATAF-NET v1 Test artifact hashes saved:\n"
    f"{artifact_hash_path}"
)


# ======================================================================
# FINAL OUTPUT VERIFICATION
# ======================================================================

print_header(
    "FINAL ATAF-NET v1 Test OUTPUT VERIFICATION"
)

final_outputs = [

    yamnet_test_path,

    ast_test_path,

    test_feature_manifest_path,

    prediction_path,

    cm_path,

    classification_report_path,

    attention_path,

    incorrect_path,

    class_distribution_path,

    summary_path,

    config_path,

    source_hash_path,

    artifact_hash_path,

]

for path in final_outputs:

    if not path.exists():

        fail(
            f"Output file missing:\n{path}"
        )

    print(
        f"PASS: {path.name}"
    )

print(
    "PASS: All ATAF-NET v1 Test output files verified."
)


# ======================================================================
# FINAL RESULT
# ======================================================================

print_header(
    "ATAF-NET v1 Test FINAL RESULT"
)

print(
    "ATAF-NET FINAL TEST EVALUATION COMPLETE"
)

print()

print(
    f"Test recordings evaluated: "
    f"{EXPECTED_TEST}"
)

print(
    f"Test loss: "
    f"{test_loss:.6f}"
)

print(
    f"Test accuracy: "
    f"{test_accuracy:.6f}"
)

print(
    f"Test balanced accuracy: "
    f"{test_balanced_accuracy:.6f}"
)

print(
    f"Test macro precision: "
    f"{test_precision_macro:.6f}"
)

print(
    f"Test macro recall: "
    f"{test_recall_macro:.6f}"
)

print(
    f"Test macro F1: "
    f"{test_f1_macro:.6f}"
)

print(
    f"Test weighted F1: "
    f"{test_f1_weighted:.6f}"
)

print()

print(
    f"Correct predictions: "
    f"{correct_count}"
)

print(
    f"Incorrect predictions: "
    f"{incorrect_count}"
)

print()

print(
    "PASS: ATAF-NET v1 Training ATAF-NET checkpoint "
    "was loaded without retraining."
)

print(
    "PASS: Test data was evaluated only "
    "for final held-out performance."
)

print(
    "PASS: No test data was used for "
    "parameter fitting."
)

print(
    "PASS: No test data was used for "
    "model selection."
)

print(
    "PASS: Fixed dataset split preserved."
)

print()

print(
    "ATAF-NET v1 Test test summary:"
)

print(
    summary_path
)

print()

print(
    "ATAF-NET v1 Test predictions:"
)

print(
    prediction_path
)

print()

print(
    "Confusion matrix:"
)

print(
    cm_path
)

print()

print(
    "Classification report:"
)

print(
    classification_report_path
)

print()

print(
    "ATAF-NET v1 Test output directory:"
)

print(
    ATAF_NET_V1_TEST_DIR
)

print()

print("=" * 78)
print("ATAF-NET v1 Test COMPLETE")
print("=" * 78)