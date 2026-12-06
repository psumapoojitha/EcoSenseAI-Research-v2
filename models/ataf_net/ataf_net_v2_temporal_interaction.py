"""
EcoSense-AI v2 - ATAF-NET v2 Training
ATAF-NET v2: ACOUSTIC-GUIDED TEMPORAL ADAPTIVE FUSION NETWORK WITH TEMPORAL INTERACTION

Purpose
-------
Train the final temporal ATAF-NET model using:

    Existing processed audio
        ->
    YAMNet frame sequence
        +
    AST token sequence
        +
    Acoustic Feature Scaling scaled acoustic descriptors
        ->
    Acoustic-conditioned temporal attention
        ->
    Adaptive cross-modal fusion
        ->
    Classification

IMPORTANT
---------
This script does NOT rerun the stages from YAMNet Embeddings to Adaptive Fusion Evaluation.

It reuses:
    - YAMNet Embeddings fixed recording manifest / processed audio
    - Acoustic Feature Scaling scaled acoustic feature matrix
    - AST Baseline AST model configuration
    - fixed 988 / 247 / 260 split

New temporal feature caches are created only for ATAF-NET v2 Training.

TEST POLICY
-----------
Test recordings are NOT used for:
    - parameter fitting
    - validation
    - model selection
    - early stopping
    - hyperparameter selection

Only training and validation recordings are used by ATAF-NET
during ATAF-NET v2 Training.

Architecture
------------
YAMNet:
    frame sequence -> 1024-D

AST:
    token sequence -> 768-D

Acoustic:
    52-D -> 128-D

Temporal length:
    fixed alignment length = 10

ATAF representation:
    10 x (1024 + 768) = 10 x 1792

Mechanism:
    acoustic-conditioned modality gates
    +
    acoustic-guided temporal attention
    +
    temporal aggregation
    +
    classifier

No Adaptive Fusion Evaluation test evaluation is repeated here.
"""

import os
import sys
import json
import hashlib
import random
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score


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

# Existing artifacts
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

ADAPTIVE_FUSION_EVALUATION_DIR = (
    ANALYSIS_ROOT
    / "adaptive_fusion_test_evaluation"
)

# Existing processed audio
AUDIO_CACHE_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "audio_16k_mono"
)

# New ATAF-NET v2 Training directory
ATAF_NET_V2_TRAINING_DIR = (
    ANALYSIS_ROOT
    / "ataf_net_v2_training"
)

FEATURE_DIR = (
    ATAF_NET_V2_TRAINING_DIR
    / "features"
)

MODEL_DIR = (
    ATAF_NET_V2_TRAINING_DIR
    / "models"
)

RESULT_DIR = (
    ATAF_NET_V2_TRAINING_DIR
    / "results"
)

CONFIG_DIR = (
    ATAF_NET_V2_TRAINING_DIR
    / "config"
)

LOG_DIR = (
    ATAF_NET_V2_TRAINING_DIR
    / "logs"
)

for directory in [
    FEATURE_DIR,
    MODEL_DIR,
    RESULT_DIR,
    CONFIG_DIR,
    LOG_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )


# ======================================================================
# EXISTING SOURCE ARTIFACTS
# ======================================================================

YAMNET_EMBEDDINGS_MANIFEST = (
    YAMNET_EMBEDDINGS_DIR
    / "yamnet_embedding_manifest.csv"
)

ACOUSTIC_FEATURE_SCALING_MATRIX = (
    ACOUSTIC_FEATURE_SCALING_DIR
    / "features"
    / "scaled_acoustic_feature_matrix.npy"
)

ACOUSTIC_ADAPTIVE_FUSION_MANIFEST = (
    ACOUSTIC_ADAPTIVE_FUSION_DIR
    / "results"
    / "acoustic_adaptive_fusion_manifest.csv"
)

# AST Baseline manifest is used only as an identity/configuration reference.
AST_BASELINE_MANIFEST = (
    AST_BASELINE_DIR
    / "results"
    / "ast_feature_manifest.csv"
)


# ======================================================================
# EXPERIMENT CONSTANTS
# ======================================================================

EXPECTED_TOTAL = 1495
EXPECTED_TRAIN = 988
EXPECTED_VALIDATION = 247
EXPECTED_TEST = 260

EXPECTED_SAMPLE_RATE = 16000
EXPECTED_DURATION = 5.0
EXPECTED_SAMPLES = 80000

YAMNET_DIM = 1024
AST_DIM = 768
ACOUSTIC_DIM = 52

TEMPORAL_LENGTH = 10

ACOUSTIC_PROJECTION_DIM = 128
GATE_HIDDEN_DIM = 128
TEMPORAL_HIDDEN_DIM = 256
ATTENTION_HIDDEN_DIM = 128

FUSION_DIM = (
    YAMNET_DIM
    + AST_DIM
)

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
    name: index
    for index, name in enumerate(
        EXPECTED_CLASSES
    )
}


# ======================================================================
# AST CONFIGURATION
# ======================================================================

AST_MODEL_NAME = (
    "MIT/ast-finetuned-audioset-10-10-0.4593"
)

AST_SAMPLE_RATE = 16000


# ======================================================================
# TRAINING CONFIGURATION
# ======================================================================

BATCH_SIZE = 16
EPOCHS = 50

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4

PATIENCE = 10

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ======================================================================
# OUTPUT PATHS
# ======================================================================

YAMNET_SEQUENCE_DIR = (
    FEATURE_DIR
    / "yamnet_frame_sequences"
)

AST_SEQUENCE_DIR = (
    FEATURE_DIR
    / "ast_token_sequences"
)

FUSION_SEQUENCE_DIR = (
    FEATURE_DIR
    / "aligned_temporal_sequences"
)

for directory in [
    YAMNET_SEQUENCE_DIR,
    AST_SEQUENCE_DIR,
    FUSION_SEQUENCE_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

TEMPORAL_MANIFEST = (
    RESULT_DIR
    / "ataf_net_v2_training_ataf_temporal_feature_manifest.csv"
)

TRAINING_HISTORY = (
    RESULT_DIR
    / "ataf_training_history.csv"
)

TRAINING_SUMMARY = (
    RESULT_DIR
    / "ataf_training_summary.csv"
)

CONFIG_PATH = (
    CONFIG_DIR
    / "ataf_net_config.json"
)

BEST_MODEL_PATH = (
    MODEL_DIR
    / "ataf_net_v2_training_best_ataf_net_model.pt"
)

LAST_MODEL_PATH = (
    MODEL_DIR
    / "last_ataf_net_model.pt"
)

SOURCE_HASH_PATH = (
    RESULT_DIR
    / "source_artifact_hashes.csv"
)

ARTIFACT_HASH_PATH = (
    RESULT_DIR
    / "artifact_hashes.csv"
)


# ======================================================================
# UTILITY FUNCTIONS
# ======================================================================

def banner(title):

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


def passed(message):

    print(
        f"PASS: {message}"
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

            sha256.update(block)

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


def normalize_split(value):

    text = str(
        value
    ).strip().lower()

    if text in {
        "train",
        "training",
    }:

        return "train"

    if text in {
        "val",
        "valid",
        "validation",
    }:

        return "validation"

    if text in {
        "test",
        "testing",
    }:

        return "test"

    return text


def resolve_audio_path(
    value
):

    if pd.isna(value):
        return None

    text = str(
        value
    ).strip()

    if not text:
        return None

    candidate = Path(
        text
    )

    if (
        candidate.is_absolute()
        and candidate.exists()
    ):

        return candidate

    candidate = (
        PROJECT_ROOT
        / text
    )

    if candidate.exists():

        return candidate

    candidate = (
        AUDIO_CACHE_DIR
        / Path(text).name
    )

    if candidate.exists():

        return candidate

    matches = list(
        AUDIO_CACHE_DIR.glob(
            Path(text).name
        )
    )

    if len(matches) == 1:

        return matches[0]

    return None


def recording_id_from_path(
    path
):

    return Path(
        path
    ).stem


def validate_sequence(
    sequence,
    dimension,
    name,
):

    sequence = np.asarray(
        sequence,
        dtype=np.float32
    )

    if sequence.ndim != 2:

        fail(
            f"{name} sequence must be 2-D. "
            f"Found {sequence.shape}."
        )

    if sequence.shape[1] != dimension:

        fail(
            f"{name} dimension mismatch. "
            f"Expected {dimension}, "
            f"found {sequence.shape[1]}."
        )

    if not np.all(
        np.isfinite(sequence)
    ):

        fail(
            f"{name} contains non-finite values."
        )

    return sequence


# ======================================================================
# START
# ======================================================================

banner(
    "EcoSense-AI v2 - ATAF-NET v2 Training"
)

print(
    "ATAF-NET: ACOUSTIC-GUIDED TEMPORAL "
    "ADAPTIVE FUSION NETWORK"
)

print()
print(
    "Existing the stages from YAMNet Embeddings to Adaptive Fusion Evaluation are NOT rerun."
)

print(
    "Processed audio is reused."
)

print(
    "Only new ATAF-NET v2 Training temporal features and "
    "ATAF-NET parameters are created."
)


# ======================================================================
# DIRECTORY VERIFICATION
# ======================================================================

banner(
    "DIRECTORY VERIFICATION"
)

required_directories = [
    (
        "Project root",
        PROJECT_ROOT,
    ),
    (
        "Processed audio cache",
        AUDIO_CACHE_DIR,
    ),
    (
        "YAMNet Embeddings directory",
        YAMNET_EMBEDDINGS_DIR,
    ),
    (
        "AST Baseline directory",
        AST_BASELINE_DIR,
    ),
    (
        "Acoustic Feature Scaling directory",
        ACOUSTIC_FEATURE_SCALING_DIR,
    ),
    (
        "Acoustic Adaptive Fusion directory",
        ACOUSTIC_ADAPTIVE_FUSION_DIR,
    ),
]

for name, path in required_directories:

    if not path.exists():

        fail(
            f"{name} does not exist:\n{path}"
        )

    passed(
        f"{name} exists."
    )

passed(
    "ATAF-NET v2 Training output directories are ready."
)


# ======================================================================
# DEPENDENCY VERIFICATION
# ======================================================================

banner(
    "DEPENDENCY VERIFICATION"
)

print(
    f"Python: "
    f"{sys.version.split()[0]}"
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
    f"Device: {DEVICE}"
)

try:

    import tensorflow as tf
    import tensorflow_hub as hub

    print(
        f"TensorFlow: {tf.__version__}"
    )

    print(
        f"TensorFlow Hub: {hub.__version__}"
    )

except Exception as exc:

    fail(
        "TensorFlow / TensorFlow Hub required "
        "for YAMNet temporal extraction.\n"
        f"{exc}"
    )


try:

    from transformers import (
        AutoFeatureExtractor,
        ASTModel,
    )

except Exception as exc:

    fail(
        "Hugging Face transformers is required "
        "for AST temporal extraction.\n"
        f"{exc}"
    )


passed(
    "Required dependencies are available."
)


# ======================================================================
# REPRODUCIBILITY
# ======================================================================

banner(
    "REPRODUCIBILITY CONFIGURATION"
)

print(
    f"Seed: {SEED}"
)

print(
    f"Batch size: {BATCH_SIZE}"
)

print(
    f"Maximum epochs: {EPOCHS}"
)

print(
    f"Learning rate: {LEARNING_RATE}"
)

print(
    f"Weight decay: {WEIGHT_DECAY}"
)

print(
    f"Early stopping patience: {PATIENCE}"
)

set_seed(
    SEED
)

passed(
    "Random seeds configured."
)


# ======================================================================
# SOURCE ARTIFACT VERIFICATION
# ======================================================================

banner(
    "SOURCE ARTIFACT VERIFICATION"
)

required_sources = [
    (
        "YAMNet Embeddings YAMNet manifest",
        YAMNET_EMBEDDINGS_MANIFEST,
    ),
    (
        "AST Baseline AST manifest",
        AST_BASELINE_MANIFEST,
    ),
    (
        "Acoustic Feature Scaling acoustic matrix",
        ACOUSTIC_FEATURE_SCALING_MATRIX,
    ),
    (
        "Acoustic Adaptive Fusion fusion manifest",
        ACOUSTIC_ADAPTIVE_FUSION_MANIFEST,
    ),
]

for name, path in required_sources:

    if not path.exists():

        fail(
            f"{name} not found:\n{path}"
        )

    passed(
        f"{name} located."
    )


# ======================================================================
# SOURCE HASHING
# ======================================================================

banner(
    "SOURCE ARTIFACT HASHING"
)

source_hashes = []

for name, path in required_sources:

    source_hashes.append(
        {
            "artifact": name,
            "path": str(path),
            "sha256": sha256_file(path),
        }
    )

pd.DataFrame(
    source_hashes
).to_csv(
    SOURCE_HASH_PATH,
    index=False
)

passed(
    f"Source hashes saved:\n"
    f"{SOURCE_HASH_PATH}"
)


# ======================================================================
# LOAD MANIFESTS
# ======================================================================

banner(
    "LOADING EXISTING MANIFESTS"
)

yamnet_df = pd.read_csv(
    YAMNET_EMBEDDINGS_MANIFEST
)

ast_df = pd.read_csv(
    AST_BASELINE_MANIFEST
)

fusion_df = pd.read_csv(
    ACOUSTIC_ADAPTIVE_FUSION_MANIFEST
)

acoustic_matrix = np.load(
    ACOUSTIC_FEATURE_SCALING_MATRIX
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
# MANIFEST VERIFICATION
# ======================================================================

banner(
    "EXISTING DATASET VERIFICATION"
)

if len(yamnet_df) != EXPECTED_TOTAL:
    fail(
        "YAMNet Embeddings manifest does not contain "
        "1495 recordings."
    )

if len(ast_df) != EXPECTED_TOTAL:
    fail(
        "AST Baseline manifest does not contain "
        "1495 recordings."
    )

if len(fusion_df) != EXPECTED_TOTAL:
    fail(
        "Acoustic Adaptive Fusion manifest does not contain "
        "1495 recordings."
    )

if acoustic_matrix.shape != (
    EXPECTED_TOTAL,
    ACOUSTIC_DIM,
):

    fail(
        "Acoustic Feature Scaling acoustic matrix has "
        "unexpected dimensions."
    )

passed(
    "All existing source artifacts contain "
    "the expected 1495 recordings."
)

passed(
    "Acoustic Feature Scaling acoustic matrix is "
    "(1495, 52)."
)


# ======================================================================
# IDENTITY ALIGNMENT
# ======================================================================

banner(
    "RECORDING IDENTITY ALIGNMENT"
)

if not yamnet_df[
    "recording_id"
].is_unique:

    fail(
        "YAMNet Embeddings recording IDs are not unique."
    )

if not ast_df[
    "recording_id"
].is_unique:

    fail(
        "AST Baseline recording IDs are not unique."
    )

if not fusion_df[
    "recording_id"
].is_unique:

    fail(
        "Acoustic Adaptive Fusion recording IDs are not unique."
    )


yamnet_ids = set(
    yamnet_df[
        "recording_id"
    ]
)

ast_ids = set(
    ast_df[
        "recording_id"
    ]
)

fusion_ids = set(
    fusion_df[
        "recording_id"
    ]
)

if yamnet_ids != ast_ids:

    fail(
        "YAMNet Embeddings and AST Baseline recording "
        "identities do not align."
    )

if yamnet_ids != fusion_ids:

    fail(
        "YAMNet Embeddings and Acoustic Adaptive Fusion recording "
        "identities do not align."
    )

passed(
    "YAMNet Embeddings / AST Baseline / Acoustic Adaptive Fusion "
    "recording identities align exactly."
)


# ======================================================================
# SPLIT ALIGNMENT
# ======================================================================

banner(
    "FIXED SPLIT VERIFICATION"
)

yamnet_df = yamnet_df.copy()
ast_df = ast_df.copy()
fusion_df = fusion_df.copy()

yamnet_df[
    "_split"
] = yamnet_df[
    "split"
].apply(
    normalize_split
)

ast_df[
    "_split"
] = ast_df[
    "split"
].apply(
    normalize_split
)

fusion_df[
    "_split"
] = fusion_df[
    "split"
].apply(
    normalize_split
)

expected_counts = {
    "train": EXPECTED_TRAIN,
    "validation": EXPECTED_VALIDATION,
    "test": EXPECTED_TEST,
}

for name, df in [
    ("YAMNet Embeddings", yamnet_df),
    ("AST Baseline", ast_df),
    ("Acoustic Adaptive Fusion", fusion_df),
]:

    counts = (
        df["_split"]
        .value_counts()
        .to_dict()
    )

    print(
        f"{name}: {counts}"
    )

    for split_name, expected in (
        expected_counts.items()
    ):

        actual = int(
            counts.get(
                split_name,
                0
            )
        )

        if actual != expected:

            fail(
                f"{name} {split_name} count "
                f"is {actual}, expected {expected}."
            )

passed(
    "Fixed 988 / 247 / 260 split verified."
)


# ======================================================================
# CLASS ALIGNMENT
# ======================================================================

banner(
    "CLASS ALIGNMENT"
)

class_map_22 = dict(
    zip(
        yamnet_df[
            "recording_id"
        ],
        yamnet_df[
            "unified_class"
        ],
    )
)

class_map_27 = dict(
    zip(
        ast_df[
            "recording_id"
        ],
        ast_df[
            "unified_class"
        ],
    )
)

class_map_34 = dict(
    zip(
        fusion_df[
            "recording_id"
        ],
        fusion_df[
            "unified_class"
        ],
    )
)

for recording_id in yamnet_ids:

    if (
        class_map_22[
            recording_id
        ]
        != class_map_27[
            recording_id
        ]
    ):

        fail(
            f"YAMNet Embeddings / AST Baseline class mismatch: "
            f"{recording_id}"
        )

    if (
        class_map_22[
            recording_id
        ]
        != class_map_34[
            recording_id
        ]
    ):

        fail(
            f"YAMNet Embeddings / Acoustic Adaptive Fusion class mismatch: "
            f"{recording_id}"
        )

classes = sorted(
    yamnet_df[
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

passed(
    "All 13 classes are aligned."
)


# ======================================================================
# SPLIT MAP
# ======================================================================

split_map = dict(
    zip(
        fusion_df[
            "recording_id"
        ],
        fusion_df[
            "_split"
        ],
    )
)


# ======================================================================
# AUDIO PATH DISCOVERY
# ======================================================================

banner(
    "PROCESSED AUDIO PATH DISCOVERY"
)

if "cache_path" not in yamnet_df.columns:

    fail(
        "YAMNet Embeddings manifest does not contain "
        "cache_path."
    )

audio_records = []

missing_audio = []

for _, row in yamnet_df.iterrows():

    recording_id = str(
        row["recording_id"]
    )

    resolved = resolve_audio_path(
        row["cache_path"]
    )

    if resolved is None:

        missing_audio.append(
            (
                recording_id,
                row["cache_path"],
            )
        )

        continue

    audio_records.append(
        {
            "recording_id":
                recording_id,
            "audio_path":
                str(resolved),
            "split":
                split_map[
                    recording_id
                ],
            "unified_class":
                class_map_22[
                    recording_id
                ],
        }
    )

if missing_audio:

    print(
        f"Missing audio files: "
        f"{len(missing_audio)}"
    )

    for item in missing_audio[:10]:

        print(
            item
        )

    fail(
        "One or more processed audio files "
        "could not be resolved."
    )

audio_df = pd.DataFrame(
    audio_records
)

if len(audio_df) != EXPECTED_TOTAL:

    fail(
        "Resolved audio count is not 1495."
    )

passed(
    f"All {EXPECTED_TOTAL} processed audio "
    "recordings resolved."
)

print(
    f"Processed audio directory:\n"
    f"{AUDIO_CACHE_DIR}"
)


# ======================================================================
# LOAD YAMNET
# ======================================================================

banner(
    "LOADING PRETRAINED YAMNET"
)

try:

    yamnet_model = hub.load(
        "https://tfhub.dev/google/yamnet/1"
    )

except Exception as exc:

    fail(
        "YAMNet could not be loaded.\n"
        f"{exc}"
    )

passed(
    "Pretrained YAMNet loaded."
)


# ======================================================================
# LOAD AST
# ======================================================================

banner(
    "LOADING PRETRAINED AST"
)

try:

    ast_extractor = (
        AutoFeatureExtractor.from_pretrained(
            AST_MODEL_NAME
        )
    )

    ast_model = (
        ASTModel.from_pretrained(
            AST_MODEL_NAME
        )
    )

except Exception as exc:

    fail(
        "AST model could not be loaded.\n"
        f"{exc}"
    )

ast_model = ast_model.to(
    DEVICE
)

ast_model.eval()

passed(
    "Pretrained AST model loaded."
)

print(
    f"AST model: {AST_MODEL_NAME}"
)


# ======================================================================
# TEMPORAL FEATURE EXTRACTION
# ======================================================================

banner(
    "ATAF-NET v2 Training TEMPORAL FEATURE EXTRACTION"
)

print(
    "IMPORTANT:"
)

print(
    "This is a NEW temporal feature cache."
)

print(
    "the stages from YAMNet Embeddings to Adaptive Fusion Evaluation are not modified."
)

print(
    "Only training and validation recordings "
    "are prepared for ATAF-NET training."
)

train_val_df = audio_df[
    audio_df[
        "split"
    ].isin(
        [
            "train",
            "validation",
        ]
    )
].copy()

print(
    f"Train + validation recordings: "
    f"{len(train_val_df)}"
)

if len(train_val_df) != (
    EXPECTED_TRAIN
    + EXPECTED_VALIDATION
):

    fail(
        "Unexpected train + validation count."
    )


# ----------------------------------------------------------------------
# Extract YAMNet and AST sequences
# ----------------------------------------------------------------------

temporal_rows = []

failed_extraction = []

for position, row in enumerate(
    train_val_df.itertuples(
        index=False
    ),
    start=1,
):

    recording_id = str(
        row.recording_id
    )

    audio_path = Path(
        row.audio_path
    )

    split = str(
        row.split
    )

    class_name = str(
        row.unified_class
    )

    yamnet_output_path = (
        YAMNET_SEQUENCE_DIR
        / f"{recording_id}.npy"
    )

    ast_output_path = (
        AST_SEQUENCE_DIR
        / f"{recording_id}.npy"
    )

    aligned_output_path = (
        FUSION_SEQUENCE_DIR
        / f"{recording_id}.npz"
    )

    try:

        # ==============================================================
        # Load processed waveform
        # ==============================================================

        waveform = np.load(
            audio_path
        )

        waveform = np.asarray(
            waveform,
            dtype=np.float32
        ).reshape(-1)

        if waveform.shape[0] != (
            EXPECTED_SAMPLES
        ):

            raise ValueError(
                f"Expected {EXPECTED_SAMPLES} "
                f"samples, found "
                f"{waveform.shape[0]}"
            )

        if not np.all(
            np.isfinite(waveform)
        ):

            raise ValueError(
                "Waveform contains "
                "non-finite values."
            )


        # ==============================================================
        # YAMNet frame sequence
        # ==============================================================

        if yamnet_output_path.exists():

            yamnet_sequence = np.load(
                yamnet_output_path
            )

        else:

            waveform_tensor = (
                tf.convert_to_tensor(
                    waveform,
                    dtype=tf.float32
                )
            )

            (
                _scores,
                embeddings,
                _spectrogram,
            ) = yamnet_model(
                waveform_tensor
            )

            yamnet_sequence = (
                embeddings.numpy()
            )

            np.save(
                yamnet_output_path,
                yamnet_sequence.astype(
                    np.float32
                )
            )


        yamnet_sequence = validate_sequence(
            yamnet_sequence,
            YAMNET_DIM,
            "YAMNet",
        )


        # ==============================================================
        # AST token sequence
        # ==============================================================

        if ast_output_path.exists():

            ast_sequence = np.load(
                ast_output_path
            )

        else:

            ast_inputs = (
                ast_extractor(
                    waveform,
                    sampling_rate=AST_SAMPLE_RATE,
                    return_tensors="pt",
                )
            )

            input_values = (
                ast_inputs[
                    "input_values"
                ].to(
                    DEVICE
                )
            )

            with torch.no_grad():

                ast_outputs = (
                    ast_model(
                        input_values
                    )
                )

            ast_hidden = (
                ast_outputs.last_hidden_state
            )

            ast_sequence = (
                ast_hidden[
                    0
                ]
                .detach()
                .cpu()
                .numpy()
                .astype(
                    np.float32
                )
            )

            # Remove CLS token when present.
            if ast_sequence.shape[0] > 1:

                ast_sequence = (
                    ast_sequence[1:]
                )

            np.save(
                ast_output_path,
                ast_sequence
            )


        ast_sequence = validate_sequence(
            ast_sequence,
            AST_DIM,
            "AST",
        )


        # ==============================================================
        # Temporal alignment
        # ==============================================================

        # Convert AST token sequence to the same
        # temporal length as the YAMNet sequence.

        ast_tensor = torch.tensor(
            ast_sequence.T,
            dtype=torch.float32,
        ).unsqueeze(
            0
        )

        ast_aligned = (
            torch.nn.functional.adaptive_avg_pool1d(
                ast_tensor,
                TEMPORAL_LENGTH,
            )
            .squeeze(0)
            .T
            .numpy()
        )

        yamnet_tensor = torch.tensor(
            yamnet_sequence.T,
            dtype=torch.float32,
        ).unsqueeze(
            0
        )

        yamnet_aligned = (
            torch.nn.functional.adaptive_avg_pool1d(
                yamnet_tensor,
                TEMPORAL_LENGTH,
            )
            .squeeze(0)
            .T
            .numpy()
        )


        yamnet_aligned = (
            yamnet_aligned.astype(
                np.float32
            )
        )

        ast_aligned = (
            ast_aligned.astype(
                np.float32
            )
        )


        # ==============================================================
        # Validate aligned sequences
        # ==============================================================

        if yamnet_aligned.shape != (
            TEMPORAL_LENGTH,
            YAMNET_DIM,
        ):

            raise ValueError(
                "Unexpected aligned YAMNet shape: "
                f"{yamnet_aligned.shape}"
            )

        if ast_aligned.shape != (
            TEMPORAL_LENGTH,
            AST_DIM,
        ):

            raise ValueError(
                "Unexpected aligned AST shape: "
                f"{ast_aligned.shape}"
            )


        if not np.all(
            np.isfinite(
                yamnet_aligned
            )
        ):

            raise ValueError(
                "Aligned YAMNet sequence "
                "contains non-finite values."
            )

        if not np.all(
            np.isfinite(
                ast_aligned
            )
        ):

            raise ValueError(
                "Aligned AST sequence "
                "contains non-finite values."
            )


        # ==============================================================
        # Save aligned temporal representation
        # ==============================================================

        np.savez_compressed(
            aligned_output_path,
            yamnet=yamnet_aligned,
            ast=ast_aligned,
        )


        temporal_rows.append(
            {
                "recording_id":
                    recording_id,

                "split":
                    split,

                "unified_class":
                    class_name,

                "audio_path":
                    str(audio_path),

                "yamnet_sequence_path":
                    str(
                        yamnet_output_path
                    ),

                "ast_sequence_path":
                    str(
                        ast_output_path
                    ),

                "aligned_sequence_path":
                    str(
                        aligned_output_path
                    ),

                "yamnet_original_frames":
                    int(
                        yamnet_sequence.shape[0]
                    ),

                "ast_original_tokens":
                    int(
                        ast_sequence.shape[0]
                    ),

                "temporal_length":
                    TEMPORAL_LENGTH,

                "yamnet_dimension":
                    YAMNET_DIM,

                "ast_dimension":
                    AST_DIM,

                "status":
                    "valid",
            }
        )


        if (
            position % 25 == 0
            or position
            == len(train_val_df)
        ):

            print(
                f"Temporal features: "
                f"{position}/"
                f"{len(train_val_df)}"
            )


    except Exception as exc:

        failed_extraction.append(
            {
                "recording_id":
                    recording_id,
                "error":
                    str(exc),
            }
        )

        print()
        print(
            f"ERROR: {recording_id}"
        )
        print(
            str(exc)
        )


# ======================================================================
# EXTRACTION VERIFICATION
# ======================================================================

banner(
    "TEMPORAL FEATURE EXTRACTION VERIFICATION"
)

if failed_extraction:

    print(
        f"Failed recordings: "
        f"{len(failed_extraction)}"
    )

    for item in failed_extraction[:10]:

        print(
            item
        )

    fail(
        "Temporal feature extraction "
        "did not complete successfully."
    )

if len(temporal_rows) != (
    EXPECTED_TRAIN
    + EXPECTED_VALIDATION
):

    fail(
        "Expected 1235 train/validation "
        "temporal feature rows."
    )

temporal_df = pd.DataFrame(
    temporal_rows
)

temporal_df.to_csv(
    TEMPORAL_MANIFEST,
    index=False
)

passed(
    "All 1235 train/validation temporal "
    "feature sequences created."
)

print(
    f"Temporal manifest:\n"
    f"{TEMPORAL_MANIFEST}"
)


# ======================================================================
# TEMPORAL MANIFEST VERIFICATION
# ======================================================================

banner(
    "TEMPORAL MANIFEST VERIFICATION"
)

if not temporal_df[
    "recording_id"
].is_unique:

    fail(
        "Temporal manifest contains "
        "duplicate recording IDs."
    )

temporal_counts = (
    temporal_df[
        "split"
    ]
    .value_counts()
    .to_dict()
)

print(
    temporal_counts
)

if temporal_counts.get(
    "train",
    0
) != EXPECTED_TRAIN:

    fail(
        "Temporal training count mismatch."
    )

if temporal_counts.get(
    "validation",
    0
) != EXPECTED_VALIDATION:

    fail(
        "Temporal validation count mismatch."
    )

if "test" in temporal_counts:

    fail(
        "TEST recordings were accidentally "
        "included in ATAF-NET v2 Training temporal features."
    )

passed(
    "Temporal cache contains training and "
    "validation only."
)

passed(
    "Test recordings are absent from the "
    "ATAF-NET v2 Training temporal feature cache."
)


# ======================================================================
# DATASET
# ======================================================================

banner(
    "BUILDING ATAF-NET DATASET"
)


class ATAFDataset(
    Dataset
):

    def __init__(
        self,
        dataframe,
        acoustic_matrix,
        acoustic_indices,
    ):

        self.dataframe = dataframe.reset_index(
            drop=True
        )

        self.acoustic = torch.tensor(
            acoustic_matrix[
                acoustic_indices
            ],
            dtype=torch.float32,
        )

        self.labels = torch.tensor(
            [
                CLASS_TO_INDEX[
                    str(class_name)
                ]
                for class_name in self.dataframe[
                    "unified_class"
                ]
            ],
            dtype=torch.long,
        )

    def __len__(
        self
    ):

        return len(
            self.dataframe
        )

    def __getitem__(
        self,
        index
    ):

        row = self.dataframe.iloc[
            index
        ]

        temporal = np.load(
            row[
                "aligned_sequence_path"
            ]
        )

        yamnet = torch.tensor(
            temporal[
                "yamnet"
            ],
            dtype=torch.float32,
        )

        ast = torch.tensor(
            temporal[
                "ast"
            ],
            dtype=torch.float32,
        )

        acoustic = self.acoustic[
            index
        ]

        label = self.labels[
            index
        ]

        return (
            yamnet,
            ast,
            acoustic,
            label,
        )


# ======================================================================
# ACOUSTIC INDEX ALIGNMENT
# ======================================================================

banner(
    "ACOUSTIC FEATURE INDEX ALIGNMENT"
)

fusion_order = (
    fusion_df[
        "recording_id"
    ]
    .tolist()
)

fusion_index_map = {
    recording_id: index
    for index, recording_id
    in enumerate(
        fusion_order
    )
}

train_acoustic_indices = []

validation_acoustic_indices = []

for recording_id in temporal_df[
    "recording_id"
]:

    if recording_id not in fusion_index_map:

        fail(
            f"Recording {recording_id} "
            "missing from Acoustic Adaptive Fusion order."
        )

    index = fusion_index_map[
        recording_id
    ]

    split = split_map[
        recording_id
    ]

    if split == "train":

        train_acoustic_indices.append(
            index
        )

    elif split == "validation":

        validation_acoustic_indices.append(
            index
        )

    else:

        fail(
            "Unexpected test recording "
            "in temporal dataset."
        )

if len(train_acoustic_indices) != (
    EXPECTED_TRAIN
):

    fail(
        "Training acoustic index count mismatch."
    )

if len(validation_acoustic_indices) != (
    EXPECTED_VALIDATION
):

    fail(
        "Validation acoustic index count mismatch."
    )

passed(
    "Acoustic descriptors aligned with "
    "ATAF temporal sequences."
)


# ======================================================================
# DATA LOADERS
# ======================================================================

train_temporal_df = temporal_df[
    temporal_df[
        "split"
    ] == "train"
].copy()

validation_temporal_df = temporal_df[
    temporal_df[
        "split"
    ] == "validation"
].copy()

train_dataset = ATAFDataset(
    train_temporal_df,
    acoustic_matrix,
    train_acoustic_indices,
)

validation_dataset = ATAFDataset(
    validation_temporal_df,
    acoustic_matrix,
    validation_acoustic_indices,
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)

print(
    f"Training samples: "
    f"{len(train_dataset)}"
)

print(
    f"Validation samples: "
    f"{len(validation_dataset)}"
)

print(
    f"Training batches: "
    f"{len(train_loader)}"
)

print(
    f"Validation batches: "
    f"{len(validation_loader)}"
)

passed(
    "ATAF-NET DataLoaders created."
)


# ======================================================================
# ATAF-NET MODEL
# ======================================================================

banner(
    "ATAF-NET MODEL CREATION"
)


class ATAFNetV2(nn.Module):
    """
    ATAF-NET v2: Acoustic-Guided Temporal Adaptive Fusion Network
    with a lightweight residual temporal interaction block.

    The ATAF-NET v1 Training inputs, temporal alignment, modality gates, and classifier
    dimensions are preserved. The controlled architectural change is the
    residual depthwise-separable temporal convolution after multimodal fusion.
    """

    def __init__(
        self,
        yamnet_dim=YAMNET_DIM,
        ast_dim=AST_DIM,
        acoustic_dim=ACOUSTIC_DIM,
        acoustic_projection_dim=ACOUSTIC_PROJECTION_DIM,
        gate_hidden_dim=GATE_HIDDEN_DIM,
        temporal_hidden_dim=TEMPORAL_HIDDEN_DIM,
        attention_hidden_dim=ATTENTION_HIDDEN_DIM,
        num_classes=NUM_CLASSES,
    ):
        super().__init__()

        self.yamnet_dim = yamnet_dim
        self.ast_dim = ast_dim
        self.acoustic_dim = acoustic_dim
        self.fusion_dim = yamnet_dim + ast_dim

        # Acoustic representation: unchanged from v1.
        self.acoustic_projection = nn.Sequential(
            nn.Linear(acoustic_dim, acoustic_projection_dim),
            nn.ReLU(),
            nn.Dropout(0.10),
        )

        # Acoustic-conditioned modality gates: unchanged from v1.
        self.yamnet_gate = nn.Sequential(
            nn.Linear(acoustic_projection_dim, gate_hidden_dim),
            nn.ReLU(),
            nn.Linear(gate_hidden_dim, yamnet_dim),
            nn.Sigmoid(),
        )

        self.ast_gate = nn.Sequential(
            nn.Linear(acoustic_projection_dim, gate_hidden_dim),
            nn.ReLU(),
            nn.Linear(gate_hidden_dim, ast_dim),
            nn.Sigmoid(),
        )

        # Multimodal fusion projection: unchanged dimensionality.
        self.temporal_projection = nn.Sequential(
            nn.Linear(self.fusion_dim, temporal_hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.10),
        )

        # --------------------------------------------------------------
        # NEW: lightweight residual temporal interaction
        # --------------------------------------------------------------
        # Input/output: B x T x 256
        # Depthwise temporal convolution models local temporal context
        # without introducing a large recurrent/Transformer module.
        self.temporal_norm = nn.LayerNorm(temporal_hidden_dim)

        self.temporal_depthwise = nn.Conv1d(
            in_channels=temporal_hidden_dim,
            out_channels=temporal_hidden_dim,
            kernel_size=3,
            padding=1,
            groups=temporal_hidden_dim,
            bias=False,
        )

        self.temporal_pointwise = nn.Conv1d(
            in_channels=temporal_hidden_dim,
            out_channels=temporal_hidden_dim,
            kernel_size=1,
            bias=True,
        )

        self.temporal_activation = nn.ReLU()
        self.temporal_dropout = nn.Dropout(0.10)

        # Acoustic-guided temporal attention: same dimensional interface.
        self.temporal_attention = nn.Sequential(
            nn.Linear(
                temporal_hidden_dim + acoustic_projection_dim,
                attention_hidden_dim,
            ),
            nn.Tanh(),
            nn.Linear(attention_hidden_dim, 1),
        )

        # Final classifier: unchanged.
        self.classifier = nn.Sequential(
            nn.Linear(temporal_hidden_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(128, num_classes),
        )

    def forward(
        self,
        yamnet,
        ast,
        acoustic,
        return_attention=False,
    ):
        acoustic_projected = self.acoustic_projection(acoustic)

        yamnet_gate = (
            self.yamnet_gate(acoustic_projected)
            .unsqueeze(1)
        )

        ast_gate = (
            self.ast_gate(acoustic_projected)
            .unsqueeze(1)
        )

        weighted_yamnet = yamnet * yamnet_gate
        weighted_ast = ast * ast_gate

        fused_sequence = torch.cat(
            [weighted_yamnet, weighted_ast],
            dim=-1,
        )

        temporal_features = self.temporal_projection(
            fused_sequence
        )

        # NEW temporal interaction.
        # Conv1d expects B x C x T.
        residual = temporal_features

        x = self.temporal_norm(temporal_features)
        x = x.transpose(1, 2)
        x = self.temporal_depthwise(x)
        x = self.temporal_pointwise(x)
        x = x.transpose(1, 2)
        x = self.temporal_activation(x)
        x = self.temporal_dropout(x)

        temporal_features = residual + x

        acoustic_sequence = (
            acoustic_projected
            .unsqueeze(1)
            .expand(
                -1,
                temporal_features.shape[1],
                -1,
            )
        )

        attention_input = torch.cat(
            [temporal_features, acoustic_sequence],
            dim=-1,
        )

        attention_scores = (
            self.temporal_attention(attention_input)
            .squeeze(-1)
        )

        attention_weights = torch.softmax(
            attention_scores,
            dim=1,
        )

        pooled = torch.sum(
            temporal_features
            * attention_weights.unsqueeze(-1),
            dim=1,
        )

        logits = self.classifier(pooled)

        if return_attention:
            return (
                logits,
                attention_weights,
                yamnet_gate.squeeze(1),
                ast_gate.squeeze(1),
            )

        return logits


model = ATAFNetV2().to(DEVICE)

model = ATAFNetV2().to(
    DEVICE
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
    f"YAMNet dimension: {YAMNET_DIM}"
)

print(
    f"AST dimension: {AST_DIM}"
)

print(
    f"Acoustic dimension: {ACOUSTIC_DIM}"
)

print(
    f"Temporal length: {TEMPORAL_LENGTH}"
)

print(
    f"Fusion dimension: {FUSION_DIM}"
)

print(
    f"Total parameters: "
    f"{total_parameters}"
)

print(
    f"Trainable parameters: "
    f"{trainable_parameters}"
)

passed(
    "ATAF-NET v2 model instantiated."
)

if not isinstance(model.temporal_depthwise, nn.Conv1d):
    fail("ATAF-NET v2 temporal depthwise convolution is missing.")

if model.temporal_depthwise.groups != TEMPORAL_HIDDEN_DIM:
    fail("ATAF-NET v2 depthwise convolution is not channel-wise.")

if model.temporal_depthwise.kernel_size != (3,):
    fail("ATAF-NET v2 temporal interaction kernel is not size 3.")

passed(
    "ATAF-NET v2 residual temporal interaction block verified."
)


# ======================================================================
# FORWARD PASS TEST
# ======================================================================

banner(
    "ATAF-NET FORWARD PASS VERIFICATION"
)

model.eval()

with torch.no_grad():

    dummy_yamnet = torch.zeros(
        2,
        TEMPORAL_LENGTH,
        YAMNET_DIM,
        device=DEVICE,
    )

    dummy_ast = torch.zeros(
        2,
        TEMPORAL_LENGTH,
        AST_DIM,
        device=DEVICE,
    )

    dummy_acoustic = torch.zeros(
        2,
        ACOUSTIC_DIM,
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
    f"YAMNet input: "
    f"{tuple(dummy_yamnet.shape)}"
)

print(
    f"AST input: "
    f"{tuple(dummy_ast.shape)}"
)

print(
    f"Acoustic input: "
    f"{tuple(dummy_acoustic.shape)}"
)

print(
    f"Classifier output: "
    f"{tuple(dummy_logits.shape)}"
)

print(
    f"Temporal attention: "
    f"{tuple(dummy_attention.shape)}"
)

print(
    f"YAMNet gates: "
    f"{tuple(dummy_yamnet_gate.shape)}"
)

print(
    f"AST gates: "
    f"{tuple(dummy_ast_gate.shape)}"
)

if dummy_logits.shape != (
    2,
    NUM_CLASSES,
):

    fail(
        "ATAF-NET classifier output "
        "shape is incorrect."
    )

if dummy_attention.shape != (
    2,
    TEMPORAL_LENGTH,
):

    fail(
        "ATAF-NET attention output "
        "shape is incorrect."
    )

passed(
    "ATAF-NET forward pass verified."
)


# ======================================================================
# LOSS / OPTIMIZER
# ======================================================================

banner(
    "ATAF-NET TRAINING CONFIGURATION"
)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)

scheduler = (
    torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
    )
)

print(
    "Loss: CrossEntropyLoss"
)

print(
    "Optimizer: AdamW"
)

print(
    f"Learning rate: "
    f"{LEARNING_RATE}"
)

print(
    f"Weight decay: "
    f"{WEIGHT_DECAY}"
)

print(
    "Model selection metric: "
    "validation accuracy"
)

passed(
    "ATAF-NET training configuration initialized."
)


# ======================================================================
# TRAINING FUNCTIONS
# ======================================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for (
        yamnet,
        ast,
        acoustic,
        targets,
    ) in loader:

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

        optimizer.zero_grad(
            set_to_none=True
        )

        logits = model(
            yamnet,
            ast,
            acoustic,
        )

        loss = criterion(
            logits,
            targets,
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0,
        )

        optimizer.step()

        batch_size = targets.size(
            0
        )

        running_loss += (
            loss.item()
            * batch_size
        )

        predictions = torch.argmax(
            logits,
            dim=1,
        )

        correct += (
            predictions == targets
        ).sum().item()

        total += batch_size

    return (
        running_loss / total,
        correct / total,
    )


def evaluate(
    model,
    loader,
    criterion,
):
    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0
    all_targets = []
    all_predictions = []

    with torch.no_grad():
        for (
            yamnet,
            ast,
            acoustic,
            targets,
        ) in loader:

            yamnet = yamnet.to(DEVICE)
            ast = ast.to(DEVICE)
            acoustic = acoustic.to(DEVICE)
            targets = targets.to(DEVICE)

            logits = model(
                yamnet,
                ast,
                acoustic,
            )

            loss = criterion(logits, targets)

            batch_size = targets.size(0)

            running_loss += loss.item() * batch_size

            predictions = torch.argmax(
                logits,
                dim=1,
            )

            correct += (
                predictions == targets
            ).sum().item()

            total += batch_size

            all_targets.extend(
                targets.detach().cpu().numpy().tolist()
            )
            all_predictions.extend(
                predictions.detach().cpu().numpy().tolist()
            )

    validation_macro_f1 = f1_score(
        all_targets,
        all_predictions,
        labels=list(range(NUM_CLASSES)),
        average="macro",
        zero_division=0,
    )

    return (
        running_loss / total,
        correct / total,
        float(validation_macro_f1),
    )


# ======================================================================
# TRAIN ATAF-NET
# ======================================================================

banner(
    "ATAF-NET TRAINING"
)

print(
    "Training partition: 988"
)

print(
    "Validation partition: 247"
)

print(
    "Test partition used: 0"
)

print(
    "Test evaluation: NOT PERFORMED"
)

print(
    "Test remains reserved for the next "
    "evaluation step."
)


history = []

best_validation_macro_f1 = -1.0
best_validation_accuracy = -1.0
best_validation_loss = float(
    "inf"
)

best_epoch = -1

epochs_without_improvement = 0


for epoch in range(
    1,
    EPOCHS + 1,
):

    train_loss, train_accuracy = (
        train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
        )
    )

    validation_loss, validation_accuracy, validation_macro_f1 = (
        evaluate(
            model,
            validation_loader,
            criterion,
        )
    )

    scheduler.step(
        validation_macro_f1
    )

    current_lr = (
        optimizer.param_groups[
            0
        ]["lr"]
    )

    history_row = {
        "epoch":
            epoch,

        "train_loss":
            train_loss,

        "train_accuracy":
            train_accuracy,

        "validation_loss":
            validation_loss,

        "validation_accuracy":
            validation_accuracy,

        "validation_macro_f1":
            validation_macro_f1,

        "learning_rate":
            current_lr,
    }

    history.append(
        history_row
    )

    print(
        f"Epoch {epoch:03d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.6f} | "
        f"Train Acc: {train_accuracy:.6f} | "
        f"Val Loss: {validation_loss:.6f} | "
        f"Val Acc: {validation_accuracy:.6f} | "
        f"Val Macro-F1: {validation_macro_f1:.6f} | "
        f"LR: {current_lr:.8f}"
    )


    # --------------------------------------------------------------
    # Validation-based model selection
    # --------------------------------------------------------------

    improved = False

    if (
        validation_macro_f1
        > best_validation_macro_f1
    ):
        improved = True

    elif (
        validation_macro_f1
        == best_validation_macro_f1
        and validation_accuracy
        > best_validation_accuracy
    ):
        improved = True

    elif (
        validation_macro_f1
        == best_validation_macro_f1
        and validation_accuracy
        == best_validation_accuracy
        and validation_loss
        < best_validation_loss
    ):
        improved = True


    if improved:

        best_validation_macro_f1 = (
            validation_macro_f1
        )

        best_validation_accuracy = (
            validation_accuracy
        )

        best_validation_loss = (
            validation_loss
        )

        best_epoch = (
            epoch
        )

        epochs_without_improvement = 0

        checkpoint = {
            "step": 43,
            "model_name":
                "ATAF-NET-v2",

            "epoch":
                epoch,

            "model_state_dict":
                model.state_dict(),

            "optimizer_state_dict":
                optimizer.state_dict(),

            "scheduler_state_dict":
                scheduler.state_dict(),

            "best_validation_macro_f1":
                best_validation_macro_f1,

            "best_validation_accuracy":
                best_validation_accuracy,

            "best_validation_loss":
                best_validation_loss,

            "class_names":
                EXPECTED_CLASSES,

            "seed":
                SEED,

            "yamnet_dimension":
                YAMNET_DIM,

            "ast_dimension":
                AST_DIM,

            "acoustic_dimension":
                ACOUSTIC_DIM,

            "temporal_length":
                TEMPORAL_LENGTH,

            "fusion_dimension":
                FUSION_DIM,

            "acoustic_projection_dimension":
                ACOUSTIC_PROJECTION_DIM,

            "gate_hidden_dimension":
                GATE_HIDDEN_DIM,

            "temporal_hidden_dimension":
                TEMPORAL_HIDDEN_DIM,

            "attention_hidden_dimension":
                ATTENTION_HIDDEN_DIM,

            "ast_model":
                AST_MODEL_NAME,
        }

        torch.save(
            checkpoint,
            BEST_MODEL_PATH,
        )

        print(
            "  -> BEST ATAF-NET MODEL SAVED"
            f" (epoch {epoch}, "
            f"validation accuracy "
            f"{validation_accuracy:.6f})"
        )

    else:

        epochs_without_improvement += 1


    # --------------------------------------------------------------
    # Last checkpoint
    # --------------------------------------------------------------

    torch.save(
        {
            "step": 43,
            "model_name":
                "ATAF-NET-v2",

            "epoch":
                epoch,

            "model_state_dict":
                model.state_dict(),

            "optimizer_state_dict":
                optimizer.state_dict(),

            "scheduler_state_dict":
                scheduler.state_dict(),

            "class_names":
                EXPECTED_CLASSES,

            "seed":
                SEED,
        },
        LAST_MODEL_PATH,
    )


    if (
        epochs_without_improvement
        >= PATIENCE
    ):

        print(
            f"Early stopping triggered "
            f"after {epoch} epochs."
        )

        break


# ======================================================================
# TRAINING COMPLETE
# ======================================================================

banner(
    "ATAF-NET TRAINING COMPLETE"
)

print(
    f"Epochs completed: "
    f"{len(history)}"
)

print(
    f"Best epoch: "
    f"{best_epoch}"
)

print(
    f"Best validation Macro-F1: "
    f"{best_validation_macro_f1:.6f}"
)

print(
    f"Best validation accuracy: "
    f"{best_validation_accuracy:.6f}"
)

print(
    f"Best validation loss: "
    f"{best_validation_loss:.6f}"
)

print(
    f"Best model:\n"
    f"{BEST_MODEL_PATH}"
)


# ======================================================================
# SAVE HISTORY
# ======================================================================

banner(
    "SAVING ATAF-NET TRAINING HISTORY"
)

history_df = pd.DataFrame(
    history
)

history_df.to_csv(
    TRAINING_HISTORY,
    index=False
)

passed(
    f"Training history saved:\n"
    f"{TRAINING_HISTORY}"
)


# ======================================================================
# RELOAD BEST CHECKPOINT
# ======================================================================

banner(
    "BEST ATAF-NET CHECKPOINT VERIFICATION"
)

if not BEST_MODEL_PATH.exists():

    fail(
        "Best ATAF-NET checkpoint "
        "does not exist."
    )

best_checkpoint = torch.load(
    BEST_MODEL_PATH,
    map_location=DEVICE,
)

model.load_state_dict(
    best_checkpoint[
        "model_state_dict"
    ]
)

model.eval()

reloaded_val_loss, reloaded_val_accuracy, reloaded_val_macro_f1 = (
    evaluate(
        model,
        validation_loader,
        criterion,
    )
)

print(
    f"Reloaded validation loss: "
    f"{reloaded_val_loss:.6f}"
)

print(
    f"Reloaded validation accuracy: "
    f"{reloaded_val_accuracy:.6f}"
)

print(
    f"Reloaded validation Macro-F1: "
    f"{reloaded_val_macro_f1:.6f}"
)

if abs(
    reloaded_val_macro_f1
    - best_validation_macro_f1
) > 1e-6:

    fail(
        "Reloaded checkpoint validation Macro-F1 "
        "does not match recorded best validation Macro-F1."
    )

if abs(
    reloaded_val_accuracy
    - best_validation_accuracy
) > 1e-6:

    fail(
        "Reloaded checkpoint validation "
        "accuracy does not match recorded "
        "best validation accuracy."
    )

passed(
    "Best ATAF-NET checkpoint independently "
    "reloaded and verified."
)


# ======================================================================
# ATTENTION SANITY CHECK
# ======================================================================

banner(
    "ATAF-NET ATTENTION SANITY CHECK"
)

sample_batch = next(
    iter(
        validation_loader
    )
)

(
    sample_yamnet,
    sample_ast,
    sample_acoustic,
    sample_targets,
) = sample_batch

sample_yamnet = (
    sample_yamnet.to(
        DEVICE
    )
)

sample_ast = (
    sample_ast.to(
        DEVICE
    )
)

sample_acoustic = (
    sample_acoustic.to(
        DEVICE
    )
)

with torch.no_grad():

    (
        sample_logits,
        attention_weights,
        yamnet_gates,
        ast_gates,
    ) = model(
        sample_yamnet,
        sample_ast,
        sample_acoustic,
        return_attention=True,
    )

attention_sum = (
    attention_weights.sum(
        dim=1
    )
    .cpu()
    .numpy()
)

if not np.allclose(
    attention_sum,
    1.0,
    atol=1e-5,
):

    fail(
        "Temporal attention weights "
        "do not sum to 1."
    )

if not torch.all(
    (yamnet_gates >= 0.0)
    & (yamnet_gates <= 1.0)
):

    fail(
        "YAMNet gates are outside [0,1]."
    )

if not torch.all(
    (ast_gates >= 0.0)
    & (ast_gates <= 1.0)
):

    fail(
        "AST gates are outside [0,1]."
    )

passed(
    "Temporal attention weights are normalized."
)

passed(
    "Acoustic-conditioned YAMNet gates "
    "are within [0,1]."
)

passed(
    "Acoustic-conditioned AST gates "
    "are within [0,1]."
)


# ======================================================================
# TEST ISOLATION VERIFICATION
# ======================================================================

banner(
    "TEST DATA ISOLATION VERIFICATION"
)

test_ids = set(
    fusion_df.loc[
        fusion_df[
            "_split"
        ] == "test",
        "recording_id",
    ]
)

temporal_ids = set(
    temporal_df[
        "recording_id"
    ]
)

overlap = (
    test_ids
    & temporal_ids
)

if overlap:

    fail(
        "Test recordings were included "
        "in ATAF-NET v2 Training temporal training cache."
    )

passed(
    "No test recordings exist in the "
    "ATAF-NET v2 Training temporal feature cache."
)

print(
    "Test parameter fitting: 0"
)

print(
    "Test model selection: 0"
)

print(
    "Test evaluation: 0"
)

passed(
    "Test partition remains reserved."
)


# ======================================================================
# TRAINING SUMMARY
# ======================================================================

banner(
    "CREATING ATAF-NET TRAINING SUMMARY"
)

summary = {
    "experiment":
        "ATAF-NET Acoustic-Guided "
        "Temporal Adaptive Fusion",

    "step":
        43,

    "total_recordings":
        EXPECTED_TOTAL,

    "training_recordings":
        EXPECTED_TRAIN,

    "validation_recordings":
        EXPECTED_VALIDATION,

    "test_recordings":
        EXPECTED_TEST,

    "test_recordings_used":
        0,

    "num_classes":
        NUM_CLASSES,

    "yamnet_dimension":
        YAMNET_DIM,

    "ast_dimension":
        AST_DIM,

    "acoustic_dimension":
        ACOUSTIC_DIM,

    "temporal_length":
        TEMPORAL_LENGTH,

    "fusion_dimension":
        FUSION_DIM,

    "acoustic_projection_dimension":
        ACOUSTIC_PROJECTION_DIM,

    "gate_hidden_dimension":
        GATE_HIDDEN_DIM,

    "temporal_hidden_dimension":
        TEMPORAL_HIDDEN_DIM,

    "attention_hidden_dimension":
        ATTENTION_HIDDEN_DIM,

    "ast_model":
        AST_MODEL_NAME,

    "batch_size":
        BATCH_SIZE,

    "maximum_epochs":
        EPOCHS,

    "epochs_completed":
        len(history),

    "learning_rate":
        LEARNING_RATE,

    "weight_decay":
        WEIGHT_DECAY,

    "optimizer":
        "AdamW",

    "loss_function":
        "CrossEntropyLoss",

    "model_selection_metric":
        "validation_accuracy",

    "best_epoch":
        best_epoch,

    "best_validation_macro_f1":
        float(
            best_validation_macro_f1
        ),

    "best_validation_accuracy":
        float(
            best_validation_accuracy
        ),

    "best_validation_loss":
        float(
            best_validation_loss
        ),

    "test_used_for_training":
        False,

    "test_used_for_model_selection":
        False,

    "test_evaluation_performed":
        False,

    "seed":
        SEED,

    "device":
        str(DEVICE),
}

summary_df = pd.DataFrame(
    [
        {
            "metric": key,
            "value": value,
        }

        for key, value
        in summary.items()
    ]
)

summary_df.to_csv(
    TRAINING_SUMMARY,
    index=False
)

passed(
    f"Training summary saved:\n"
    f"{TRAINING_SUMMARY}"
)


# ======================================================================
# CONFIGURATION
# ======================================================================

banner(
    "SAVING ATAF-NET v2 Training CONFIGURATION"
)

config = {
    "project":
        "EcoSense-AI v2",

    "step":
        43,

    "experiment":
        "ATAF-NET Acoustic-Guided "
        "Temporal Adaptive Fusion Network",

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

    "input_dimensions": {
        "yamnet":
            YAMNET_DIM,

        "ast":
            AST_DIM,

        "acoustic":
            ACOUSTIC_DIM,

        "fusion":
            FUSION_DIM,
    },

    "temporal": {
        "target_length":
            TEMPORAL_LENGTH,

        "yamnet":
            "YAMNet frame sequence",

        "ast":
            "AST token sequence",

        "alignment":
            "adaptive average pooling",
    },

    "architecture": {
        "acoustic_projection":
            f"{ACOUSTIC_DIM}->"
            f"{ACOUSTIC_PROJECTION_DIM}",

        "yamnet_gate":
            "acoustic-conditioned sigmoid gate",

        "ast_gate":
            "acoustic-conditioned sigmoid gate",

        "temporal_fusion":
            "weighted YAMNet + weighted AST",

        "temporal_interaction":
            "LayerNorm + depthwise Conv1D(k=3) + pointwise Conv1D + residual",

        "temporal_attention":
            "acoustic-guided temporal attention",

        "temporal_pooling":
            "attention-weighted temporal pooling",

        "classifier":
            "256 -> 128 -> 13",
    },

    "training": {
        "batch_size":
            BATCH_SIZE,

        "epochs":
            EPOCHS,

        "learning_rate":
            LEARNING_RATE,

        "weight_decay":
            WEIGHT_DECAY,

        "optimizer":
            "AdamW",

        "loss":
            "CrossEntropyLoss",

        "scheduler":
            "ReduceLROnPlateau",

        "early_stopping_patience":
            PATIENCE,
    },

    "model_selection": {
        "metric":
            "validation_accuracy",

        "tie_breaker":
            "validation_accuracy_then_validation_loss",

        "test_used":
            False,
    },

    "leakage_control": {
        "train_used_for_fitting":
            EXPECTED_TRAIN,

        "validation_used_for_fitting":
            0,

        "test_used_for_fitting":
            0,

        "validation_used_for_selection":
            True,

        "test_used_for_selection":
            False,

        "test_evaluation":
            False,
    },

    "artifacts": {
        "temporal_manifest":
            str(
                TEMPORAL_MANIFEST
            ),

        "best_model":
            str(
                BEST_MODEL_PATH
            ),

        "last_model":
            str(
                LAST_MODEL_PATH
            ),

        "training_history":
            str(
                TRAINING_HISTORY
            ),

        "training_summary":
            str(
                TRAINING_SUMMARY
            ),
    },
}

with open(
    CONFIG_PATH,
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        config,
        file,
        indent=4,
    )

passed(
    f"ATAF-NET v2 Training configuration saved:\n"
    f"{CONFIG_PATH}"
)


# ======================================================================
# ARTIFACT HASHING
# ======================================================================

banner(
    "ATAF-NET v2 Training ARTIFACT HASHING"
)

artifact_paths = [
    (
        "ataf_net_v2_training_temporal_manifest",
        TEMPORAL_MANIFEST,
    ),
    (
        "ataf_net_v2_training_best_model",
        BEST_MODEL_PATH,
    ),
    (
        "last_model",
        LAST_MODEL_PATH,
    ),
    (
        "training_history",
        TRAINING_HISTORY,
    ),
    (
        "training_summary",
        TRAINING_SUMMARY,
    ),
    (
        "configuration",
        CONFIG_PATH,
    ),
]

artifact_hashes = []

for name, path in artifact_paths:

    if not path.exists():

        fail(
            f"Expected artifact missing:\n"
            f"{path}"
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

pd.DataFrame(
    artifact_hashes
).to_csv(
    ARTIFACT_HASH_PATH,
    index=False
)

passed(
    f"Artifact hashes saved:\n"
    f"{ARTIFACT_HASH_PATH}"
)


# ======================================================================
# FINAL VERIFICATION
# ======================================================================

banner(
    "FINAL ATAF-NET v2 Training VERIFICATION"
)

if len(
    temporal_df
) != (
    EXPECTED_TRAIN
    + EXPECTED_VALIDATION
):

    fail(
        "Temporal manifest count incorrect."
    )

if (
    temporal_df[
        "recording_id"
    ].nunique()
    !=
    EXPECTED_TRAIN
    + EXPECTED_VALIDATION
):

    fail(
        "Temporal recording IDs are not unique."
    )

if overlap:

    fail(
        "Test leakage detected."
    )

if not BEST_MODEL_PATH.exists():

    fail(
        "Best ATAF-NET model is missing."
    )

if not TRAINING_HISTORY.exists():

    fail(
        "Training history is missing."
    )

if not TRAINING_SUMMARY.exists():

    fail(
        "Training summary is missing."
    )

if not CONFIG_PATH.exists():

    fail(
        "ATAF-NET v2 Training configuration is missing."
    )

passed(
    "1495-recording dataset identity preserved."
)

passed(
    "988 / 247 / 260 fixed split preserved."
)

passed(
    "13-class configuration preserved."
)

passed(
    "YAMNet 1024-D temporal representation verified."
)

passed(
    "AST 768-D temporal representation verified."
)

passed(
    "Acoustic 52-D representation verified."
)

passed(
    f"Temporal alignment length "
    f"{TEMPORAL_LENGTH} verified."
)

passed(
    "Acoustic-conditioned modality gates verified."
)

passed(
    "Acoustic-guided temporal attention verified."
)

passed(
    "Adaptive temporal fusion verified."
)

passed(
    "Training restricted to the training partition."
)

passed(
    "Validation used only for model selection."
)

passed(
    "Test recordings excluded from ATAF-NET v2 Training training."
)

passed(
    "Test recordings excluded from ATAF-NET v2 Training model selection."
)

passed(
    "Test evaluation was not performed."
)


# ======================================================================
# FINAL RESULT
# ======================================================================

banner(
    "ATAF-NET v2 Training FINAL RESULT"
)

print(
    "ATAF-NET TEMPORAL MODEL TRAINING COMPLETE"
)

print()

print(
    f"Best validation epoch: "
    f"{best_epoch}"
)

print(
    f"Best validation Macro-F1: "
    f"{best_validation_macro_f1:.6f}"
)

print(
    f"Best validation accuracy: "
    f"{best_validation_accuracy:.6f}"
)

print(
    f"Best validation loss: "
    f"{best_validation_loss:.6f}"
)

print()

print(
    "Best ATAF-NET model:"
)

print(
    BEST_MODEL_PATH
)

print()

print(
    "Temporal feature manifest:"
)

print(
    TEMPORAL_MANIFEST
)

print()

print(
    "Training history:"
)

print(
    TRAINING_HISTORY
)

print()

print(
    "Training summary:"
)

print(
    TRAINING_SUMMARY
)

print()

print(
    "Configuration:"
)

print(
    CONFIG_PATH
)

print()

print(
    "ATAF-NET v2 Training output directory:"
)

print(
    ATAF_NET_V2_TRAINING_DIR
)

print()

print(
    "TEST DATA STATUS:"
)

print(
    "Test parameter fitting: NO"
)

print(
    "Test model selection: NO"
)

print(
    "Test evaluation: NO"
)

print()

print(
    "=" * 78
)

print(
    "ATAF-NET v2 Training COMPLETE"
)

print(
    "=" * 78
)
