"""
EcoSense-AI v2 - ATAF-NET v2 Ablation Test
ATAF-NET v2 ablation (no temporal interaction): ACOUSTIC-GUIDED TEMPORAL ADAPTIVE FUSION NETWORK WITH TEMPORAL INTERACTION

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

New temporal feature caches are created only for ATAF-NET v2 Ablation Test.

TEST POLICY
-----------
Test recordings are NOT used for:
    - parameter fitting
    - validation
    - model selection
    - early stopping
    - hyperparameter selection

Only training and validation recordings are used by ATAF-NET
during ATAF-NET v2 Ablation Test.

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

# New ATAF-NET v2 Ablation Test directory
ATAF_NET_V2_ABLATION_TEST_DIR = (
    ANALYSIS_ROOT
    / "ataf_net_v2_ablation_test"
)

FEATURE_DIR = (
    ATAF_NET_V2_ABLATION_TEST_DIR
    / "features"
)

MODEL_DIR = (
    ATAF_NET_V2_ABLATION_TEST_DIR
    / "models"
)

RESULT_DIR = (
    ATAF_NET_V2_ABLATION_TEST_DIR
    / "results"
)

CONFIG_DIR = (
    ATAF_NET_V2_ABLATION_TEST_DIR
    / "config"
)

LOG_DIR = (
    ATAF_NET_V2_ABLATION_TEST_DIR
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
    / "ataf_temporal_feature_manifest.csv"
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
    ANALYSIS_ROOT
    / "ataf_net_v2_ablation_training"
    / "models"
    / "ataf_net_v2_ablation_training_best_ataf_net_model.pt"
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
    "EcoSense-AI v2 - ATAF-NET v2 Ablation Test"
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
    "Only new ATAF-NET v2 Ablation Test temporal features and "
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
    "ATAF-NET v2 Ablation Test output directories are ready."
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
class ATAFNetV2NoTemporalInteraction(nn.Module):
    """
    ATAF-NET v2 ablation: Acoustic-Guided Temporal Adaptive Fusion Network
    with the temporal interaction block removed.

    The ATAF-NET v2 Training inputs, temporal alignment, modality gates, and classifier
    dimensions are preserved. The temporal interaction block is intentionally
    removed to isolate its contribution in a controlled ablation.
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

        # Temporal interaction intentionally removed for ablation.
        # The projected 10-step multimodal sequence is passed directly
        # to the unchanged acoustic-guided temporal attention mechanism.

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




# ======================================================================
# ATAF-NET v2 Ablation Test FINAL HELD-OUT TEST EVALUATION
# ======================================================================

banner(
    "ATAF-NET v2 Ablation Test FINAL HELD-OUT TEST EVALUATION"
)

print(
    "Model is frozen before test evaluation."
)
print(
    "Selected checkpoint: ATAF-NET v2 Ablation Training no-temporal-interaction ablation."
)
print(
    "No retraining, tuning, or model selection is performed in ATAF-NET v2 Ablation Test."
)

TEST_TEMPORAL_FEATURE_DIR = FEATURE_DIR / "test_temporal"
TEST_YAMNET_SEQUENCE_DIR = TEST_TEMPORAL_FEATURE_DIR / "yamnet_frame_sequences"
TEST_AST_SEQUENCE_DIR = TEST_TEMPORAL_FEATURE_DIR / "ast_token_sequences"
TEST_FUSION_SEQUENCE_DIR = TEST_TEMPORAL_FEATURE_DIR / "aligned_temporal_sequences"
for directory in [
    TEST_TEMPORAL_FEATURE_DIR,
    TEST_YAMNET_SEQUENCE_DIR,
    TEST_AST_SEQUENCE_DIR,
    TEST_FUSION_SEQUENCE_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)

TEST_TEMPORAL_MANIFEST = (
    RESULT_DIR / "test_temporal_feature_manifest.csv"
)
TEST_PREDICTIONS_PATH = (
    RESULT_DIR / "ataf_net_v2_ablation_test_ataf_net_test_predictions.csv"
)
TEST_ERRORS_PATH = (
    RESULT_DIR / "ataf_net_test_errors.csv"
)
TEST_CLASSIFICATION_REPORT_PATH = (
    RESULT_DIR / "ataf_net_classification_report.csv"
)
TEST_CLASSWISE_PATH = (
    RESULT_DIR / "ataf_net_test_classwise_performance.csv"
)
TEST_CONFUSION_MATRIX_PATH = (
    RESULT_DIR / "ataf_net_confusion_matrix.csv"
)
TEST_SUMMARY_PATH = (
    RESULT_DIR / "ataf_net_test_summary.csv"
)
TEST_ARTIFACT_HASH_PATH = (
    RESULT_DIR / "artifact_hashes.csv"
)
ATAF_NET_V2_ABLATION_TEST_CONFIG_PATH = (
    CONFIG_DIR / "ataf_net_test_config.json"
)

# ----------------------------------------------------------------------
# Test split identity and audio verification
# ----------------------------------------------------------------------

banner("TEST SPLIT VERIFICATION")

test_df = pd.DataFrame(audio_records)
test_df = test_df[test_df["split"] == "test"].copy()

if len(test_df) != EXPECTED_TEST:
    fail(
        f"Expected {EXPECTED_TEST} test recordings, found {len(test_df)}."
    )

if test_df["recording_id"].duplicated().any():
    fail("Duplicate test recording IDs detected.")

train_ids = set(
    fusion_df.loc[fusion_df["_split"] == "train", "recording_id"]
)
validation_ids = set(
    fusion_df.loc[fusion_df["_split"] == "validation", "recording_id"]
)
test_ids = set(test_df["recording_id"])

if train_ids & test_ids:
    fail("Train/test identity overlap detected.")
if validation_ids & test_ids:
    fail("Validation/test identity overlap detected.")
if len(test_ids) != EXPECTED_TEST:
    fail("Unexpected test identity count.")

if set(test_df["unified_class"]) != set(EXPECTED_CLASSES):
    fail("Test split does not contain the expected 13 classes.")

passed(
    "Exactly 260 fixed test recordings verified with no train/validation overlap."
)

# ----------------------------------------------------------------------
# Test-only temporal feature extraction
# ----------------------------------------------------------------------

banner("ATAF-NET v2 Ablation Test TEST TEMPORAL FEATURE EXTRACTION")
print("The test cache is created only after model selection is frozen.")
print(f"Test recordings: {len(test_df)}")

test_temporal_rows = []
failed_extraction = []

for position, row in enumerate(test_df.itertuples(index=False), start=1):
    recording_id = str(row.recording_id)
    audio_path = Path(row.audio_path)
    class_name = str(row.unified_class)

    yamnet_output_path = TEST_YAMNET_SEQUENCE_DIR / f"{recording_id}.npy"
    ast_output_path = TEST_AST_SEQUENCE_DIR / f"{recording_id}.npy"
    aligned_output_path = TEST_FUSION_SEQUENCE_DIR / f"{recording_id}.npz"

    try:
        waveform = np.load(audio_path)
        waveform = np.asarray(waveform, dtype=np.float32).reshape(-1)
        if waveform.shape[0] != EXPECTED_SAMPLES:
            raise ValueError(
                f"Expected {EXPECTED_SAMPLES} samples, found {waveform.shape[0]}"
            )
        if not np.all(np.isfinite(waveform)):
            raise ValueError("Waveform contains non-finite values.")

        # YAMNet sequence: reuse existing per-recording cache only inside ATAF-NET v2 Ablation Test.
        if yamnet_output_path.exists():
            yamnet_sequence = np.load(yamnet_output_path)
        else:
            waveform_tensor = tf.convert_to_tensor(waveform, dtype=tf.float32)
            _, embeddings, _ = yamnet_model(waveform_tensor)
            yamnet_sequence = embeddings.numpy()
            np.save(yamnet_output_path, yamnet_sequence.astype(np.float32))
        yamnet_sequence = validate_sequence(
            yamnet_sequence, YAMNET_DIM, "YAMNet"
        )

        # AST sequence: exact ATAF-NET v2 Ablation Training extraction protocol, including CLS removal.
        if ast_output_path.exists():
            ast_sequence = np.load(ast_output_path)
        else:
            ast_inputs = ast_extractor(
                waveform,
                sampling_rate=AST_SAMPLE_RATE,
                return_tensors="pt",
            )
            input_values = ast_inputs["input_values"].to(DEVICE)
            with torch.no_grad():
                ast_outputs = ast_model(input_values)
            ast_sequence = (
                ast_outputs.last_hidden_state[0]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )
            if ast_sequence.shape[0] > 1:
                ast_sequence = ast_sequence[1:]
            np.save(ast_output_path, ast_sequence)
        ast_sequence = validate_sequence(ast_sequence, AST_DIM, "AST")

        ast_tensor = torch.tensor(
            ast_sequence.T, dtype=torch.float32
        ).unsqueeze(0)
        ast_aligned = (
            torch.nn.functional.adaptive_avg_pool1d(
                ast_tensor, TEMPORAL_LENGTH
            )
            .squeeze(0)
            .T
            .numpy()
            .astype(np.float32)
        )

        yamnet_tensor = torch.tensor(
            yamnet_sequence.T, dtype=torch.float32
        ).unsqueeze(0)
        yamnet_aligned = (
            torch.nn.functional.adaptive_avg_pool1d(
                yamnet_tensor, TEMPORAL_LENGTH
            )
            .squeeze(0)
            .T
            .numpy()
            .astype(np.float32)
        )

        if yamnet_aligned.shape != (TEMPORAL_LENGTH, YAMNET_DIM):
            raise ValueError(
                f"Unexpected aligned YAMNet shape: {yamnet_aligned.shape}"
            )
        if ast_aligned.shape != (TEMPORAL_LENGTH, AST_DIM):
            raise ValueError(
                f"Unexpected aligned AST shape: {ast_aligned.shape}"
            )

        np.savez_compressed(
            aligned_output_path,
            yamnet=yamnet_aligned,
            ast=ast_aligned,
        )

        test_temporal_rows.append(
            {
                "recording_id": recording_id,
                "split": "test",
                "unified_class": class_name,
                "yamnet_sequence_path": str(yamnet_output_path),
                "ast_sequence_path": str(ast_output_path),
                "aligned_sequence_path": str(aligned_output_path),
                "yamnet_temporal_length": yamnet_aligned.shape[0],
                "yamnet_dimension": yamnet_aligned.shape[1],
                "ast_temporal_length": ast_aligned.shape[0],
                "ast_dimension": ast_aligned.shape[1],
            }
        )

        if position % 20 == 0 or position == len(test_df):
            print(f"Test temporal features: {position}/{len(test_df)}")

    except Exception as exc:
        failed_extraction.append(
            {
                "recording_id": recording_id,
                "error": str(exc),
            }
        )

if failed_extraction:
    fail(
        f"Test temporal feature extraction failed for {len(failed_extraction)} recordings."
    )

if len(test_temporal_rows) != EXPECTED_TEST:
    fail(
        f"Expected {EXPECTED_TEST} test temporal rows, found {len(test_temporal_rows)}."
    )

test_temporal_df = pd.DataFrame(test_temporal_rows)
test_temporal_df.to_csv(TEST_TEMPORAL_MANIFEST, index=False)

passed("All 260 test temporal feature sequences created.")

# ----------------------------------------------------------------------
# Acoustic feature alignment
# ----------------------------------------------------------------------

banner("TEST ACOUSTIC FEATURE ALIGNMENT")

fusion_order = fusion_df["recording_id"].tolist()
fusion_index_map = {
    recording_id: index
    for index, recording_id in enumerate(fusion_order)
}

test_acoustic_indices = []
for recording_id in test_temporal_df["recording_id"]:
    if recording_id not in fusion_index_map:
        fail(f"Test recording {recording_id} missing from Acoustic Adaptive Fusion order.")
    test_acoustic_indices.append(fusion_index_map[recording_id])

if len(test_acoustic_indices) != EXPECTED_TEST:
    fail("Test acoustic index count mismatch.")

# ----------------------------------------------------------------------
# Test dataset
# ----------------------------------------------------------------------

class TestATAFDataset(Dataset):
    def __init__(self, dataframe, acoustic_matrix, acoustic_indices):
        self.dataframe = dataframe.reset_index(drop=True)
        self.acoustic = torch.tensor(
            acoustic_matrix[acoustic_indices], dtype=torch.float32
        )
        self.labels = torch.tensor(
            [CLASS_TO_INDEX[str(x)] for x in self.dataframe["unified_class"]],
            dtype=torch.long,
        )

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]
        temporal = np.load(row["aligned_sequence_path"])
        yamnet = torch.tensor(temporal["yamnet"], dtype=torch.float32)
        ast = torch.tensor(temporal["ast"], dtype=torch.float32)
        acoustic = self.acoustic[index]
        label = self.labels[index]
        return yamnet, ast, acoustic, label


test_dataset = TestATAFDataset(
    test_temporal_df,
    acoustic_matrix,
    test_acoustic_indices,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)

passed("Test DataLoader created with exactly 260 recordings.")

# ----------------------------------------------------------------------
# Model creation and checkpoint loading
# ----------------------------------------------------------------------

banner("ATAF-NET v2 Ablation Test FROZEN MODEL CHECKPOINT")

model = ATAFNetV2NoTemporalInteraction().to(DEVICE)
checkpoint = torch.load(BEST_MODEL_PATH, map_location=DEVICE)

if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
    fail("ATAF-NET v2 Ablation Training checkpoint format is invalid.")

model.load_state_dict(checkpoint["model_state_dict"], strict=True)
model.eval()

passed("ATAF-NET v2 Ablation Training best checkpoint loaded with strict=True.")
print(f"Checkpoint: {BEST_MODEL_PATH}")
print(f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")
print(
    f"Checkpoint validation Macro-F1: "
    f"{checkpoint.get('validation_macro_f1', 'unknown')}"
)

# ----------------------------------------------------------------------
# Final test evaluation
# ----------------------------------------------------------------------

banner("ATAF-NET v2 Ablation Test FINAL TEST EVALUATION")

criterion = nn.CrossEntropyLoss()
all_targets = []
all_predictions = []
all_confidences = []
all_recording_ids = []
all_true_classes = []
all_predicted_classes = []
all_split = []
all_attention = []
all_yamnet_gates = []
all_ast_gates = []

running_loss = 0.0
correct = 0
total = 0

with torch.no_grad():
    for batch_index, (yamnet, ast, acoustic, targets) in enumerate(test_loader):
        yamnet = yamnet.to(DEVICE)
        ast = ast.to(DEVICE)
        acoustic = acoustic.to(DEVICE)
        targets = targets.to(DEVICE)

        logits, attention, yamnet_gate, ast_gate = model(
            yamnet,
            ast,
            acoustic,
            return_attention=True,
        )

        loss = criterion(logits, targets)
        batch_size = targets.size(0)
        running_loss += loss.item() * batch_size

        probabilities = torch.softmax(logits, dim=1)
        predictions = torch.argmax(logits, dim=1)
        confidences = torch.max(probabilities, dim=1).values

        correct += (predictions == targets).sum().item()
        total += batch_size

        all_targets.extend(targets.cpu().numpy().tolist())
        all_predictions.extend(predictions.cpu().numpy().tolist())
        all_confidences.extend(confidences.cpu().numpy().tolist())
        all_attention.extend(attention.cpu().numpy().tolist())
        all_yamnet_gates.extend(yamnet_gate.cpu().numpy().tolist())
        all_ast_gates.extend(ast_gate.cpu().numpy().tolist())

        start = batch_index * BATCH_SIZE
        end = start + batch_size
        batch_ids = test_temporal_df.iloc[start:end]["recording_id"].astype(str).tolist()
        batch_true = test_temporal_df.iloc[start:end]["unified_class"].astype(str).tolist()
        batch_pred = [EXPECTED_CLASSES[i] for i in predictions.cpu().numpy().tolist()]

        all_recording_ids.extend(batch_ids)
        all_true_classes.extend(batch_true)
        all_predicted_classes.extend(batch_pred)
        all_split.extend(["test"] * batch_size)

if total != EXPECTED_TEST:
    fail(f"Expected {EXPECTED_TEST} test evaluations, got {total}.")

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

test_loss = running_loss / total
test_accuracy = accuracy_score(all_targets, all_predictions)
test_balanced_accuracy = balanced_accuracy_score(all_targets, all_predictions)
test_precision_macro = precision_score(
    all_targets, all_predictions,
    labels=list(range(NUM_CLASSES)), average="macro", zero_division=0,
)
test_recall_macro = recall_score(
    all_targets, all_predictions,
    labels=list(range(NUM_CLASSES)), average="macro", zero_division=0,
)
test_f1_macro = f1_score(
    all_targets, all_predictions,
    labels=list(range(NUM_CLASSES)), average="macro", zero_division=0,
)
test_precision_weighted = precision_score(
    all_targets, all_predictions,
    labels=list(range(NUM_CLASSES)), average="weighted", zero_division=0,
)
test_recall_weighted = recall_score(
    all_targets, all_predictions,
    labels=list(range(NUM_CLASSES)), average="weighted", zero_division=0,
)
test_f1_weighted = f1_score(
    all_targets, all_predictions,
    labels=list(range(NUM_CLASSES)), average="weighted", zero_division=0,
)

cm = confusion_matrix(
    all_targets,
    all_predictions,
    labels=list(range(NUM_CLASSES)),
)

report_dict = classification_report(
    all_targets,
    all_predictions,
    labels=list(range(NUM_CLASSES)),
    target_names=EXPECTED_CLASSES,
    output_dict=True,
    zero_division=0,
)

classwise_rows = []
for class_index, class_name in enumerate(EXPECTED_CLASSES):
    entry = report_dict[class_name]
    classwise_rows.append(
        {
            "class": class_name,
            "precision": entry["precision"],
            "recall": entry["recall"],
            "f1_score": entry["f1-score"],
            "support": int(entry["support"]),
            "correct": int(cm[class_index, class_index]),
            "incorrect": int(cm[class_index].sum() - cm[class_index, class_index]),
        }
    )

pd.DataFrame(
    {
        "class": EXPECTED_CLASSES,
        **{
            EXPECTED_CLASSES[j]: cm[:, j]
            for j in range(NUM_CLASSES)
        },
    }
).to_csv(TEST_CONFUSION_MATRIX_PATH, index=False)

pd.DataFrame(classwise_rows).to_csv(TEST_CLASSWISE_PATH, index=False)
pd.DataFrame(report_dict).T.to_csv(TEST_CLASSIFICATION_REPORT_PATH)

prediction_df = pd.DataFrame(
    {
        "recording_id": all_recording_ids,
        "split": all_split,
        "true_class": all_true_classes,
        "predicted_class": all_predicted_classes,
        "true_index": all_targets,
        "predicted_index": all_predictions,
        "confidence": all_confidences,
        "correct": [
            int(t == p)
            for t, p in zip(all_targets, all_predictions)
        ],
    }
)
prediction_df.to_csv(TEST_PREDICTIONS_PATH, index=False)
prediction_df.loc[
    prediction_df["correct"] == 0
].to_csv(TEST_ERRORS_PATH, index=False)

attention_array = np.asarray(all_attention, dtype=np.float32)
yamnet_gate_array = np.asarray(all_yamnet_gates, dtype=np.float32)
ast_gate_array = np.asarray(all_ast_gates, dtype=np.float32)

attention_columns = {
    f"attention_t{t+1}": attention_array[:, t]
    for t in range(TEMPORAL_LENGTH)
}
gate_columns = {
    f"yamnet_gate_dim_{d+1}": yamnet_gate_array[:, d]
    for d in range(YAMNET_DIM)
}
gate_columns.update(
    {
        f"ast_gate_dim_{d+1}": ast_gate_array[:, d]
        for d in range(AST_DIM)
    }
)

pd.DataFrame(
    {
        "recording_id": all_recording_ids,
        **attention_columns,
        **gate_columns,
    }
).to_csv(
    RESULT_DIR / "ataf_net_attention_gate_outputs.csv",
    index=False,
)

# ----------------------------------------------------------------------
# Integrity verification and summary
# ----------------------------------------------------------------------

banner("ATAF-NET v2 Ablation Test TEST INTEGRITY VERIFICATION")

if set(prediction_df["recording_id"]) != test_ids:
    fail("Evaluated recording IDs do not match the fixed test set.")
if len(prediction_df) != EXPECTED_TEST:
    fail("Prediction row count is not 260.")
if prediction_df["recording_id"].duplicated().any():
    fail("Duplicate test prediction IDs detected.")
if not (prediction_df["split"] == "test").all():
    fail("Non-test split found in final predictions.")

if not np.allclose(attention_array.sum(axis=1), 1.0, atol=1e-6):
    fail("Temporal attention weights are not normalized.")
if np.min(yamnet_gate_array) < -1e-6 or np.max(yamnet_gate_array) > 1 + 1e-6:
    fail("YAMNet gates outside [0,1].")
if np.min(ast_gate_array) < -1e-6 or np.max(ast_gate_array) > 1 + 1e-6:
    fail("AST gates outside [0,1].")

passed("All 260 fixed test recordings evaluated exactly once.")
passed("Prediction IDs match the fixed test partition exactly.")
passed("Temporal attention weights are normalized.")
passed("YAMNet and AST gates are within [0,1].")
passed("No training or validation recordings were used for final test evaluation.")

summary = {
    "test_recordings": EXPECTED_TEST,
    "test_loss": float(test_loss),
    "test_accuracy": float(test_accuracy),
    "test_balanced_accuracy": float(test_balanced_accuracy),
    "test_macro_precision": float(test_precision_macro),
    "test_macro_recall": float(test_recall_macro),
    "test_macro_f1": float(test_f1_macro),
    "test_weighted_precision": float(test_precision_weighted),
    "test_weighted_recall": float(test_recall_weighted),
    "test_weighted_f1": float(test_f1_weighted),
    "correct_predictions": int(correct),
    "incorrect_predictions": int(total - correct),
    "selected_checkpoint": str(BEST_MODEL_PATH),
    "selected_checkpoint_epoch": checkpoint.get("epoch"),
    "selected_validation_macro_f1": checkpoint.get("validation_macro_f1"),
    "selected_validation_accuracy": checkpoint.get("validation_accuracy"),
    "selected_validation_loss": checkpoint.get("validation_loss"),
}
pd.DataFrame([summary]).to_csv(TEST_SUMMARY_PATH, index=False)

# ----------------------------------------------------------------------
# ATAF-NET v2 Ablation Test configuration
# ----------------------------------------------------------------------

config = {
    "project": "EcoSense-AI v2",
    "step": 46,
    "experiment": "Final held-out test evaluation of selected ATAF-NET no-temporal-interaction model",
    "selected_model_source": "ATAF-NET v2 Ablation Training best validation Macro-F1 checkpoint",
    "dataset": {
        "total": EXPECTED_TOTAL,
        "train": EXPECTED_TRAIN,
        "validation": EXPECTED_VALIDATION,
        "test": EXPECTED_TEST,
        "classes": EXPECTED_CLASSES,
    },
    "inputs": {
        "yamnet_dimension": YAMNET_DIM,
        "ast_dimension": AST_DIM,
        "acoustic_dimension": ACOUSTIC_DIM,
        "temporal_length": TEMPORAL_LENGTH,
    },
    "architecture": {
        "model": "ATAFNetV2NoTemporalInteraction",
        "temporal_interaction": "removed",
        "yamnet_gate": "acoustic-conditioned sigmoid gate",
        "ast_gate": "acoustic-conditioned sigmoid gate",
        "temporal_attention": "acoustic-guided temporal attention",
        "classifier": "256 -> 128 -> 13",
    },
    "checkpoint": {
        "path": str(BEST_MODEL_PATH),
        "strict_load": True,
        "epoch": checkpoint.get("epoch"),
    },
    "test_policy": {
        "test_used_for_training": False,
        "test_used_for_model_selection": False,
        "test_used_for_final_evaluation": True,
        "test_evaluation_count": EXPECTED_TEST,
    },
    "artifacts": {
        "test_temporal_manifest": str(TEST_TEMPORAL_MANIFEST),
        "predictions": str(TEST_PREDICTIONS_PATH),
        "errors": str(TEST_ERRORS_PATH),
        "classification_report": str(TEST_CLASSIFICATION_REPORT_PATH),
        "classwise": str(TEST_CLASSWISE_PATH),
        "confusion_matrix": str(TEST_CONFUSION_MATRIX_PATH),
        "summary": str(TEST_SUMMARY_PATH),
    },
}

with open(ATAF_NET_V2_ABLATION_TEST_CONFIG_PATH, "w", encoding="utf-8") as file:
    json.dump(config, file, indent=4)

# ----------------------------------------------------------------------
# Hashing
# ----------------------------------------------------------------------

artifact_paths = [
    ("test_temporal_manifest", TEST_TEMPORAL_MANIFEST),
    ("selected_best_model", BEST_MODEL_PATH),
    ("predictions", TEST_PREDICTIONS_PATH),
    ("errors", TEST_ERRORS_PATH),
    ("classification_report", TEST_CLASSIFICATION_REPORT_PATH),
    ("classwise", TEST_CLASSWISE_PATH),
    ("confusion_matrix", TEST_CONFUSION_MATRIX_PATH),
    ("summary", TEST_SUMMARY_PATH),
    ("configuration", ATAF_NET_V2_ABLATION_TEST_CONFIG_PATH),
]
artifact_hashes = []
for name, path in artifact_paths:
    if not path.exists():
        fail(f"Expected artifact missing: {path}")
    artifact_hashes.append(
        {
            "artifact": name,
            "path": str(path),
            "sha256": sha256_file(path),
        }
    )
pd.DataFrame(artifact_hashes).to_csv(TEST_ARTIFACT_HASH_PATH, index=False)

banner("ATAF-NET v2 Ablation Test FINAL RESULT")
print("ATAF-NET FINAL HELD-OUT TEST EVALUATION COMPLETE")
print()
print(f"Test recordings evaluated: {EXPECTED_TEST}")
print(f"Test loss: {test_loss:.6f}")
print(f"Test accuracy: {test_accuracy:.6f}")
print(f"Test balanced accuracy: {test_balanced_accuracy:.6f}")
print(f"Test macro precision: {test_precision_macro:.6f}")
print(f"Test macro recall: {test_recall_macro:.6f}")
print(f"Test macro F1: {test_f1_macro:.6f}")
print(f"Test weighted F1: {test_f1_weighted:.6f}")
print()
print(f"Correct predictions: {correct}")
print(f"Incorrect predictions: {total - correct}")
print()
print("Selected model: ATAF-NET v2 Ablation Training no-temporal-interaction ablation")
print(f"Checkpoint: {BEST_MODEL_PATH}")
print(f"Test summary: {TEST_SUMMARY_PATH}")
print(f"Predictions: {TEST_PREDICTIONS_PATH}")
print(f"Classification report: {TEST_CLASSIFICATION_REPORT_PATH}")
print(f"Confusion matrix: {TEST_CONFUSION_MATRIX_PATH}")
print(f"ATAF-NET v2 Ablation Test output directory: {ATAF_NET_V2_ABLATION_TEST_DIR}")
print()
print("TEST POLICY:")
print("Test parameter fitting: NO")
print("Test model selection: NO")
print("Test evaluation: YES - FINAL HELD-OUT EVALUATION")
print("=" * 78)
print("ATAF-NET v2 Ablation Test COMPLETE")
print("=" * 78)
