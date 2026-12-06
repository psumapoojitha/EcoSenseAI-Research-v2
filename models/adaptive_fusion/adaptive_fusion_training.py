"""
EcoSense-AI v2 - Adaptive Fusion Training
ADAPTIVE FUSION TRAINING / VALIDATION MODEL SELECTION

Adaptive Fusion Training trains the acoustic-aware adaptive fusion classifier.

Inputs:
    YAMNet Embeddings - YAMNet embeddings
    AST Baseline - AST embeddings
    Acoustic Feature Scaling - scaled acoustic descriptors
    Acoustic Adaptive Fusion - adaptive fusion source manifest

Protocol:
    Training set      : 988 recordings
    Validation set    : 247 recordings
    Test set          : 260 recordings

Training:
    - Model parameters fitted ONLY on training data.
    - Validation data used ONLY for model selection.
    - Test data is completely untouched.
    - Best checkpoint selected using validation accuracy.
    - No test evaluation is performed in Adaptive Fusion Training.

Architecture:
    YAMNet       : 1024-D
    AST          : 768-D
    Acoustic     : 52-D
    Acoustic projection: 52 -> 128
    Gate hidden dimension: 128
    Fused representation: 1792-D

Adaptive mechanism:
    Acoustic descriptors generate modality-specific gates.
    The gates adaptively weight YAMNet and AST representations.
    The weighted representations are concatenated and classified.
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


# ======================================================================
# CONFIGURATION
# ======================================================================

SEED = 42

PROJECT_ROOT = Path(
    __import__("os").environ.get("ECOSENSE_ROOT", ".")
)

ANALYSIS_ROOT = PROJECT_ROOT / "datasets" / "analysis"

YAMNET_EMBEDDINGS_DIR = ANALYSIS_ROOT / "yamnet_embeddings"
AST_BASELINE_DIR = ANALYSIS_ROOT / "ast_baseline"
ACOUSTIC_FEATURE_SCALING_DIR = ANALYSIS_ROOT / "acoustic_feature_scaling"
ACOUSTIC_ADAPTIVE_FUSION_DIR = ANALYSIS_ROOT / "acoustic_adaptive_fusion"

ADAPTIVE_FUSION_TRAINING_DIR = ANALYSIS_ROOT / "adaptive_fusion_training"

FEATURE_DIR = ADAPTIVE_FUSION_TRAINING_DIR / "features"
MODEL_DIR = ADAPTIVE_FUSION_TRAINING_DIR / "models"
RESULT_DIR = ADAPTIVE_FUSION_TRAINING_DIR / "results"
CONFIG_DIR = ADAPTIVE_FUSION_TRAINING_DIR / "config"
LOG_DIR = ADAPTIVE_FUSION_TRAINING_DIR / "logs"

for directory in [
    FEATURE_DIR,
    MODEL_DIR,
    RESULT_DIR,
    CONFIG_DIR,
    LOG_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)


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
EXPECTED_FUSION_DIM = 1792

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
    for index, class_name in enumerate(EXPECTED_CLASSES)
}

NUM_CLASSES = len(EXPECTED_CLASSES)

YAMNET_MANIFEST = (
    YAMNET_EMBEDDINGS_DIR / "yamnet_embedding_manifest.csv"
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

# Training parameters
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

ACOUSTIC_PROJECTION_DIM = 128
GATE_HIDDEN_DIM = 128

PATIENCE = 10

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ======================================================================
# UTILITY FUNCTIONS
# ======================================================================

def print_header(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def fail(message):
    print(f"FAIL: {message}")
    raise RuntimeError(message)


def sha256_file(path):
    sha256 = hashlib.sha256()

    with open(path, "rb") as file:
        while True:
            block = file.read(1024 * 1024)

            if not block:
                break

            sha256.update(block)

    return sha256.hexdigest()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_embedding_path(path_value):
    path = Path(str(path_value))

    if path.is_absolute() and path.exists():
        return path

    candidates = [
        PROJECT_ROOT / path,
        YAMNET_EMBEDDINGS_DIR / path,
        AST_BASELINE_DIR / path,
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    # Try path relative to project root using normalized separators.
    normalized = str(path_value).replace("\\", "/")

    candidate = PROJECT_ROOT / normalized

    if candidate.exists():
        return candidate

    return None


def load_embedding(path, expected_dim):
    resolved = resolve_embedding_path(path)

    if resolved is None:
        fail(
            f"Embedding file could not be resolved: {path}"
        )

    embedding = np.load(resolved)

    embedding = np.asarray(
        embedding,
        dtype=np.float32
    ).reshape(-1)

    if embedding.shape[0] != expected_dim:
        fail(
            f"Embedding dimension mismatch for {resolved}. "
            f"Expected {expected_dim}, "
            f"found {embedding.shape[0]}."
        )

    if not np.all(np.isfinite(embedding)):
        fail(
            f"Non-finite embedding values detected: {resolved}"
        )

    return embedding


# ======================================================================
# DATASET
# ======================================================================

class AdaptiveFusionDataset(Dataset):

    def __init__(
        self,
        yamnet,
        ast,
        acoustic,
        labels,
    ):
        self.yamnet = torch.tensor(
            yamnet,
            dtype=torch.float32
        )

        self.ast = torch.tensor(
            ast,
            dtype=torch.float32
        )

        self.acoustic = torch.tensor(
            acoustic,
            dtype=torch.float32
        )

        self.labels = torch.tensor(
            labels,
            dtype=torch.long
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):

        return (
            self.yamnet[index],
            self.ast[index],
            self.acoustic[index],
            self.labels[index],
        )


# ======================================================================
# ADAPTIVE FUSION MODEL
# ======================================================================

class AcousticAdaptiveFusion(nn.Module):

    def __init__(
        self,
        yamnet_dim=EXPECTED_YAMNET_DIM,
        ast_dim=EXPECTED_AST_DIM,
        acoustic_dim=EXPECTED_ACOUSTIC_DIM,
        acoustic_projection_dim=ACOUSTIC_PROJECTION_DIM,
        gate_hidden_dim=GATE_HIDDEN_DIM,
        num_classes=NUM_CLASSES,
    ):
        super().__init__()

        self.yamnet_dim = yamnet_dim
        self.ast_dim = ast_dim
        self.acoustic_dim = acoustic_dim
        self.fusion_dim = yamnet_dim + ast_dim

        # --------------------------------------------------------------
        # Acoustic descriptor projection
        # --------------------------------------------------------------

        self.acoustic_projection = nn.Sequential(
            nn.Linear(
                acoustic_dim,
                acoustic_projection_dim
            ),
            nn.ReLU(),
        )

        # --------------------------------------------------------------
        # Acoustic-aware YAMNet gate
        # --------------------------------------------------------------

        self.yamnet_gate = nn.Sequential(
            nn.Linear(
                acoustic_projection_dim,
                gate_hidden_dim
            ),
            nn.ReLU(),
            nn.Linear(
                gate_hidden_dim,
                yamnet_dim
            ),
            nn.Sigmoid(),
        )

        # --------------------------------------------------------------
        # Acoustic-aware AST gate
        # --------------------------------------------------------------

        self.ast_gate = nn.Sequential(
            nn.Linear(
                acoustic_projection_dim,
                gate_hidden_dim
            ),
            nn.ReLU(),
            nn.Linear(
                gate_hidden_dim,
                ast_dim
            ),
            nn.Sigmoid(),
        )

        # --------------------------------------------------------------
        # Classifier
        # --------------------------------------------------------------

        self.classifier = nn.Sequential(
            nn.Linear(
                self.fusion_dim,
                512
            ),
            nn.ReLU(),
            nn.Dropout(0.30),

            nn.Linear(
                512,
                256
            ),
            nn.ReLU(),
            nn.Dropout(0.20),

            nn.Linear(
                256,
                num_classes
            ),
        )

    def forward(
        self,
        yamnet,
        ast,
        acoustic,
    ):

        acoustic_projected = (
            self.acoustic_projection(acoustic)
        )

        yamnet_gate = self.yamnet_gate(
            acoustic_projected
        )

        ast_gate = self.ast_gate(
            acoustic_projected
        )

        weighted_yamnet = (
            yamnet * yamnet_gate
        )

        weighted_ast = (
            ast * ast_gate
        )

        fused = torch.cat(
            [
                weighted_yamnet,
                weighted_ast,
            ],
            dim=1,
        )

        logits = self.classifier(fused)

        return logits


# ======================================================================
# DIRECTORY VERIFICATION
# ======================================================================

print_header(
    "EcoSense-AI v2 - Adaptive Fusion Training"
)

print(
    "ADAPTIVE FUSION TRAINING / "
    "VALIDATION MODEL SELECTION"
)

print()
print(
    "Adaptive Fusion Training trains the acoustic-aware adaptive "
    "fusion classifier."
)

print(
    "Training uses only the fixed training partition."
)

print(
    "Validation is used only for model selection."
)

print(
    "The test partition remains completely untouched."
)


print_header("DIRECTORY VERIFICATION")

if not PROJECT_ROOT.exists():
    fail("Project root directory does not exist.")

print("PASS: Project root directory exists.")

if not YAMNET_EMBEDDINGS_DIR.exists():
    fail("YAMNet Embeddings YAMNet directory does not exist.")

print("PASS: YAMNet Embeddings YAMNet embedding directory exists.")

if not AST_BASELINE_DIR.exists():
    fail("AST Baseline AST directory does not exist.")

print("PASS: AST Baseline AST baseline directory exists.")

if not ACOUSTIC_FEATURE_SCALING_DIR.exists():
    fail("Acoustic Feature Scaling acoustic scaling directory does not exist.")

print("PASS: Acoustic Feature Scaling acoustic scaling directory exists.")

if not ACOUSTIC_ADAPTIVE_FUSION_DIR.exists():
    fail("Acoustic Adaptive Fusion adaptive fusion directory does not exist.")

print("PASS: Acoustic Adaptive Fusion adaptive fusion directory exists.")

print("PASS: Adaptive Fusion Training output directories are ready.")


# ======================================================================
# DEPENDENCY VERIFICATION
# ======================================================================

print_header("DEPENDENCY VERIFICATION")

print(
    f"Python version: "
    f"{__import__('sys').version.split()[0]}"
)

print(f"NumPy version: {np.__version__}")
print(f"pandas version: {pd.__version__}")
print(f"PyTorch version: {torch.__version__}")

print(
    f"Compute device: {DEVICE}"
)

print("PASS: Required Adaptive Fusion Training dependencies are available.")


# ======================================================================
# REPRODUCIBILITY
# ======================================================================

print_header("REPRODUCIBILITY CONFIGURATION")

print(f"Random seed: {SEED}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Maximum epochs: {EPOCHS}")
print(f"Learning rate: {LEARNING_RATE}")
print(f"Weight decay: {WEIGHT_DECAY}")
print(f"Early stopping patience: {PATIENCE}")

set_seed(SEED)

print("PASS: Random seeds configured.")


# ======================================================================
# SOURCE ARTIFACT DISCOVERY
# ======================================================================

print_header("SOURCE ARTIFACT DISCOVERY")

required_sources = [
    ("YAMNet Embeddings YAMNet manifest", YAMNET_MANIFEST),
    ("AST Baseline AST manifest", AST_MANIFEST),
    ("Acoustic Adaptive Fusion adaptive-fusion manifest", ACOUSTIC_ADAPTIVE_FUSION_MANIFEST),
    ("Acoustic Feature Scaling scaled acoustic matrix", ACOUSTIC_MATRIX),
]

for name, path in required_sources:

    if not path.exists():
        fail(
            f"{name} not found: {path}"
        )

    print(
        f"PASS: {name} located."
    )


# ======================================================================
# SOURCE ARTIFACT HASHING
# ======================================================================

print_header("SOURCE ARTIFACT HASHING")

source_hashes = []

for name, path in required_sources:

    print(f"Hashing: {name}")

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
    / "source_artifact_hashes.csv"
)

source_hash_df.to_csv(
    source_hash_path,
    index=False
)

print(
    f"PASS: Source artifact hashes saved:\n"
    f"{source_hash_path}"
)


# ======================================================================
# LOADING MANIFESTS
# ======================================================================

print_header("LOADING SOURCE MANIFESTS")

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
    f"YAMNet manifest rows: {len(yamnet_df)}"
)

print(
    f"AST manifest rows: {len(ast_df)}"
)

print(
    f"Adaptive fusion manifest rows: "
    f"{len(fusion_df)}"
)

print(
    f"Acoustic matrix shape: "
    f"{acoustic_matrix.shape}"
)


# ======================================================================
# MANIFEST SIZE VERIFICATION
# ======================================================================

print_header("MANIFEST SIZE VERIFICATION")

if len(yamnet_df) != EXPECTED_TOTAL:
    fail(
        f"YAMNet manifest expected "
        f"{EXPECTED_TOTAL} rows, found "
        f"{len(yamnet_df)}."
    )

if len(ast_df) != EXPECTED_TOTAL:
    fail(
        f"AST manifest expected "
        f"{EXPECTED_TOTAL} rows, found "
        f"{len(ast_df)}."
    )

if len(fusion_df) != EXPECTED_TOTAL:
    fail(
        f"Adaptive fusion manifest expected "
        f"{EXPECTED_TOTAL} rows, found "
        f"{len(fusion_df)}."
    )

print(
    f"PASS: All manifests contain exactly "
    f"{EXPECTED_TOTAL} recordings."
)


# ======================================================================
# COLUMN VERIFICATION
# ======================================================================

print_header("MANIFEST COLUMN VERIFICATION")

required_yamnet_columns = [
    "recording_id",
    "unified_class",
    "split",
    "embedding_path",
]

required_ast_columns = [
    "recording_id",
    "unified_class",
    "split",
    "ast_embedding_path",
]

required_fusion_columns = [
    "recording_id",
    "unified_class",
    "split",
]

for column in required_yamnet_columns:

    if column not in yamnet_df.columns:
        fail(
            f"Required YAMNet column missing: "
            f"{column}"
        )

for column in required_ast_columns:

    if column not in ast_df.columns:
        fail(
            f"Required AST column missing: "
            f"{column}"
        )

for column in required_fusion_columns:

    if column not in fusion_df.columns:
        fail(
            f"Required fusion column missing: "
            f"{column}"
        )

print(
    "PASS: Required manifest columns identified."
)


# ======================================================================
# RECORDING IDENTITY VERIFICATION
# ======================================================================

print_header("RECORDING IDENTITY VERIFICATION")

if not yamnet_df["recording_id"].is_unique:
    fail("YAMNet recording IDs are not unique.")

if not ast_df["recording_id"].is_unique:
    fail("AST recording IDs are not unique.")

if not fusion_df["recording_id"].is_unique:
    fail(
        "Adaptive fusion recording IDs are not unique."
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
        "YAMNet and AST recording identities do not align."
    )

if yamnet_ids != fusion_ids:
    fail(
        "YAMNet and adaptive-fusion recording identities "
        "do not align."
    )

print(
    "PASS: Recording identities are unique "
    "and exactly aligned."
)


# ======================================================================
# CLASS VERIFICATION
# ======================================================================

print_header("CLASS CONFIGURATION VERIFICATION")

for name, df in [
    ("YAMNet", yamnet_df),
    ("AST", ast_df),
    ("Adaptive fusion", fusion_df),
]:

    classes = sorted(
        df["unified_class"].unique().tolist()
    )

    if classes != sorted(EXPECTED_CLASSES):
        fail(
            f"{name} class configuration does not "
            f"match the expected 13 classes."
        )

print(
    "PASS: Exactly 13 expected classes verified."
)


# ======================================================================
# CLASS ALIGNMENT
# ======================================================================

print_header("CLASS ALIGNMENT")

yamnet_class_map = dict(
    zip(
        yamnet_df["recording_id"],
        yamnet_df["unified_class"],
    )
)

ast_class_map = dict(
    zip(
        ast_df["recording_id"],
        ast_df["unified_class"],
    )
)

fusion_class_map = dict(
    zip(
        fusion_df["recording_id"],
        fusion_df["unified_class"],
    )
)

for recording_id in yamnet_ids:

    if (
        yamnet_class_map[recording_id]
        != ast_class_map[recording_id]
    ):
        fail(
            f"YAMNet/AST class mismatch: "
            f"{recording_id}"
        )

    if (
        yamnet_class_map[recording_id]
        != fusion_class_map[recording_id]
    ):
        fail(
            f"YAMNet/fusion class mismatch: "
            f"{recording_id}"
        )

print(
    "PASS: YAMNet, AST and acoustic class labels "
    "are exactly aligned."
)


# ======================================================================
# SPLIT VERIFICATION
# ======================================================================

print_header("FIXED SPLIT VERIFICATION")

expected_split_counts = {
    "train": EXPECTED_TRAIN,
    "validation": EXPECTED_VALIDATION,
    "test": EXPECTED_TEST,
}

for name, df in [
    ("YAMNet", yamnet_df),
    ("AST", ast_df),
    ("Adaptive fusion", fusion_df),
]:

    counts = (
        df["split"]
        .value_counts()
        .to_dict()
    )

    print(
        f"{name} split counts: {counts}"
    )

    for split_name, expected in expected_split_counts.items():

        actual = counts.get(
            split_name,
            0
        )

        print(
            f"{name} {split_name}: "
            f"{actual} (expected {expected})"
        )

        if actual != expected:
            fail(
                f"{name} split mismatch for "
                f"{split_name}."
            )

print(
    "PASS: Fixed 988 / 247 / 260 split verified."
)


# ======================================================================
# SPLIT ALIGNMENT
# ======================================================================

print_header("SPLIT ALIGNMENT")

yamnet_split_map = dict(
    zip(
        yamnet_df["recording_id"],
        yamnet_df["split"],
    )
)

ast_split_map = dict(
    zip(
        ast_df["recording_id"],
        ast_df["split"],
    )
)

fusion_split_map = dict(
    zip(
        fusion_df["recording_id"],
        fusion_df["split"],
    )
)

for recording_id in yamnet_ids:

    if (
        yamnet_split_map[recording_id]
        != ast_split_map[recording_id]
    ):
        fail(
            f"YAMNet/AST split mismatch: "
            f"{recording_id}"
        )

    if (
        yamnet_split_map[recording_id]
        != fusion_split_map[recording_id]
    ):
        fail(
            f"YAMNet/fusion split mismatch: "
            f"{recording_id}"
        )

print(
    "PASS: YAMNet, AST and acoustic splits "
    "are exactly aligned."
)


# ======================================================================
# ACOUSTIC MATRIX VERIFICATION
# ======================================================================

print_header("ACOUSTIC FEATURE MATRIX VERIFICATION")

if acoustic_matrix.shape != (
    EXPECTED_TOTAL,
    EXPECTED_ACOUSTIC_DIM,
):
    fail(
        "Acoustic feature matrix shape mismatch."
    )

if acoustic_matrix.dtype != np.float32:
    fail(
        f"Acoustic feature matrix dtype expected "
        f"float32, found {acoustic_matrix.dtype}."
    )

if not np.all(
    np.isfinite(acoustic_matrix)
):
    fail(
        "Non-finite acoustic feature values detected."
    )

print(
    f"PASS: Acoustic matrix verified as "
    f"({EXPECTED_TOTAL}, {EXPECTED_ACOUSTIC_DIM})."
)

print(
    "PASS: All acoustic feature values are finite."
)


# ======================================================================
# ACOUSTIC MANIFEST ALIGNMENT
# ======================================================================

print_header("ACOUSTIC FEATURE ALIGNMENT")

if len(fusion_df) != len(acoustic_matrix):
    fail(
        "Acoustic matrix and fusion manifest "
        "row counts do not match."
    )

if "acoustic_feature_index" in fusion_df.columns:

    indices = (
        fusion_df["acoustic_feature_index"]
        .to_numpy()
    )

    expected_indices = np.arange(
        EXPECTED_TOTAL
    )

    if not np.array_equal(
        indices,
        expected_indices
    ):
        fail(
            "Acoustic feature indices are not "
            "sequentially aligned."
        )

print(
    "PASS: Acoustic feature rows are aligned "
    "with the adaptive-fusion manifest."
)


# ======================================================================
# BUILD COMMON ORDER
# ======================================================================

print_header("BUILDING COMMON RECORDING ORDER")

fusion_df = fusion_df.copy()

fusion_df["_class_index"] = (
    fusion_df["unified_class"]
    .map(CLASS_TO_INDEX)
)

if fusion_df["_class_index"].isna().any():
    fail(
        "Unable to map one or more classes "
        "to class indices."
    )

fusion_df["_class_index"] = (
    fusion_df["_class_index"]
    .astype(int)
)

# The Acoustic Adaptive Fusion manifest order is the reference order.
recording_ids = (
    fusion_df["recording_id"]
    .tolist()
)

yamnet_lookup = (
    yamnet_df
    .set_index("recording_id")
)

ast_lookup = (
    ast_df
    .set_index("recording_id")
)

yamnet_paths = []
ast_paths = []

for recording_id in recording_ids:

    yamnet_paths.append(
        yamnet_lookup.loc[
            recording_id,
            "embedding_path",
        ]
    )

    ast_paths.append(
        ast_lookup.loc[
            recording_id,
            "ast_embedding_path",
        ]
    )

print(
    "PASS: Common recording order established."
)


# ======================================================================
# LOADING YAMNET EMBEDDINGS
# ======================================================================

print_header("LOADING YAMNET EMBEDDINGS")

yamnet_features = np.zeros(
    (
        EXPECTED_TOTAL,
        EXPECTED_YAMNET_DIM,
    ),
    dtype=np.float32,
)

for index, path in enumerate(yamnet_paths):

    yamnet_features[index] = load_embedding(
        path,
        EXPECTED_YAMNET_DIM,
    )

    if (
        (index + 1) % 250 == 0
        or index + 1 == EXPECTED_TOTAL
    ):
        print(
            f"Loaded YAMNet embeddings: "
            f"{index + 1}/{EXPECTED_TOTAL}"
        )

print(
    f"PASS: YAMNet feature matrix created: "
    f"{yamnet_features.shape}"
)


# ======================================================================
# LOADING AST EMBEDDINGS
# ======================================================================

print_header("LOADING AST EMBEDDINGS")

ast_features = np.zeros(
    (
        EXPECTED_TOTAL,
        EXPECTED_AST_DIM,
    ),
    dtype=np.float32,
)

for index, path in enumerate(ast_paths):

    ast_features[index] = load_embedding(
        path,
        EXPECTED_AST_DIM,
    )

    if (
        (index + 1) % 250 == 0
        or index + 1 == EXPECTED_TOTAL
    ):
        print(
            f"Loaded AST embeddings: "
            f"{index + 1}/{EXPECTED_TOTAL}"
        )

print(
    f"PASS: AST feature matrix created: "
    f"{ast_features.shape}"
)


# ======================================================================
# FINAL INPUT MATRIX VERIFICATION
# ======================================================================

print_header("FINAL INPUT MATRIX VERIFICATION")

if yamnet_features.shape != (
    EXPECTED_TOTAL,
    EXPECTED_YAMNET_DIM,
):
    fail("YAMNet matrix shape mismatch.")

if ast_features.shape != (
    EXPECTED_TOTAL,
    EXPECTED_AST_DIM,
):
    fail("AST matrix shape mismatch.")

print(
    f"YAMNet: {yamnet_features.shape}"
)

print(
    f"AST: {ast_features.shape}"
)

print(
    f"Acoustic: {acoustic_matrix.shape}"
)

print(
    f"Expected fusion representation: "
    f"{EXPECTED_FUSION_DIM}"
)

print(
    "PASS: All model input dimensions verified."
)


# ======================================================================
# LABEL MATRIX
# ======================================================================

labels = (
    fusion_df["_class_index"]
    .to_numpy(
        dtype=np.int64
    )
)


# ======================================================================
# SPLIT INDICES
# ======================================================================

print_header("CREATING FIXED SPLIT INDICES")

splits = (
    fusion_df["split"]
    .astype(str)
    .to_numpy()
)

train_indices = np.where(
    splits == "train"
)[0]

validation_indices = np.where(
    splits == "validation"
)[0]

test_indices = np.where(
    splits == "test"
)[0]

print(
    f"Training indices: "
    f"{len(train_indices)}"
)

print(
    f"Validation indices: "
    f"{len(validation_indices)}"
)

print(
    f"Test indices: "
    f"{len(test_indices)}"
)

if len(train_indices) != EXPECTED_TRAIN:
    fail("Training index count mismatch.")

if len(validation_indices) != EXPECTED_VALIDATION:
    fail("Validation index count mismatch.")

if len(test_indices) != EXPECTED_TEST:
    fail("Test index count mismatch.")

print(
    "PASS: Fixed split indices created."
)


# ======================================================================
# TRAINING / VALIDATION DATA
# ======================================================================

train_dataset = AdaptiveFusionDataset(
    yamnet_features[train_indices],
    ast_features[train_indices],
    acoustic_matrix[train_indices],
    labels[train_indices],
)

validation_dataset = AdaptiveFusionDataset(
    yamnet_features[validation_indices],
    ast_features[validation_indices],
    acoustic_matrix[validation_indices],
    labels[validation_indices],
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

print_header("DATA LOADER CONFIGURATION")

print(
    f"Training samples: {len(train_dataset)}"
)

print(
    f"Validation samples: {len(validation_dataset)}"
)

print(
    f"Training batches: {len(train_loader)}"
)

print(
    f"Validation batches: {len(validation_loader)}"
)

print(
    "PASS: Training and validation loaders created."
)


# ======================================================================
# MODEL CREATION
# ======================================================================

print_header("ADAPTIVE FUSION MODEL CREATION")

model = AcousticAdaptiveFusion(
    yamnet_dim=EXPECTED_YAMNET_DIM,
    ast_dim=EXPECTED_AST_DIM,
    acoustic_dim=EXPECTED_ACOUSTIC_DIM,
    acoustic_projection_dim=ACOUSTIC_PROJECTION_DIM,
    gate_hidden_dim=GATE_HIDDEN_DIM,
    num_classes=NUM_CLASSES,
).to(DEVICE)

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
    f"YAMNet input dimension: "
    f"{EXPECTED_YAMNET_DIM}"
)

print(
    f"AST input dimension: "
    f"{EXPECTED_AST_DIM}"
)

print(
    f"Acoustic input dimension: "
    f"{EXPECTED_ACOUSTIC_DIM}"
)

print(
    f"Acoustic projection: "
    f"{EXPECTED_ACOUSTIC_DIM} -> "
    f"{ACOUSTIC_PROJECTION_DIM}"
)

print(
    f"Gate hidden dimension: "
    f"{GATE_HIDDEN_DIM}"
)

print(
    f"Fusion representation dimension: "
    f"{EXPECTED_FUSION_DIM}"
)

print(
    f"Number of classes: {NUM_CLASSES}"
)

print(
    f"Total parameters: {total_parameters}"
)

print(
    f"Trainable parameters: "
    f"{trainable_parameters}"
)

print(
    "PASS: Adaptive fusion model instantiated."
)


# ======================================================================
# FORWARD PASS VERIFICATION
# ======================================================================

print_header("MODEL FORWARD-PASS VERIFICATION")

model.eval()

with torch.no_grad():

    dummy_yamnet = torch.zeros(
        2,
        EXPECTED_YAMNET_DIM,
        device=DEVICE,
    )

    dummy_ast = torch.zeros(
        2,
        EXPECTED_AST_DIM,
        device=DEVICE,
    )

    dummy_acoustic = torch.zeros(
        2,
        EXPECTED_ACOUSTIC_DIM,
        device=DEVICE,
    )

    dummy_output = model(
        dummy_yamnet,
        dummy_ast,
        dummy_acoustic,
    )

print(
    f"Dummy YAMNet input: "
    f"{tuple(dummy_yamnet.shape)}"
)

print(
    f"Dummy AST input: "
    f"{tuple(dummy_ast.shape)}"
)

print(
    f"Dummy acoustic input: "
    f"{tuple(dummy_acoustic.shape)}"
)

print(
    f"Dummy classifier output: "
    f"{tuple(dummy_output.shape)}"
)

if dummy_output.shape != (
    2,
    NUM_CLASSES,
):
    fail(
        "Unexpected classifier output shape."
    )

print(
    "PASS: Model forward pass verified."
)


# ======================================================================
# OPTIMIZER / LOSS
# ======================================================================

print_header("TRAINING CONFIGURATION")

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=3,
)

print(
    "Loss function: CrossEntropyLoss"
)

print(
    "Optimizer: AdamW"
)

print(
    f"Initial learning rate: {LEARNING_RATE}"
)

print(
    f"Weight decay: {WEIGHT_DECAY}"
)

print(
    "Validation metric for model selection: accuracy"
)

print(
    "PASS: Training configuration initialized."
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

        yamnet = yamnet.to(DEVICE)
        ast = ast.to(DEVICE)
        acoustic = acoustic.to(DEVICE)
        targets = targets.to(DEVICE)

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

        optimizer.step()

        batch_size = targets.size(0)

        running_loss += (
            loss.item()
            * batch_size
        )

        predictions = (
            torch.argmax(
                logits,
                dim=1,
            )
        )

        correct += (
            predictions == targets
        ).sum().item()

        total += batch_size

    epoch_loss = (
        running_loss / total
    )

    epoch_accuracy = (
        correct / total
    )

    return (
        epoch_loss,
        epoch_accuracy,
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

            loss = criterion(
                logits,
                targets,
            )

            batch_size = targets.size(0)

            running_loss += (
                loss.item()
                * batch_size
            )

            predictions = (
                torch.argmax(
                    logits,
                    dim=1,
                )
            )

            correct += (
                predictions == targets
            ).sum().item()

            total += batch_size

    epoch_loss = (
        running_loss / total
    )

    epoch_accuracy = (
        correct / total
    )

    return (
        epoch_loss,
        epoch_accuracy,
    )


# ======================================================================
# TRAINING
# ======================================================================

print_header(
    "ADAPTIVE FUSION MODEL TRAINING"
)

print(
    "IMPORTANT:"
)

print(
    "Training samples used for parameter fitting: "
    f"{EXPECTED_TRAIN}"
)

print(
    "Validation samples used for model selection: "
    f"{EXPECTED_VALIDATION}"
)

print(
    "Test samples used during Adaptive Fusion Training: 0"
)

print(
    "Test data remains completely untouched."
)

history = []

best_validation_accuracy = -1.0
best_validation_loss = float("inf")
best_epoch = -1
epochs_without_improvement = 0

best_checkpoint_path = (
    MODEL_DIR
    / "best_adaptive_fusion_model.pt"
)

last_checkpoint_path = (
    MODEL_DIR
    / "last_adaptive_fusion_model.pt"
)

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

    validation_loss, validation_accuracy = (
        evaluate(
            model,
            validation_loader,
            criterion,
        )
    )

    scheduler.step(
        validation_accuracy
    )

    current_lr = optimizer.param_groups[0]["lr"]

    history_row = {
        "epoch": epoch,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "validation_loss": validation_loss,
        "validation_accuracy": validation_accuracy,
        "learning_rate": current_lr,
    }

    history.append(history_row)

    print(
        f"Epoch {epoch:03d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.6f} | "
        f"Train Acc: {train_accuracy:.6f} | "
        f"Val Loss: {validation_loss:.6f} | "
        f"Val Acc: {validation_accuracy:.6f} | "
        f"LR: {current_lr:.8f}"
    )

    # --------------------------------------------------------------
    # Model selection
    # --------------------------------------------------------------

    improved = False

    if validation_accuracy > best_validation_accuracy:

        improved = True

    elif (
        validation_accuracy
        == best_validation_accuracy
        and validation_loss
        < best_validation_loss
    ):

        improved = True

    if improved:

        best_validation_accuracy = (
            validation_accuracy
        )

        best_validation_loss = (
            validation_loss
        )

        best_epoch = epoch

        epochs_without_improvement = 0

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_validation_accuracy":
                best_validation_accuracy,
            "best_validation_loss":
                best_validation_loss,
            "class_names":
                EXPECTED_CLASSES,
            "seed": SEED,
            "yamnet_dimension":
                EXPECTED_YAMNET_DIM,
            "ast_dimension":
                EXPECTED_AST_DIM,
            "acoustic_dimension":
                EXPECTED_ACOUSTIC_DIM,
            "fusion_dimension":
                EXPECTED_FUSION_DIM,
            "acoustic_projection_dimension":
                ACOUSTIC_PROJECTION_DIM,
            "gate_hidden_dimension":
                GATE_HIDDEN_DIM,
        }

        torch.save(
            checkpoint,
            best_checkpoint_path,
        )

        print(
            f"  -> BEST MODEL SAVED "
            f"(epoch {epoch}, "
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
            "epoch": epoch,
            "model_state_dict":
                model.state_dict(),
            "optimizer_state_dict":
                optimizer.state_dict(),
            "scheduler_state_dict":
                scheduler.state_dict(),
            "class_names":
                EXPECTED_CLASSES,
            "seed": SEED,
        },
        last_checkpoint_path,
    )

    if (
        epochs_without_improvement
        >= PATIENCE
    ):

        print(
            f"Early stopping triggered after "
            f"{epoch} epochs."
        )

        break


print_header(
    "TRAINING COMPLETE"
)

print(
    f"Best validation epoch: "
    f"{best_epoch}"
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
    f"Best checkpoint:\n"
    f"{best_checkpoint_path}"
)


# ======================================================================
# SAVING TRAINING HISTORY
# ======================================================================

print_header(
    "SAVING TRAINING HISTORY"
)

history_df = pd.DataFrame(
    history
)

history_path = (
    RESULT_DIR
    / "training_history.csv"
)

history_df.to_csv(
    history_path,
    index=False
)

print(
    f"PASS: Training history saved:\n"
    f"{history_path}"
)


# ======================================================================
# BEST MODEL VALIDATION
# ======================================================================

print_header(
    "BEST MODEL VALIDATION"
)

if not best_checkpoint_path.exists():
    fail(
        "Best adaptive-fusion checkpoint was not created."
    )

best_checkpoint = torch.load(
    best_checkpoint_path,
    map_location=DEVICE,
)

model.load_state_dict(
    best_checkpoint["model_state_dict"]
)

model.eval()

best_val_loss, best_val_accuracy = evaluate(
    model,
    validation_loader,
    criterion,
)

print(
    f"Reloaded best model validation loss: "
    f"{best_val_loss:.6f}"
)

print(
    f"Reloaded best model validation accuracy: "
    f"{best_val_accuracy:.6f}"
)

if abs(
    best_val_accuracy
    - best_validation_accuracy
) > 1e-6:

    fail(
        "Reloaded checkpoint validation "
        "accuracy does not match the recorded "
        "best validation accuracy."
    )

print(
    "PASS: Best checkpoint independently "
    "reloaded and verified."
)


# ======================================================================
# TRAINING-ONLY VERIFICATION
# ======================================================================

print_header(
    "TRAINING DATA ISOLATION VERIFICATION"
)

print(
    f"Training samples used for fitting: "
    f"{EXPECTED_TRAIN}"
)

print(
    f"Validation samples used for fitting: 0"
)

print(
    f"Test samples used for fitting: 0"
)

print(
    "PASS: Model parameter fitting was restricted "
    "to the training partition."
)

print(
    "PASS: Validation data was used only "
    "for model selection."
)

print(
    "PASS: Test data was not loaded into "
    "the training or validation DataLoader."
)


# ======================================================================
# TEST ISOLATION
# ======================================================================

print_header(
    "TEST DATA ISOLATION VERIFICATION"
)

print(
    "Adaptive Fusion Training test evaluation: NOT PERFORMED"
)

print(
    f"Test recordings reserved for Adaptive Fusion Evaluation: "
    f"{len(test_indices)}"
)

print(
    "PASS: Test data remains untouched."
)


# ======================================================================
# TRAINING SUMMARY
# ======================================================================

print_header(
    "CREATING TRAINING SUMMARY"
)

summary = {
    "experiment": (
        "Acoustic-Descriptor Adaptive Fusion "
        "Training"
    ),
    "step": 35,
    "total_recordings": EXPECTED_TOTAL,
    "training_recordings": EXPECTED_TRAIN,
    "validation_recordings": EXPECTED_VALIDATION,
    "test_recordings": EXPECTED_TEST,
    "yamnet_dimension": EXPECTED_YAMNET_DIM,
    "ast_dimension": EXPECTED_AST_DIM,
    "acoustic_dimension": EXPECTED_ACOUSTIC_DIM,
    "fusion_dimension": EXPECTED_FUSION_DIM,
    "acoustic_projection_dimension":
        ACOUSTIC_PROJECTION_DIM,
    "gate_hidden_dimension":
        GATE_HIDDEN_DIM,
    "num_classes": NUM_CLASSES,
    "batch_size": BATCH_SIZE,
    "maximum_epochs": EPOCHS,
    "epochs_completed": len(history),
    "learning_rate": LEARNING_RATE,
    "weight_decay": WEIGHT_DECAY,
    "optimizer": "AdamW",
    "loss_function": "CrossEntropyLoss",
    "model_selection_metric":
        "validation_accuracy",
    "best_epoch": best_epoch,
    "best_validation_accuracy":
        float(best_validation_accuracy),
    "best_validation_loss":
        float(best_validation_loss),
    "seed": SEED,
    "device": str(DEVICE),
    "test_evaluation_performed": False,
    "test_used_for_training": False,
    "test_used_for_model_selection": False,
}

summary_df = pd.DataFrame(
    [
        {
            "metric": key,
            "value": value,
        }
        for key, value in summary.items()
    ]
)

summary_path = (
    RESULT_DIR
    / "adaptive_fusion_training_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)

print(
    f"PASS: Training summary saved:\n"
    f"{summary_path}"
)


# ======================================================================
# MODEL CONFIGURATION
# ======================================================================

print_header(
    "SAVING Adaptive Fusion Training CONFIGURATION"
)

config = {
    "step": 35,
    "experiment":
        "Adaptive Fusion Training / "
        "Validation Model Selection",

    "seed": SEED,

    "dataset": {
        "total_recordings": EXPECTED_TOTAL,
        "train": EXPECTED_TRAIN,
        "validation": EXPECTED_VALIDATION,
        "test": EXPECTED_TEST,
        "classes": EXPECTED_CLASSES,
        "num_classes": NUM_CLASSES,
    },

    "input_dimensions": {
        "yamnet": EXPECTED_YAMNET_DIM,
        "ast": EXPECTED_AST_DIM,
        "acoustic": EXPECTED_ACOUSTIC_DIM,
        "fusion": EXPECTED_FUSION_DIM,
    },

    "architecture": {
        "acoustic_projection":
            f"{EXPECTED_ACOUSTIC_DIM}->"
            f"{ACOUSTIC_PROJECTION_DIM}",
        "gate_hidden_dimension":
            GATE_HIDDEN_DIM,
        "yamnet_gate":
            "acoustic-aware sigmoid gate",
        "ast_gate":
            "acoustic-aware sigmoid gate",
        "fusion":
            "weighted YAMNet + weighted AST",
        "classifier":
            "512 -> 256 -> 13",
    },

    "training": {
        "batch_size": BATCH_SIZE,
        "maximum_epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "optimizer": "AdamW",
        "loss": "CrossEntropyLoss",
        "scheduler":
            "ReduceLROnPlateau",
        "early_stopping_patience":
            PATIENCE,
    },

    "model_selection": {
        "metric":
            "validation_accuracy",
        "tie_breaker":
            "validation_loss",
        "test_used": False,
    },

    "leakage_control": {
        "training_samples_for_fitting":
            EXPECTED_TRAIN,
        "validation_samples_for_fitting":
            0,
        "test_samples_for_fitting":
            0,
        "validation_used_for_selection":
            True,
        "test_used_for_selection":
            False,
        "test_evaluation_performed":
            False,
    },

    "artifacts": {
        "best_model":
            str(best_checkpoint_path),
        "last_model":
            str(last_checkpoint_path),
        "training_history":
            str(history_path),
        "training_summary":
            str(summary_path),
    },
}

config_path = (
    CONFIG_DIR
    / "adaptive_fusion_training_config.json"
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
    f"PASS: Adaptive Fusion Training configuration saved:\n"
    f"{config_path}"
)


# ======================================================================
# ARTIFACT HASHING
# ======================================================================

print_header(
    "Adaptive Fusion Training ARTIFACT HASHING"
)

artifact_paths = [
    (
        "best_model",
        best_checkpoint_path,
    ),
    (
        "last_model",
        last_checkpoint_path,
    ),
    (
        "training_history",
        history_path,
    ),
    (
        "training_summary",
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
            f"Expected artifact missing: {path}"
        )

    artifact_hashes.append(
        {
            "artifact": name,
            "path": str(path),
            "sha256": sha256_file(path),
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
    index=False
)

print(
    f"PASS: Adaptive Fusion Training artifact hashes saved:\n"
    f"{artifact_hash_path}"
)


# ======================================================================
# FINAL ALIGNMENT VERIFICATION
# ======================================================================

print_header(
    "FINAL Adaptive Fusion Training ALIGNMENT VERIFICATION"
)

if len(recording_ids) != EXPECTED_TOTAL:
    fail(
        "Final recording count mismatch."
    )

if (
    len(train_indices)
    + len(validation_indices)
    + len(test_indices)
    != EXPECTED_TOTAL
):
    fail(
        "Final split counts do not sum to "
        "1495."
    )

if (
    EXPECTED_YAMNET_DIM
    + EXPECTED_AST_DIM
    != EXPECTED_FUSION_DIM
):
    fail(
        "Fusion dimensionality calculation "
        "is incorrect."
    )

print(
    "PASS: Recording identity preserved."
)

print(
    "PASS: Class configuration preserved."
)

print(
    "PASS: Fixed train/validation/test split preserved."
)

print(
    "PASS: YAMNet 1024-D input preserved."
)

print(
    "PASS: AST 768-D input preserved."
)

print(
    "PASS: Acoustic 52-D input preserved."
)

print(
    "PASS: Fusion representation dimension "
    "verified as 1792."
)

print(
    "PASS: Training-only parameter fitting verified."
)

print(
    "PASS: Validation-only model selection verified."
)

print(
    "PASS: Test partition remained untouched."
)


# ======================================================================
# FINAL OUTPUT VERIFICATION
# ======================================================================

print_header(
    "FINAL OUTPUT VERIFICATION"
)

final_outputs = [
    best_checkpoint_path,
    last_checkpoint_path,
    history_path,
    summary_path,
    source_hash_path,
    artifact_hash_path,
    config_path,
]

for path in final_outputs:

    if not path.exists():
        fail(
            f"Output file does not exist: {path}"
        )

    print(
        f"PASS: Output file exists: "
        f"{path.name}"
    )

print(
    "PASS: All Adaptive Fusion Training output files verified."
)


# ======================================================================
# FINAL RESULT
# ======================================================================

print_header(
    "Adaptive Fusion Training FINAL RESULT"
)

print(
    f"PASS: Exactly {EXPECTED_TOTAL} recordings prepared."
)

print(
    f"PASS: Fixed split preserved: "
    f"{EXPECTED_TRAIN} train / "
    f"{EXPECTED_VALIDATION} validation / "
    f"{EXPECTED_TEST} test."
)

print(
    f"PASS: Exactly {NUM_CLASSES} classes preserved."
)

print(
    f"PASS: YAMNet embedding dimension: "
    f"{EXPECTED_YAMNET_DIM}."
)

print(
    f"PASS: AST embedding dimension: "
    f"{EXPECTED_AST_DIM}."
)

print(
    f"PASS: Acoustic descriptor dimension: "
    f"{EXPECTED_ACOUSTIC_DIM}."
)

print(
    f"PASS: Fusion representation dimension: "
    f"{EXPECTED_FUSION_DIM}."
)

print(
    "PASS: Acoustic-aware adaptive gates trained."
)

print(
    "PASS: Training parameters fitted only "
    "using the training partition."
)

print(
    "PASS: Validation partition used only "
    "for model selection."
)

print(
    "PASS: Best validation checkpoint saved."
)

print(
    f"PASS: Best validation epoch: "
    f"{best_epoch}."
)

print(
    f"PASS: Best validation accuracy: "
    f"{best_validation_accuracy:.6f}."
)

print(
    "PASS: Test data was not used for training."
)

print(
    "PASS: Test data was not used for model selection."
)

print(
    "PASS: Test evaluation was not performed."
)

print(
    "PASS: Dataset split was not modified."
)

print()
print(
    "Best adaptive-fusion model:"
)

print(best_checkpoint_path)

print()
print(
    "Training history:"
)

print(history_path)

print()
print(
    "Training summary:"
)

print(summary_path)

print()
print(
    "Adaptive Fusion Training configuration:"
)

print(config_path)

print()
print(
    "Adaptive Fusion Training output directory:"
)

print(ADAPTIVE_FUSION_TRAINING_DIR)

print()
print("=" * 70)
print("Adaptive Fusion Training COMPLETE")
print("=" * 70)