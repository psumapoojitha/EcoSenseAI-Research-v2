# ================================================================
# EcoSense-AI v2 - Adaptive Fusion Evaluation
# ADAPTIVE FUSION EVALUATION
#
# Evaluates the frozen best acoustic-aware adaptive fusion model
# selected in Adaptive Fusion Training.
#
# NO TRAINING
# NO SCALER FITTING
# NO FEATURE SELECTION
# NO MODEL SELECTION
# TEST USED ONLY FOR FINAL EVALUATION
# ================================================================

import os
import json
import hashlib
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)


# ================================================================
# CONFIGURATION
# ================================================================

SEED = 42

PROJECT_ROOT = Path(
    __import__("os").environ.get("ECOSENSE_ROOT", ".")
)

ANALYSIS_DIR = PROJECT_ROOT / "datasets" / "analysis"

YAMNET_EMBEDDINGS_DIR = ANALYSIS_DIR / "yamnet_embeddings"
AST_BASELINE_DIR = ANALYSIS_DIR / "ast_baseline"
STATIC_FUSION_DIR = ANALYSIS_DIR / "static_fusion"
ACOUSTIC_FEATURE_SCALING_DIR = ANALYSIS_DIR / "acoustic_feature_scaling"
ACOUSTIC_ADAPTIVE_FUSION_DIR = ANALYSIS_DIR / "acoustic_adaptive_fusion"
ADAPTIVE_FUSION_TRAINING_DIR = ANALYSIS_DIR / "adaptive_fusion_training"
ADAPTIVE_FUSION_EVALUATION_DIR = ANALYSIS_DIR / "adaptive_fusion_evaluation"

ADAPTIVE_FUSION_EVALUATION_RESULTS = ADAPTIVE_FUSION_EVALUATION_DIR / "results"
ADAPTIVE_FUSION_EVALUATION_CONFIG = ADAPTIVE_FUSION_EVALUATION_DIR / "config"

ADAPTIVE_FUSION_EVALUATION_RESULTS.mkdir(parents=True, exist_ok=True)
ADAPTIVE_FUSION_EVALUATION_CONFIG.mkdir(parents=True, exist_ok=True)


# ================================================================
# FIXED DATASET CONFIGURATION
# ================================================================

EXPECTED_RECORDINGS = 1495
EXPECTED_TRAIN = 988
EXPECTED_VALIDATION = 247
EXPECTED_TEST = 260

YAMNET_DIM = 1024
AST_DIM = 768
ACOUSTIC_DIM = 52
FUSION_DIM = 1792
NUM_CLASSES = 13

CLASSES = [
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
    cls_name: idx for idx, cls_name in enumerate(CLASSES)
}


# ================================================================
# REPRODUCIBILITY
# ================================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ================================================================
# UTILITY FUNCTIONS
# ================================================================

def banner(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def fail(message):
    raise RuntimeError(message)


def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)

            if not chunk:
                break

            h.update(chunk)

    return h.hexdigest()


def locate_file(directory, filename):
    matches = list(directory.rglob(filename))

    if not matches:
        return None

    return matches[0]


def locate_manifest(directory, candidates):
    for candidate in candidates:
        path = locate_file(directory, candidate)

        if path is not None:
            return path

    return None


# ================================================================
# Adaptive Fusion Training MODEL ARCHITECTURE
#
# IMPORTANT:
# This architecture MUST exactly match the architecture used
# during Adaptive Fusion Training training.
#
# Adaptive Fusion Training checkpoint proves:
#
# classifier.3.weight = [256, 512]
# classifier.6.weight = [13, 256]
#
# Therefore:
#
# 1792 -> 512 -> 256 -> 13
# ================================================================

class AcousticAdaptiveFusion(nn.Module):

    def __init__(
        self,
        yamnet_dim=1024,
        ast_dim=768,
        acoustic_dim=52,
        acoustic_projection_dim=128,
        gate_hidden_dim=128,
        num_classes=13,
    ):

        super().__init__()

        self.yamnet_dim = yamnet_dim
        self.ast_dim = ast_dim
        self.acoustic_dim = acoustic_dim
        self.acoustic_projection_dim = acoustic_projection_dim
        self.gate_hidden_dim = gate_hidden_dim

        # --------------------------------------------------------
        # Acoustic descriptor projection
        # --------------------------------------------------------

        self.acoustic_projection = nn.Sequential(
            nn.Linear(
                acoustic_dim,
                acoustic_projection_dim
            ),
            nn.ReLU()
        )

        # --------------------------------------------------------
        # Acoustic-aware YAMNet gate
        # --------------------------------------------------------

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
            nn.Sigmoid()
        )

        # --------------------------------------------------------
        # Acoustic-aware AST gate
        # --------------------------------------------------------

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
            nn.Sigmoid()
        )

        # --------------------------------------------------------
        # IMPORTANT:
        # This classifier exactly matches Adaptive Fusion Training.
        #
        # 1792 -> 512 -> 256 -> 13
        # --------------------------------------------------------

        self.classifier = nn.Sequential(
            nn.Linear(
                yamnet_dim + ast_dim,
                512
            ),
            nn.ReLU(),
            nn.Dropout(0.30),

            nn.Linear(
                512,
                256
            ),
            nn.ReLU(),
            nn.Dropout(0.30),

            nn.Linear(
                256,
                num_classes
            )
        )

    def forward(
        self,
        yamnet,
        ast,
        acoustic
    ):

        acoustic_projected = self.acoustic_projection(
            acoustic
        )

        yamnet_gate = self.yamnet_gate(
            acoustic_projected
        )

        ast_gate = self.ast_gate(
            acoustic_projected
        )

        weighted_yamnet = yamnet * yamnet_gate
        weighted_ast = ast * ast_gate

        fused = torch.cat(
            [
                weighted_yamnet,
                weighted_ast
            ],
            dim=1
        )

        logits = self.classifier(fused)

        return logits


# ================================================================
# MAIN
# ================================================================

def main():

    banner("EcoSense-AI v2 - Adaptive Fusion Evaluation")

    print("ADAPTIVE FUSION EVALUATION")
    print()
    print(
        "Adaptive Fusion Evaluation evaluates the frozen best acoustic-aware "
        "adaptive fusion model selected in Adaptive Fusion Training."
    )
    print()
    print("No training.")
    print("No scaler fitting.")
    print("No feature selection.")
    print("No validation model selection.")
    print("Test partition is used only for final evaluation.")

    # ============================================================
    # DIRECTORY VERIFICATION
    # ============================================================

    banner("DIRECTORY VERIFICATION")

    required_dirs = [
        YAMNET_EMBEDDINGS_DIR,
        AST_BASELINE_DIR,
        STATIC_FUSION_DIR,
        ACOUSTIC_FEATURE_SCALING_DIR,
        ACOUSTIC_ADAPTIVE_FUSION_DIR,
        ADAPTIVE_FUSION_TRAINING_DIR,
        ADAPTIVE_FUSION_EVALUATION_DIR,
    ]

    for directory in required_dirs:

        if not directory.exists():
            fail(
                f"Required directory does not exist: {directory}"
            )

        print(f"PASS: {directory.name} directory exists.")

    print("PASS: Adaptive Fusion Evaluation output directories are ready.")

    # ============================================================
    # DEPENDENCY VERIFICATION
    # ============================================================

    banner("DEPENDENCY VERIFICATION")

    print(
        f"Python version: "
        f"{__import__('sys').version.split()[0]}"
    )

    print(f"NumPy version: {np.__version__}")
    print(f"pandas version: {pd.__version__}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"Evaluation device: {DEVICE}")

    print("PASS: Required Adaptive Fusion Evaluation dependencies are available.")

    # ============================================================
    # SOURCE ARTIFACT DISCOVERY
    # ============================================================

    banner("SOURCE ARTIFACT DISCOVERY")

    yamnet_manifest = locate_manifest(
        YAMNET_EMBEDDINGS_DIR,
        [
            "yamnet_embedding_manifest.csv",
            "yamnet_embedding_manifest.csv",
        ]
    )

    ast_manifest = locate_manifest(
        AST_BASELINE_DIR,
        [
            "ast_feature_manifest.csv",
        ]
    )

    adaptive_manifest = locate_manifest(
        ACOUSTIC_ADAPTIVE_FUSION_DIR,
        [
            "acoustic_adaptive_fusion_manifest.csv",
        ]
    )

    acoustic_matrix_path = locate_file(
        ACOUSTIC_FEATURE_SCALING_DIR,
        "scaled_acoustic_feature_matrix.npy"
    )

    best_model_path = locate_file(
        ADAPTIVE_FUSION_TRAINING_DIR,
        "best_adaptive_fusion_model.pt"
    )

    training_summary_path = locate_file(
        ADAPTIVE_FUSION_TRAINING_DIR,
        "adaptive_fusion_training_summary.csv"
    )

    training_history_path = locate_file(
        ADAPTIVE_FUSION_TRAINING_DIR,
        "training_history.csv"
    )

    paths = {
        "yamnet_manifest": yamnet_manifest,
        "ast_manifest": ast_manifest,
        "adaptive_manifest": adaptive_manifest,
        "acoustic_matrix": acoustic_matrix_path,
        "best_model": best_model_path,
        "training_summary": training_summary_path,
        "training_history": training_history_path,
    }

    for name, path in paths.items():

        if path is None:
            fail(
                f"Required source artifact not found: {name}"
            )

        print(f"PASS: {name} located:")
        print(path)

    # ============================================================
    # SOURCE ARTIFACT HASHING
    # ============================================================

    banner("SOURCE ARTIFACT HASHING")

    source_hashes = []

    for name, path in paths.items():

        print(f"Hashing: {name}")

        source_hashes.append(
            {
                "artifact": name,
                "path": str(path),
                "sha256": sha256_file(path),
            }
        )

    source_hash_df = pd.DataFrame(source_hashes)

    source_hash_path = (
        ADAPTIVE_FUSION_EVALUATION_RESULTS /
        "source_artifact_hashes.csv"
    )

    source_hash_df.to_csv(
        source_hash_path,
        index=False
    )

    print(
        f"PASS: Source artifact hashes saved:\n"
        f"{source_hash_path}"
    )

    # ============================================================
    # LOAD MANIFESTS
    # ============================================================

    banner("LOADING SOURCE MANIFESTS")

    yamnet_df = pd.read_csv(yamnet_manifest)
    ast_df = pd.read_csv(ast_manifest)
    adaptive_df = pd.read_csv(adaptive_manifest)

    acoustic_matrix = np.load(
        acoustic_matrix_path
    )

    print(
        f"YAMNet manifest rows: {len(yamnet_df)}"
    )

    print(
        f"AST manifest rows: {len(ast_df)}"
    )

    print(
        f"Adaptive fusion manifest rows: "
        f"{len(adaptive_df)}"
    )

    print(
        f"Acoustic matrix shape: "
        f"{acoustic_matrix.shape}"
    )

    if len(yamnet_df) != EXPECTED_RECORDINGS:
        fail("YAMNet manifest does not contain 1495 recordings.")

    if len(ast_df) != EXPECTED_RECORDINGS:
        fail("AST manifest does not contain 1495 recordings.")

    if len(adaptive_df) != EXPECTED_RECORDINGS:
        fail(
            "Adaptive-fusion manifest does not contain "
            "1495 recordings."
        )

    print(
        "PASS: All manifests contain exactly "
        "1495 recordings."
    )

    # ============================================================
    # MANIFEST COLUMN VERIFICATION
    # ============================================================

    banner("IDENTIFYING MANIFEST COLUMNS")

    required_yamnet = [
        "recording_id",
        "unified_class",
        "split",
        "embedding_path",
    ]

    required_ast = [
        "recording_id",
        "unified_class",
        "split",
        "ast_embedding_path",
    ]

    required_adaptive = [
        "recording_id",
        "unified_class",
        "split",
    ]

    for column in required_yamnet:

        if column not in yamnet_df.columns:
            fail(
                f"Missing YAMNet column: {column}"
            )

    for column in required_ast:

        if column not in ast_df.columns:
            fail(
                f"Missing AST column: {column}"
            )

    for column in required_adaptive:

        if column not in adaptive_df.columns:
            fail(
                f"Missing adaptive-fusion column: {column}"
            )

    print(
        "YAMNet recording ID column: recording_id"
    )

    print(
        "YAMNet class column: unified_class"
    )

    print(
        "YAMNet split column: split"
    )

    print(
        "YAMNet embedding path column: embedding_path"
    )

    print(
        "AST recording ID column: recording_id"
    )

    print(
        "AST class column: unified_class"
    )

    print(
        "AST split column: split"
    )

    print(
        "AST embedding path column: ast_embedding_path"
    )

    print(
        "Adaptive recording ID column: recording_id"
    )

    print(
        "Adaptive class column: unified_class"
    )

    print(
        "Adaptive split column: split"
    )

    print(
        "PASS: Required manifest columns identified."
    )

    # ============================================================
    # RECORDING IDENTITY VERIFICATION
    # ============================================================

    banner("RECORDING IDENTITY VERIFICATION")

    for name, df in [
        ("YAMNet", yamnet_df),
        ("AST", ast_df),
        ("Adaptive", adaptive_df),
    ]:

        if not df["recording_id"].is_unique:
            fail(
                f"{name} recording IDs are not unique."
            )

    yamnet_ids = set(yamnet_df["recording_id"])
    ast_ids = set(ast_df["recording_id"])
    adaptive_ids = set(adaptive_df["recording_id"])

    if yamnet_ids != ast_ids:
        fail(
            "YAMNet and AST recording identities "
            "are not exactly aligned."
        )

    if yamnet_ids != adaptive_ids:
        fail(
            "YAMNet and adaptive-fusion recording "
            "identities are not exactly aligned."
        )

    print(
        "PASS: Recording identities are unique "
        "and exactly aligned."
    )

    # ============================================================
    # COMMON RECORDING ORDER
    # ============================================================

    banner("BUILDING COMMON RECORDING ORDER")

    common_ids = yamnet_df["recording_id"].tolist()

    ast_lookup = ast_df.set_index(
        "recording_id"
    )

    adaptive_lookup = adaptive_df.set_index(
        "recording_id"
    )

    print(
        "PASS: Common recording order established."
    )

    # ============================================================
    # CLASS CONFIGURATION
    # ============================================================

    banner("CLASS CONFIGURATION VERIFICATION")

    for name, df in [
        ("YAMNet", yamnet_df),
        ("AST", ast_df),
        ("Adaptive", adaptive_df),
    ]:

        classes = sorted(
            df["unified_class"].unique().tolist()
        )

        if classes != sorted(CLASSES):
            fail(
                f"{name} class configuration does not "
                f"match expected 13 classes."
            )

    print(f"Classes: {CLASSES}")
    print(
        "PASS: Exactly 13 expected classes verified."
    )

    # ============================================================
    # CLASS ALIGNMENT
    # ============================================================

    banner("CLASS ALIGNMENT")

    for recording_id in common_ids:

        y_class = yamnet_df.loc[
            yamnet_df["recording_id"] == recording_id,
            "unified_class"
        ].iloc[0]

        a_class = ast_lookup.loc[
            recording_id,
            "unified_class"
        ]

        f_class = adaptive_lookup.loc[
            recording_id,
            "unified_class"
        ]

        if not (
            y_class == a_class == f_class
        ):
            fail(
                f"Class alignment failure for "
                f"{recording_id}"
            )

    print(
        "PASS: YAMNet, AST and adaptive-fusion "
        "class labels are aligned."
    )

    # ============================================================
    # SPLIT VERIFICATION
    # ============================================================

    banner("FIXED SPLIT VERIFICATION")

    expected_splits = {
        "train": EXPECTED_TRAIN,
        "validation": EXPECTED_VALIDATION,
        "test": EXPECTED_TEST,
    }

    for name, df in [
        ("YAMNet", yamnet_df),
        ("AST", ast_df),
        ("Adaptive fusion", adaptive_df),
    ]:

        counts = df["split"].value_counts().to_dict()

        print(f"{name} split counts: {counts}")

        for split_name, expected in expected_splits.items():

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
                    f"{name} {split_name} split "
                    f"count mismatch."
                )

    print(
        "PASS: Fixed 988 / 247 / 260 split "
        "verified for all source manifests."
    )

    # ============================================================
    # SPLIT ALIGNMENT
    # ============================================================

    banner("SPLIT ALIGNMENT")

    for recording_id in common_ids:

        y_split = yamnet_df.loc[
            yamnet_df["recording_id"] == recording_id,
            "split"
        ].iloc[0]

        a_split = ast_lookup.loc[
            recording_id,
            "split"
        ]

        f_split = adaptive_lookup.loc[
            recording_id,
            "split"
        ]

        if not (
            y_split == a_split == f_split
        ):
            fail(
                f"Split alignment failure for "
                f"{recording_id}"
            )

    print(
        "PASS: All source splits are exactly aligned."
    )

    # ============================================================
    # ACOUSTIC MATRIX VERIFICATION
    # ============================================================

    banner("ACOUSTIC FEATURE MATRIX VERIFICATION")

    if acoustic_matrix.shape != (
        EXPECTED_RECORDINGS,
        ACOUSTIC_DIM
    ):
        fail(
            "Acoustic matrix has incorrect shape."
        )

    if not np.isfinite(
        acoustic_matrix
    ).all():
        fail(
            "Acoustic matrix contains non-finite values."
        )

    print(
        "PASS: Acoustic matrix verified as "
        "(1495, 52)."
    )

    print(
        "PASS: All acoustic feature values are finite."
    )

    # ============================================================
    # RESOLVE EMBEDDING PATHS
    # ============================================================

    banner("RESOLVING EMBEDDING PATHS")

    def resolve_embedding_path(
        manifest_path,
        embedding_path
    ):

        p = Path(str(embedding_path))

        if p.is_absolute() and p.exists():
            return p

        candidates = [
            manifest_path.parent / p,
            YAMNET_EMBEDDINGS_DIR / p,
            AST_BASELINE_DIR / p,
            PROJECT_ROOT / p,
        ]

        for candidate in candidates:

            if candidate.exists():
                return candidate.resolve()

        # Search by filename as a final safe fallback.
        matches = list(
            manifest_path.parent.rglob(
                p.name
            )
        )

        if matches:
            return matches[0].resolve()

        return None

    yamnet_paths = []
    ast_paths = []

    yamnet_lookup = yamnet_df.set_index(
        "recording_id"
    )

    for recording_id in common_ids:

        yamnet_path = resolve_embedding_path(
            yamnet_manifest,
            yamnet_lookup.loc[
                recording_id,
                "embedding_path"
            ]
        )

        ast_path = resolve_embedding_path(
            ast_manifest,
            ast_lookup.loc[
                recording_id,
                "ast_embedding_path"
            ]
        )

        if yamnet_path is None:
            fail(
                f"Unable to resolve YAMNet embedding "
                f"for {recording_id}"
            )

        if ast_path is None:
            fail(
                f"Unable to resolve AST embedding "
                f"for {recording_id}"
            )

        yamnet_paths.append(yamnet_path)
        ast_paths.append(ast_path)

    print(
        "PASS: All 1495 YAMNet embeddings resolved."
    )

    print(
        "PASS: All 1495 AST embeddings resolved."
    )

    # ============================================================
    # LOAD YAMNET
    # ============================================================

    banner("LOADING YAMNET EMBEDDINGS")

    yamnet_features = np.zeros(
        (
            EXPECTED_RECORDINGS,
            YAMNET_DIM
        ),
        dtype=np.float32
    )

    for i, path in enumerate(yamnet_paths):

        arr = np.asarray(
            np.load(path),
            dtype=np.float32
        ).reshape(-1)

        if arr.shape[0] != YAMNET_DIM:
            fail(
                f"YAMNet embedding dimension mismatch "
                f"at {path}: {arr.shape}"
            )

        if not np.isfinite(arr).all():
            fail(
                f"Non-finite YAMNet embedding: {path}"
            )

        yamnet_features[i] = arr

        if (
            (i + 1) % 250 == 0
            or i + 1 == EXPECTED_RECORDINGS
        ):
            print(
                f"Loaded YAMNet embeddings: "
                f"{i + 1}/{EXPECTED_RECORDINGS}"
            )

    print(
        "PASS: YAMNet feature matrix created: "
        f"{yamnet_features.shape}"
    )

    # ============================================================
    # LOAD AST
    # ============================================================

    banner("LOADING AST EMBEDDINGS")

    ast_features = np.zeros(
        (
            EXPECTED_RECORDINGS,
            AST_DIM
        ),
        dtype=np.float32
    )

    for i, path in enumerate(ast_paths):

        arr = np.asarray(
            np.load(path),
            dtype=np.float32
        ).reshape(-1)

        if arr.shape[0] != AST_DIM:
            fail(
                f"AST embedding dimension mismatch "
                f"at {path}: {arr.shape}"
            )

        if not np.isfinite(arr).all():
            fail(
                f"Non-finite AST embedding: {path}"
            )

        ast_features[i] = arr

        if (
            (i + 1) % 250 == 0
            or i + 1 == EXPECTED_RECORDINGS
        ):
            print(
                f"Loaded AST embeddings: "
                f"{i + 1}/{EXPECTED_RECORDINGS}"
            )

    print(
        "PASS: AST feature matrix created: "
        f"{ast_features.shape}"
    )

    # ============================================================
    # FINAL INPUT VERIFICATION
    # ============================================================

    banner("FINAL INPUT MATRIX VERIFICATION")

    print(f"YAMNet: {yamnet_features.shape}")
    print(f"AST: {ast_features.shape}")
    print(f"Acoustic: {acoustic_matrix.shape}")
    print(
        f"Expected fusion representation: "
        f"{FUSION_DIM}"
    )

    if (
        YAMNET_DIM + AST_DIM
        != FUSION_DIM
    ):
        fail(
            "Fusion dimension configuration error."
        )

    print(
        "PASS: All model input dimensions verified."
    )

    # ============================================================
    # CREATE TEST INDICES
    # ============================================================

    banner("CREATING FIXED TEST INDICES")

    test_indices = np.array(
        [
            i
            for i, recording_id
            in enumerate(common_ids)
            if yamnet_lookup.loc[
                recording_id,
                "split"
            ] == "test"
        ],
        dtype=np.int64
    )

    if len(test_indices) != EXPECTED_TEST:
        fail(
            "Expected exactly 260 test recordings."
        )

    print(
        f"Test indices: {len(test_indices)}"
    )

    print(
        "PASS: Exactly 260 untouched test "
        "recordings selected."
    )

    # ============================================================
    # PREPARE TEST INPUTS
    # ============================================================

    banner("PREPARING TEST INPUTS")

    test_yamnet = yamnet_features[
        test_indices
    ]

    test_ast = ast_features[
        test_indices
    ]

    test_acoustic = acoustic_matrix[
        test_indices
    ]

    test_classes = [
        yamnet_lookup.loc[
            common_ids[i],
            "unified_class"
        ]
        for i in test_indices
    ]

    test_labels = np.array(
        [
            CLASS_TO_INDEX[c]
            for c in test_classes
        ],
        dtype=np.int64
    )

    print(
        f"Test YAMNet matrix: "
        f"{test_yamnet.shape}"
    )

    print(
        f"Test AST matrix: "
        f"{test_ast.shape}"
    )

    print(
        f"Test acoustic matrix: "
        f"{test_acoustic.shape}"
    )

    print(
        f"Test labels: "
        f"{test_labels.shape}"
    )

    print(
        "PASS: Test inputs prepared."
    )

    # ============================================================
    # LOAD FROZEN BEST MODEL
    # ============================================================

    banner("LOADING FROZEN BEST ADAPTIVE FUSION MODEL")

    print(
        "IMPORTANT: Adaptive Fusion Evaluation does NOT train or modify "
        "the model."
    )

    print(
        "Reconstructing the exact Adaptive Fusion Training architecture:"
    )

    print(
        "  YAMNet: 1024"
    )

    print(
        "  AST: 768"
    )

    print(
        "  Acoustic: 52"
    )

    print(
        "  Fusion: 1792"
    )

    print(
        "  Classifier: 1792 -> 512 -> 256 -> 13"
    )

    model = AcousticAdaptiveFusion(
        yamnet_dim=YAMNET_DIM,
        ast_dim=AST_DIM,
        acoustic_dim=ACOUSTIC_DIM,
        acoustic_projection_dim=128,
        gate_hidden_dim=128,
        num_classes=NUM_CLASSES,
    ).to(DEVICE)

    # ------------------------------------------------------------
    # Load checkpoint
    # ------------------------------------------------------------

    checkpoint = torch.load(
        best_model_path,
        map_location=DEVICE
    )

    if isinstance(checkpoint, dict):

        if "model_state_dict" in checkpoint:
            state_dict = checkpoint[
                "model_state_dict"
            ]

        elif "state_dict" in checkpoint:
            state_dict = checkpoint[
                "state_dict"
            ]

        else:
            # The Adaptive Fusion Training output may itself be the state dict.
            state_dict = checkpoint

    else:
        fail(
            "Unsupported Adaptive Fusion Training checkpoint format."
        )

    # ------------------------------------------------------------
    # Verify architecture against checkpoint BEFORE loading.
    # ------------------------------------------------------------

    expected_shapes = {
        "classifier.0.weight":
            (512, 1792),

        "classifier.0.bias":
            (512,),

        "classifier.3.weight":
            (256, 512),

        "classifier.3.bias":
            (256,),

        "classifier.6.weight":
            (13, 256),

        "classifier.6.bias":
            (13,),
    }

    for key, expected_shape in expected_shapes.items():

        if key not in state_dict:
            fail(
                f"Adaptive Fusion Training checkpoint is missing "
                f"required parameter: {key}"
            )

        actual_shape = tuple(
            state_dict[key].shape
        )

        if actual_shape != expected_shape:
            fail(
                f"Checkpoint architecture mismatch "
                f"for {key}: "
                f"expected {expected_shape}, "
                f"found {actual_shape}"
            )

    print(
        "PASS: Adaptive Fusion Training checkpoint classifier "
        "architecture verified."
    )

    print(
        "PASS: Classifier dimensions: "
        "1792 -> 512 -> 256 -> 13."
    )

    # ------------------------------------------------------------
    # Load exact Adaptive Fusion Training parameters
    # ------------------------------------------------------------

    model.load_state_dict(
        state_dict,
        strict=True
    )

    model.eval()

    print(
        "PASS: Frozen best adaptive-fusion model "
        "loaded successfully."
    )

    # ============================================================
    # PARAMETER COUNT VERIFICATION
    # ============================================================

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(
        f"Total parameters: {total_parameters}"
    )

    print(
        f"Trainable parameters: "
        f"{trainable_parameters}"
    )

    # ============================================================
    # FREEZE MODEL
    # ============================================================

    for parameter in model.parameters():
        parameter.requires_grad = False

    print(
        "PASS: All model parameters frozen for "
        "final evaluation."
    )

    # ============================================================
    # TEST EVALUATION
    # ============================================================

    banner("FINAL TEST EVALUATION")

    y_true = []
    y_pred = []
    test_probabilities = []

    test_batch_size = 32

    with torch.no_grad():

        for start in range(
            0,
            len(test_indices),
            test_batch_size
        ):

            end = min(
                start + test_batch_size,
                len(test_indices)
            )

            batch_yamnet = torch.from_numpy(
                test_yamnet[start:end]
            ).to(DEVICE)

            batch_ast = torch.from_numpy(
                test_ast[start:end]
            ).to(DEVICE)

            batch_acoustic = torch.from_numpy(
                test_acoustic[start:end]
            ).to(DEVICE)

            logits = model(
                batch_yamnet,
                batch_ast,
                batch_acoustic
            )

            probabilities = torch.softmax(
                logits,
                dim=1
            )

            predictions = torch.argmax(
                probabilities,
                dim=1
            )

            y_true.extend(
                test_labels[start:end].tolist()
            )

            y_pred.extend(
                predictions.cpu().numpy().tolist()
            )

            test_probabilities.append(
                probabilities.cpu().numpy()
            )

    y_true = np.asarray(
        y_true,
        dtype=np.int64
    )

    y_pred = np.asarray(
        y_pred,
        dtype=np.int64
    )

    probabilities = np.concatenate(
        test_probabilities,
        axis=0
    )

    if len(y_true) != EXPECTED_TEST:
        fail(
            "Final test evaluation did not process "
            "exactly 260 recordings."
        )

    print(
        "PASS: Exactly 260 test recordings evaluated."
    )

    # ============================================================
    # OVERALL METRICS
    # ============================================================

    banner("OVERALL TEST PERFORMANCE")

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision_macro, recall_macro, f1_macro, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )
    )

    precision_weighted, recall_weighted, f1_weighted, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0
        )
    )

    print(
        f"Test Accuracy: "
        f"{accuracy:.6f}"
    )

    print(
        f"Test Accuracy (%): "
        f"{accuracy * 100:.2f}%"
    )

    print(
        f"Macro Precision: "
        f"{precision_macro:.6f}"
    )

    print(
        f"Macro Recall: "
        f"{recall_macro:.6f}"
    )

    print(
        f"Macro F1: "
        f"{f1_macro:.6f}"
    )

    print(
        f"Weighted Precision: "
        f"{precision_weighted:.6f}"
    )

    print(
        f"Weighted Recall: "
        f"{recall_weighted:.6f}"
    )

    print(
        f"Weighted F1: "
        f"{f1_weighted:.6f}"
    )

    # ============================================================
    # CLASS-WISE PERFORMANCE
    # ============================================================

    banner("CLASS-WISE TEST PERFORMANCE")

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        target_names=CLASSES,
        output_dict=True,
        zero_division=0
    )

    class_rows = []

    for class_name in CLASSES:

        metrics = report[class_name]

        class_rows.append(
            {
                "class": class_name,
                "n_test_samples": int(
                    np.sum(
                        y_true
                        == CLASS_TO_INDEX[class_name]
                    )
                ),
                "precision": metrics[
                    "precision"
                ],
                "recall": metrics[
                    "recall"
                ],
                "f1_score": metrics[
                    "f1-score"
                ],
                "support": metrics[
                    "support"
                ],
            }
        )

        print(
            f"{class_name:18s} | "
            f"Precision: {metrics['precision']:.6f} | "
            f"Recall: {metrics['recall']:.6f} | "
            f"F1: {metrics['f1-score']:.6f}"
        )

    class_df = pd.DataFrame(
        class_rows
    )

    class_path = (
        ADAPTIVE_FUSION_EVALUATION_RESULTS /
        "adaptive_fusion_class_performance.csv"
    )

    class_df.to_csv(
        class_path,
        index=False
    )

    print(
        f"PASS: Class-wise performance saved:\n"
        f"{class_path}"
    )

    # ============================================================
    # CONFUSION MATRIX
    # ============================================================

    banner("CONFUSION MATRIX")

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES))
    )

    cm_df = pd.DataFrame(
        cm,
        index=CLASSES,
        columns=CLASSES
    )

    cm_path = (
        ADAPTIVE_FUSION_EVALUATION_RESULTS /
        "adaptive_fusion_confusion_matrix.csv"
    )

    cm_df.to_csv(
        cm_path
    )

    print(cm_df)

    print(
        f"PASS: Confusion matrix saved:\n"
        f"{cm_path}"
    )

    # ============================================================
    # PREDICTIONS
    # ============================================================

    banner("SAVING TEST PREDICTIONS")

    prediction_rows = []

    for i, original_index in enumerate(
        test_indices
    ):

        recording_id = common_ids[
            original_index
        ]

        true_class = CLASSES[
            y_true[i]
        ]

        predicted_class = CLASSES[
            y_pred[i]
        ]

        confidence = float(
            probabilities[i].max()
        )

        prediction_rows.append(
            {
                "recording_id": recording_id,
                "true_class": true_class,
                "predicted_class": predicted_class,
                "correct": bool(
                    y_true[i] == y_pred[i]
                ),
                "prediction_confidence": confidence,
            }
        )

    predictions_df = pd.DataFrame(
        prediction_rows
    )

    predictions_path = (
        ADAPTIVE_FUSION_EVALUATION_RESULTS /
        "adaptive_fusion_test_predictions.csv"
    )

    predictions_df.to_csv(
        predictions_path,
        index=False
    )

    print(
        f"PASS: Test predictions saved:\n"
        f"{predictions_path}"
    )

    # ============================================================
    # TEST SPLIT INTEGRITY
    # ============================================================

    banner("TEST SPLIT INTEGRITY VERIFICATION")

    if len(test_indices) != 260:
        fail(
            "Test split size changed."
        )

    if set(
        yamnet_df.iloc[
            test_indices
        ]["split"]
    ) != {"test"}:
        fail(
            "Non-test recording entered evaluation."
        )

    print(
        "PASS: Exactly 260 test recordings evaluated."
    )

    print(
        "PASS: No training recordings evaluated."
    )

    print(
        "PASS: No validation recordings evaluated."
    )

    print(
        "PASS: Test partition remained isolated "
        "until final evaluation."
    )

    # ============================================================
    # NO TRAINING VERIFICATION
    # ============================================================

    banner("TRAINING / FITTING VERIFICATION")

    print(
        "Model was loaded from Adaptive Fusion Training best checkpoint."
    )

    print(
        "No optimizer created."
    )

    print(
        "No loss function used for parameter updates."
    )

    print(
        "No backward pass performed."
    )

    print(
        "No parameter update performed."
    )

    print(
        "No scaler fitting performed."
    )

    print(
        "No feature selection performed."
    )

    print(
        "No validation model selection performed."
    )

    print(
        "PASS: Adaptive Fusion Evaluation is evaluation-only."
    )

    # ============================================================
    # EVALUATION SUMMARY
    # ============================================================

    banner("CREATING Adaptive Fusion Evaluation EVALUATION SUMMARY")

    summary = {
        "experiment": "Adaptive Fusion Evaluation",
        "step": 36,
        "recordings": EXPECTED_RECORDINGS,
        "train_samples": EXPECTED_TRAIN,
        "validation_samples": EXPECTED_VALIDATION,
        "test_samples": EXPECTED_TEST,
        "num_classes": NUM_CLASSES,
        "yamnet_dimension": YAMNET_DIM,
        "ast_dimension": AST_DIM,
        "acoustic_dimension": ACOUSTIC_DIM,
        "fusion_dimension": FUSION_DIM,
        "classifier_architecture":
            "1792 -> 512 -> 256 -> 13",
        "checkpoint":
            str(best_model_path),
        "test_accuracy": float(accuracy),
        "test_accuracy_percent":
            float(accuracy * 100),
        "macro_precision":
            float(precision_macro),
        "macro_recall":
            float(recall_macro),
        "macro_f1":
            float(f1_macro),
        "weighted_precision":
            float(precision_weighted),
        "weighted_recall":
            float(recall_weighted),
        "weighted_f1":
            float(f1_weighted),
        "test_evaluation_only": True,
        "training_performed": False,
        "scaler_fitting_performed": False,
        "feature_selection_performed": False,
        "validation_model_selection_performed": False,
    }

    summary_df = pd.DataFrame(
        [summary]
    )

    summary_path = (
        ADAPTIVE_FUSION_EVALUATION_RESULTS /
        "adaptive_fusion_evaluation_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    print(
        f"PASS: Evaluation summary saved:\n"
        f"{summary_path}"
    )

    # ============================================================
    # CONFIGURATION
    # ============================================================

    banner("SAVING Adaptive Fusion Evaluation CONFIGURATION")

    config = {
        "step": 36,
        "experiment":
            "Adaptive Fusion Evaluation",

        "random_seed": SEED,

        "dataset": {
            "recordings": EXPECTED_RECORDINGS,
            "train": EXPECTED_TRAIN,
            "validation": EXPECTED_VALIDATION,
            "test": EXPECTED_TEST,
            "classes": CLASSES,
        },

        "dimensions": {
            "yamnet": YAMNET_DIM,
            "ast": AST_DIM,
            "acoustic": ACOUSTIC_DIM,
            "fusion": FUSION_DIM,
        },

        "classifier": {
            "architecture":
                [
                    1792,
                    512,
                    256,
                    13
                ],
            "description":
                "1792 -> 512 -> 256 -> 13"
        },

        "evaluation_protocol": {
            "training": False,
            "scaler_fitting": False,
            "feature_selection": False,
            "validation_model_selection": False,
            "test_only_final_evaluation": True,
        },

        "device": str(DEVICE),

        "checkpoint": str(
            best_model_path
        ),
    }

    config_path = (
        ADAPTIVE_FUSION_EVALUATION_CONFIG /
        "adaptive_fusion_evaluation_config.json"
    )

    with open(
        config_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            config,
            f,
            indent=4
        )

    print(
        f"PASS: Adaptive Fusion Evaluation configuration saved:\n"
        f"{config_path}"
    )

    # ============================================================
    # FINAL ARTIFACT HASHING
    # ============================================================

    banner("Adaptive Fusion Evaluation ARTIFACT HASHING")

    artifacts_to_hash = [
        class_path,
        cm_path,
        predictions_path,
        summary_path,
        config_path,
        source_hash_path,
    ]

    artifact_hash_rows = []

    for path in artifacts_to_hash:

        if path.exists():

            artifact_hash_rows.append(
                {
                    "artifact":
                        path.name,
                    "path":
                        str(path),
                    "sha256":
                        sha256_file(path),
                }
            )

    artifact_hash_df = pd.DataFrame(
        artifact_hash_rows
    )

    artifact_hash_path = (
        ADAPTIVE_FUSION_EVALUATION_RESULTS /
        "artifact_hashes.csv"
    )

    artifact_hash_df.to_csv(
        artifact_hash_path,
        index=False
    )

    print(
        f"PASS: Adaptive Fusion Evaluation artifact hashes saved:\n"
        f"{artifact_hash_path}"
    )

    # ============================================================
    # FINAL RESULT
    # ============================================================

    banner("Adaptive Fusion Evaluation FINAL RESULT")

    print(
        f"PASS: Exactly {EXPECTED_RECORDINGS} "
        f"recordings prepared."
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
        f"{YAMNET_DIM}."
    )

    print(
        f"PASS: AST embedding dimension: "
        f"{AST_DIM}."
    )

    print(
        f"PASS: Acoustic descriptor dimension: "
        f"{ACOUSTIC_DIM}."
    )

    print(
        f"PASS: Fusion representation dimension: "
        f"{FUSION_DIM}."
    )

    print(
        "PASS: Adaptive Fusion Training best adaptive-fusion "
        "checkpoint loaded successfully."
    )

    print(
        "PASS: Exact Adaptive Fusion Training classifier architecture "
        "verified: 1792 -> 512 -> 256 -> 13."
    )

    print(
        f"PASS: Final test accuracy: "
        f"{accuracy * 100:.2f}%."
    )

    print(
        f"PASS: Macro F1: "
        f"{f1_macro:.6f}."
    )

    print(
        "PASS: Test data was used only for "
        "final evaluation."
    )

    print(
        "PASS: No training performed."
    )

    print(
        "PASS: No scaler fitting performed."
    )

    print(
        "PASS: No feature selection performed."
    )

    print(
        "PASS: No validation model selection performed."
    )

    print(
        "PASS: Dataset split was not modified."
    )

    print()
    print(
        "Best adaptive-fusion model:"
    )
    print(best_model_path)

    print()
    print(
        "Test predictions:"
    )
    print(predictions_path)

    print()
    print(
        "Confusion matrix:"
    )
    print(cm_path)

    print()
    print(
        "Class-wise performance:"
    )
    print(class_path)

    print()
    print(
        "Evaluation summary:"
    )
    print(summary_path)

    print()
    print(
        "Adaptive Fusion Evaluation configuration:"
    )
    print(config_path)

    print()
    print(
        "Adaptive Fusion Evaluation output directory:"
    )
    print(ADAPTIVE_FUSION_EVALUATION_DIR)

    banner("Adaptive Fusion Evaluation COMPLETE")


if __name__ == "__main__":
    main()