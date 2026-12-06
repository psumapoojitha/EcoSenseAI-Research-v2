from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


# ======================================================================
# EcoSense-AI v2 - Acoustic Adaptive Fusion
# ACOUSTIC-DESCRIPTOR ADAPTIVE FUSION IMPLEMENTATION
# ======================================================================

STEP_NUMBER = 34

PROJECT_ROOT = Path(
    __import__("os").environ.get("ECOSENSE_ROOT", ".")
)

ANALYSIS_ROOT = PROJECT_ROOT / "datasets" / "analysis"

YAMNET_EMBEDDINGS_DIR = ANALYSIS_ROOT / "yamnet_embeddings"
AST_BASELINE_DIR = ANALYSIS_ROOT / "ast_baseline"
STATIC_FUSION_DIR = ANALYSIS_ROOT / "static_fusion"
ACOUSTIC_DESCRIPTORS_DIR = ANALYSIS_ROOT / "acoustic_descriptors"
ACOUSTIC_FEATURE_SCALING_DIR = ANALYSIS_ROOT / "acoustic_feature_scaling"

ACOUSTIC_ADAPTIVE_FUSION_DIR = ANALYSIS_ROOT / "acoustic_adaptive_fusion"

FEATURE_DIR = ACOUSTIC_ADAPTIVE_FUSION_DIR / "features"
RESULT_DIR = ACOUSTIC_ADAPTIVE_FUSION_DIR / "results"
CONFIG_DIR = ACOUSTIC_ADAPTIVE_FUSION_DIR / "config"

for directory in [
    ACOUSTIC_ADAPTIVE_FUSION_DIR,
    FEATURE_DIR,
    RESULT_DIR,
    CONFIG_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------
# Expected experiment constants
# ----------------------------------------------------------------------

EXPECTED_RECORDINGS = 1495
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

EXPECTED_SPLITS = {
    "train": 988,
    "validation": 247,
    "test": 260,
}

YAMNET_DIM = 1024
AST_DIM = 768
ACOUSTIC_DIM = 52

ACOUSTIC_HIDDEN_DIM = 128
GATE_HIDDEN_DIM = 128

FUSED_DIM = YAMNET_DIM + AST_DIM


# ----------------------------------------------------------------------
# Utility functions
# ----------------------------------------------------------------------

def header(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def fail(message):
    print(f"FAIL: {message}")
    raise RuntimeError(message)


def pass_msg(message):
    print(f"PASS: {message}")


def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def locate_file(directory, candidates):
    for candidate in candidates:
        path = directory / candidate
        if path.exists():
            return path

    return None


def resolve_manifest_path(manifest_path, value):
    """
    Resolve embedding paths recorded in manifests.

    Supports:
    - absolute paths
    - project-relative paths
    - paths relative to the manifest directory
    """

    value = str(value)

    candidates = []

    raw = Path(value)

    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.append(manifest_path.parent / raw)
        candidates.append(PROJECT_ROOT / raw)

    for candidate in candidates:
        candidate = candidate.resolve()

        if candidate.exists():
            return candidate

    return None


def load_embedding(path):
    """
    Load a single embedding file.

    Supports .npy and .npz.
    """

    suffix = path.suffix.lower()

    if suffix == ".npy":
        arr = np.load(path, allow_pickle=False)

    elif suffix == ".npz":
        data = np.load(path, allow_pickle=False)

        if len(data.files) != 1:
            raise RuntimeError(
                f"Expected one array inside NPZ file: {path}"
            )

        arr = data[data.files[0]]

    else:
        raise RuntimeError(
            f"Unsupported embedding file format: {path}"
        )

    arr = np.asarray(arr)

    arr = np.squeeze(arr)

    return arr


def verify_embedding(path, expected_dim, label):
    arr = load_embedding(path)

    if arr.ndim != 1:
        raise RuntimeError(
            f"{label} embedding is not 1-D: "
            f"{path} -> shape {arr.shape}"
        )

    if arr.shape[0] != expected_dim:
        raise RuntimeError(
            f"{label} embedding dimension mismatch: "
            f"{path} -> {arr.shape[0]}, expected {expected_dim}"
        )

    if not np.all(np.isfinite(arr)):
        raise RuntimeError(
            f"{label} embedding contains non-finite values: {path}"
        )

    return arr.astype(np.float32)


# ======================================================================
# Acoustic Adaptive Fusion
# ======================================================================

header("EcoSense-AI v2 - Acoustic Adaptive Fusion")
print("ACOUSTIC-DESCRIPTOR ADAPTIVE FUSION IMPLEMENTATION")
print()
print(
    "Acoustic Adaptive Fusion implements the acoustic-aware adaptive fusion architecture."
)
print(
    "YAMNet embeddings are sourced from the YAMNet Embeddings embedding manifest."
)
print(
    "AST embeddings are sourced from the AST Baseline AST feature manifest."
)
print(
    "Acoustic descriptors are sourced from the Acoustic Feature Scaling scaled matrix."
)
print()
print(
    "No model training or dataset modification is performed."
)


# ======================================================================
# DIRECTORY VERIFICATION
# ======================================================================

header("DIRECTORY VERIFICATION")

if not PROJECT_ROOT.exists():
    fail("Project root directory does not exist.")
pass_msg("Project root directory exists.")

if not YAMNET_EMBEDDINGS_DIR.exists():
    fail("YAMNet Embeddings YAMNet embedding directory does not exist.")
pass_msg("YAMNet Embeddings YAMNet embedding directory exists.")

if not AST_BASELINE_DIR.exists():
    fail("AST Baseline AST baseline directory does not exist.")
pass_msg("AST Baseline AST baseline directory exists.")

if not STATIC_FUSION_DIR.exists():
    fail("Static Fusion static-fusion directory does not exist.")
pass_msg("Static Fusion static-fusion directory exists.")

if not ACOUSTIC_DESCRIPTORS_DIR.exists():
    fail("Acoustic Descriptors acoustic descriptor directory does not exist.")
pass_msg("Acoustic Descriptors acoustic descriptor directory exists.")

if not ACOUSTIC_FEATURE_SCALING_DIR.exists():
    fail("Acoustic Feature Scaling acoustic scaling directory does not exist.")
pass_msg("Acoustic Feature Scaling acoustic scaling directory exists.")

if not (ACOUSTIC_FEATURE_SCALING_DIR / "features").exists():
    fail("Acoustic Feature Scaling features directory does not exist.")
pass_msg("Acoustic Feature Scaling features directory exists.")

pass_msg("Acoustic Adaptive Fusion output directories are ready.")


# ======================================================================
# DEPENDENCY VERIFICATION
# ======================================================================

header("DEPENDENCY VERIFICATION")

print(f"Python version: {sys.version.split()[0]}")
print(f"NumPy version: {np.__version__}")
print(f"pandas version: {pd.__version__}")
print(f"PyTorch version: {torch.__version__}")

pass_msg("NumPy dependency available.")
pass_msg("pandas dependency available.")
pass_msg("PyTorch dependency available.")


# ======================================================================
# SOURCE MANIFEST DISCOVERY
# ======================================================================

header("SOURCE MANIFEST DISCOVERY")

yamnet_manifest = locate_file(
    YAMNET_EMBEDDINGS_DIR,
    [
        "yamnet_embedding_manifest.csv",
        "yamnet_embedding_manifest.csv",
    ],
)

if yamnet_manifest is None:
    fail(
        "YAMNet Embeddings YAMNet embedding manifest could not be located."
    )

print(f"YAMNet manifest:")
print(yamnet_manifest)
pass_msg("YAMNet Embeddings YAMNet embedding manifest located.")


ast_manifest = locate_file(
    AST_BASELINE_DIR / "results",
    [
        "ast_feature_manifest.csv",
        "ast_feature_manifest.csv",
    ],
)

if ast_manifest is None:
    fail(
        "AST Baseline AST feature manifest could not be located."
    )

print()
print("AST manifest:")
print(ast_manifest)
pass_msg("AST Baseline AST feature manifest located.")


static_manifest = locate_file(
    STATIC_FUSION_DIR / "results",
    [
        "static_fusion_manifest.csv",
        "static_fusion_manifest.csv",
    ],
)

if static_manifest is not None:
    print()
    print("Static-fusion manifest:")
    print(static_manifest)
    pass_msg("Static Fusion static-fusion manifest located.")
else:
    print()
    print(
        "WARNING: Static Fusion static-fusion manifest was not located."
    )
    print(
        "Acoustic Adaptive Fusion will continue using the authoritative YAMNet Embeddings and "
        "AST Baseline source manifests."
    )


# ======================================================================
# ACOUSTIC FEATURE DISCOVERY
# ======================================================================

header("ACOUSTIC FEATURE DISCOVERY")

acoustic_matrix = (
    ACOUSTIC_FEATURE_SCALING_DIR
    / "features"
    / "scaled_acoustic_feature_matrix.npy"
)

if not acoustic_matrix.exists():
    fail(
        "Acoustic Feature Scaling scaled acoustic feature matrix could not be located."
    )

print(f"Acoustic feature matrix:")
print(acoustic_matrix)
pass_msg("Acoustic Feature Scaling scaled acoustic feature matrix located.")


# ======================================================================
# LOADING SOURCE MANIFESTS
# ======================================================================

header("LOADING SOURCE MANIFESTS")

yamnet_df = pd.read_csv(yamnet_manifest)
ast_df = pd.read_csv(ast_manifest)

print(f"YAMNet manifest rows: {len(yamnet_df)}")
print(f"AST manifest rows: {len(ast_df)}")

if len(yamnet_df) != EXPECTED_RECORDINGS:
    fail(
        f"YAMNet manifest contains {len(yamnet_df)} recordings; "
        f"expected {EXPECTED_RECORDINGS}."
    )

if len(ast_df) != EXPECTED_RECORDINGS:
    fail(
        f"AST manifest contains {len(ast_df)} recordings; "
        f"expected {EXPECTED_RECORDINGS}."
    )

pass_msg("YAMNet manifest contains exactly 1495 recordings.")
pass_msg("AST manifest contains exactly 1495 recordings.")


# ======================================================================
# IDENTIFY MANIFEST COLUMNS
# ======================================================================

header("IDENTIFYING SOURCE MANIFEST COLUMNS")


def find_column(df, candidates, label):
    for candidate in candidates:
        if candidate in df.columns:
            return candidate

    fail(
        f"Could not identify {label} column. "
        f"Available columns: {list(df.columns)}"
    )


yamnet_id_col = find_column(
    yamnet_df,
    ["recording_id"],
    "YAMNet recording ID",
)

yamnet_class_col = find_column(
    yamnet_df,
    ["unified_class", "class"],
    "YAMNet class",
)

yamnet_split_col = find_column(
    yamnet_df,
    ["split"],
    "YAMNet split",
)

yamnet_path_col = find_column(
    yamnet_df,
    ["embedding_path"],
    "YAMNet embedding path",
)


ast_id_col = find_column(
    ast_df,
    ["recording_id"],
    "AST recording ID",
)

ast_class_col = find_column(
    ast_df,
    ["unified_class", "class"],
    "AST class",
)

ast_split_col = find_column(
    ast_df,
    ["split"],
    "AST split",
)

ast_path_col = find_column(
    ast_df,
    ["ast_embedding_path", "embedding_path"],
    "AST embedding path",
)


print(f"YAMNet recording ID column: {yamnet_id_col}")
print(f"YAMNet class column: {yamnet_class_col}")
print(f"YAMNet split column: {yamnet_split_col}")
print(f"YAMNet embedding path column: {yamnet_path_col}")

print()

print(f"AST recording ID column: {ast_id_col}")
print(f"AST class column: {ast_class_col}")
print(f"AST split column: {ast_split_col}")
print(f"AST embedding path column: {ast_path_col}")

pass_msg("Required YAMNet manifest columns identified.")
pass_msg("Required AST manifest columns identified.")


# ======================================================================
# YAMNET MANIFEST VERIFICATION
# ======================================================================

header("YAMNET MANIFEST VERIFICATION")

if not yamnet_df[yamnet_id_col].is_unique:
    fail("YAMNet recording IDs are not unique.")

pass_msg("YAMNet recording IDs are unique.")

yamnet_classes = sorted(
    yamnet_df[yamnet_class_col].astype(str).unique().tolist()
)

if yamnet_classes != EXPECTED_CLASSES:
    fail(
        "YAMNet class configuration does not match the expected "
        f"13 classes.\nFound: {yamnet_classes}"
    )

pass_msg("YAMNet contains exactly 13 expected classes.")

yamnet_split_counts = (
    yamnet_df[yamnet_split_col]
    .value_counts()
    .to_dict()
)

print(f"YAMNet split counts: {yamnet_split_counts}")

for split, expected in EXPECTED_SPLITS.items():

    actual = int(yamnet_split_counts.get(split, 0))

    print(
        f"{split}: {actual} "
        f"(expected {expected})"
    )

    if actual != expected:
        fail(
            f"YAMNet {split} count mismatch."
        )

pass_msg(
    "YAMNet fixed split verified: "
    "988 train / 247 validation / 260 test."
)


# ======================================================================
# AST MANIFEST VERIFICATION
# ======================================================================

header("AST MANIFEST VERIFICATION")

if not ast_df[ast_id_col].is_unique:
    fail("AST recording IDs are not unique.")

pass_msg("AST recording IDs are unique.")

ast_classes = sorted(
    ast_df[ast_class_col].astype(str).unique().tolist()
)

if ast_classes != EXPECTED_CLASSES:
    fail(
        "AST class configuration does not match the expected "
        f"13 classes.\nFound: {ast_classes}"
    )

pass_msg("AST contains exactly 13 expected classes.")

ast_split_counts = (
    ast_df[ast_split_col]
    .value_counts()
    .to_dict()
)

print(f"AST split counts: {ast_split_counts}")

for split, expected in EXPECTED_SPLITS.items():

    actual = int(ast_split_counts.get(split, 0))

    print(
        f"{split}: {actual} "
        f"(expected {expected})"
    )

    if actual != expected:
        fail(
            f"AST {split} count mismatch."
        )

pass_msg(
    "AST fixed split verified: "
    "988 train / 247 validation / 260 test."
)


# ======================================================================
# YAMNET / AST ID ALIGNMENT
# ======================================================================

header("YAMNET / AST ID ALIGNMENT")

yamnet_ids = set(
    yamnet_df[yamnet_id_col].astype(str)
)

ast_ids = set(
    ast_df[ast_id_col].astype(str)
)

if yamnet_ids != ast_ids:
    missing_from_ast = sorted(yamnet_ids - ast_ids)
    missing_from_yamnet = sorted(ast_ids - yamnet_ids)

    fail(
        "YAMNet and AST recording identities do not match.\n"
        f"Missing from AST: {missing_from_ast[:10]}\n"
        f"Missing from YAMNet: {missing_from_yamnet[:10]}"
    )

pass_msg(
    "YAMNet and AST recording identities are exactly aligned."
)


# ======================================================================
# CLASS ALIGNMENT
# ======================================================================

header("CLASS ALIGNMENT")

yamnet_class_map = dict(
    zip(
        yamnet_df[yamnet_id_col].astype(str),
        yamnet_df[yamnet_class_col].astype(str),
    )
)

ast_class_map = dict(
    zip(
        ast_df[ast_id_col].astype(str),
        ast_df[ast_class_col].astype(str),
    )
)

class_mismatches = []

for recording_id in sorted(yamnet_ids):

    if yamnet_class_map[recording_id] != ast_class_map[recording_id]:
        class_mismatches.append(recording_id)

if class_mismatches:
    fail(
        "YAMNet/AST class mismatch detected for "
        f"{len(class_mismatches)} recordings."
    )

pass_msg("YAMNet and AST class labels are exactly aligned.")


# ======================================================================
# SPLIT ALIGNMENT
# ======================================================================

header("SPLIT ALIGNMENT")

yamnet_split_map = dict(
    zip(
        yamnet_df[yamnet_id_col].astype(str),
        yamnet_df[yamnet_split_col].astype(str),
    )
)

ast_split_map = dict(
    zip(
        ast_df[ast_id_col].astype(str),
        ast_df[ast_split_col].astype(str),
    )
)

split_mismatches = []

for recording_id in sorted(yamnet_ids):

    if yamnet_split_map[recording_id] != ast_split_map[recording_id]:
        split_mismatches.append(recording_id)

if split_mismatches:
    fail(
        "YAMNet/AST split mismatch detected for "
        f"{len(split_mismatches)} recordings."
    )

pass_msg(
    "YAMNet and AST train/validation/test assignments are aligned."
)


# ======================================================================
# RESOLVING EMBEDDING PATHS
# ======================================================================

header("RESOLVING EMBEDDING PATHS")

yamnet_resolved = []
ast_resolved = []

yamnet_missing = []
ast_missing = []

yamnet_path_map = dict(
    zip(
        yamnet_df[yamnet_id_col].astype(str),
        yamnet_df[yamnet_path_col].astype(str),
    )
)

ast_path_map = dict(
    zip(
        ast_df[ast_id_col].astype(str),
        ast_df[ast_path_col].astype(str),
    )
)

for recording_id in sorted(yamnet_ids):

    yamnet_path = resolve_manifest_path(
        yamnet_manifest,
        yamnet_path_map[recording_id],
    )

    ast_path = resolve_manifest_path(
        ast_manifest,
        ast_path_map[recording_id],
    )

    if yamnet_path is None:
        yamnet_missing.append(recording_id)

    else:
        yamnet_resolved.append(
            (recording_id, yamnet_path)
        )

    if ast_path is None:
        ast_missing.append(recording_id)

    else:
        ast_resolved.append(
            (recording_id, ast_path)
        )


if yamnet_missing:
    fail(
        f"Could not resolve {len(yamnet_missing)} YAMNet embedding paths."
    )

if ast_missing:
    fail(
        f"Could not resolve {len(ast_missing)} AST embedding paths."
    )

pass_msg(
    "All 1495 YAMNet embedding paths resolved."
)

pass_msg(
    "All 1495 AST embedding paths resolved."
)


# ======================================================================
# EMBEDDING DIMENSION VERIFICATION
# ======================================================================

header("EMBEDDING DIMENSION VERIFICATION")

print(f"Expected YAMNet dimension: {YAMNET_DIM}")
print(f"Expected AST dimension: {AST_DIM}")

yamnet_dimension_errors = []
ast_dimension_errors = []

for i, (recording_id, path) in enumerate(yamnet_resolved, start=1):

    arr = verify_embedding(
        path,
        YAMNET_DIM,
        "YAMNet",
    )

    if i % 250 == 0:
        print(
            f"Verified YAMNet embeddings: "
            f"{i}/{EXPECTED_RECORDINGS}"
        )


for i, (recording_id, path) in enumerate(ast_resolved, start=1):

    arr = verify_embedding(
        path,
        AST_DIM,
        "AST",
    )

    if i % 250 == 0:
        print(
            f"Verified AST embeddings: "
            f"{i}/{EXPECTED_RECORDINGS}"
        )


if yamnet_dimension_errors:
    fail(
        "YAMNet embedding dimension errors detected."
    )

if ast_dimension_errors:
    fail(
        "AST embedding dimension errors detected."
    )

pass_msg(
    "All YAMNet embeddings verified as 1024-D."
)

pass_msg(
    "All AST embeddings verified as 768-D."
)


# ======================================================================
# ACOUSTIC FEATURE MATRIX VERIFICATION
# ======================================================================

header("ACOUSTIC FEATURE MATRIX VERIFICATION")

acoustic_features = np.load(
    acoustic_matrix,
    allow_pickle=False,
)

print(f"Acoustic feature matrix shape: {acoustic_features.shape}")
print(f"Acoustic feature matrix dtype: {acoustic_features.dtype}")

if acoustic_features.shape != (
    EXPECTED_RECORDINGS,
    ACOUSTIC_DIM,
):
    fail(
        "Acoustic feature matrix shape mismatch."
    )

if not np.all(np.isfinite(acoustic_features)):
    fail(
        "Acoustic feature matrix contains non-finite values."
    )

pass_msg(
    "Acoustic matrix verified as "
    "(1495, 52)."
)

pass_msg(
    "All acoustic feature values are finite."
)


# ======================================================================
# ACOUSTIC FEATURE MANIFEST
# ======================================================================

header("ACOUSTIC FEATURE MANIFEST")

acoustic_manifest = (
    ACOUSTIC_FEATURE_SCALING_DIR
    / "results"
    / "scaled_acoustic_feature_manifest.csv"
)

if not acoustic_manifest.exists():
    fail(
        "Acoustic Feature Scaling scaled acoustic feature manifest could not be located."
    )

acoustic_df = pd.read_csv(acoustic_manifest)

if len(acoustic_df) != EXPECTED_RECORDINGS:
    fail(
        "Acoustic Feature Scaling acoustic manifest does not contain 1495 recordings."
    )

if "recording_id" not in acoustic_df.columns:
    fail(
        "Acoustic Feature Scaling acoustic manifest does not contain recording_id."
    )

acoustic_ids = set(
    acoustic_df["recording_id"].astype(str)
)

if acoustic_ids != yamnet_ids:
    fail(
        "Acoustic Feature Scaling acoustic recording identities do not match "
        "the YAMNet/AST identities."
    )

pass_msg(
    "Acoustic feature identities align with YAMNet and AST."
)


# ======================================================================
# ACOUSTIC CLASS / SPLIT ALIGNMENT
# ======================================================================

header("ACOUSTIC CLASS / SPLIT ALIGNMENT")

if "unified_class" not in acoustic_df.columns:
    fail(
        "Acoustic manifest does not contain unified_class."
    )

if "split" not in acoustic_df.columns:
    fail(
        "Acoustic manifest does not contain split."
    )

acoustic_class_map = dict(
    zip(
        acoustic_df["recording_id"].astype(str),
        acoustic_df["unified_class"].astype(str),
    )
)

acoustic_split_map = dict(
    zip(
        acoustic_df["recording_id"].astype(str),
        acoustic_df["split"].astype(str),
    )
)

for recording_id in sorted(yamnet_ids):

    if acoustic_class_map[recording_id] != yamnet_class_map[recording_id]:
        fail(
            f"Acoustic/YAMNet class mismatch: {recording_id}"
        )

    if acoustic_split_map[recording_id] != yamnet_split_map[recording_id]:
        fail(
            f"Acoustic/YAMNet split mismatch: {recording_id}"
        )

pass_msg(
    "Acoustic descriptors are class-aligned with YAMNet and AST."
)

pass_msg(
    "Acoustic descriptors are split-aligned with YAMNet and AST."
)


# ======================================================================
# ADAPTIVE FUSION ARCHITECTURE
# ======================================================================

header("ADAPTIVE FUSION ARCHITECTURE")

print("Architecture:")
print()
print("YAMNet embedding             : 1024-D")
print("AST embedding                : 768-D")
print("Acoustic descriptor input    : 52-D")
print("Acoustic projection          : 52 -> 128")
print("Gate hidden dimension        : 128")
print("YAMNet adaptive gate         : acoustic-aware")
print("AST adaptive gate            : acoustic-aware")
print("Fusion representation        : 1792-D")
print()
print(
    "The acoustic descriptor branch controls modality weighting."
)
print(
    "The architecture is implemented but NOT trained in Acoustic Adaptive Fusion."
)


class AcousticAdaptiveFusion(nn.Module):
    """
    Acoustic-aware adaptive fusion architecture.

    Inputs:
        yamnet:   [batch, 1024]
        ast:      [batch, 768]
        acoustic: [batch, 52]

    Outputs:
        fused:    [batch, 1792]

    The two modality gates are produced from the acoustic
    descriptor representation.

    Training is intentionally NOT performed in Acoustic Adaptive Fusion.
    """

    def __init__(
        self,
        yamnet_dim=1024,
        ast_dim=768,
        acoustic_dim=52,
        acoustic_hidden=128,
        gate_hidden=128,
    ):
        super().__init__()

        self.yamnet_dim = yamnet_dim
        self.ast_dim = ast_dim
        self.acoustic_dim = acoustic_dim

        self.acoustic_encoder = nn.Sequential(
            nn.Linear(
                acoustic_dim,
                acoustic_hidden,
            ),
            nn.ReLU(),
        )

        self.yamnet_gate = nn.Sequential(
            nn.Linear(
                acoustic_hidden,
                gate_hidden,
            ),
            nn.ReLU(),
            nn.Linear(
                gate_hidden,
                1,
            ),
            nn.Sigmoid(),
        )

        self.ast_gate = nn.Sequential(
            nn.Linear(
                acoustic_hidden,
                gate_hidden,
            ),
            nn.ReLU(),
            nn.Linear(
                gate_hidden,
                1,
            ),
            nn.Sigmoid(),
        )

    def forward(
        self,
        yamnet,
        ast,
        acoustic,
    ):

        acoustic_repr = self.acoustic_encoder(
            acoustic
        )

        yamnet_weight = self.yamnet_gate(
            acoustic_repr
        )

        ast_weight = self.ast_gate(
            acoustic_repr
        )

        weighted_yamnet = (
            yamnet * yamnet_weight
        )

        weighted_ast = (
            ast * ast_weight
        )

        fused = torch.cat(
            [
                weighted_yamnet,
                weighted_ast,
            ],
            dim=1,
        )

        return fused


model = AcousticAdaptiveFusion(
    yamnet_dim=YAMNET_DIM,
    ast_dim=AST_DIM,
    acoustic_dim=ACOUSTIC_DIM,
    acoustic_hidden=ACOUSTIC_HIDDEN_DIM,
    gate_hidden=GATE_HIDDEN_DIM,
)


# ======================================================================
# ARCHITECTURE FORWARD-PASS VERIFICATION
# ======================================================================

header("ARCHITECTURE FORWARD-PASS VERIFICATION")

dummy_yamnet = torch.zeros(
    2,
    YAMNET_DIM,
)

dummy_ast = torch.zeros(
    2,
    AST_DIM,
)

dummy_acoustic = torch.zeros(
    2,
    ACOUSTIC_DIM,
)

with torch.no_grad():

    dummy_fused = model(
        dummy_yamnet,
        dummy_ast,
        dummy_acoustic,
    )

print(
    f"Dummy YAMNet input shape: "
    f"{tuple(dummy_yamnet.shape)}"
)

print(
    f"Dummy AST input shape: "
    f"{tuple(dummy_ast.shape)}"
)

print(
    f"Dummy acoustic input shape: "
    f"{tuple(dummy_acoustic.shape)}"
)

print(
    f"Dummy fused output shape: "
    f"{tuple(dummy_fused.shape)}"
)

expected_output_shape = (
    2,
    FUSED_DIM,
)

if tuple(dummy_fused.shape) != expected_output_shape:
    fail(
        "Adaptive fusion forward-pass output shape mismatch."
    )

if not torch.isfinite(dummy_fused).all():
    fail(
        "Adaptive fusion forward-pass produced non-finite values."
    )

pass_msg(
    "Adaptive fusion forward pass verified."
)

pass_msg(
    "Expected fused representation dimension: 1792."
)


# ======================================================================
# PARAMETER / TRAINING VERIFICATION
# ======================================================================

header("TRAINING STATUS VERIFICATION")

print(
    "Acoustic Adaptive Fusion performs architecture implementation only."
)

print(
    "No optimizer created."
)

print(
    "No loss function used."
)

print(
    "No backward pass performed."
)

print(
    "No parameter update performed."
)

pass_msg("No model training performed.")
pass_msg("No classifier fitting performed.")
pass_msg("No validation model selection performed.")
pass_msg("No test evaluation performed.")


# ======================================================================
# CREATING ADAPTIVE FUSION SOURCE MANIFEST
# ======================================================================

header("CREATING ADAPTIVE FUSION SOURCE MANIFEST")

fusion_rows = []

yamnet_path_lookup = dict(yamnet_resolved)
ast_path_lookup = dict(ast_resolved)

for index, recording_id in enumerate(
    sorted(yamnet_ids)
):

    fusion_rows.append(
        {
            "recording_id": recording_id,
            "unified_class": yamnet_class_map[recording_id],
            "split": yamnet_split_map[recording_id],
            "yamnet_embedding_path": str(
                yamnet_path_lookup[recording_id]
            ),
            "yamnet_feature_dimension": YAMNET_DIM,
            "ast_embedding_path": str(
                ast_path_lookup[recording_id]
            ),
            "ast_feature_dimension": AST_DIM,
            "acoustic_feature_matrix": str(
                acoustic_matrix
            ),
            "acoustic_feature_dimension": ACOUSTIC_DIM,
            "fusion_input_dimension": FUSED_DIM,
            "acoustic_hidden_dimension": ACOUSTIC_HIDDEN_DIM,
            "gate_hidden_dimension": GATE_HIDDEN_DIM,
        }
    )

fusion_manifest = pd.DataFrame(
    fusion_rows
)

fusion_manifest_path = (
    RESULT_DIR
    / "acoustic_adaptive_fusion_manifest.csv"
)

fusion_manifest.to_csv(
    fusion_manifest_path,
    index=False,
)

pass_msg(
    "Adaptive fusion source manifest saved:"
)

print(fusion_manifest_path)


# ======================================================================
# SPLIT SUMMARY
# ======================================================================

header("CREATING SPLIT SUMMARY")

split_summary = (
    fusion_manifest
    .groupby("split")
    .size()
    .reindex(
        ["train", "validation", "test"]
    )
    .reset_index(name="n_samples")
)

split_summary["yamnet_dimension"] = YAMNET_DIM
split_summary["ast_dimension"] = AST_DIM
split_summary["acoustic_dimension"] = ACOUSTIC_DIM
split_summary["fusion_dimension"] = FUSED_DIM

split_summary_path = (
    RESULT_DIR
    / "adaptive_fusion_split_summary.csv"
)

split_summary.to_csv(
    split_summary_path,
    index=False,
)

print(split_summary.to_string(index=False))

pass_msg(
    "Adaptive fusion split summary saved."
)


# ======================================================================
# CLASS SUMMARY
# ======================================================================

header("CREATING CLASS SUMMARY")

class_summary = (
    fusion_manifest
    .groupby("unified_class")
    .size()
    .reset_index(name="n_samples")
)

class_summary["yamnet_dimension"] = YAMNET_DIM
class_summary["ast_dimension"] = AST_DIM
class_summary["acoustic_dimension"] = ACOUSTIC_DIM
class_summary["fusion_dimension"] = FUSED_DIM

class_summary_path = (
    RESULT_DIR
    / "adaptive_fusion_class_summary.csv"
)

class_summary.to_csv(
    class_summary_path,
    index=False,
)

print(class_summary.to_string(index=False))

pass_msg(
    "Adaptive fusion class summary saved."
)


# ======================================================================
# ARCHITECTURE CONFIGURATION
# ======================================================================

header("SAVING Acoustic Adaptive Fusion CONFIGURATION")

configuration = {
    "step": 34,
    "experiment": (
        "Acoustic-Descriptor Adaptive Fusion Implementation"
    ),
    "training_performed": False,
    "classifier_fitting_performed": False,
    "validation_model_selection_performed": False,
    "test_evaluation_performed": False,

    "dataset": {
        "recordings": EXPECTED_RECORDINGS,
        "classes": EXPECTED_CLASSES,
        "class_count": len(EXPECTED_CLASSES),
        "split": EXPECTED_SPLITS,
    },

    "source_manifests": {
        "yamnet": str(yamnet_manifest),
        "ast": str(ast_manifest),
        "static_fusion": (
            str(static_manifest)
            if static_manifest is not None
            else None
        ),
        "acoustic": str(acoustic_manifest),
    },

    "feature_dimensions": {
        "yamnet": YAMNET_DIM,
        "ast": AST_DIM,
        "acoustic": ACOUSTIC_DIM,
        "static_concatenation": FUSED_DIM,
    },

    "architecture": {
        "acoustic_encoder": {
            "input_dimension": ACOUSTIC_DIM,
            "hidden_dimension": ACOUSTIC_HIDDEN_DIM,
            "activation": "ReLU",
        },
        "yamnet_gate": {
            "hidden_dimension": GATE_HIDDEN_DIM,
            "output_dimension": 1,
            "activation": "Sigmoid",
        },
        "ast_gate": {
            "hidden_dimension": GATE_HIDDEN_DIM,
            "output_dimension": 1,
            "activation": "Sigmoid",
        },
        "fusion": {
            "method": "acoustic-aware gated concatenation",
            "output_dimension": FUSED_DIM,
        },
    },

    "leakage_control": {
        "acoustic_scaler": (
            "already fitted exclusively on training data in Acoustic Feature Scaling"
        ),
        "scaler_fitting": False,
        "test_used_for_fitting": False,
        "validation_used_for_fitting": False,
    },

    "source_steps": {
        "yamnet": 22,
        "ast": 27,
        "static_fusion_reference": 29,
        "acoustic_descriptors": 31,
        "acoustic_verification": 32,
        "acoustic_scaling": 33,
    },
}

config_path = (
    CONFIG_DIR
    / "acoustic_adaptive_fusion_config.json"
)

with open(
    config_path,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        configuration,
        f,
        indent=4,
    )

pass_msg(
    "Acoustic Adaptive Fusion configuration saved:"
)

print(config_path)


# ======================================================================
# SOURCE ARTIFACT HASHING
# ======================================================================

header("SOURCE ARTIFACT HASHING")

hash_rows = []

source_artifacts = [
    ("yamnet_manifest", yamnet_manifest),
    ("ast_manifest", ast_manifest),
    ("acoustic_matrix", acoustic_matrix),
    ("acoustic_manifest", acoustic_manifest),
]

if static_manifest is not None:
    source_artifacts.append(
        (
            "static_fusion_manifest",
            static_manifest,
        )
    )

for name, path in source_artifacts:

    digest = sha256_file(path)

    hash_rows.append(
        {
            "artifact": name,
            "path": str(path),
            "sha256": digest,
        }
    )

    print(
        f"Hashed: {name}"
    )

source_hash_df = pd.DataFrame(
    hash_rows
)

source_hash_path = (
    RESULT_DIR
    / "source_artifact_hashes.csv"
)

source_hash_df.to_csv(
    source_hash_path,
    index=False,
)

pass_msg(
    "Acoustic Adaptive Fusion source artifact hashes saved."
)


# ======================================================================
# ARCHITECTURE SUMMARY
# ======================================================================

header("CREATING ARCHITECTURE SUMMARY")

architecture_summary = pd.DataFrame(
    [
        {
            "component": "YAMNet",
            "input_dimension": YAMNET_DIM,
            "role": "audio embedding",
        },
        {
            "component": "AST",
            "input_dimension": AST_DIM,
            "role": "audio embedding",
        },
        {
            "component": "Acoustic descriptor",
            "input_dimension": ACOUSTIC_DIM,
            "role": "adaptive fusion conditioning",
        },
        {
            "component": "Acoustic encoder",
            "input_dimension": ACOUSTIC_DIM,
            "role": "acoustic context representation",
        },
        {
            "component": "YAMNet gate",
            "input_dimension": ACOUSTIC_HIDDEN_DIM,
            "role": "adaptive YAMNet weighting",
        },
        {
            "component": "AST gate",
            "input_dimension": ACOUSTIC_HIDDEN_DIM,
            "role": "adaptive AST weighting",
        },
        {
            "component": "Fusion",
            "input_dimension": FUSED_DIM,
            "role": "weighted concatenation",
        },
    ]
)

architecture_summary_path = (
    RESULT_DIR
    / "adaptive_fusion_architecture.csv"
)

architecture_summary.to_csv(
    architecture_summary_path,
    index=False,
)

pass_msg(
    "Adaptive fusion architecture summary saved."
)


# ======================================================================
# FINAL ALIGNMENT VERIFICATION
# ======================================================================

header("FINAL Acoustic Adaptive Fusion ALIGNMENT VERIFICATION")

if len(fusion_manifest) != EXPECTED_RECORDINGS:
    fail(
        "Final adaptive fusion manifest does not contain 1495 rows."
    )

if set(
    fusion_manifest["unified_class"]
) != set(EXPECTED_CLASSES):

    fail(
        "Final adaptive fusion class configuration mismatch."
    )

final_split_counts = (
    fusion_manifest["split"]
    .value_counts()
    .to_dict()
)

for split, expected in EXPECTED_SPLITS.items():

    if int(final_split_counts.get(split, 0)) != expected:

        fail(
            f"Final adaptive fusion {split} count mismatch."
        )

pass_msg("Recording identity preserved.")
pass_msg("Class configuration preserved.")
pass_msg("Fixed train/validation/test split preserved.")
pass_msg("YAMNet 1024-D input verified.")
pass_msg("AST 768-D input verified.")
pass_msg("Acoustic 52-D input verified.")
pass_msg("Adaptive fusion representation dimension verified as 1792.")


# ======================================================================
# FINAL OUTPUT VERIFICATION
# ======================================================================

header("FINAL OUTPUT VERIFICATION")

required_outputs = [
    fusion_manifest_path,
    split_summary_path,
    class_summary_path,
    config_path,
    source_hash_path,
    architecture_summary_path,
]

for path in required_outputs:

    if not path.exists():
        fail(
            f"Expected output file does not exist: {path}"
        )

    print(
        f"PASS: Output file exists: {path.name}"
    )

pass_msg(
    "All Acoustic Adaptive Fusion output files verified."
)


# ======================================================================
# Acoustic Adaptive Fusion FINAL RESULT
# ======================================================================

header("Acoustic Adaptive Fusion FINAL RESULT")

print(
    "PASS: Exactly 1495 recordings prepared."
)

print(
    "PASS: Fixed split preserved: "
    "988 train / 247 validation / 260 test."
)

print(
    "PASS: Exactly 13 classes preserved."
)

print(
    "PASS: YAMNet embedding dimension: 1024."
)

print(
    "PASS: AST embedding dimension: 768."
)

print(
    "PASS: Acoustic descriptor dimension: 52."
)

print(
    "PASS: Static concatenation dimension: 1792."
)

print(
    "PASS: YAMNet/AST recording identities aligned."
)

print(
    "PASS: YAMNet/AST class labels aligned."
)

print(
    "PASS: YAMNet/AST split assignments aligned."
)

print(
    "PASS: Acoustic descriptors aligned with recording identities."
)

print(
    "PASS: Acoustic descriptors aligned with class labels."
)

print(
    "PASS: Acoustic descriptors aligned with fixed splits."
)

print(
    "PASS: Acoustic-aware adaptive fusion architecture implemented."
)

print(
    "PASS: Forward-pass architecture verification completed."
)

print(
    "PASS: No model training performed."
)

print(
    "PASS: No classifier fitting performed."
)

print(
    "PASS: No validation model selection performed."
)

print(
    "PASS: No test evaluation performed."
)

print(
    "PASS: No dataset split modification performed."
)

print(
    "PASS: Original YAMNet embeddings were not modified."
)

print(
    "PASS: Original AST embeddings were not modified."
)

print(
    "PASS: Original acoustic features were not modified."
)

print()
print(
    "Adaptive fusion source manifest:"
)
print(fusion_manifest_path)

print()
print(
    "Adaptive fusion architecture:"
)
print(architecture_summary_path)

print()
print(
    "Acoustic Adaptive Fusion configuration:"
)
print(config_path)

print()
print(
    "Acoustic Adaptive Fusion output directory:"
)
print(ACOUSTIC_ADAPTIVE_FUSION_DIR)

print()
print("=" * 70)
print("Acoustic Adaptive Fusion COMPLETE")
print("=" * 70)