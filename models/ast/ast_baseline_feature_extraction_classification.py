"""
EcoSense-AI v2 - AST Baseline
AST BASELINE FEATURE EXTRACTION & CLASSIFICATION

Purpose
-------
1. Load the exact experimental manifest established in YAMNet Embeddings.
2. Preserve the fixed 1495-recording / 13-class experiment.
3. Verify recording isolation and split integrity.
4. Load the exact AST checkpoint verified in AST Environment Verification.
5. Extract frozen AST representations from the experimental recordings.
6. Mean-pool the AST last hidden state to obtain 768-dimensional features.
7. Store features using disk-backed NumPy memmaps.
8. Train baseline classifiers using TRAINING data only.
9. Select the best classifier using VALIDATION Macro F1 only.
10. Evaluate the selected classifier exactly once on the untouched TEST set.
11. Save complete reproducible outputs.

IMPORTANT
---------
- PyTorch is imported before scikit-learn to avoid the Windows c10.dll
  WinError 1114 initialization conflict observed in the previous run.
- Original audio files are NOT modified.
- Original split files are NOT modified.
- Existing YAMNet embeddings are NOT modified.
- Existing Log-Mel caches are NOT modified.
- AST parameters are NOT trained in this step.
- Test data are NOT used for model selection or training.
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ======================================================================
# CRITICAL WINDOWS / PYTORCH IMPORT ORDER
# ======================================================================
# PyTorch can raise WinError 1114 (c10.dll initialization failure) when
# scikit-learn/SciPy native libraries are imported before PyTorch.
# The simple environment test confirms that PyTorch itself is installed
# correctly. Therefore PyTorch is deliberately imported BEFORE sklearn.
# Do not move the sklearn imports above this block.
try:
    import torch
except OSError as exc:
    fail_message = (
        "PyTorch failed to initialize before scikit-learn was imported. "
        "This is commonly caused by a Windows native DLL/OpenMP loading "
        "conflict. The AST Baseline script has been arranged to load PyTorch "
        "first. Original error: " + str(exc)
    )
    raise OSError(fail_message) from exc


from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC
from sklearn.neighbors import KNeighborsClassifier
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
# PROJECT CONFIGURATION
# ======================================================================

PROJECT_ROOT = Path(
    __import__("os").environ.get("ECOSENSE_ROOT", ".")
)

YAMNET_EMBEDDINGS_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "analysis"
    / "yamnet_embeddings"
)

# AST Environment Verification verified the AST environment here.
AST_ENVIRONMENT_VERIFICATION_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "analysis"
    / "ast_environment_verification"
)

AST_BASELINE_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "analysis"
    / "ast_baseline"
)

RESULTS_DIR = AST_BASELINE_DIR / "results"
FEATURE_DIR = AST_BASELINE_DIR / "features"
MEMMAP_DIR = AST_BASELINE_DIR / "temporary_memmap"
CONFIG_DIR = AST_BASELINE_DIR / "config"

AST_CHECKPOINT = "MIT/ast-finetuned-audioset-10-10-0.4593"

EXPECTED_TOTAL = 1495
EXPECTED_TRAIN = 988
EXPECTED_VALIDATION = 247
EXPECTED_TEST = 260
EXPECTED_CLASSES = 13
EXPECTED_AST_DIMENSION = 768

RANDOM_STATE = 42

EXPECTED_CLASS_ORDER = [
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

for directory in [
    RESULTS_DIR,
    FEATURE_DIR,
    MEMMAP_DIR,
    CONFIG_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)


# ======================================================================
# HELPERS
# ======================================================================

def section(title: str):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def fail(message: str):
    raise RuntimeError(message)


def save_json(data, path: Path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def finite_check(values, name):
    arr = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        fail(f"{name} contains non-finite values.")


def find_manifest():
    candidates = [
        YAMNET_EMBEDDINGS_DIR / "yamnet_embedding_manifest.csv",
        PROJECT_ROOT
        / "datasets"
        / "analysis"
        / "yamnet_embeddings"
        / "yamnet_embedding_manifest.csv",
    ]

    existing = [p for p in candidates if p.exists()]

    if not existing:
        fail(
            "Could not locate the verified YAMNet Embeddings experimental manifest."
        )

    return existing[0]


def locate_audio_path(row):
    """
    Resolve audio/cache path from the manifest.

    YAMNet Embeddings manifest uses cache_path. The cache is expected to contain
    the processed 16 kHz mono waveform as .npy.

    If cache_path is unavailable, fall back to source_filename.
    """

    cache_value = row.get("cache_path", None)

    if pd.notna(cache_value):
        p = Path(str(cache_value))

        if p.is_absolute() and p.exists():
            return p

        candidate = PROJECT_ROOT / str(cache_value)
        if candidate.exists():
            return candidate

    source_value = row.get("source_filename", None)

    if pd.notna(source_value):
        source = str(source_value).strip()

        if source:
            candidates = [
                PROJECT_ROOT / source,
                PROJECT_ROOT / "datasets" / source,
                PROJECT_ROOT / "datasets" / "ESC50" / "audio" / source,
                PROJECT_ROOT / "datasets" / "FSC22" / source,
            ]

            for candidate in candidates:
                if candidate.exists():
                    return candidate

    return None


# ======================================================================
# DIRECTORY VERIFICATION
# ======================================================================

section("DIRECTORY VERIFICATION")

if not PROJECT_ROOT.exists():
    fail("Project root does not exist.")
print("PASS: Project root exists.")

if not YAMNET_EMBEDDINGS_DIR.exists():
    fail("YAMNet Embeddings directory does not exist.")
print("PASS: YAMNet Embeddings directory exists.")

if not AST_ENVIRONMENT_VERIFICATION_DIR.exists():
    fail("AST Environment Verification directory does not exist.")
print("PASS: AST Environment Verification directory exists.")

print("PASS: AST Baseline output directories are ready.")


# ======================================================================
# DEPENDENCY VERIFICATION
# ======================================================================

section("DEPENDENCY VERIFICATION")

print(f"Python version: {sys.version.split()[0]}")
print(f"NumPy version: {np.__version__}")
print(f"Pandas version: {pd.__version__}")

# PyTorch was imported above intentionally before sklearn/SciPy native
# libraries. Keep this dependency check here so the normal AST Baseline log
# still reports the installed version.
try:
    torch.__version__
except Exception:
    fail("PyTorch is not available or failed to initialize.")

try:
    import librosa
except ImportError:
    fail("librosa is not available.")

try:
    import soundfile
except ImportError:
    fail("soundfile is not available.")

try:
    from transformers import (
        AutoFeatureExtractor,
        AutoModelForAudioClassification,
    )
except ImportError:
    fail(
        "Transformers is not available. "
        "Install Hugging Face Transformers before running AST Baseline."
    )

print(f"PyTorch version: {torch.__version__}")
print(f"Transformers version: __import__('transformers').__version__")
print(f"librosa version: {librosa.__version__}")
print(f"soundfile version: {soundfile.__version__}")
print("PASS: Required AST baseline dependencies are available.")


# ======================================================================
# DEVICE CONFIGURATION
# ======================================================================

section("DEVICE CONFIGURATION")

device = torch.device("cpu")
print(f"Execution device: {device}")

torch.set_grad_enabled(False)

print("PASS: AST baseline configured for frozen CPU inference.")


# ======================================================================
# AST MODEL IDENTIFICATION
# ======================================================================

section("AST MODEL IDENTIFICATION")

print(f"AST model checkpoint: {AST_CHECKPOINT}")
print(
    "Using the exact pretrained AST checkpoint verified in AST Environment Verification."
)

if AST_CHECKPOINT != "MIT/ast-finetuned-audioset-10-10-0.4593":
    fail("Unexpected AST checkpoint.")

print("PASS: Exact AST checkpoint verified.")


# ======================================================================
# LOADING AST FEATURE EXTRACTOR
# ======================================================================

section("LOADING AST FEATURE EXTRACTOR")

feature_extractor = AutoFeatureExtractor.from_pretrained(
    AST_CHECKPOINT
)

print("PASS: AST feature extractor loaded successfully.")


# ======================================================================
# LOADING AST MODEL
# ======================================================================

section("LOADING AST MODEL")

ast_model = AutoModelForAudioClassification.from_pretrained(
    AST_CHECKPOINT
)

ast_model.to(device)
ast_model.eval()

# Freeze the pretrained AST explicitly.
# AST Baseline uses AST only as a fixed feature extractor; no AST parameter
# may participate in training.
for parameter in ast_model.parameters():
    parameter.requires_grad_(False)

total_parameters = sum(
    p.numel() for p in ast_model.parameters()
)

trainable_parameters = sum(
    p.numel()
    for p in ast_model.parameters()
    if p.requires_grad
)

print(f"Total AST parameters: {total_parameters}")
print(f"Trainable parameters: {trainable_parameters}")

if trainable_parameters != 0:
    fail("AST model contains trainable parameters.")

print("PASS: AST model loaded with all parameters frozen.")


# ======================================================================
# AST REPRESENTATION DIMENSION VERIFICATION
# ======================================================================

section("AST REPRESENTATION CONFIGURATION")

ast_config = ast_model.config

hidden_size = int(
    getattr(ast_config, "hidden_size", 0)
)

if hidden_size != EXPECTED_AST_DIMENSION:
    fail(
        f"Unexpected AST hidden dimension: {hidden_size}; "
        f"expected {EXPECTED_AST_DIMENSION}."
    )

print(f"AST hidden representation dimension: {hidden_size}")
print("PASS: AST representation dimension verified.")


# ======================================================================
# DATASET MANIFEST DISCOVERY
# ======================================================================

section("DISCOVERING EXPERIMENTAL MANIFEST")

manifest_path = find_manifest()

print(f"Selected experimental manifest: {manifest_path}")

if not manifest_path.exists():
    fail("Experimental manifest does not exist.")

print("PASS: Experimental manifest located.")


# ======================================================================
# LOADING MANIFEST
# ======================================================================

section("LOADING EXPERIMENTAL MANIFEST")

manifest = pd.read_csv(
    manifest_path,
    engine="python"
)

print(f"Manifest rows: {len(manifest)}")
print(f"Manifest columns: {manifest.columns.tolist()}")

required_columns = [
    "recording_id",
    "unified_class",
    "split",
]

for column in required_columns:
    if column not in manifest.columns:
        fail(f"Required manifest column missing: {column}")

if len(manifest) != EXPECTED_TOTAL:
    fail(
        f"Expected {EXPECTED_TOTAL} recordings, "
        f"found {len(manifest)}."
    )

print("PASS: Manifest contains exactly 1495 recordings.")


# ======================================================================
# RECORDING ID VERIFICATION
# ======================================================================

section("RECORDING ID VERIFICATION")

recording_ids = manifest["recording_id"].astype(str)

unique_ids = recording_ids.nunique()

print(f"Unique recording identities: {unique_ids}")

if unique_ids != EXPECTED_TOTAL:
    fail("Recording IDs are not unique.")

print("PASS: All recording identities are unique.")


# ======================================================================
# CLASS VERIFICATION
# ======================================================================

section("CLASS VERIFICATION")

classes = sorted(
    manifest["unified_class"]
    .astype(str)
    .unique()
)

print(f"Number of classes: {len(classes)}")
print(f"Classes: {classes}")

if len(classes) != EXPECTED_CLASSES:
    fail("Unexpected number of classes.")

if set(classes) != set(EXPECTED_CLASS_ORDER):
    fail("Class configuration differs from the verified 13-class setup.")

print("PASS: Exactly the expected 13 classes are present.")


# ======================================================================
# SPLIT VERIFICATION
# ======================================================================

section("SPLIT VERIFICATION")

split_counts = manifest["split"].value_counts().to_dict()

print(f"Split counts: {split_counts}")

expected_splits = {
    "train": EXPECTED_TRAIN,
    "validation": EXPECTED_VALIDATION,
    "test": EXPECTED_TEST,
}

for split_name, expected_count in expected_splits.items():

    actual_count = int(split_counts.get(split_name, 0))

    print(
        f"{split_name}: actual={actual_count}, "
        f"expected={expected_count}"
    )

    if actual_count != expected_count:
        fail(
            f"Incorrect {split_name} count."
        )

print("PASS: Fixed experimental split verified.")


# ======================================================================
# RECORDING ISOLATION
# ======================================================================

section("RECORDING ISOLATION VERIFICATION")

split_ids = {}

for split_name in expected_splits:
    split_ids[split_name] = set(
        manifest.loc[
            manifest["split"] == split_name,
            "recording_id"
        ].astype(str)
    )

if split_ids["train"] & split_ids["validation"]:
    fail("Train/validation recording overlap detected.")

if split_ids["train"] & split_ids["test"]:
    fail("Train/test recording overlap detected.")

if split_ids["validation"] & split_ids["test"]:
    fail("Validation/test recording overlap detected.")

print(
    "PASS: No recording overlap between "
    "train, validation and test."
)

print("PASS: Recording isolation verified.")


# ======================================================================
# AUDIO PATH VERIFICATION
# ======================================================================

section("RESOLVING AUDIO INPUT PATHS")

resolved_paths = []

missing_paths = []

for index, row in manifest.iterrows():

    path = locate_audio_path(row)

    if path is None:
        missing_paths.append(
            str(row["recording_id"])
        )
    else:
        resolved_paths.append(path)

    if (index + 1) % 250 == 0 or index + 1 == len(manifest):
        print(
            f"Audio path verification progress: "
            f"{index + 1}/{len(manifest)}"
        )

if missing_paths:
    fail(
        f"Could not resolve {len(missing_paths)} "
        "experimental audio/cache files."
    )

print(
    f"PASS: All {len(resolved_paths)} "
    "experimental audio/cache paths resolved."
)


# ======================================================================
# FEATURE EXTRACTION FUNCTION
# ======================================================================

def load_waveform(path: Path) -> np.ndarray:
    """
    Load waveform and prepare it for AST.

    If the path is a .npy cache, the cache is expected to already be
    16 kHz mono according to the verified YAMNet Embeddings preprocessing protocol.

    If the path is an audio file, librosa performs the model-specific
    conversion to 16 kHz mono in memory only.
    """

    if path.suffix.lower() == ".npy":

        waveform = np.load(
            path,
            mmap_mode="r"
        )

        waveform = np.asarray(
            waveform,
            dtype=np.float32
        )

        if waveform.ndim != 1:
            waveform = np.squeeze(waveform)

        if waveform.ndim != 1:
            fail(
                f"Expected mono waveform for {path}, "
                f"got shape {waveform.shape}."
            )

        return waveform

    waveform, sample_rate = librosa.load(
        str(path),
        sr=16000,
        mono=True
    )

    return np.asarray(
        waveform,
        dtype=np.float32
    )


def extract_ast_embedding(
    waveform: np.ndarray
) -> np.ndarray:

    inputs = feature_extractor(
        waveform,
        sampling_rate=16000,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.inference_mode():

        outputs = ast_model.base_model(
            **inputs,
            output_hidden_states=False,
            return_dict=True
        )

        hidden = outputs.last_hidden_state

        # Mean pooling over AST tokens.
        embedding = hidden.mean(
            dim=1
        ).squeeze(0)

    embedding = (
        embedding
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32)
    )

    return embedding


# ======================================================================
# TEST ONE AST EXTRACTION
# ======================================================================

section("AST FEATURE EXTRACTION SANITY TEST")

sample_path = resolved_paths[0]

print(f"Sample input: {sample_path}")

sample_waveform = load_waveform(sample_path)

print(
    f"Sample waveform shape: {sample_waveform.shape}"
)
print(
    f"Sample waveform dtype: {sample_waveform.dtype}"
)

sample_embedding = extract_ast_embedding(
    sample_waveform
)

print(
    f"Sample AST embedding shape: "
    f"{sample_embedding.shape}"
)

print(
    f"Sample AST embedding dtype: "
    f"{sample_embedding.dtype}"
)

if sample_embedding.shape != (
    EXPECTED_AST_DIMENSION,
):
    fail(
        "AST mean-pooled representation does not "
        "have 768 dimensions."
    )

finite_check(
    sample_embedding,
    "Sample AST embedding"
)

print(
    "PASS: AST feature extraction sanity test completed."
)


# ======================================================================
# PREPARE SPLIT TABLES
# ======================================================================

section("CREATING TRAIN / VALIDATION / TEST TABLES")

train_df = manifest[
    manifest["split"] == "train"
].reset_index(drop=True)

validation_df = manifest[
    manifest["split"] == "validation"
].reset_index(drop=True)

test_df = manifest[
    manifest["split"] == "test"
].reset_index(drop=True)

print(f"Training recordings: {len(train_df)}")
print(f"Validation recordings: {len(validation_df)}")
print(f"Test recordings: {len(test_df)}")

if len(train_df) != EXPECTED_TRAIN:
    fail("Training split count mismatch.")

if len(validation_df) != EXPECTED_VALIDATION:
    fail("Validation split count mismatch.")

if len(test_df) != EXPECTED_TEST:
    fail("Test split count mismatch.")

print("PASS: Split datasets verified.")


# ======================================================================
# AST FEATURE EXTRACTION
# ======================================================================

section("EXTRACTING AST REPRESENTATIONS")

feature_manifest_rows = []

split_frames = [
    ("train", train_df),
    ("validation", validation_df),
    ("test", test_df),
]

for split_name, split_df in split_frames:

    split_feature_dir = (
        FEATURE_DIR / split_name
    )

    split_feature_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print(
        f"\nExtracting {split_name} AST representations..."
    )

    for index, row in split_df.iterrows():

        recording_id = str(
            row["recording_id"]
        )

        input_path = locate_audio_path(row)

        if input_path is None:
            fail(
                f"Unable to resolve audio for "
                f"recording {recording_id}."
            )

        waveform = load_waveform(
            input_path
        )

        embedding = extract_ast_embedding(
            waveform
        )

        if embedding.shape != (
            EXPECTED_AST_DIMENSION,
        ):
            fail(
                f"Unexpected AST embedding shape for "
                f"{recording_id}: {embedding.shape}"
            )

        finite_check(
            embedding,
            f"AST embedding {recording_id}"
        )

        output_path = (
            split_feature_dir
            / f"{recording_id}.npy"
        )

        np.save(
            output_path,
            embedding
        )

        feature_manifest_rows.append(
            {
                "recording_id": recording_id,
                "source_filename": (
                    row["source_filename"]
                    if "source_filename" in row
                    else ""
                ),
                "unified_class": str(
                    row["unified_class"]
                ),
                "split": split_name,
                "input_path": str(
                    input_path
                ),
                "ast_embedding_path": str(
                    output_path
                ),
                "ast_embedding_dimension": int(
                    embedding.shape[0]
                ),
                "ast_embedding_pooling": (
                    "mean_pool_last_hidden_state"
                ),
                "embedding_min": float(
                    np.min(embedding)
                ),
                "embedding_max": float(
                    np.max(embedding)
                ),
                "embedding_mean": float(
                    np.mean(embedding)
                ),
                "embedding_std": float(
                    np.std(embedding)
                ),
                "status": "ok",
            }
        )

        del waveform
        del embedding

        if (
            (index + 1) % 50 == 0
            or index + 1 == len(split_df)
        ):
            print(
                f"AST extraction progress: "
                f"{index + 1}/{len(split_df)}"
            )

        if (index + 1) % 100 == 0:
            gc.collect()

feature_manifest = pd.DataFrame(
    feature_manifest_rows
)

if len(feature_manifest) != EXPECTED_TOTAL:
    fail(
        "AST feature manifest does not contain "
        "1495 recordings."
    )

feature_manifest_path = (
    RESULTS_DIR
    / "ast_feature_manifest.csv"
)

feature_manifest.to_csv(
    feature_manifest_path,
    index=False
)

print(
    f"PASS: AST representations extracted for "
    f"{len(feature_manifest)} recordings."
)

print(
    f"Feature manifest: {feature_manifest_path}"
)


# ======================================================================
# FEATURE MANIFEST VERIFICATION
# ======================================================================

section("AST FEATURE MANIFEST VERIFICATION")

if feature_manifest["recording_id"].nunique() != EXPECTED_TOTAL:
    fail("AST feature manifest contains duplicate recording IDs.")

if set(
    feature_manifest["recording_id"].astype(str)
) != set(
    manifest["recording_id"].astype(str)
):
    fail(
        "AST feature manifest recording IDs do not "
        "match the experimental manifest."
    )

if set(
    feature_manifest["unified_class"].astype(str)
) != set(EXPECTED_CLASS_ORDER):
    fail("AST feature manifest class configuration mismatch.")

for split_name, expected_count in expected_splits.items():

    actual = int(
        (
            feature_manifest["split"]
            == split_name
        ).sum()
    )

    if actual != expected_count:
        fail(
            f"AST feature manifest {split_name} count "
            f"mismatch."
        )

print(
    "PASS: AST feature manifest matches the fixed "
    "experimental dataset."
)


# ======================================================================
# DISK-BACKED FEATURE LOADER
# ======================================================================

def load_embeddings_memmap(
    dataframe: pd.DataFrame,
    path_column: str,
    split_name: str
):

    n = len(dataframe)
    d = EXPECTED_AST_DIMENSION

    memmap_path = (
        MEMMAP_DIR
        / f"ast_baseline_{split_name}_embeddings.dat"
    )

    if memmap_path.exists():
        try:
            memmap_path.unlink()
        except PermissionError:
            pass

    X = np.memmap(
        memmap_path,
        dtype=np.float32,
        mode="w+",
        shape=(n, d)
    )

    print()
    print(
        f"Loading {split_name} AST embeddings..."
    )
    print(f"Number of recordings: {n}")
    print(f"Embedding dimension: {d}")
    print(
        f"Disk-backed feature matrix size: "
        f"{(n * d * 4) / (1024 ** 2):.2f} MB"
    )
    print(f"Storage: {memmap_path}")

    for index, row in dataframe.iterrows():

        path = Path(
            str(row[path_column])
        )

        if not path.exists():
            fail(
                f"AST embedding missing: {path}"
            )

        embedding = np.load(
            path
        )

        embedding = np.asarray(
            embedding,
            dtype=np.float32
        ).reshape(-1)

        if embedding.shape != (d,):
            fail(
                f"Unexpected embedding shape at {path}: "
                f"{embedding.shape}"
            )

        if not np.all(
            np.isfinite(embedding)
        ):
            fail(
                f"Non-finite embedding detected: {path}"
            )

        X[index] = embedding

        if (
            (index + 1) % 100 == 0
            or index + 1 == n
        ):
            print(
                f"Embedding loading progress: "
                f"{index + 1}/{n}"
            )

    X.flush()

    print(
        f"Loaded matrix shape: {X.shape}"
    )
    print(
        f"Loaded matrix dtype: {X.dtype}"
    )

    return X, memmap_path


# ======================================================================
# LABEL ENCODING
# ======================================================================

section("ENCODING CLASS LABELS")

class_to_index = {
    name: index
    for index, name in enumerate(
        EXPECTED_CLASS_ORDER
    )
}

for index, class_name in enumerate(
    EXPECTED_CLASS_ORDER
):
    print(f"{index}: {class_name}")


def encode_labels(dataframe):
    labels = []

    for value in dataframe["unified_class"]:
        value = str(value)

        if value not in class_to_index:
            fail(
                f"Unknown class label: {value}"
            )

        labels.append(
            class_to_index[value]
        )

    return np.asarray(
        labels,
        dtype=np.int64
    )


y_train = encode_labels(train_df)
y_validation = encode_labels(validation_df)
y_test = encode_labels(test_df)

print("PASS: Class labels encoded.")


# ======================================================================
# LOAD TRAINING FEATURES
# ======================================================================

section("LOADING TRAINING AST EMBEDDINGS")

train_feature_df = feature_manifest[
    feature_manifest["split"] == "train"
].reset_index(drop=True)

X_train, train_memmap_path = (
    load_embeddings_memmap(
        train_feature_df,
        "ast_embedding_path",
        "train"
    )
)

print("PASS: Training AST embeddings loaded successfully.")


# ======================================================================
# LOAD VALIDATION FEATURES
# ======================================================================

section("LOADING VALIDATION AST EMBEDDINGS")

validation_feature_df = feature_manifest[
    feature_manifest["split"] == "validation"
].reset_index(drop=True)

X_validation, validation_memmap_path = (
    load_embeddings_memmap(
        validation_feature_df,
        "ast_embedding_path",
        "validation"
    )
)

print(
    "PASS: Validation AST embeddings loaded successfully."
)


# ======================================================================
# NUMERICAL VERIFICATION
# ======================================================================

section("AST DATASET NUMERICAL VERIFICATION")

train_min = float(np.min(X_train))
train_max = float(np.max(X_train))

validation_min = float(
    np.min(X_validation)
)
validation_max = float(
    np.max(X_validation)
)

print(
    f"Training minimum: {train_min:.6f}"
)
print(
    f"Training maximum: {train_max:.6f}"
)
print(
    f"Validation minimum: {validation_min:.6f}"
)
print(
    f"Validation maximum: {validation_max:.6f}"
)

finite_check(
    X_train,
    "Training AST embeddings"
)

finite_check(
    X_validation,
    "Validation AST embeddings"
)

print(
    "PASS: Training and validation AST embeddings "
    "are numerically valid."
)


# ======================================================================
# STANDARDIZATION
# ======================================================================

section("FEATURE STANDARDIZATION")

print(
    "Fitting StandardScaler using TRAINING data only..."
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(
    X_train
)

print(
    "Transforming validation data..."
)

X_validation_scaled = scaler.transform(
    X_validation
)

finite_check(
    X_train_scaled,
    "Standardized training features"
)

finite_check(
    X_validation_scaled,
    "Standardized validation features"
)

print(
    "PASS: Feature standardization completed "
    "using training data only."
)


# ======================================================================
# CLASSIFIER DEFINITIONS
# ======================================================================

section("TRAINING BASELINE CLASSIFIERS")

models = {
    "logistic_regression": LogisticRegression(
        max_iter=3000,
        random_state=RANDOM_STATE
    ),

    "linear_svm": LinearSVC(
        max_iter=10000,
        random_state=RANDOM_STATE
    ),

    "rbf_svm": SVC(
        kernel="rbf",
        random_state=RANDOM_STATE
    ),

    "knn": KNeighborsClassifier(
        n_neighbors=5
    ),
}

trained_models = {}
training_times = {}

for model_name, model in models.items():

    print()
    print("-" * 70)
    print(
        f"MODEL: {model_name}"
    )
    print("-" * 70)

    start = time.perf_counter()

    model.fit(
        X_train_scaled,
        y_train
    )

    elapsed = (
        time.perf_counter()
        - start
    )

    trained_models[model_name] = model
    training_times[model_name] = elapsed

    print(
        f"Training time: {elapsed:.4f} seconds"
    )
    print(
        f"PASS: {model_name} trained."
    )


# ======================================================================
# VALIDATION EVALUATION
# ======================================================================

section("VALIDATION SET EVALUATION")

validation_rows = []

validation_predictions = {}

for model_name, model in trained_models.items():

    print()
    print("-" * 70)
    print(
        f"Evaluating: {model_name}"
    )
    print("-" * 70)

    start = time.perf_counter()

    predictions = model.predict(
        X_validation_scaled
    )

    inference_time = (
        time.perf_counter()
        - start
    )

    validation_predictions[
        model_name
    ] = predictions

    accuracy = accuracy_score(
        y_validation,
        predictions
    )

    balanced_accuracy = (
        balanced_accuracy_score(
            y_validation,
            predictions
        )
    )

    macro_precision = (
        precision_score(
            y_validation,
            predictions,
            average="macro",
            zero_division=0
        )
    )

    macro_recall = (
        recall_score(
            y_validation,
            predictions,
            average="macro",
            zero_division=0
        )
    )

    macro_f1 = f1_score(
        y_validation,
        predictions,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_validation,
        predictions,
        average="weighted",
        zero_division=0
    )

    print(
        f"Accuracy           : {accuracy:.6f}"
    )
    print(
        f"Balanced Accuracy  : {balanced_accuracy:.6f}"
    )
    print(
        f"Macro Precision    : {macro_precision:.6f}"
    )
    print(
        f"Macro Recall       : {macro_recall:.6f}"
    )
    print(
        f"Macro F1           : {macro_f1:.6f}"
    )
    print(
        f"Weighted F1        : {weighted_f1:.6f}"
    )
    print(
        f"Inference time     : {inference_time:.6f} seconds"
    )

    validation_rows.append(
        {
            "model": model_name,
            "split": "validation",
            "accuracy": accuracy,
            "balanced_accuracy": balanced_accuracy,
            "macro_precision": macro_precision,
            "macro_recall": macro_recall,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "n_samples": len(y_validation),
            "training_seconds": training_times[
                model_name
            ],
            "inference_seconds": inference_time,
        }
    )

validation_results = pd.DataFrame(
    validation_rows
)

validation_results = validation_results.sort_values(
    "macro_f1",
    ascending=False
).reset_index(drop=True)

validation_results_path = (
    RESULTS_DIR
    / "validation_results.csv"
)

validation_results.to_csv(
    validation_results_path,
    index=False
)

print()
print(validation_results.to_string(index=False))
print(
    "PASS: Validation results saved."
)


# ======================================================================
# MODEL SELECTION
# ======================================================================

section("MODEL SELECTION")

best_row = validation_results.iloc[0]

selected_model_name = str(
    best_row["model"]
)

selected_model = trained_models[
    selected_model_name
]

selected_validation_macro_f1 = float(
    best_row["macro_f1"]
)

selected_validation_accuracy = float(
    best_row["accuracy"]
)

print(
    f"Selected model: {selected_model_name}"
)

print(
    "Selection criterion: highest validation macro F1"
)

print(
    f"Validation macro F1: "
    f"{selected_validation_macro_f1:.6f}"
)

print(
    f"Validation accuracy: "
    f"{selected_validation_accuracy:.6f}"
)

print(
    "PASS: Best AST baseline model selected "
    "using validation data only."
)


# ======================================================================
# LOAD TEST EMBEDDINGS
# ======================================================================

section("LOADING TEST AST EMBEDDINGS")

print(
    "IMPORTANT: Test AST embeddings are being "
    "loaded only after model selection."
)

test_feature_df = feature_manifest[
    feature_manifest["split"] == "test"
].reset_index(drop=True)

X_test, test_memmap_path = (
    load_embeddings_memmap(
        test_feature_df,
        "ast_embedding_path",
        "test"
    )
)

print(
    "PASS: Test AST embeddings loaded after "
    "validation-based model selection."
)


# ======================================================================
# TEST STANDARDIZATION
# ======================================================================

section("STANDARDIZING TEST AST EMBEDDINGS")

X_test_scaled = scaler.transform(
    X_test
)

finite_check(
    X_test_scaled,
    "Standardized test AST features"
)

print(
    "PASS: Test AST embeddings transformed "
    "using training-fitted scaler."
)


# ======================================================================
# FINAL TEST EVALUATION
# ======================================================================

section("FINAL TEST SET EVALUATION")

print(
    f"Final selected model: "
    f"{selected_model_name}"
)

print(
    f"Test recordings: {len(y_test)}"
)

print(
    "Test evaluation is being performed exactly "
    "once for the selected baseline."
)

start = time.perf_counter()

test_predictions = selected_model.predict(
    X_test_scaled
)

test_inference_time = (
    time.perf_counter()
    - start
)

test_accuracy = accuracy_score(
    y_test,
    test_predictions
)

test_balanced_accuracy = (
    balanced_accuracy_score(
        y_test,
        test_predictions
    )
)

test_macro_precision = (
    precision_score(
        y_test,
        test_predictions,
        average="macro",
        zero_division=0
    )
)

test_macro_recall = (
    recall_score(
        y_test,
        test_predictions,
        average="macro",
        zero_division=0
    )
)

test_macro_f1 = f1_score(
    y_test,
    test_predictions,
    average="macro",
    zero_division=0
)

test_weighted_f1 = f1_score(
    y_test,
    test_predictions,
    average="weighted",
    zero_division=0
)

print(
    f"Test Accuracy: {test_accuracy:.6f}"
)
print(
    f"Test Balanced Accuracy: "
    f"{test_balanced_accuracy:.6f}"
)
print(
    f"Test Macro Precision: "
    f"{test_macro_precision:.6f}"
)
print(
    f"Test Macro Recall: "
    f"{test_macro_recall:.6f}"
)
print(
    f"Test Macro F1: "
    f"{test_macro_f1:.6f}"
)
print(
    f"Test Weighted F1: "
    f"{test_weighted_f1:.6f}"
)
print(
    f"Test inference time: "
    f"{test_inference_time:.6f} seconds"
)

test_results = pd.DataFrame(
    [
        {
            "model": selected_model_name,
            "split": "test",
            "accuracy": test_accuracy,
            "balanced_accuracy": test_balanced_accuracy,
            "macro_precision": test_macro_precision,
            "macro_recall": test_macro_recall,
            "macro_f1": test_macro_f1,
            "weighted_f1": test_weighted_f1,
            "n_samples": len(y_test),
            "inference_seconds": test_inference_time,
        }
    ]
)

test_results_path = (
    RESULTS_DIR
    / "test_results.csv"
)

test_results.to_csv(
    test_results_path,
    index=False
)

print(
    "PASS: Test result saved."
)


# ======================================================================
# CONFUSION MATRIX
# ======================================================================

section("CREATING TEST CONFUSION MATRIX")

cm = confusion_matrix(
    y_test,
    test_predictions,
    labels=list(range(EXPECTED_CLASSES))
)

if cm.shape != (
    EXPECTED_CLASSES,
    EXPECTED_CLASSES
):
    fail(
        "Unexpected confusion matrix shape."
    )

cm_df = pd.DataFrame(
    cm,
    index=EXPECTED_CLASS_ORDER,
    columns=EXPECTED_CLASS_ORDER
)

cm_path = (
    RESULTS_DIR
    / "test_confusion_matrix.csv"
)

cm_df.to_csv(cm_path)

print(
    f"Confusion matrix shape: {cm.shape}"
)

print(
    "PASS: Test confusion matrix saved."
)


# ======================================================================
# CLASSIFICATION REPORT
# ======================================================================

section("CREATING TEST CLASSIFICATION REPORT")

report = classification_report(
    y_test,
    test_predictions,
    labels=list(range(EXPECTED_CLASSES)),
    target_names=EXPECTED_CLASS_ORDER,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

report_path = (
    RESULTS_DIR
    / "test_classification_report.csv"
)

report_df.to_csv(report_path)

print(
    "PASS: Test classification report saved."
)


# ======================================================================
# CLASS-WISE TEST PERFORMANCE
# ======================================================================

section("CLASS-WISE TEST PERFORMANCE")

classwise_rows = []

for class_index, class_name in enumerate(
    EXPECTED_CLASS_ORDER
):

    mask = y_test == class_index

    total = int(
        np.sum(mask)
    )

    correct = int(
        np.sum(
            test_predictions[mask]
            == class_index
        )
    )

    class_accuracy = (
        correct / total
        if total > 0
        else 0.0
    )

    classwise_rows.append(
        {
            "class_index": class_index,
            "class": class_name,
            "correct": correct,
            "total": total,
            "class_accuracy": class_accuracy,
        }
    )

classwise_df = pd.DataFrame(
    classwise_rows
)

classwise_path = (
    RESULTS_DIR
    / "test_classwise_performance.csv"
)

classwise_df.to_csv(
    classwise_path,
    index=False
)

print(
    classwise_df.to_string(index=False)
)

print(
    "PASS: Class-wise test performance saved."
)


# ======================================================================
# SUMMARY
# ======================================================================

section("CALCULATING AST Baseline SUMMARY")

summary = pd.DataFrame(
    [
        {
            "project": "EcoSense-AI v2",
            "step": 27,
            "experiment": (
                "AST Baseline Feature Extraction "
                "& Classification"
            ),
            "total_recordings": EXPECTED_TOTAL,
            "train_recordings": EXPECTED_TRAIN,
            "validation_recordings": EXPECTED_VALIDATION,
            "test_recordings": EXPECTED_TEST,
            "number_of_classes": EXPECTED_CLASSES,
            "representation": (
                "Pretrained AST last-hidden-state "
                "mean-pooled embedding"
            ),
            "checkpoint": AST_CHECKPOINT,
            "embedding_dimension": EXPECTED_AST_DIMENSION,
            "embedding_pooling": (
                "mean_pool_last_hidden_state"
            ),
            "ast_total_parameters": total_parameters,
            "ast_trainable_parameters": (
                trainable_parameters
            ),
            "selected_model": selected_model_name,
            "validation_accuracy": (
                selected_validation_accuracy
            ),
            "validation_macro_f1": (
                selected_validation_macro_f1
            ),
            "validation_balanced_accuracy": float(
                best_row["balanced_accuracy"]
            ),
            "validation_macro_precision": float(
                best_row["macro_precision"]
            ),
            "validation_macro_recall": float(
                best_row["macro_recall"]
            ),
            "validation_weighted_f1": float(
                best_row["weighted_f1"]
            ),
            "test_accuracy": test_accuracy,
            "test_balanced_accuracy": (
                test_balanced_accuracy
            ),
            "test_macro_precision": (
                test_macro_precision
            ),
            "test_macro_recall": (
                test_macro_recall
            ),
            "test_macro_f1": test_macro_f1,
            "test_weighted_f1": test_weighted_f1,
            "test_inference_seconds": (
                test_inference_time
            ),
            "random_state": RANDOM_STATE,
            "test_used_for_model_selection": False,
            "test_used_for_training": False,
            "standardization_fitted_on_training_only": True,
            "ast_parameters_trained": False,
            "feature_dtype": "float32",
            "feature_storage": "NumPy memmap",
            "fixed_split_verified": True,
            "recording_isolation_verified": True,
            "source_audio_modified": False,
            "existing_yamnet_embeddings_modified": False,
            "existing_logmel_features_modified": False,
        }
    ]
)

summary_path = (
    RESULTS_DIR
    / "ast_baseline_summary.csv"
)

summary.to_csv(
    summary_path,
    index=False
)

if len(summary) != 1:
    fail(
        "AST Baseline summary must contain exactly "
        "one scalar summary row."
    )

finite_check(
    summary.select_dtypes(
        include=[np.number]
    ).values,
    "AST Baseline summary"
)

print(
    "PASS: AST Baseline summary saved successfully."
)


# ======================================================================
# CONFIGURATION
# ======================================================================

section("SAVING AST Baseline CONFIGURATION")

configuration = {
    "project": "EcoSense-AI v2",
    "step": 27,
    "experiment": (
        "AST Baseline Feature Extraction "
        "& Classification"
    ),
    "project_root": str(PROJECT_ROOT),
    "yamnet_embeddings_manifest": str(manifest_path),
    "directory": str(AST_ENVIRONMENT_VERIFICATION_DIR),
    "output_directory": str(AST_BASELINE_DIR),
    "ast_checkpoint": AST_CHECKPOINT,
    "device": str(device),
    "random_state": RANDOM_STATE,
    "total_recordings": EXPECTED_TOTAL,
    "train_recordings": EXPECTED_TRAIN,
    "validation_recordings": EXPECTED_VALIDATION,
    "test_recordings": EXPECTED_TEST,
    "number_of_classes": EXPECTED_CLASSES,
    "classes": EXPECTED_CLASS_ORDER,
    "ast_embedding_dimension": EXPECTED_AST_DIMENSION,
    "ast_embedding_pooling": (
        "mean_pool_last_hidden_state"
    ),
    "feature_dtype": "float32",
    "feature_storage": "NumPy memmap",
    "classifiers": [
        "logistic_regression",
        "linear_svm",
        "rbf_svm",
        "knn",
    ],
    "selection_metric": (
        "validation_macro_f1"
    ),
    "test_evaluation_policy": (
        "single evaluation after model selection"
    ),
    "standardization": (
        "StandardScaler fitted on training data only"
    ),
    "ast_parameters_trained": False,
    "test_used_for_training": False,
    "test_used_for_model_selection": False,
    "source_audio_modified": False,
    "dataset_split_modified": False,
    "yamnet_embeddings_modified": False,
    "logmel_features_modified": False,
}

config_path = (
    CONFIG_DIR
    / "ast_baseline_config.json"
)

save_json(
    configuration,
    config_path
)

print(
    "PASS: AST Baseline configuration saved."
)


# ======================================================================
# FINAL OUTPUT VERIFICATION
# ======================================================================

section("FINAL OUTPUT VERIFICATION")

required_outputs = [
    feature_manifest_path,
    validation_results_path,
    test_results_path,
    cm_path,
    report_path,
    classwise_path,
    summary_path,
    config_path,
]

for path in required_outputs:

    if not path.exists():
        fail(
            f"Required output missing: {path}"
        )

    print(
        f"PASS: Output file exists: {path.name}"
    )

if len(summary) != 1:
    fail(
        "Summary does not contain exactly one row."
    )

if len(classwise_df) != EXPECTED_CLASSES:
    fail(
        "Class-wise results do not contain all 13 classes."
    )

if len(validation_results) != 4:
    fail(
        "Validation results do not contain all four classifiers."
    )

if len(test_results) != 1:
    fail(
        "Test results must contain exactly one selected model."
    )

print(
    "PASS: All AST Baseline output files verified."
)


# ======================================================================
# CLEANUP
# ======================================================================

section("FLUSHING TEMPORARY FEATURE STORAGE")

for memmap_object in [
    X_train,
    X_validation,
    X_test,
]:

    try:
        memmap_object.flush()
    except Exception:
        pass

print(
    "PASS: Temporary disk-backed feature matrices flushed."
)


# ======================================================================
# FINAL RESULT
# ======================================================================

section("AST Baseline FINAL RESULT")

print(
    "PASS: YAMNet Embeddings experimental manifest loaded."
)

print(
    "PASS: Exactly 1495 recordings verified."
)

print(
    "PASS: Fixed split verified: "
    "988 train / 247 validation / 260 test."
)

print(
    "PASS: Recording identity verified."
)

print(
    "PASS: No recording overlap between splits."
)

print(
    "PASS: AST checkpoint verified: "
    f"{AST_CHECKPOINT}"
)

print(
    "PASS: AST representations extracted."
)

print(
    "PASS: AST representation dimension: 768."
)

print(
    "PASS: AST parameters remained frozen."
)

print(
    "PASS: Standardization fitted using training data only."
)

print(
    "PASS: Baseline classifiers trained."
)

print(
    "PASS: Model selection performed using validation "
    "Macro F1 only."
)

print(
    f"PASS: Selected model: {selected_model_name}"
)

print(
    f"PASS: Validation Macro F1: "
    f"{selected_validation_macro_f1:.6f}"
)

print(
    f"PASS: Final Test Accuracy: "
    f"{test_accuracy:.6f}"
)

print(
    f"PASS: Final Test Macro F1: "
    f"{test_macro_f1:.6f}"
)

print(
    "PASS: Test recordings were not used for "
    "model selection."
)

print(
    "PASS: Test recordings were not used for training."
)

print(
    "PASS: Test set evaluated only after model selection."
)

print(
    "PASS: Existing dataset and feature artifacts "
    "were not modified."
)

print()
print("Output directory:")
print(AST_BASELINE_DIR)

print()
print("AST feature manifest:")
print(feature_manifest_path)

print()
print("Validation results:")
print(validation_results_path)

print()
print("Test results:")
print(test_results_path)

print()
print("Confusion matrix:")
print(cm_path)

print()
print("Classification report:")
print(report_path)

print()
print("Class-wise performance:")
print(classwise_path)

print()
print("Summary:")
print(summary_path)

print()
print("Configuration:")
print(config_path)

print()
print("AST Baseline is complete.")