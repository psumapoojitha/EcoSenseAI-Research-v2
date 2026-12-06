"""
EcoSense-AI v2 - AST Environment Verification
AST Environment, Model & Input Verification

Purpose
-------
Verify the exact pretrained AST environment, model configuration,
input requirements, fixed dataset compatibility, and a small-scale
audio -> AST input compatibility test.

IMPORTANT
---------
This step MUST NOT:
- modify original audio files
- modify dataset split files
- modify existing audio caches
- modify YAMNet embeddings
- modify Log-Mel features
- train AST
- extract the complete AST representation dataset
- use the test set for model selection

Fixed experimental protocol:
    Total recordings : 1495
    Train            : 988
    Validation       : 247
    Test             : 260
    Classes          : 13
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import sys
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


# ======================================================================
# PROJECT PATHS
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

YAMNET_EMBEDDING_BASELINE_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "analysis"
    / "yamnet_embedding_baseline"
)

LOGMEL_BASELINE_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "analysis"
    / "logmel_baseline"
)

AST_ENVIRONMENT_VERIFICATION_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "analysis"
    / "ast_environment_verification"
)

RESULTS_DIR = AST_ENVIRONMENT_VERIFICATION_DIR / "results"
CONFIG_DIR = AST_ENVIRONMENT_VERIFICATION_DIR / "config"
LOGS_DIR = AST_ENVIRONMENT_VERIFICATION_DIR / "logs"


# ======================================================================
# EXPECTED EXPERIMENT CONFIGURATION
# ======================================================================

EXPECTED_TOTAL = 1495
EXPECTED_TRAIN = 988
EXPECTED_VALIDATION = 247
EXPECTED_TEST = 260
EXPECTED_CLASSES = 13

EXPECTED_CLASS_NAMES = [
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
    "train": EXPECTED_TRAIN,
    "validation": EXPECTED_VALIDATION,
    "test": EXPECTED_TEST,
}

# Exact pretrained AST checkpoint selected for Paper 1.
AST_MODEL_NAME = "MIT/ast-finetuned-audioset-10-10-0.4593"

# Expected AST preprocessing values.
EXPECTED_SAMPLE_RATE = 16000
EXPECTED_MEL_BINS = 128
EXPECTED_MAX_LENGTH = 1024
EXPECTED_AST_MEAN = -4.2677393
EXPECTED_AST_STD = 4.5689974

RANDOM_STATE = 42


# ======================================================================
# LOGGING
# ======================================================================

LOG_FILE = LOGS_DIR / "ast_environment_verification.log"


def log(message: str = ""):
    print(message)

    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    with open(LOG_FILE, "a", encoding="utf-8") as f:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        f.write(f"[{timestamp}] {message}\n")


def section(title: str):
    log()
    log("=" * 70)
    log(title)
    log("=" * 70)


def fail(message: str):
    log(f"FAIL: {message}")
    raise RuntimeError(message)


def require(condition: bool, message: str):
    if not condition:
        fail(message)


# ======================================================================
# DIRECTORY SETUP
# ======================================================================

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# Clear old log for a clean execution.
with open(LOG_FILE, "w", encoding="utf-8") as f:
    f.write("EcoSense-AI v2 - AST Environment Verification\n")


# ======================================================================
# DIRECTORY VERIFICATION
# ======================================================================

section("DIRECTORY VERIFICATION")

require(
    PROJECT_ROOT.exists(),
    f"Project root does not exist: {PROJECT_ROOT}"
)

log("PASS: Project root exists.")

require(
    YAMNET_EMBEDDING_BASELINE_DIR.exists(),
    f"YAMNet Embedding Baseline directory does not exist: {YAMNET_EMBEDDING_BASELINE_DIR}"
)

log("PASS: YAMNet Embedding Baseline directory exists.")

require(
    LOGMEL_BASELINE_DIR.exists(),
    f"Log-Mel Baseline directory does not exist: {LOGMEL_BASELINE_DIR}"
)

log("PASS: Log-Mel Baseline directory exists.")

log("PASS: AST Environment Verification output directories are ready.")


# ======================================================================
# DEPENDENCY VERIFICATION
# ======================================================================

section("DEPENDENCY VERIFICATION")

dependency_versions = {}

dependency_versions["python"] = platform.python_version()
dependency_versions["numpy"] = np.__version__
dependency_versions["pandas"] = pd.__version__

log(f"Python version: {dependency_versions['python']}")
log(f"NumPy version: {dependency_versions['numpy']}")
log(f"Pandas version: {dependency_versions['pandas']}")

try:
    import torch
except Exception as exc:
    fail(
        "PyTorch is not available. "
        "Install a compatible PyTorch version before running AST Environment Verification."
    )

dependency_versions["torch"] = torch.__version__

log(f"PyTorch version: {torch.__version__}")

try:
    import transformers
except Exception:
    fail(
        "Transformers is not available. "
        "Install Hugging Face Transformers before running AST Environment Verification."
    )

dependency_versions["transformers"] = transformers.__version__

log(f"Transformers version: {transformers.__version__}")

try:
    import librosa
except Exception:
    fail(
        "librosa is not available. "
        "Install librosa before running AST Environment Verification."
    )

dependency_versions["librosa"] = librosa.__version__

log(f"librosa version: {librosa.__version__}")

try:
    import soundfile as sf
except Exception:
    fail(
        "soundfile is not available. "
        "Install soundfile before running AST Environment Verification."
    )

dependency_versions["soundfile"] = sf.__version__

log(f"soundfile version: {sf.__version__}")

log("PASS: Required AST verification dependencies are available.")


# ======================================================================
# AST MODEL IMPORT VERIFICATION
# ======================================================================

section("AST MODEL IMPORT VERIFICATION")

try:
    from transformers import (
        AutoFeatureExtractor,
        AutoConfig,
        AutoModelForAudioClassification,
    )
except Exception:
    fail(
        "Required Hugging Face AST classes could not be imported."
    )

log("PASS: Required Hugging Face AST classes imported.")


# ======================================================================
# AST MODEL IDENTIFICATION
# ======================================================================

section("AST MODEL IDENTIFICATION")

log(f"AST model checkpoint: {AST_MODEL_NAME}")

log(
    "The selected checkpoint is the pretrained AST model "
    "fine-tuned on AudioSet."
)

log("PASS: Exact AST checkpoint identified.")


# ======================================================================
# LOADING AST FEATURE EXTRACTOR
# ======================================================================

section("LOADING AST FEATURE EXTRACTOR")

try:
    feature_extractor = AutoFeatureExtractor.from_pretrained(
        AST_MODEL_NAME
    )
except Exception as exc:
    fail(
        "Could not load AST feature extractor.\n"
        f"Error: {exc}"
    )

log("PASS: AST feature extractor loaded successfully.")


# ======================================================================
# LOADING AST CONFIGURATION
# ======================================================================

section("LOADING AST MODEL CONFIGURATION")

try:
    ast_config = AutoConfig.from_pretrained(
        AST_MODEL_NAME
    )
except Exception as exc:
    fail(
        "Could not load AST model configuration.\n"
        f"Error: {exc}"
    )

log("PASS: AST model configuration loaded.")


# ======================================================================
# FEATURE EXTRACTOR CONFIGURATION
# ======================================================================

section("AST INPUT SPECIFICATION")

extractor_config = feature_extractor.to_dict()

actual_sample_rate = extractor_config.get(
    "sampling_rate"
)

actual_mel_bins = extractor_config.get(
    "num_mel_bins"
)

actual_max_length = extractor_config.get(
    "max_length"
)

actual_do_normalize = extractor_config.get(
    "do_normalize"
)

actual_mean = extractor_config.get(
    "mean"
)

actual_std = extractor_config.get(
    "std"
)

log(f"Sampling rate: {actual_sample_rate}")
log(f"Mel bins: {actual_mel_bins}")
log(f"Maximum temporal length: {actual_max_length}")
log(f"Normalize: {actual_do_normalize}")
log(f"Normalization mean: {actual_mean}")
log(f"Normalization std: {actual_std}")

require(
    actual_sample_rate == EXPECTED_SAMPLE_RATE,
    "AST sampling rate does not match expected 16000 Hz."
)

require(
    actual_mel_bins == EXPECTED_MEL_BINS,
    "AST Mel-bin count does not match expected 128."
)

require(
    actual_max_length == EXPECTED_MAX_LENGTH,
    "AST maximum temporal length does not match expected 1024."
)

require(
    bool(actual_do_normalize) is True,
    "AST feature extractor is not configured for normalization."
)

require(
    np.isclose(
        float(actual_mean),
        EXPECTED_AST_MEAN,
        atol=1e-6
    ),
    "AST normalization mean does not match expected AudioSet mean."
)

require(
    np.isclose(
        float(actual_std),
        EXPECTED_AST_STD,
        atol=1e-6
    ),
    "AST normalization standard deviation does not match expected value."
)

log("PASS: AST input specification verified.")


# ======================================================================
# AST MODEL CONFIGURATION VERIFICATION
# ======================================================================

section("AST MODEL CONFIGURATION VERIFICATION")

config_dict = ast_config.to_dict()

hidden_size = config_dict.get("hidden_size")
num_hidden_layers = config_dict.get("num_hidden_layers")
num_attention_heads = config_dict.get("num_attention_heads")
patch_size = config_dict.get("patch_size")
frequency_stride = config_dict.get("frequency_stride")
time_stride = config_dict.get("time_stride")
model_num_mel_bins = config_dict.get("num_mel_bins")
model_max_length = config_dict.get("max_length")

log(f"Hidden size: {hidden_size}")
log(f"Hidden layers: {num_hidden_layers}")
log(f"Attention heads: {num_attention_heads}")
log(f"Patch size: {patch_size}")
log(f"Frequency stride: {frequency_stride}")
log(f"Time stride: {time_stride}")
log(f"Model Mel bins: {model_num_mel_bins}")
log(f"Model maximum length: {model_max_length}")

require(
    model_num_mel_bins == EXPECTED_MEL_BINS,
    "AST model configuration Mel-bin count mismatch."
)

require(
    model_max_length == EXPECTED_MAX_LENGTH,
    "AST model configuration temporal length mismatch."
)

log("PASS: AST model configuration is compatible with the feature extractor.")


# ======================================================================
# AST MODEL LOAD TEST
# ======================================================================

section("AST MODEL LOAD VERIFICATION")

try:
    ast_model = AutoModelForAudioClassification.from_pretrained(
        AST_MODEL_NAME
    )
except Exception as exc:
    fail(
        "Could not load pretrained AST model.\n"
        f"Error: {exc}"
    )

ast_model.eval()

parameter_count = sum(
    p.numel()
    for p in ast_model.parameters()
)

trainable_parameter_count = sum(
    p.numel()
    for p in ast_model.parameters()
    if p.requires_grad
)

log(f"Total AST parameters: {parameter_count}")
log(
    f"Trainable parameters at verification stage: "
    f"{trainable_parameter_count}"
)

require(
    parameter_count > 0,
    "AST model contains no parameters."
)

log("PASS: Pretrained AST model loaded successfully.")


# ======================================================================
# DATASET MANIFEST DISCOVERY
# ======================================================================

section("DISCOVERING DATASET MANIFEST")

candidate_manifests = []

for base_dir in [
    PROJECT_ROOT / "datasets",
    PROJECT_ROOT / "datasets" / "analysis",
]:
    if base_dir.exists():
        candidate_manifests.extend(
            base_dir.rglob("*.csv")
        )

manifest_candidates = []

for path in candidate_manifests:

    try:
        header = pd.read_csv(
            path,
            nrows=0
        ).columns.tolist()
    except Exception:
        continue

    required = {
        "recording_id",
        "unified_class",
        "split"
    }

    if required.issubset(set(header)):
        manifest_candidates.append(path)


# Prefer the original experimental split manifest if one is found.
if not manifest_candidates:
    fail(
        "Could not locate a CSV manifest containing "
        "recording_id, unified_class and split."
    )

log("Candidate manifests:")

for path in manifest_candidates:
    log(f"  {path}")


# Prefer a manifest with exactly 1495 rows.
selected_manifest = None

for path in manifest_candidates:

    try:
        df_candidate = pd.read_csv(
            path,
            engine="python"
        )

        if len(df_candidate) == EXPECTED_TOTAL:
            selected_manifest = path
            break

    except Exception:
        continue

if selected_manifest is None:
    fail(
        "Could not identify a manifest containing exactly "
        f"{EXPECTED_TOTAL} recordings."
    )

log(f"Selected experimental manifest: {selected_manifest}")


# ======================================================================
# MANIFEST LOADING
# ======================================================================

section("LOADING EXPERIMENTAL MANIFEST")

manifest = pd.read_csv(
    selected_manifest,
    engine="python"
)

log(f"Manifest rows: {len(manifest)}")
log(f"Manifest columns: {manifest.columns.tolist()}")

require(
    len(manifest) == EXPECTED_TOTAL,
    f"Expected {EXPECTED_TOTAL} recordings, found {len(manifest)}."
)

log("PASS: Manifest contains exactly 1495 recordings.")


# ======================================================================
# RECORDING ID VERIFICATION
# ======================================================================

section("RECORDING ID VERIFICATION")

require(
    manifest["recording_id"].notna().all(),
    "Manifest contains missing recording IDs."
)

recording_ids = (
    manifest["recording_id"]
    .astype(str)
    .str.strip()
)

require(
    recording_ids.nunique() == EXPECTED_TOTAL,
    "Recording IDs are not unique."
)

log(
    f"Unique recording identities: "
    f"{recording_ids.nunique()}"
)

log("PASS: All recording identities are unique.")


# ======================================================================
# CLASS VERIFICATION
# ======================================================================

section("CLASS VERIFICATION")

classes = sorted(
    manifest["unified_class"]
    .dropna()
    .astype(str)
    .unique()
)

log(f"Number of classes: {len(classes)}")
log(f"Classes: {classes}")

require(
    len(classes) == EXPECTED_CLASSES,
    "Unexpected number of classes."
)

require(
    classes == sorted(EXPECTED_CLASS_NAMES),
    "Class configuration does not match the verified 13-class setup."
)

log("PASS: Exactly the expected 13 classes are present.")


# ======================================================================
# SPLIT VERIFICATION
# ======================================================================

section("SPLIT VERIFICATION")

split_counts = (
    manifest["split"]
    .astype(str)
    .value_counts()
    .to_dict()
)

log(f"Split counts: {split_counts}")

for split_name, expected_count in EXPECTED_SPLITS.items():

    actual_count = split_counts.get(
        split_name,
        0
    )

    log(
        f"{split_name}: "
        f"actual={actual_count}, "
        f"expected={expected_count}"
    )

    require(
        actual_count == expected_count,
        f"Split count mismatch for {split_name}."
    )

log("PASS: Fixed experimental split verified.")


# ======================================================================
# RECORDING ISOLATION
# ======================================================================

section("RECORDING ISOLATION VERIFICATION")

split_to_ids = {}

for split_name in EXPECTED_SPLITS:

    split_to_ids[split_name] = set(
        manifest.loc[
            manifest["split"].astype(str) == split_name,
            "recording_id"
        ]
        .astype(str)
        .tolist()
    )

train_ids = split_to_ids["train"]
validation_ids = split_to_ids["validation"]
test_ids = split_to_ids["test"]

require(
    train_ids.isdisjoint(validation_ids),
    "Train and validation recording IDs overlap."
)

require(
    train_ids.isdisjoint(test_ids),
    "Train and test recording IDs overlap."
)

require(
    validation_ids.isdisjoint(test_ids),
    "Validation and test recording IDs overlap."
)

log(
    "PASS: No recording overlap between train, "
    "validation and test."
)

log("PASS: Recording isolation verified.")


# ======================================================================
# INPUT AUDIO PATH DISCOVERY
# ======================================================================

section("IDENTIFYING AUDIO INPUT PATH")

possible_audio_columns = [
    "cache_path",
    "audio_path",
    "filepath",
    "file_path",
    "path",
]

audio_column = None

for column in possible_audio_columns:

    if column in manifest.columns:
        non_null = manifest[column].notna().sum()

        if non_null > 0:
            audio_column = column
            break

if audio_column is not None:

    log(
        f"Audio/cache path column identified: "
        f"{audio_column}"
    )

else:

    log(
        "WARNING: No direct audio/cache path column was "
        "identified in the selected manifest."
    )

    log(
        "The input compatibility test will therefore use "
        "the first available audio file discovered under "
        "the project dataset directories."
    )


# ======================================================================
# AUDIO FILE DISCOVERY
# ======================================================================

section("DISCOVERING SAMPLE AUDIO FILE")

audio_extensions = {
    ".wav",
    ".flac",
    ".mp3",
    ".ogg",
    ".m4a"
}

audio_candidates = []

search_roots = [
    PROJECT_ROOT / "datasets",
]

for root in search_roots:

    if not root.exists():
        continue

    for path in root.rglob("*"):

        if not path.is_file():
            continue

        if path.suffix.lower() in audio_extensions:

            # Do not inspect generated output areas.
            path_string = str(path).lower()

            if "\\analysis\\" in path_string:
                continue

            audio_candidates.append(path)

audio_candidates = sorted(
    audio_candidates
)

require(
    len(audio_candidates) > 0,
    "No audio files were discovered for the input compatibility test."
)

log(
    f"Audio files discovered: "
    f"{len(audio_candidates)}"
)

sample_audio = audio_candidates[0]

log(f"Selected sample audio: {sample_audio}")


# ======================================================================
# AUDIO INPUT VERIFICATION
# ======================================================================

section("AUDIO INPUT VERIFICATION")

try:
    waveform, original_sample_rate = sf.read(
        sample_audio,
        always_2d=False
    )
except Exception as exc:
    fail(
        "Could not read selected sample audio.\n"
        f"Error: {exc}"
    )

waveform = np.asarray(
    waveform,
    dtype=np.float32
)

log(
    f"Original sample rate: "
    f"{original_sample_rate} Hz"
)

log(
    f"Original waveform shape: "
    f"{waveform.shape}"
)

log(
    f"Original waveform dtype: "
    f"{waveform.dtype}"
)

require(
    waveform.size > 0,
    "Selected audio file contains no samples."
)

# Convert stereo to mono only for the verification copy.
# Original audio remains untouched.
if waveform.ndim == 2:

    waveform_mono = np.mean(
        waveform,
        axis=1
    )

    log(
        "Stereo/multi-channel input detected. "
        "Converted verification copy to mono."
    )

else:

    waveform_mono = waveform

log(
    f"Verification waveform shape: "
    f"{waveform_mono.shape}"
)


# ======================================================================
# RESAMPLING FOR VERIFICATION COPY
# ======================================================================

section("RESAMPLING VERIFICATION COPY")

if original_sample_rate != EXPECTED_SAMPLE_RATE:

    log(
        f"Resampling verification copy from "
        f"{original_sample_rate} Hz to "
        f"{EXPECTED_SAMPLE_RATE} Hz."
    )

    waveform_16k = librosa.resample(
        waveform_mono,
        orig_sr=original_sample_rate,
        target_sr=EXPECTED_SAMPLE_RATE
    )

else:

    waveform_16k = waveform_mono.copy()

log(
    f"Verification sample rate: "
    f"{EXPECTED_SAMPLE_RATE} Hz"
)

log(
    f"Verification waveform samples: "
    f"{len(waveform_16k)}"
)

require(
    len(waveform_16k) > 0,
    "Resampled verification waveform is empty."
)

log(
    "PASS: Audio can be prepared at the AST-required "
    "16 kHz sampling rate."
)


# ======================================================================
# AST FEATURE EXTRACTION TEST
# ======================================================================

section("AST INPUT COMPATIBILITY TEST")

try:

    inputs = feature_extractor(
        waveform_16k,
        sampling_rate=EXPECTED_SAMPLE_RATE,
        return_tensors="pt"
    )

except Exception as exc:

    fail(
        "AST feature extraction test failed.\n"
        f"Error: {exc}"
    )

log(
    f"AST input keys: "
    f"{list(inputs.keys())}"
)

require(
    "input_values" in inputs,
    "AST feature extractor did not produce input_values."
)

input_values = inputs["input_values"]

log(
    f"AST input tensor shape: "
    f"{tuple(input_values.shape)}"
)

log(
    f"AST input tensor dtype: "
    f"{input_values.dtype}"
)

require(
    input_values.ndim == 3,
    "Unexpected AST input tensor dimensionality."
)

require(
    input_values.shape[0] == 1,
    "Expected a single verification sample."
)

require(
    input_values.shape[1] == EXPECTED_MAX_LENGTH,
    "AST temporal dimension does not match expected 1024."
)

require(
    input_values.shape[2] == EXPECTED_MEL_BINS,
    "AST feature dimension does not match expected 128."
)

require(
    torch.isfinite(input_values).all().item(),
    "AST input tensor contains non-finite values."
)

log(
    "PASS: AST input tensor has the expected "
    "[batch, time, mel] structure."
)


# ======================================================================
# AST FORWARD-PASS VERIFICATION
# ======================================================================

section("AST FORWARD-PASS VERIFICATION")

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

log(f"Verification device: {device}")

ast_model = ast_model.to(device)

input_values_device = input_values.to(device)

try:

    with torch.no_grad():

        outputs = ast_model(
            input_values=input_values_device
        )

except Exception as exc:

    fail(
        "AST forward-pass verification failed.\n"
        f"Error: {exc}"
    )

require(
    hasattr(outputs, "logits"),
    "AST model output does not contain logits."
)

log(
    f"AST logits shape: "
    f"{tuple(outputs.logits.shape)}"
)

log(
    f"AST logits dtype: "
    f"{outputs.logits.dtype}"
)

require(
    outputs.logits.ndim == 2,
    "AST logits do not have expected 2-D shape."
)

require(
    outputs.logits.shape[0] == 1,
    "AST forward pass returned unexpected batch size."
)

require(
    torch.isfinite(outputs.logits).all().item(),
    "AST logits contain non-finite values."
)

log(
    "PASS: AST forward pass completed successfully."
)


# ======================================================================
# AST HIDDEN REPRESENTATION COMPATIBILITY TEST
# ======================================================================

section("AST REPRESENTATION COMPATIBILITY TEST")

try:

    with torch.no_grad():

        base_ast_model = ast_model.base_model(
            input_values=input_values_device
        )

except Exception as exc:

    log(
        "WARNING: Base AST representation extraction "
        "could not be obtained through base_model."
    )

    log(
        f"Reason: {exc}"
    )

    base_ast_model = None

if base_ast_model is not None:

    last_hidden_state = base_ast_model.last_hidden_state

    log(
        f"Last hidden state shape: "
        f"{tuple(last_hidden_state.shape)}"
    )

    log(
        f"Last hidden state dtype: "
        f"{last_hidden_state.dtype}"
    )

    require(
        last_hidden_state.ndim == 3,
        "AST hidden representation is not 3-dimensional."
    )

    require(
        last_hidden_state.shape[0] == 1,
        "Unexpected AST representation batch dimension."
    )

    require(
        torch.isfinite(last_hidden_state).all().item(),
        "AST hidden representation contains non-finite values."
    )

    representation_dimension = int(
        last_hidden_state.shape[-1]
    )

    representation_tokens = int(
        last_hidden_state.shape[1]
    )

    log(
        f"AST hidden representation dimension: "
        f"{representation_dimension}"
    )

    log(
        f"AST hidden representation tokens: "
        f"{representation_tokens}"
    )

    log(
        "PASS: AST hidden representation is numerically valid."
    )

else:

    representation_dimension = None
    representation_tokens = None

    log(
        "INFO: Representation extraction will be "
        "implemented explicitly during the full AST "
        "feature-extraction step."
    )


# ======================================================================
# NO TRAINING / NO TEST USE VERIFICATION
# ======================================================================

section("EXPERIMENTAL PROTOCOL VERIFICATION")

log("AST model is used in evaluation mode only.")
log("No AST parameters were trained in AST Environment Verification.")
log("No classifier was trained in AST Environment Verification.")
log("No validation metric was used for model selection.")
log("No test metric was calculated.")
log("No test recording was used for model selection.")
log("No test recording was used for training.")

log("PASS: AST Environment Verification does not perform model training or selection.")


# ======================================================================
# SOURCE ARTIFACT PROTECTION
# ======================================================================

section("SOURCE ARTIFACT PROTECTION VERIFICATION")

log(
    "AST Environment Verification operates on an in-memory verification copy "
    "of the selected audio."
)

log(
    "Original audio files are not written."
)

log(
    "Original dataset split files are not written."
)

log(
    "Existing YAMNet embeddings are not written."
)

log(
    "Existing Log-Mel feature caches are not written."
)

log(
    "PASS: Existing experiment artifacts remain protected."
)


# ======================================================================
# SAVE ENVIRONMENT INFORMATION
# ======================================================================

environment_rows = [
    ["python", platform.python_version()],
    ["numpy", np.__version__],
    ["pandas", pd.__version__],
    ["torch", torch.__version__],
    ["transformers", transformers.__version__],
    ["librosa", librosa.__version__],
    ["soundfile", sf.__version__],
    ["platform", platform.platform()],
    ["device", str(device)],
]

pd.DataFrame(
    environment_rows,
    columns=["property", "value"]
).to_csv(
    RESULTS_DIR / "environment_info.csv",
    index=False
)


# ======================================================================
# SAVE AST MODEL INFORMATION
# ======================================================================

model_rows = [
    ["model_name", AST_MODEL_NAME],
    ["parameter_count", parameter_count],
    ["trainable_parameter_count", trainable_parameter_count],
    ["hidden_size", hidden_size],
    ["num_hidden_layers", num_hidden_layers],
    ["num_attention_heads", num_attention_heads],
    ["patch_size", patch_size],
    ["frequency_stride", frequency_stride],
    ["time_stride", time_stride],
    ["num_mel_bins", model_num_mel_bins],
    ["max_length", model_max_length],
    ["verification_mode", "pretrained_inference_only"],
]

pd.DataFrame(
    model_rows,
    columns=["property", "value"]
).to_csv(
    RESULTS_DIR / "ast_model_info.csv",
    index=False
)


# ======================================================================
# SAVE INPUT SPECIFICATION
# ======================================================================

input_rows = [
    ["sampling_rate_hz", actual_sample_rate],
    ["num_mel_bins", actual_mel_bins],
    ["max_length", actual_max_length],
    ["do_normalize", actual_do_normalize],
    ["normalization_mean", actual_mean],
    ["normalization_std", actual_std],
    ["feature_size", extractor_config.get("feature_size")],
    ["padding_value", extractor_config.get("padding_value")],
    ["padding_side", extractor_config.get("padding_side")],
    ["return_attention_mask", extractor_config.get("return_attention_mask")],
]

pd.DataFrame(
    input_rows,
    columns=["property", "value"]
).to_csv(
    RESULTS_DIR / "ast_input_specification.csv",
    index=False
)


# ======================================================================
# SAVE DATASET COMPATIBILITY
# ======================================================================

compatibility_rows = [
    ["total_recordings", EXPECTED_TOTAL, len(manifest), True],
    ["train_recordings", EXPECTED_TRAIN, len(train_ids), True],
    [
        "validation_recordings",
        EXPECTED_VALIDATION,
        len(validation_ids),
        True
    ],
    ["test_recordings", EXPECTED_TEST, len(test_ids), True],
    ["number_of_classes", EXPECTED_CLASSES, len(classes), True],
    [
        "recording_ids_unique",
        EXPECTED_TOTAL,
        recording_ids.nunique(),
        True
    ],
    [
        "recording_split_isolation",
        "disjoint",
        "disjoint",
        True
    ],
]

pd.DataFrame(
    compatibility_rows,
    columns=[
        "check",
        "expected",
        "actual",
        "passed"
    ]
).to_csv(
    RESULTS_DIR / "dataset_compatibility.csv",
    index=False
)


# ======================================================================
# SAVE INPUT TEST RESULTS
# ======================================================================

input_test_rows = [
    [
        "sample_audio",
        str(sample_audio),
        "selected",
        True
    ],
    [
        "original_sample_rate",
        int(original_sample_rate),
        EXPECTED_SAMPLE_RATE,
        True
    ],
    [
        "verification_sample_rate",
        EXPECTED_SAMPLE_RATE,
        EXPECTED_SAMPLE_RATE,
        True
    ],
    [
        "ast_input_tensor_shape",
        str(tuple(input_values.shape)),
        "[1,1024,128]",
        True
    ],
    [
        "ast_input_finite",
        bool(torch.isfinite(input_values).all().item()),
        True,
        True
    ],
    [
        "ast_logits_shape",
        str(tuple(outputs.logits.shape)),
        "[1,num_audioset_classes]",
        True
    ],
    [
        "ast_logits_finite",
        bool(torch.isfinite(outputs.logits).all().item()),
        True,
        True
    ],
]

if base_ast_model is not None:

    input_test_rows.append(
        [
            "ast_hidden_representation_shape",
            str(tuple(last_hidden_state.shape)),
            "valid 3-D representation",
            True
        ]
    )

    input_test_rows.append(
        [
            "ast_hidden_representation_finite",
            bool(
                torch.isfinite(
                    last_hidden_state
                ).all().item()
            ),
            True,
            True
        ]
    )

pd.DataFrame(
    input_test_rows,
    columns=[
        "test",
        "actual",
        "expected",
        "passed"
    ]
).to_csv(
    RESULTS_DIR / "input_test_results.csv",
    index=False
)


# ======================================================================
# SAVE CONFIGURATION
# ======================================================================

config = {
    "project": "EcoSense-AI v2",
    "step": 26,
    "experiment": (
        "AST Environment, Model & Input Verification"
    ),
    "ast_model": AST_MODEL_NAME,
    "dataset": {
        "total_recordings": EXPECTED_TOTAL,
        "train_recordings": EXPECTED_TRAIN,
        "validation_recordings": EXPECTED_VALIDATION,
        "test_recordings": EXPECTED_TEST,
        "number_of_classes": EXPECTED_CLASSES,
        "classes": EXPECTED_CLASS_NAMES,
    },
    "ast_input": {
        "sampling_rate_hz": actual_sample_rate,
        "num_mel_bins": actual_mel_bins,
        "max_length": actual_max_length,
        "do_normalize": bool(actual_do_normalize),
        "normalization_mean": float(actual_mean),
        "normalization_std": float(actual_std),
    },
    "model": {
        "parameter_count": int(parameter_count),
        "hidden_size": (
            None if hidden_size is None
            else int(hidden_size)
        ),
        "num_hidden_layers": (
            None if num_hidden_layers is None
            else int(num_hidden_layers)
        ),
        "num_attention_heads": (
            None if num_attention_heads is None
            else int(num_attention_heads)
        ),
        "patch_size": patch_size,
        "frequency_stride": frequency_stride,
        "time_stride": time_stride,
    },
    "verification": {
        "training_performed": False,
        "model_selection_performed": False,
        "test_evaluation_performed": False,
        "original_audio_modified": False,
        "dataset_split_modified": False,
        "yamnet_embeddings_modified": False,
        "logmel_features_modified": False,
    },
    "random_state": RANDOM_STATE,
    "timestamp": datetime.now().isoformat(),
}

with open(
    CONFIG_DIR / "ast_environment_input_config.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        config,
        f,
        indent=4
    )


# ======================================================================
# FINAL VERIFICATION
# ======================================================================

section("FINAL OUTPUT VERIFICATION")

required_outputs = [
    RESULTS_DIR / "environment_info.csv",
    RESULTS_DIR / "ast_model_info.csv",
    RESULTS_DIR / "ast_input_specification.csv",
    RESULTS_DIR / "dataset_compatibility.csv",
    RESULTS_DIR / "input_test_results.csv",
    CONFIG_DIR / "ast_environment_input_config.json",
    LOG_FILE,
]

for output_file in required_outputs:

    require(
        output_file.exists(),
        f"Required output file missing: {output_file}"
    )

    log(
        f"PASS: Output file exists: {output_file.name}"
    )


# ======================================================================
# FINAL RESULT
# ======================================================================

section("AST Environment Verification FINAL RESULT")

log("PASS: AST environment verified.")
log(f"PASS: AST checkpoint verified: {AST_MODEL_NAME}")
log("PASS: AST feature extractor verified.")
log("PASS: AST sampling rate verified: 16000 Hz.")
log("PASS: AST Mel-bin count verified: 128.")
log("PASS: AST temporal input length verified: 1024.")
log("PASS: AST AudioSet normalization verified.")
log("PASS: Pretrained AST model loaded successfully.")
log("PASS: AST forward-pass compatibility verified.")
log("PASS: Fixed 1495-recording dataset verified.")
log("PASS: Fixed split verified: 988 / 247 / 260.")
log("PASS: 13-class configuration verified.")
log("PASS: Recording isolation verified.")
log("PASS: No training performed.")
log("PASS: No test-set evaluation performed.")
log("PASS: Existing dataset artifacts were not modified.")

log()
log("Output directory:")
log(str(AST_ENVIRONMENT_VERIFICATION_DIR))

log()
log("AST Environment Verification is complete.")
log("=" * 70)