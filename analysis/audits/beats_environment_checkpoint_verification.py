from pathlib import Path
import json
import hashlib
import importlib.util
import platform
import sys
from datetime import datetime

import torch


# =============================================================================
# PRIORITY 4B
# BEATs ENVIRONMENT & CHECKPOINT VERIFICATION
#
# PURPOSE
# -------
# Verify whether a reproducible BEATs implementation/checkpoint is available
# for the EcoSense-AI v2 environment and frozen experimental protocol.
#
# THIS SCRIPT DOES NOT:
#   - train BEATs
#   - extract the 1495-recording dataset
#   - run validation inference
#   - run test inference
#   - fit a classifier
#   - select a model
#   - modify any frozen experiment
# =============================================================================


# =============================================================================
# PATHS
# =============================================================================

PROJECT_ROOT = Path(
    __import__("os").environ.get("ECOSENSE_ROOT", ".")
).resolve()

ANALYSIS_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "analysis"
).resolve()

OUTPUT_DIR = (
    ANALYSIS_ROOT
    / "priority4b_beats_environment_checkpoint_verification"
).resolve()

TABLE_DIR = OUTPUT_DIR / "tables"
CONFIG_DIR = OUTPUT_DIR / "config"
REPORT_DIR = OUTPUT_DIR / "reports"
LOG_DIR = OUTPUT_DIR / "logs"


# =============================================================================
# FROZEN PROTOCOL
# =============================================================================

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

EXPECTED_NUM_CLASSES = 13
EXPECTED_TOTAL = 1495
EXPECTED_TRAIN = 988
EXPECTED_VALIDATION = 247
EXPECTED_TEST = 260


# =============================================================================
# BEATs CANDIDATE INFORMATION
# =============================================================================
#
# We intentionally do NOT hard-code a local checkpoint path.
# This audit discovers local files and installed Python packages first.
#
# If no usable checkpoint/repository is found, the correct result is
# "not yet available", not an invented path.
# =============================================================================

BEATS_NAME_TERMS = [
    "beats",
]

CHECKPOINT_EXTENSIONS = {
    ".pt",
    ".pth",
    ".bin",
    ".ckpt",
    ".safetensors",
}


# =============================================================================
# LOGGING
# =============================================================================

LOG_LINES = []


def log(message: str = "") -> None:
    print(message)
    LOG_LINES.append(message)


def passed(message: str) -> None:
    log(f"PASS: {message}")


def warning(message: str) -> None:
    log(f"WARNING: {message}")


def failed(message: str) -> None:
    log(f"FAIL: {message}")


# =============================================================================
# HELPERS
# =============================================================================

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def module_available(module_name: str) -> bool:
    return (
        importlib.util.find_spec(module_name)
        is not None
    )


def safe_version(module_name: str):
    try:
        module = __import__(module_name)

        return getattr(
            module,
            "__version__",
            None,
        )

    except Exception:
        return None


def discover_beats_files(root: Path):
    matches = []

    if not root.exists():
        return matches

    for path in root.rglob("*"):

        if not path.is_file():
            continue

        name = path.name.lower()
        full_path = str(path).lower()

        if (
            "beats" in name
            or "beats" in full_path
        ):
            matches.append(path)

    return sorted(
        set(matches),
        key=lambda item: str(item).lower(),
    )


def discover_beats_checkpoints(root: Path):
    matches = []

    if not root.exists():
        return matches

    for path in root.rglob("*"):

        if not path.is_file():
            continue

        if path.suffix.lower() not in CHECKPOINT_EXTENSIONS:
            continue

        name = path.name.lower()
        full_path = str(path).lower()

        if (
            "beats" in name
            or "beats" in full_path
        ):
            matches.append(path)

    return sorted(
        set(matches),
        key=lambda item: str(item).lower(),
    )


def write_csv(rows, path: Path):
    import pandas as pd

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    pd.DataFrame(rows).to_csv(
        path,
        index=False,
    )


def write_text(text: str, path: Path):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        text,
        encoding="utf-8",
    )


# =============================================================================
# START
# =============================================================================

log("=" * 80)
log("PRIORITY 4B")
log("BEATs ENVIRONMENT & CHECKPOINT VERIFICATION")
log("=" * 80)
log()

log(
    f"Project root: {PROJECT_ROOT}"
)

log(
    f"Analysis root: {ANALYSIS_ROOT}"
)

log(
    f"Output directory: {OUTPUT_DIR}"
)

log()


# =============================================================================
# BASIC PATH VERIFICATION
# =============================================================================

if not PROJECT_ROOT.exists():
    raise RuntimeError(
        f"Project root does not exist: {PROJECT_ROOT}"
    )

if not ANALYSIS_ROOT.exists():
    raise RuntimeError(
        f"Analysis root does not exist: {ANALYSIS_ROOT}"
    )

passed("Project root exists.")
passed("Analysis root exists.")


# =============================================================================
# CREATE OUTPUT DIRECTORIES
# =============================================================================

for directory in [
    OUTPUT_DIR,
    TABLE_DIR,
    CONFIG_DIR,
    REPORT_DIR,
    LOG_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )


# =============================================================================
# PYTHON / PLATFORM
# =============================================================================

log()
log("=" * 80)
log("PYTHON / PLATFORM ENVIRONMENT")
log("=" * 80)
log()

environment_rows = [
    {
        "component": "python_version",
        "value": sys.version,
    },
    {
        "component": "platform",
        "value": platform.platform(),
    },
    {
        "component": "machine",
        "value": platform.machine(),
    },
    {
        "component": "processor",
        "value": platform.processor(),
    },
    {
        "component": "torch_version",
        "value": torch.__version__,
    },
    {
        "component": "cuda_available",
        "value": torch.cuda.is_available(),
    },
    {
        "component": "cuda_version",
        "value": torch.version.cuda,
    },
    {
        "component": "cuda_device_count",
        "value": torch.cuda.device_count(),
    },
]

for row in environment_rows:
    log(
        f"{row['component']}: {row['value']}"
    )

environment_path = (
    TABLE_DIR
    / "priority4b_environment.csv"
)

write_csv(
    environment_rows,
    environment_path,
)

passed("Environment information saved.")


# =============================================================================
# PYTORCH / AUDIO DEPENDENCY CHECK
# =============================================================================

log()
log("=" * 80)
log("DEPENDENCY AVAILABILITY")
log("=" * 80)
log()

candidate_modules = [
    "torch",
    "torchaudio",
    "transformers",
    "soundfile",
    "librosa",
    "numpy",
    "pandas",
]

dependency_rows = []

for module_name in candidate_modules:

    available = module_available(
        module_name
    )

    version = (
        safe_version(module_name)
        if available
        else None
    )

    dependency_rows.append(
        {
            "module": module_name,
            "available": available,
            "version": version,
        }
    )

    if available:
        passed(
            f"{module_name} is importable."
        )

        if version:
            log(
                f"  version: {version}"
            )

    else:
        warning(
            f"{module_name} is not importable."
        )

dependency_path = (
    TABLE_DIR
    / "priority4b_dependency_availability.csv"
)

write_csv(
    dependency_rows,
    dependency_path,
)

passed("Dependency availability table saved.")


# =============================================================================
# BEATs IMPLEMENTATION DISCOVERY
# =============================================================================

log()
log("=" * 80)
log("BEATs IMPLEMENTATION DISCOVERY")
log("=" * 80)
log()

beats_modules = [
    "beats",
    "BEATs",
    "fairseq",
]

beats_module_rows = []

for module_name in beats_modules:

    available = module_available(
        module_name
    )

    version = (
        safe_version(module_name)
        if available
        else None
    )

    beats_module_rows.append(
        {
            "module": module_name,
            "available": available,
            "version": version,
        }
    )

    if available:
        passed(
            f"Potential BEATs-related module available: "
            f"{module_name}"
        )

    else:
        log(
            f"Not importable: {module_name}"
        )

beats_module_path = (
    TABLE_DIR
    / "priority4b_beats_module_availability.csv"
)

write_csv(
    beats_module_rows,
    beats_module_path,
)


# =============================================================================
# LOCAL BEATs FILE DISCOVERY
# =============================================================================

log()
log("=" * 80)
log("LOCAL BEATs FILE DISCOVERY")
log("=" * 80)
log()

beats_files = discover_beats_files(
    PROJECT_ROOT
)

log(
    f"Potential BEATs-related files found: "
    f"{len(beats_files)}"
)

for path in beats_files:
    log(
        str(path)
    )

beats_file_rows = []

for path in beats_files:

    try:
        size = path.stat().st_size

    except Exception:
        size = None

    beats_file_rows.append(
        {
            "path": str(path),
            "suffix": path.suffix.lower(),
            "size_bytes": size,
        }
    )

beats_files_path = (
    TABLE_DIR
    / "priority4b_beats_file_discovery.csv"
)

write_csv(
    beats_file_rows,
    beats_files_path,
)


# =============================================================================
# LOCAL CHECKPOINT DISCOVERY
# =============================================================================

log()
log("=" * 80)
log("LOCAL BEATs CHECKPOINT DISCOVERY")
log("=" * 80)
log()

beats_checkpoints = discover_beats_checkpoints(
    PROJECT_ROOT
)

log(
    f"Potential local BEATs checkpoints found: "
    f"{len(beats_checkpoints)}"
)

for path in beats_checkpoints:
    log(
        str(path)
    )

checkpoint_rows = []

for path in beats_checkpoints:

    try:
        size_bytes = path.stat().st_size
        sha256 = sha256_file(path)

    except Exception as exc:

        warning(
            f"Could not hash checkpoint {path}: {exc}"
        )

        size_bytes = None
        sha256 = None

    checkpoint_rows.append(
        {
            "path": str(path),
            "suffix": path.suffix.lower(),
            "size_bytes": size_bytes,
            "sha256": sha256,
        }
    )

checkpoint_path = (
    TABLE_DIR
    / "priority4b_beats_checkpoint_inventory.csv"
)

write_csv(
    checkpoint_rows,
    checkpoint_path,
)


# =============================================================================
# FROZEN EXPERIMENT PROTOCOL
# =============================================================================

log()
log("=" * 80)
log("FROZEN ECO-SENSE PROTOCOL")
log("=" * 80)
log()

protocol_rows = [
    {
        "parameter": "datasets",
        "value": "FSC22 + ESC-50",
    },
    {
        "parameter": "excluded_dataset",
        "value": "UrbanSound8K",
    },
    {
        "parameter": "num_classes",
        "value": EXPECTED_NUM_CLASSES,
    },
    {
        "parameter": "total_recordings",
        "value": EXPECTED_TOTAL,
    },
    {
        "parameter": "train_recordings",
        "value": EXPECTED_TRAIN,
    },
    {
        "parameter": "validation_recordings",
        "value": EXPECTED_VALIDATION,
    },
    {
        "parameter": "test_recordings",
        "value": EXPECTED_TEST,
    },
    {
        "parameter": "test_used_for_training",
        "value": False,
    },
    {
        "parameter": "test_used_for_model_selection",
        "value": False,
    },
    {
        "parameter": "learned_preprocessing",
        "value": "training split only",
    },
    {
        "parameter": "classifier_fitting",
        "value": "training split only",
    },
    {
        "parameter": "model_selection",
        "value": "validation split only",
    },
    {
        "parameter": "final_test",
        "value": "single held-out evaluation",
    },
    {
        "parameter": "paired_predictions",
        "value": "required",
    },
]

protocol_path = (
    TABLE_DIR
    / "priority4b_frozen_protocol.csv"
)

write_csv(
    protocol_rows,
    protocol_path,
)

passed(
    "Frozen experimental protocol saved."
)


# =============================================================================
# BEATs AUDIO INPUT REQUIREMENTS
# =============================================================================

log()
log("=" * 80)
log("BEATs INPUT REQUIREMENTS TO VERIFY BEFORE TRAINING")
log("=" * 80)
log()

input_rows = [
    {
        "parameter": "dataset_audio_duration",
        "required_value": "5.0 seconds",
        "status": "frozen EcoSense input",
    },
    {
        "parameter": "sample_rate",
        "required_value": "16000 Hz",
        "status": "frozen EcoSense input",
    },
    {
        "parameter": "channels",
        "required_value": "mono",
        "status": "frozen EcoSense input",
    },
    {
        "parameter": "input_samples",
        "required_value": "80000",
        "status": "frozen EcoSense input",
    },
    {
        "parameter": "resampling",
        "required_value": "must be documented if BEATs implementation requires another rate",
        "status": "verify before extraction",
    },
    {
        "parameter": "normalization",
        "required_value": "must use the chosen BEATs implementation's documented preprocessing",
        "status": "verify before extraction",
    },
    {
        "parameter": "feature_layer",
        "required_value": "must be fixed before training",
        "status": "verify before extraction",
    },
    {
        "parameter": "pooling",
        "required_value": "must be fixed before training",
        "status": "verify before extraction",
    },
]

input_path = (
    TABLE_DIR
    / "priority4b_beats_input_requirements.csv"
)

write_csv(
    input_rows,
    input_path,
)

passed(
    "BEATs input verification requirements saved."
)


# =============================================================================
# FAIR COMPARISON DESIGN
# =============================================================================

log()
log("=" * 80)
log("FAIR COMPARISON DESIGN")
log("=" * 80)
log()

comparison_rows = [
    {
        "stage": "dataset",
        "requirement": "same frozen FSC22 + ESC-50 1495-recording dataset",
    },
    {
        "stage": "classes",
        "requirement": "same 13 common classes",
    },
    {
        "stage": "split",
        "requirement": "same 988/247/260 split",
    },
    {
        "stage": "preprocessing",
        "requirement": "training-only learned preprocessing",
    },
    {
        "stage": "representation",
        "requirement": "fixed BEATs checkpoint and fixed feature extraction rule",
    },
    {
        "stage": "classifier",
        "requirement": "training split only",
    },
    {
        "stage": "model_selection",
        "requirement": "validation split only",
    },
    {
        "stage": "test",
        "requirement": "single final held-out evaluation",
    },
    {
        "stage": "statistics",
        "requirement": "save per-recording test predictions for paired comparison",
    },
]

comparison_path = (
    TABLE_DIR
    / "priority4b_fair_comparison_design.csv"
)

write_csv(
    comparison_rows,
    comparison_path,
)

passed(
    "Fair-comparison design saved."
)


# =============================================================================
# AUDIT STATUS
# =============================================================================

checkpoint_available = (
    len(beats_checkpoints) > 0
)

beats_module_available = any(
    row["available"]
    for row in beats_module_rows
)

status_rows = [
    {
        "item": "BEATs Python implementation detected",
        "status": beats_module_available,
    },
    {
        "item": "BEATs checkpoint detected locally",
        "status": checkpoint_available,
    },
    {
        "item": "Frozen EcoSense protocol documented",
        "status": True,
    },
    {
        "item": "Training performed",
        "status": False,
    },
    {
        "item": "Validation inference performed",
        "status": False,
    },
    {
        "item": "Test inference performed",
        "status": False,
    },
    {
        "item": "Model selected",
        "status": False,
    },
]

status_path = (
    TABLE_DIR
    / "priority4b_audit_status.csv"
)

write_csv(
    status_rows,
    status_path,
)


# =============================================================================
# CONFIGURATION
# =============================================================================

config = {
    "priority": "4B",
    "name": "BEATs Environment & Checkpoint Verification",
    "timestamp": datetime.now().isoformat(),

    "project_root": str(PROJECT_ROOT),
    "analysis_root": str(ANALYSIS_ROOT),
    "output_directory": str(OUTPUT_DIR),

    "frozen_protocol": {
        "datasets": [
            "FSC22",
            "ESC-50",
        ],
        "excluded_dataset": "UrbanSound8K",
        "num_classes": EXPECTED_NUM_CLASSES,
        "classes": EXPECTED_CLASSES,
        "total": EXPECTED_TOTAL,
        "train": EXPECTED_TRAIN,
        "validation": EXPECTED_VALIDATION,
        "test": EXPECTED_TEST,
    },

    "beets_candidate": {
        "implementation_detected": beats_module_available,
        "local_checkpoint_detected": checkpoint_available,
    },

    "audit_only": True,
    "training_performed": False,
    "validation_inference_performed": False,
    "test_inference_performed": False,
    "model_selection_performed": False,
}


config_path = (
    CONFIG_DIR
    / "priority4b_beats_environment_checkpoint_verification_config.json"
)

config_path.write_text(
    json.dumps(
        config,
        indent=2,
    ),
    encoding="utf-8",
)

passed(
    "Priority 4B configuration saved."
)


# =============================================================================
# REPORT
# =============================================================================

report = []

report.append(
    "PRIORITY 4B — BEATs ENVIRONMENT & CHECKPOINT VERIFICATION"
)

report.append("=" * 80)
report.append("")

report.append(
    "Purpose:"
)

report.append(
    "Verify whether a reproducible BEATs implementation and local "
    "checkpoint are available before any modern pretrained baseline "
    "training or inference is attempted."
)

report.append("")

report.append(
    "Frozen EcoSense-AI v2 protocol:"
)

report.append(
    "FSC22 + ESC-50 only."
)

report.append(
    "UrbanSound8K excluded."
)

report.append(
    "13 common classes."
)

report.append(
    "1495 recordings."
)

report.append(
    "988 training / 247 validation / 260 test."
)

report.append("")

report.append(
    f"BEATs-related Python module detected: "
    f"{beats_module_available}"
)

report.append(
    f"Local BEATs checkpoint detected: "
    f"{checkpoint_available}"
)

report.append("")

if checkpoint_available:

    report.append(
        "At least one local BEATs-related checkpoint was found."
    )

    report.append(
        "The checkpoint must still be verified for architecture, "
        "pretraining source, preprocessing, feature extraction "
        "interface, and reproducibility before it is used."
    )

else:

    report.append(
        "No local BEATs checkpoint was detected."
    )

    report.append(
        "This is not a failure of the EcoSense experiment."
    )

    report.append(
        "A reproducible external checkpoint/source must be identified "
        "before Priority 4C training or inference."
    )

report.append("")

report.append(
    "No training was performed."
)

report.append(
    "No validation inference was performed."
)

report.append(
    "No test inference was performed."
)

report.append(
    "No model-selection decision was performed."
)

report.append("")

report.append(
    "STATUS: ENVIRONMENT/CHECKPOINT VERIFICATION COMPLETE."
)

report_text = "\n".join(
    report
)

report_path = (
    REPORT_DIR
    / "priority4b_beats_environment_checkpoint_verification_report.txt"
)

write_text(
    report_text,
    report_path,
)


# =============================================================================
# FINAL LOG
# =============================================================================

log()
log("=" * 80)
log("PRIORITY 4B COMPLETE")
log("=" * 80)
log()

log(
    f"BEATs implementation detected: "
    f"{beats_module_available}"
)

log(
    f"Local BEATs checkpoint detected: "
    f"{checkpoint_available}"
)

log()

log(
    "No training was performed."
)

log(
    "No validation inference was performed."
)

log(
    "No test inference was performed."
)

log(
    "No model-selection decision was performed."
)

log()

log(
    f"Output directory: {OUTPUT_DIR}"
)

log()

log(
    "Key outputs:"
)

log(
    f"  {environment_path}"
)

log(
    f"  {dependency_path}"
)

log(
    f"  {beats_module_path}"
)

log(
    f"  {beats_files_path}"
)

log(
    f"  {checkpoint_path}"
)

log(
    f"  {protocol_path}"
)

log(
    f"  {input_path}"
)

log(
    f"  {comparison_path}"
)

log(
    f"  {status_path}"
)

log(
    f"  {config_path}"
)

log(
    f"  {report_path}"
)

log()

log(
    "STOP HERE AFTER RUNNING THIS AUDIT."
)

log(
    "Do not train or evaluate BEATs yet."
)

log()

log("=" * 80)
log("DONE")
log("=" * 80)


log_path = (
    LOG_DIR
    / "priority4b_beats_environment_checkpoint_verification_log.txt"
)

write_text(
    "\n".join(LOG_LINES),
    log_path,
)