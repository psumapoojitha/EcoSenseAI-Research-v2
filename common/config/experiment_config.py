# ============================================================
# EcoSense-AI v2
# EXPERIMENT CONFIGURATION
# ============================================================

from pathlib import Path


# ============================================================
# PROJECT
# ============================================================

PROJECT_ROOT = Path(
    __import__("os").environ.get("ECOSENSE_ROOT", ".")
)


# ============================================================
# DATASETS
# ============================================================

FSC22_SPLIT_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "splits"
)

ESC50_SPLIT_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "splits"
)


# ============================================================
# COMMON LABEL SPACE
# ============================================================

COMMON_CLASSES = [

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


# ============================================================
# CLASS INDEX
# ============================================================

CLASS_TO_INDEX = {
    class_name: index
    for index, class_name
    in enumerate(COMMON_CLASSES)
}


INDEX_TO_CLASS = {
    index: class_name
    for class_name, index
    in CLASS_TO_INDEX.items()
}


# ============================================================
# SPLIT FILES
# ============================================================

FSC22_TRAIN = FSC22_SPLIT_DIR / "FSC22_train.csv"
FSC22_VAL = FSC22_SPLIT_DIR / "FSC22_val.csv"
FSC22_TEST = FSC22_SPLIT_DIR / "FSC22_test.csv"


ESC50_TRAIN = ESC50_SPLIT_DIR / "ESC50_train.csv"
ESC50_VAL = ESC50_SPLIT_DIR / "ESC50_val.csv"
ESC50_TEST = ESC50_SPLIT_DIR / "ESC50_test.csv"


# ============================================================
# EXPECTED COUNTS
# ============================================================

EXPECTED_COUNTS = {

    "FSC22": {
        "train": 676,
        "validation": 143,
        "test": 156,
        "total": 975,
    },

    "ESC-50": {
        "train": 312,
        "validation": 104,
        "test": 104,
        "total": 520,
    },

}


# ============================================================
# AUDIO STANDARDIZATION
# ============================================================

TARGET_SAMPLE_RATE = 16000

TARGET_CHANNELS = 1


# ============================================================
# RESEARCH NOTE
# ============================================================

EXPERIMENT_PROTOCOL = """

The experiment uses the 13-class semantic intersection between
FSC22 and ESC-50.

The original audio files are not modified.

Dataset-specific train, validation, and test splits are preserved.

FSC22 and ESC-50 are not randomly merged into a single dataset.

The two datasets can therefore be evaluated independently and
used to investigate cross-dataset generalization.

A duplicate pair exists internally in FSC22:

8_10810.wav
8_10811.wav

Both files have identical MD5 hashes and belong to the
Helicopter class. Both are currently contained in the FSC22
test split so that no duplicate crosses train, validation,
and test partitions.

This duplicate must be explicitly considered when reporting
final evaluation results.
"""