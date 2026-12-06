from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# EcoSense-AI v2
# Audio Statistics - AUDIO QUALITY & DATASET STATISTICS
# ============================================================


PROJECT_ROOT = Path(
    __import__("os").environ.get("ECOSENSE_ROOT", ".")
)


METADATA_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "metadata"
)


SPLIT_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "splits"
)


OUTPUT_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "analysis"
)


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# FILES
# ============================================================

FSC22_INVENTORY = (
    METADATA_DIR
    / "FSC22_inventory.csv"
)

ESC50_INVENTORY = (
    METADATA_DIR
    / "ESC50_inventory.csv"
)


FSC22_TRAIN = (
    SPLIT_DIR
    / "FSC22_train.csv"
)

FSC22_VAL = (
    SPLIT_DIR
    / "FSC22_val.csv"
)

FSC22_TEST = (
    SPLIT_DIR
    / "FSC22_test.csv"
)


ESC50_TRAIN = (
    SPLIT_DIR
    / "ESC50_train.csv"
)

ESC50_VAL = (
    SPLIT_DIR
    / "ESC50_val.csv"
)

ESC50_TEST = (
    SPLIT_DIR
    / "ESC50_test.csv"
)


# ============================================================
# COMMON CLASSES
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
# HELPER
# ============================================================

def print_section(title):

    print("\n")
    print("=" * 70)
    print(title)
    print("=" * 70)


# ============================================================
# LOAD INVENTORIES
# ============================================================

print_section(
    "EcoSense-AI v2 - Audio Statistics"
)

print(
    "AUDIO QUALITY & DATASET STATISTICS"
)


print("\nProject root:")
print(PROJECT_ROOT)


print("\nLoading inventories...")


fsc_inventory = pd.read_csv(
    FSC22_INVENTORY
)

esc_inventory = pd.read_csv(
    ESC50_INVENTORY
)


print(
    "\nFSC22 inventory rows:",
    len(fsc_inventory)
)

print(
    "ESC-50 inventory rows:",
    len(esc_inventory)
)


# ============================================================
# LOAD EXPERIMENTAL SPLITS
# ============================================================

fsc_train = pd.read_csv(FSC22_TRAIN)
fsc_val = pd.read_csv(FSC22_VAL)
fsc_test = pd.read_csv(FSC22_TEST)


esc_train = pd.read_csv(ESC50_TRAIN)
esc_val = pd.read_csv(ESC50_VAL)
esc_test = pd.read_csv(ESC50_TEST)


# Combine split manifests
fsc_splits = pd.concat(
    [
        fsc_train,
        fsc_val,
        fsc_test
    ],
    ignore_index=True
)


esc_splits = pd.concat(
    [
        esc_train,
        esc_val,
        esc_test
    ],
    ignore_index=True
)


# ============================================================
# MERGE WITH INVENTORY INFORMATION
# ============================================================

# We use filepath because it uniquely identifies the audio file.

fsc_splits = fsc_splits[
    ["filepath", "unified_class", "split"]
].copy()


esc_splits = esc_splits[
    ["filepath", "unified_class", "split"]
].copy()


fsc = fsc_splits.merge(
    fsc_inventory,
    on="filepath",
    how="left",
    suffixes=("", "_inventory")
)


esc = esc_splits.merge(
    esc_inventory,
    on="filepath",
    how="left",
    suffixes=("", "_inventory")
)


# ============================================================
# VERIFY MERGE
# ============================================================

print_section(
    "MERGE VERIFICATION"
)


print(
    "FSC22 rows after merge:",
    len(fsc)
)

print(
    "ESC-50 rows after merge:",
    len(esc)
)


if fsc["sample_rate"].isna().any():

    print(
        "\nWARNING: FSC22 records have missing audio metadata."
    )

else:

    print(
        "\nPASS: FSC22 audio metadata available for all records."
    )


if esc["sample_rate"].isna().any():

    print(
        "WARNING: ESC-50 records have missing audio metadata."
    )

else:

    print(
        "PASS: ESC-50 audio metadata available for all records."
    )


# ============================================================
# BASIC AUDIO STATISTICS
# ============================================================

def analyze_dataset(
    df,
    dataset_name
):

    print_section(
        dataset_name
        + " - AUDIO STATISTICS"
    )


    print(
        "\nNumber of recordings:",
        len(df)
    )


    # --------------------------------------------------------
    # Sample rate
    # --------------------------------------------------------

    print("\nSample rate distribution:")

    print(
        df["sample_rate"]
        .value_counts(dropna=False)
        .sort_index()
        .to_string()
    )


    # --------------------------------------------------------
    # Channels
    # --------------------------------------------------------

    print("\nChannel distribution:")

    print(
        df["channels"]
        .value_counts(dropna=False)
        .sort_index()
        .to_string()
    )


    # --------------------------------------------------------
    # Duration
    # --------------------------------------------------------

    duration = pd.to_numeric(
        df["duration_seconds"],
        errors="coerce"
    )


    print("\nDuration statistics (seconds):")

    print(
        duration.describe()
        .to_string()
    )


    print(
        "\nMinimum duration:",
        round(duration.min(), 4),
        "seconds"
    )

    print(
        "Maximum duration:",
        round(duration.max(), 4),
        "seconds"
    )

    print(
        "Mean duration:",
        round(duration.mean(), 4),
        "seconds"
    )

    print(
        "Median duration:",
        round(duration.median(), 4),
        "seconds"
    )


    # --------------------------------------------------------
    # Very short files
    # --------------------------------------------------------

    very_short = df[
        duration < 1.0
    ]


    print(
        "\nFiles shorter than 1 second:",
        len(very_short)
    )


    # --------------------------------------------------------
    # Long files
    # --------------------------------------------------------

    long_files = df[
        duration > 10.0
    ]


    print(
        "Files longer than 10 seconds:",
        len(long_files)
    )


    # --------------------------------------------------------
    # Audio errors
    # --------------------------------------------------------

    if "audio_error" in df.columns:

        errors = df[
            df["audio_error"]
            .fillna("")
            .astype(str)
            .str.strip()
            != ""
        ]

        print(
            "\nAudio files with recorded errors:",
            len(errors)
        )


    # --------------------------------------------------------
    # Format
    # --------------------------------------------------------

    print("\nAudio format distribution:")

    print(
        df["format"]
        .value_counts(dropna=False)
        .to_string()
    )


    # --------------------------------------------------------
    # Subtype
    # --------------------------------------------------------

    print("\nAudio subtype distribution:")

    print(
        df["subtype"]
        .value_counts(dropna=False)
        .to_string()
    )


    return {
        "dataset": dataset_name,
        "recordings": len(df),
        "mean_duration": duration.mean(),
        "median_duration": duration.median(),
        "min_duration": duration.min(),
        "max_duration": duration.max(),
        "shorter_than_1s": len(very_short),
        "longer_than_10s": len(long_files),
    }


# ============================================================
# ANALYZE
# ============================================================

fsc_summary = analyze_dataset(
    fsc,
    "FSC22"
)


esc_summary = analyze_dataset(
    esc,
    "ESC-50"
)


# ============================================================
# PER-CLASS DURATION
# ============================================================

print_section(
    "PER-CLASS DURATION STATISTICS"
)


for dataset_name, df in [
    ("FSC22", fsc),
    ("ESC-50", esc)
]:

    print(
        "\n"
        + "-" * 70
    )

    print(
        dataset_name
    )

    print(
        "-" * 70
    )


    class_stats = (
        df
        .groupby("unified_class")[
            "duration_seconds"
        ]
        .agg(
            [
                "count",
                "mean",
                "median",
                "min",
                "max"
            ]
        )
        .round(4)
    )


    print(
        class_stats.to_string()
    )


# ============================================================
# PER-SPLIT COUNTS
# ============================================================

print_section(
    "SPLIT COUNTS"
)


print("\nFSC22:")

print(
    fsc["split"]
    .value_counts()
    .to_string()
)


print("\nESC-50:")

print(
    esc["split"]
    .value_counts()
    .to_string()
)


# ============================================================
# SAVE ANALYSIS TABLE
# ============================================================

summary_df = pd.DataFrame(
    [
        fsc_summary,
        esc_summary
    ]
)


output_file = (
    OUTPUT_DIR
    / "audio_statistics_summary.csv"
)


summary_df.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# SAVE FULL EXPERIMENTAL AUDIO TABLES
# ============================================================

fsc_output = (
    OUTPUT_DIR
    / "FSC22_common13_audio_statistics.csv"
)

esc_output = (
    OUTPUT_DIR
    / "ESC50_common13_audio_statistics.csv"
)


fsc.to_csv(
    fsc_output,
    index=False,
    encoding="utf-8-sig"
)


esc.to_csv(
    esc_output,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# FINAL
# ============================================================

print_section(
    "Audio Statistics COMPLETE"
)


print(
    "\nSummary saved:"
)

print(
    output_file
)


print(
    "\nFSC22 detailed statistics:"
)

print(
    fsc_output
)


print(
    "\nESC-50 detailed statistics:"
)

print(
    esc_output
)


print(
    "\nNo audio files were modified."
)

print(
    "No dataset split files were modified."
)