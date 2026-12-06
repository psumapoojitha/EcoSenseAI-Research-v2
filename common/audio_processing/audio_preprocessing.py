from pathlib import Path

import numpy as np
import pandas as pd
import librosa


# ============================================================
# EcoSense-AI v2
# Audio Preprocessing - AUDIO PREPROCESSING PIPELINE
# ============================================================


PROJECT_ROOT = Path(
    __import__("os").environ.get("ECOSENSE_ROOT", ".")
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
# CONFIGURATION
# ============================================================

TARGET_SAMPLE_RATE = 16000
TARGET_CHANNELS = 1
TARGET_DURATION = 5.0

TARGET_SAMPLES = int(
    TARGET_SAMPLE_RATE * TARGET_DURATION
)


# ============================================================
# SPLIT FILES
# ============================================================

SPLIT_FILES = {

    "FSC22_train":
        SPLIT_DIR / "FSC22_train.csv",

    "FSC22_val":
        SPLIT_DIR / "FSC22_val.csv",

    "FSC22_test":
        SPLIT_DIR / "FSC22_test.csv",

    "ESC50_train":
        SPLIT_DIR / "ESC50_train.csv",

    "ESC50_val":
        SPLIT_DIR / "ESC50_val.csv",

    "ESC50_test":
        SPLIT_DIR / "ESC50_test.csv",

}


# ============================================================
# SECTION PRINTING
# ============================================================

def print_section(title):

    print("\n")
    print("=" * 70)
    print(title)
    print("=" * 70)


# ============================================================
# AUDIO LOADING FUNCTION
# ============================================================

def load_and_preprocess_audio(audio_path):

    """
    Load one audio file and convert it to:

        16 kHz
        mono
        exactly 5 seconds

    Original audio file is never modified.
    """

    # --------------------------------------------------------
    # Load audio
    # --------------------------------------------------------

    waveform, sample_rate = librosa.load(
        str(audio_path),
        sr=None,
        mono=False
    )


    # --------------------------------------------------------
    # Convert stereo -> mono
    # --------------------------------------------------------

    if waveform.ndim == 2:

        waveform = np.mean(
            waveform,
            axis=0
        )


    elif waveform.ndim != 1:

        raise ValueError(
            f"Unexpected waveform shape: "
            f"{waveform.shape}"
        )


    # --------------------------------------------------------
    # Resample to 16 kHz
    # --------------------------------------------------------

    if sample_rate != TARGET_SAMPLE_RATE:

        waveform = librosa.resample(
            waveform,
            orig_sr=sample_rate,
            target_sr=TARGET_SAMPLE_RATE
        )


    # --------------------------------------------------------
    # Standardize to exactly 5 seconds
    # --------------------------------------------------------

    if len(waveform) < TARGET_SAMPLES:

        waveform = np.pad(
            waveform,
            (
                0,
                TARGET_SAMPLES - len(waveform)
            ),
            mode="constant"
        )


    elif len(waveform) > TARGET_SAMPLES:

        waveform = waveform[
            :TARGET_SAMPLES
        ]


    # --------------------------------------------------------
    # Final safety check
    # --------------------------------------------------------

    waveform = waveform.astype(
        np.float32
    )


    if len(waveform) != TARGET_SAMPLES:

        raise ValueError(
            f"Incorrect final length: "
            f"{len(waveform)}"
        )


    return waveform


# ============================================================
# TEST ONE AUDIO FILE
# ============================================================

print_section(
    "EcoSense-AI v2 - Audio Preprocessing"
)

print(
    "AUDIO PREPROCESSING PIPELINE TEST"
)


print("\nProject root:")
print(PROJECT_ROOT)


print("\nTarget configuration:")

print(
    "Sample rate:",
    TARGET_SAMPLE_RATE,
    "Hz"
)

print(
    "Channels:",
    TARGET_CHANNELS
)

print(
    "Duration:",
    TARGET_DURATION,
    "seconds"
)

print(
    "Target samples:",
    TARGET_SAMPLES
)


# ============================================================
# LOAD SPLITS
# ============================================================

print_section(
    "LOADING EXPERIMENTAL SPLITS"
)


all_split_data = []


for split_name, split_file in SPLIT_FILES.items():

    print(
        f"\nReading {split_name}:"
    )

    print(split_file)


    df = pd.read_csv(
        split_file
    )


    print(
        "Rows:",
        len(df)
    )


    df["source_split"] = split_name


    all_split_data.append(
        df
    )


all_data = pd.concat(
    all_split_data,
    ignore_index=True
)


print(
    "\nTotal experimental recordings:",
    len(all_data)
)


# ============================================================
# SELECT TEST FILES
# ============================================================

print_section(
    "SELECTING TEST FILES"
)


# Select one file from each dataset/split combination.

test_files = []


for split_name in SPLIT_FILES.keys():

    subset = all_data[
        all_data["source_split"]
        == split_name
    ]


    if len(subset) > 0:

        test_files.append(
            subset.iloc[0]
        )


print(
    "\nFiles selected for preprocessing test:",
    len(test_files)
)


# ============================================================
# PROCESS TEST FILES
# ============================================================

print_section(
    "PREPROCESSING TEST"
)


results = []


for row in test_files:

    audio_path = row["filepath"]


    print("\nProcessing:")
    print(audio_path)


    try:

        waveform = load_and_preprocess_audio(
            audio_path
        )


        print(
            "PASS: Audio loaded successfully."
        )


        print(
            "Final shape:",
            waveform.shape
        )


        print(
            "Final dtype:",
            waveform.dtype
        )


        print(
            "Final samples:",
            len(waveform)
        )


        print(
            "Expected samples:",
            TARGET_SAMPLES
        )


        print(
            "Minimum amplitude:",
            float(np.min(waveform))
        )


        print(
            "Maximum amplitude:",
            float(np.max(waveform))
        )


        if (
            len(waveform)
            == TARGET_SAMPLES
        ):

            print(
                "PASS: Correct final length."
            )

        else:

            print(
                "FAIL: Incorrect final length."
            )


        results.append({

            "source_split":
                row["source_split"],

            "dataset":
                row.get(
                    "dataset",
                    ""
                ),

            "class":
                row.get(
                    "unified_class",
                    ""
                ),

            "filepath":
                audio_path,

            "status":
                "PASS",

            "samples":
                len(waveform),

            "sample_rate":
                TARGET_SAMPLE_RATE,

            "channels":
                TARGET_CHANNELS,

            "dtype":
                str(
                    waveform.dtype
                ),

        })


    except Exception as e:

        print(
            "FAIL:",
            str(e)
        )


        results.append({

            "source_split":
                row["source_split"],

            "dataset":
                row.get(
                    "dataset",
                    ""
                ),

            "class":
                row.get(
                    "unified_class",
                    ""
                ),

            "filepath":
                audio_path,

            "status":
                "FAIL",

            "samples":
                None,

            "sample_rate":
                None,

            "channels":
                None,

            "dtype":
                "",

        })


# ============================================================
# SAVE TEST RESULTS
# ============================================================

results_df = pd.DataFrame(
    results
)


output_file = (
    OUTPUT_DIR
    / "audio_preprocessing_test.csv"
)


results_df.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print_section(
    "Audio Preprocessing FINAL RESULT"
)


passed = (
    results_df["status"]
    == "PASS"
).sum()


failed = (
    results_df["status"]
    == "FAIL"
).sum()


print(
    "\nTests passed:",
    passed
)


print(
    "Tests failed:",
    failed
)


if failed == 0:

    print(
        "\nPASS: Audio preprocessing pipeline "
        "is working correctly."
    )

else:

    print(
        "\nFAIL: Some audio preprocessing tests failed."
    )


print(
    "\nTest results saved:"
)

print(
    output_file
)


print(
    "\nOriginal audio files were NOT modified."
)

print(
    "Original dataset split files were NOT modified."
)