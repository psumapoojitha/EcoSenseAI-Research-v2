from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import librosa
from tqdm import tqdm


# ============================================================
# EcoSense-AI v2
# Audio Cache Build - BUILD PREPROCESSED AUDIO CACHE
# ============================================================


PROJECT_ROOT = Path(
    __import__("os").environ.get("ECOSENSE_ROOT", ".")
)


SPLIT_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "splits"
)


CACHE_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "audio_16k_mono"
)


ANALYSIS_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "analysis"
)


CACHE_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# CONFIGURATION
# ============================================================

TARGET_SAMPLE_RATE = 16000
TARGET_DURATION = 5.0
TARGET_SAMPLES = 80000


# ============================================================
# SPLITS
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
# HELPER
# ============================================================

def print_section(title):

    print("\n")
    print("=" * 70)
    print(title)
    print("=" * 70)


# ============================================================
# CREATE STABLE CACHE NAME
# ============================================================

def create_cache_name(audio_path):

    """
    Create a deterministic filename from the
    original absolute audio path.

    This prevents collisions between datasets.
    """

    path_string = str(
        Path(audio_path).resolve()
    ).encode("utf-8")

    digest = hashlib.sha1(
        path_string
    ).hexdigest()

    return digest + ".npy"


# ============================================================
# PREPROCESS AUDIO
# ============================================================

def preprocess_audio(audio_path):

    waveform, sample_rate = librosa.load(
        str(audio_path),
        sr=None,
        mono=False
    )

    # --------------------------------------------------------
    # Stereo -> mono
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
    # Resample
    # --------------------------------------------------------

    if sample_rate != TARGET_SAMPLE_RATE:

        waveform = librosa.resample(
            waveform,
            orig_sr=sample_rate,
            target_sr=TARGET_SAMPLE_RATE
        )

    # --------------------------------------------------------
    # Exactly 5 seconds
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
    # Float32
    # --------------------------------------------------------

    waveform = waveform.astype(
        np.float32
    )

    # --------------------------------------------------------
    # Final verification
    # --------------------------------------------------------

    if len(waveform) != TARGET_SAMPLES:

        raise ValueError(
            "Final waveform length is incorrect."
        )

    return waveform


# ============================================================
# LOAD ALL SPLITS
# ============================================================

print_section(
    "EcoSense-AI v2 - Audio Cache Build"
)

print(
    "BUILD PREPROCESSED AUDIO CACHE"
)


print("\nProject root:")
print(PROJECT_ROOT)


print("\nCache directory:")
print(CACHE_DIR)


all_data = []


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

    all_data.append(
        df
    )


data = pd.concat(
    all_data,
    ignore_index=True
)


print(
    "\nTotal recordings to process:",
    len(data)
)


# ============================================================
# CREATE CACHE PATHS
# ============================================================

data["cache_filename"] = data[
    "filepath"
].apply(
    create_cache_name
)


data["cache_path"] = data[
    "cache_filename"
].apply(
    lambda x: str(
        CACHE_DIR / x
    )
)


# ============================================================
# CHECK FOR EXISTING CACHE
# ============================================================

existing = 0

for path in data["cache_path"]:

    if Path(path).exists():

        existing += 1


print(
    "\nExisting cached files:",
    existing
)


print(
    "Files requiring processing:",
    len(data) - existing
)


# ============================================================
# PROCESS
# ============================================================

print_section(
    "PROCESSING AUDIO"
)


processed = 0
skipped = 0
failed = 0


errors = []


for _, row in tqdm(
    data.iterrows(),
    total=len(data),
    desc="Building audio cache"
):

    audio_path = Path(
        row["filepath"]
    )

    cache_path = Path(
        row["cache_path"]
    )


    # --------------------------------------------------------
    # Existing cache
    # --------------------------------------------------------

    if cache_path.exists():

        skipped += 1

        continue


    try:

        waveform = preprocess_audio(
            audio_path
        )


        np.save(
            cache_path,
            waveform
        )


        processed += 1


    except Exception as e:

        failed += 1

        errors.append({

            "filepath":
                str(audio_path),

            "error":
                str(e),

        })


# ============================================================
# SAVE MANIFEST
# ============================================================

manifest_file = (
    ANALYSIS_DIR
    / "audio_cache_manifest.csv"
)


data.to_csv(
    manifest_file,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# SAVE ERRORS
# ============================================================

error_file = (
    ANALYSIS_DIR
    / "audio_cache_errors.csv"
)


if errors:

    pd.DataFrame(
        errors
    ).to_csv(
        error_file,
        index=False,
        encoding="utf-8-sig"
    )

else:

    pd.DataFrame(
        columns=[
            "filepath",
            "error"
        ]
    ).to_csv(
        error_file,
        index=False,
        encoding="utf-8-sig"
    )


# ============================================================
# CACHE VERIFICATION
# ============================================================

print_section(
    "CACHE VERIFICATION"
)


manifest = pd.read_csv(
    manifest_file
)


missing = []
invalid = []


for _, row in tqdm(
    manifest.iterrows(),
    total=len(manifest),
    desc="Verifying cache"
):

    cache_path = Path(
        row["cache_path"]
    )


    if not cache_path.exists():

        missing.append(
            str(cache_path)
        )

        continue


    try:

        waveform = np.load(
            cache_path
        )


        if waveform.shape != (
            TARGET_SAMPLES,
        ):

            invalid.append({

                "cache_path":
                    str(cache_path),

                "shape":
                    str(
                        waveform.shape
                    ),

            })


        elif waveform.dtype != np.float32:

            invalid.append({

                "cache_path":
                    str(cache_path),

                "shape":
                    str(
                        waveform.shape
                    ),

                "dtype":
                    str(
                        waveform.dtype
                    ),

            })


    except Exception as e:

        invalid.append({

            "cache_path":
                str(cache_path),

            "error":
                str(e),

        })


# ============================================================
# FINAL RESULT
# ============================================================

print_section(
    "Audio Cache Build FINAL RESULT"
)


print(
    "\nTotal recordings:",
    len(data)
)


print(
    "Newly processed:",
    processed
)


print(
    "Already cached:",
    skipped
)


print(
    "Processing failures:",
    failed
)


print(
    "Missing cache files:",
    len(missing)
)


print(
    "Invalid cache files:",
    len(invalid)
)


if (
    failed == 0
    and len(missing) == 0
    and len(invalid) == 0
):

    print(
        "\nPASS: All audio files were "
        "successfully cached and verified."
    )

else:

    print(
        "\nFAIL: Cache verification found problems."
    )


print(
    "\nCache directory:"
)

print(
    CACHE_DIR
)


print(
    "\nManifest:"
)

print(
    manifest_file
)


print(
    "\nError report:"
)

print(
    error_file
)


print(
    "\nOriginal audio files were NOT modified."
)

print(
    "Original dataset split files were NOT modified."
)