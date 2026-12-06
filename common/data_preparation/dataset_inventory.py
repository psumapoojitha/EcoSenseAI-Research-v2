from pathlib import Path
import pandas as pd
import soundfile as sf
from collections import Counter
from tqdm import tqdm
import hashlib
import sys


# ============================================================
# 1. PROJECT PATHS
# ============================================================

# IMPORTANT:
# Change this to the location of your EcoSense_Research folder.

PROJECT_ROOT = Path(__import__("os").environ.get("ECOSENSE_ROOT", "."))

FSC22_ROOT = PROJECT_ROOT / "datasets" / "FSC22"
ESC50_ROOT = PROJECT_ROOT / "datasets" / "ESC50"

OUTPUT_DIR = PROJECT_ROOT / "datasets" / "metadata"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. GENERAL AUDIO INFORMATION
# ============================================================

def get_audio_info(audio_path):
    """
    Read basic information from an audio file.
    """

    try:
        info = sf.info(str(audio_path))

        duration = info.frames / info.samplerate if info.samplerate else None

        return {
            "sample_rate": info.samplerate,
            "channels": info.channels,
            "frames": info.frames,
            "duration_seconds": duration,
            "format": info.format,
            "subtype": info.subtype,
            "error": ""
        }

    except Exception as e:

        return {
            "sample_rate": None,
            "channels": None,
            "frames": None,
            "duration_seconds": None,
            "format": "",
            "subtype": "",
            "error": str(e)
        }


# ============================================================
# 3. FILE HASH
# ============================================================

def calculate_md5(file_path, chunk_size=1024 * 1024):
    """
    Calculate MD5 hash.
    Used only for detecting exact duplicate files.
    """

    md5 = hashlib.md5()

    try:

        with open(file_path, "rb") as f:

            while True:

                data = f.read(chunk_size)

                if not data:
                    break

                md5.update(data)

        return md5.hexdigest()

    except Exception:
        return ""


# ============================================================
# 4. FIND AUDIO FILES
# ============================================================

def find_audio_files(root):

    extensions = {
        ".wav",
        ".wave",
        ".flac",
        ".mp3",
        ".ogg",
        ".m4a"
    }

    files = []

    for path in root.rglob("*"):

        if path.is_file() and path.suffix.lower() in extensions:
            files.append(path)

    return sorted(files)


# ============================================================
# 5. FSC22 METADATA
# ============================================================

def find_fsc22_metadata():

    candidates = list(FSC22_ROOT.rglob("*.csv")) + \
                 list(FSC22_ROOT.rglob("*.xlsx")) + \
                 list(FSC22_ROOT.rglob("*.xls"))

    if not candidates:

        print("\nERROR: No FSC22 CSV/XLS/XLSX metadata file found.")
        return None

    print("\nFSC22 metadata files found:")

    for i, file in enumerate(candidates):

        print(f"{i}: {file}")

    # We prefer CSV if available because it is easier to process.
    csv_files = [f for f in candidates if f.suffix.lower() == ".csv"]

    if csv_files:
        return csv_files[0]

    return candidates[0]


# ============================================================
# 6. READ FSC22 METADATA
# ============================================================

def read_fsc22_metadata(metadata_file):

    print("\nReading FSC22 metadata:")
    print(metadata_file)

    try:

        if metadata_file.suffix.lower() == ".csv":

            df = pd.read_csv(metadata_file)

        else:

            df = pd.read_excel(metadata_file)

        print("\nFSC22 metadata columns:")

        for column in df.columns:
            print("  -", column)

        print("\nNumber of metadata rows:", len(df))

        return df

    except Exception as e:

        print("\nERROR reading FSC22 metadata:")
        print(e)

        return None


# ============================================================
# 7. MATCH FSC22 AUDIO TO METADATA
# ============================================================

def create_fsc22_inventory():

    print("\n" + "=" * 70)
    print("FSC22 DATASET INVENTORY")
    print("=" * 70)

    metadata_file = find_fsc22_metadata()

    if metadata_file is None:
        return

    metadata = read_fsc22_metadata(metadata_file)

    if metadata is None:
        return

    audio_files = find_audio_files(FSC22_ROOT)

    print("\nFSC22 audio files found:", len(audio_files))

    # --------------------------------------------------------
    # Create lookup dictionaries
    # --------------------------------------------------------

    filename_lookup = {}

    for path in audio_files:

        filename_lookup[path.name] = path

    # --------------------------------------------------------
    # Determine useful metadata columns
    # --------------------------------------------------------

    normalized_columns = {
        str(col).strip().lower(): col
        for col in metadata.columns
    }

    source_col = None
    dataset_col = None
    class_id_col = None
    class_name_col = None

    for normalized, original in normalized_columns.items():

        if "source file name" in normalized:
            source_col = original

        elif "dataset file name" in normalized:
            dataset_col = original

        elif "class id" in normalized:
            class_id_col = original

        elif "class name" in normalized:
            class_name_col = original

    print("\nDetected FSC22 columns:")

    print("Source file:", source_col)
    print("Dataset file:", dataset_col)
    print("Class ID:", class_id_col)
    print("Class Name:", class_name_col)

    # --------------------------------------------------------
    # Build inventory
    # --------------------------------------------------------

    rows = []

    matched = 0
    unmatched = 0

    for _, row in tqdm(
        metadata.iterrows(),
        total=len(metadata),
        desc="Processing FSC22"
    ):

        source_filename = ""

        if source_col is not None:
            source_filename = str(row[source_col]).strip()

        dataset_filename = ""

        if dataset_col is not None:
            dataset_filename = str(row[dataset_col]).strip()

        audio_path = None

        # Try dataset filename first.
        if dataset_filename in filename_lookup:

            audio_path = filename_lookup[dataset_filename]

        # Try source filename.
        elif source_filename in filename_lookup:

            audio_path = filename_lookup[source_filename]

        # Sometimes spreadsheet cells may contain NaN.
        else:

            source_filename_clean = Path(
                source_filename
            ).name

            dataset_filename_clean = Path(
                dataset_filename
            ).name

            if dataset_filename_clean in filename_lookup:

                audio_path = filename_lookup[dataset_filename_clean]

            elif source_filename_clean in filename_lookup:

                audio_path = filename_lookup[source_filename_clean]

        if audio_path is None:

            unmatched += 1

            rows.append({
                "dataset": "FSC22",
                "source_filename": source_filename,
                "dataset_filename": dataset_filename,
                "filepath": "",
                "class_id": row[class_id_col]
                    if class_id_col else "",
                "original_class": row[class_name_col]
                    if class_name_col else "",
                "sample_rate": None,
                "channels": None,
                "frames": None,
                "duration_seconds": None,
                "format": "",
                "subtype": "",
                "md5": "",
                "audio_error": "Audio file not found"
            })

            continue

        matched += 1

        audio_info = get_audio_info(audio_path)

        rows.append({
            "dataset": "FSC22",
            "source_filename": source_filename,
            "dataset_filename": dataset_filename,
            "filepath": str(audio_path.resolve()),
            "class_id": row[class_id_col]
                if class_id_col else "",
            "original_class": row[class_name_col]
                if class_name_col else "",
            "sample_rate": audio_info["sample_rate"],
            "channels": audio_info["channels"],
            "frames": audio_info["frames"],
            "duration_seconds": audio_info["duration_seconds"],
            "format": audio_info["format"],
            "subtype": audio_info["subtype"],
            "md5": calculate_md5(audio_path),
            "audio_error": audio_info["error"]
        })

    inventory = pd.DataFrame(rows)

    output_file = OUTPUT_DIR / "FSC22_inventory.csv"

    inventory.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nFSC22 inventory saved:")
    print(output_file)

    print("\nMatching summary:")
    print("Metadata rows:", len(metadata))
    print("Matched audio:", matched)
    print("Unmatched:", unmatched)

    print("\nFSC22 class distribution:")

    if "original_class" in inventory.columns:

        print(
            inventory["original_class"]
            .value_counts(dropna=False)
            .to_string()
        )


# ============================================================
# 8. ESC-50 METADATA
# ============================================================

def find_esc50_metadata():

    candidates = list(ESC50_ROOT.rglob("esc50.csv"))

    if not candidates:

        candidates = list(ESC50_ROOT.rglob("*.csv"))

    if not candidates:

        print("\nERROR: ESC-50 metadata CSV not found.")
        return None

    return candidates[0]


# ============================================================
# 9. CREATE ESC-50 INVENTORY
# ============================================================

def create_esc50_inventory():

    print("\n" + "=" * 70)
    print("ESC-50 DATASET INVENTORY")
    print("=" * 70)

    metadata_file = find_esc50_metadata()

    if metadata_file is None:
        return

    print("\nESC-50 metadata:")
    print(metadata_file)

    metadata = pd.read_csv(metadata_file)

    print("\nESC-50 metadata columns:")

    for column in metadata.columns:
        print("  -", column)

    print("\nMetadata rows:", len(metadata))

    audio_files = find_audio_files(ESC50_ROOT)

    print("\nESC-50 audio files found:", len(audio_files))

    filename_lookup = {
        path.name: path
        for path in audio_files
    }

    rows = []

    matched = 0
    unmatched = 0

    for _, row in tqdm(
        metadata.iterrows(),
        total=len(metadata),
        desc="Processing ESC-50"
    ):

        filename = str(row["filename"]).strip()

        audio_path = filename_lookup.get(filename)

        if audio_path is None:

            unmatched += 1

            rows.append({
                "dataset": "ESC-50",
                "filename": filename,
                "filepath": "",
                "fold": row.get("fold", ""),
                "target": row.get("target", ""),
                "original_class": row.get("category", ""),
                "esc10": row.get("esc10", ""),
                "src_file": row.get("src_file", ""),
                "take": row.get("take", ""),
                "sample_rate": None,
                "channels": None,
                "frames": None,
                "duration_seconds": None,
                "format": "",
                "subtype": "",
                "md5": "",
                "audio_error": "Audio file not found"
            })

            continue

        matched += 1

        audio_info = get_audio_info(audio_path)

        rows.append({
            "dataset": "ESC-50",
            "filename": filename,
            "filepath": str(audio_path.resolve()),
            "fold": row.get("fold", ""),
            "target": row.get("target", ""),
            "original_class": row.get("category", ""),
            "esc10": row.get("esc10", ""),
            "src_file": row.get("src_file", ""),
            "take": row.get("take", ""),
            "sample_rate": audio_info["sample_rate"],
            "channels": audio_info["channels"],
            "frames": audio_info["frames"],
            "duration_seconds": audio_info["duration_seconds"],
            "format": audio_info["format"],
            "subtype": audio_info["subtype"],
            "md5": calculate_md5(audio_path),
            "audio_error": audio_info["error"]
        })

    inventory = pd.DataFrame(rows)

    output_file = OUTPUT_DIR / "ESC50_inventory.csv"

    inventory.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nESC-50 inventory saved:")
    print(output_file)

    print("\nMatching summary:")
    print("Metadata rows:", len(metadata))
    print("Matched audio:", matched)
    print("Unmatched:", unmatched)

    print("\nESC-50 class distribution:")

    print(
        inventory["original_class"]
        .value_counts(dropna=False)
        .to_string()
    )


# ============================================================
# 10. MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 70)
    print("EcoSense-AI v2 - DATASET INVENTORY")
    print("=" * 70)

    print("\nProject root:")
    print(PROJECT_ROOT)

    print("\nFSC22:")
    print(FSC22_ROOT)

    print("\nESC-50:")
    print(ESC50_ROOT)

    # Check paths

    if not FSC22_ROOT.exists():

        print("\nWARNING: FSC22 folder does not exist:")
        print(FSC22_ROOT)

    else:

        create_fsc22_inventory()

    if not ESC50_ROOT.exists():

        print("\nWARNING: ESC-50 folder does not exist:")
        print(ESC50_ROOT)

    else:

        create_esc50_inventory()

    print("\n")
    print("=" * 70)
    print("INVENTORY COMPLETE")
    print("=" * 70)

    print("\nCheck:")
    print(OUTPUT_DIR)

    print("\nExpected files:")

    print("  FSC22_inventory.csv")
    print("  ESC50_inventory.csv")


if __name__ == "__main__":
    main()