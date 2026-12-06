from pathlib import Path
import pandas as pd
import re


# ============================================================
# EcoSense-AI v2
# DATASET CLASS-OVERLAP ANALYSIS
# ============================================================

# IMPORTANT:
# Change this path to your actual EcoSense-AI_Research folder.

PROJECT_ROOT = Path(
    __import__("os").environ.get("ECOSENSE_ROOT", ".")
)

METADATA_DIR = PROJECT_ROOT / "datasets" / "metadata"

FSC22_FILE = METADATA_DIR / "FSC22_inventory.csv"
ESC50_FILE = METADATA_DIR / "ESC50_inventory.csv"

OUTPUT_DIR = METADATA_DIR

OUTPUT_FILE = OUTPUT_DIR / "FSC22_ESC50_class_overlap.csv"


# ============================================================
# 1. NORMALIZE CLASS NAMES
# ============================================================

def normalize_label(label):
    """
    Normalize class names only for comparison.

    This does NOT modify the original inventory files.
    """

    if pd.isna(label):
        return ""

    label = str(label).strip().lower()

    # Replace underscores, hyphens and spaces with nothing.
    label = re.sub(r"[_\-\s]+", "", label)

    return label


# ============================================================
# 2. LOAD INVENTORIES
# ============================================================

def load_inventories():

    print("\n" + "=" * 70)
    print("LOADING DATASET INVENTORIES")
    print("=" * 70)

    if not FSC22_FILE.exists():

        print("\nERROR: FSC22 inventory not found:")
        print(FSC22_FILE)
        return None, None

    if not ESC50_FILE.exists():

        print("\nERROR: ESC-50 inventory not found:")
        print(ESC50_FILE)
        return None, None

    print("\nReading:")
    print(FSC22_FILE)

    fsc22 = pd.read_csv(FSC22_FILE)

    print("\nReading:")
    print(ESC50_FILE)

    esc50 = pd.read_csv(ESC50_FILE)

    print("\nFSC22 rows:", len(fsc22))
    print("ESC-50 rows:", len(esc50))

    return fsc22, esc50


# ============================================================
# 3. GET CLASS DISTRIBUTIONS
# ============================================================

def get_class_distribution(df):

    distribution = (
        df.groupby("original_class")
        .size()
        .reset_index(name="recordings")
    )

    distribution["normalized_class"] = (
        distribution["original_class"]
        .apply(normalize_label)
    )

    return distribution


# ============================================================
# 4. MANUAL SEMANTIC MAPPING
# ============================================================
#
# IMPORTANT:
#
# These are NOT automatically declared equivalent.
#
# They are "semantic candidates" that should be reviewed
# before being used in a final experimental protocol.
#
# Direct matches are handled automatically.
#
# ============================================================

SEMANTIC_MAPPING = {

    # FSC22 : ESC-50

    "BirdChirping": "chirping_birds",

    "Fire": "crackling_fire",

    "Firework": "fireworks",

    "Handsaw": "hand_saw",

    "VehicleEngine": "engine",

    "Insect": "insects",

}


# ============================================================
# 5. CREATE NORMALIZED LOOKUP
# ============================================================

def create_lookup(distribution):

    lookup = {}

    for _, row in distribution.iterrows():

        normalized = row["normalized_class"]

        lookup[normalized] = {
            "class_name": row["original_class"],
            "recordings": int(row["recordings"])
        }

    return lookup


# ============================================================
# 6. CLASS OVERLAP ANALYSIS
# ============================================================

def analyze_overlap(fsc22, esc50):

    print("\n" + "=" * 70)
    print("CLASS OVERLAP ANALYSIS")
    print("=" * 70)

    fsc_dist = get_class_distribution(fsc22)
    esc_dist = get_class_distribution(esc50)

    fsc_lookup = create_lookup(fsc_dist)
    esc_lookup = create_lookup(esc_dist)

    results = []

    # --------------------------------------------------------
    # FSC22 -> ESC-50 comparison
    # --------------------------------------------------------

    for _, fsc_row in fsc_dist.iterrows():

        fsc_class = fsc_row["original_class"]
        fsc_count = int(fsc_row["recordings"])
        fsc_norm = fsc_row["normalized_class"]

        # ----------------------------------------------------
        # DIRECT MATCH
        # ----------------------------------------------------

        if fsc_norm in esc_lookup:

            esc_info = esc_lookup[fsc_norm]

            results.append({

                "fsc22_class": fsc_class,

                "fsc22_recordings": fsc_count,

                "esc50_class": esc_info["class_name"],

                "esc50_recordings": esc_info["recordings"],

                "match_type": "DIRECT",

                "mapping_confidence": "HIGH",

                "recommended_for_common_class":
                    "YES",

                "notes":
                    "Class labels match after normalization."

            })

        # ----------------------------------------------------
        # SEMANTIC CANDIDATE
        # ----------------------------------------------------

        elif fsc_class in SEMANTIC_MAPPING:

            proposed_esc_class = SEMANTIC_MAPPING[fsc_class]

            proposed_norm = normalize_label(
                proposed_esc_class
            )

            if proposed_norm in esc_lookup:

                esc_info = esc_lookup[proposed_norm]

                results.append({

                    "fsc22_class": fsc_class,

                    "fsc22_recordings": fsc_count,

                    "esc50_class": esc_info["class_name"],

                    "esc50_recordings":
                        esc_info["recordings"],

                    "match_type":
                        "SEMANTIC_CANDIDATE",

                    "mapping_confidence":
                        "REVIEW_REQUIRED",

                    "recommended_for_common_class":
                        "REVIEW",

                    "notes":
                        "Potential semantic correspondence. "
                        "Do not merge automatically."

                })

            else:

                results.append({

                    "fsc22_class": fsc_class,

                    "fsc22_recordings": fsc_count,

                    "esc50_class": "",

                    "esc50_recordings": 0,

                    "match_type": "FSC22_ONLY",

                    "mapping_confidence": "NONE",

                    "recommended_for_common_class":
                        "NO",

                    "notes":
                        "Proposed semantic mapping was not found."

                })

        # ----------------------------------------------------
        # FSC22 ONLY
        # ----------------------------------------------------

        else:

            results.append({

                "fsc22_class": fsc_class,

                "fsc22_recordings": fsc_count,

                "esc50_class": "",

                "esc50_recordings": 0,

                "match_type": "FSC22_ONLY",

                "mapping_confidence": "NONE",

                "recommended_for_common_class":
                    "NO",

                "notes":
                    "No direct or predefined semantic match."

            })

    # ========================================================
    # 7. FIND ESC-50 ONLY CLASSES
    # ========================================================

    fsc_normalized_classes = set(
        fsc_dist["normalized_class"]
    )

    semantic_esc_classes = set()

    for fsc_class, esc_class in SEMANTIC_MAPPING.items():

        semantic_esc_classes.add(
            normalize_label(esc_class)
        )

    for _, esc_row in esc_dist.iterrows():

        esc_class = esc_row["original_class"]

        esc_count = int(
            esc_row["recordings"]
        )

        esc_norm = esc_row["normalized_class"]

        # Already represented by direct matching.
        if esc_norm in fsc_normalized_classes:

            continue

        # Already represented by semantic mapping.
        if esc_norm in semantic_esc_classes:

            continue

        # Otherwise ESC-50 only.
        results.append({

            "fsc22_class": "",

            "fsc22_recordings": 0,

            "esc50_class": esc_class,

            "esc50_recordings": esc_count,

            "match_type": "ESC50_ONLY",

            "mapping_confidence": "NONE",

            "recommended_for_common_class":
                "NO",

            "notes":
                "No direct or predefined semantic match."

        })

    return pd.DataFrame(results)


# ============================================================
# 8. PRINT SUMMARY
# ============================================================

def print_summary(results):

    print("\n" + "=" * 70)
    print("OVERLAP SUMMARY")
    print("=" * 70)

    print("\nMatch type counts:")

    print(
        results["match_type"]
        .value_counts()
        .to_string()
    )

    # --------------------------------------------------------
    # Direct matches
    # --------------------------------------------------------

    direct = results[
        results["match_type"] == "DIRECT"
    ]

    print("\n" + "-" * 70)
    print("DIRECT MATCHES")
    print("-" * 70)

    if len(direct) == 0:

        print("None")

    else:

        print(
            direct[
                [
                    "fsc22_class",
                    "fsc22_recordings",
                    "esc50_class",
                    "esc50_recordings"
                ]
            ].to_string(index=False)
        )

    # --------------------------------------------------------
    # Semantic candidates
    # --------------------------------------------------------

    semantic = results[
        results["match_type"] == "SEMANTIC_CANDIDATE"
    ]

    print("\n" + "-" * 70)
    print("SEMANTIC CANDIDATES — REVIEW REQUIRED")
    print("-" * 70)

    if len(semantic) == 0:

        print("None")

    else:

        print(
            semantic[
                [
                    "fsc22_class",
                    "fsc22_recordings",
                    "esc50_class",
                    "esc50_recordings"
                ]
            ].to_string(index=False)
        )

    # --------------------------------------------------------
    # FSC22 only
    # --------------------------------------------------------

    fsc_only = results[
        results["match_type"] == "FSC22_ONLY"
    ]

    print("\n" + "-" * 70)
    print("FSC22-ONLY CLASSES")
    print("-" * 70)

    if len(fsc_only) == 0:

        print("None")

    else:

        print(
            fsc_only[
                [
                    "fsc22_class",
                    "fsc22_recordings"
                ]
            ].to_string(index=False)
        )

    # --------------------------------------------------------
    # ESC50 only
    # --------------------------------------------------------

    esc_only = results[
        results["match_type"] == "ESC50_ONLY"
    ]

    print("\n" + "-" * 70)
    print("ESC-50-ONLY CLASSES")
    print("-" * 70)

    if len(esc_only) == 0:

        print("None")

    else:

        print(
            esc_only[
                [
                    "esc50_class",
                    "esc50_recordings"
                ]
            ].to_string(index=False)
        )


# ============================================================
# 9. MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 70)
    print("EcoSense-AI v2 - CLASS OVERLAP ANALYSIS")
    print("=" * 70)

    print("\nProject root:")
    print(PROJECT_ROOT)

    print("\nMetadata directory:")
    print(METADATA_DIR)

    # --------------------------------------------------------
    # Load inventories
    # --------------------------------------------------------

    fsc22, esc50 = load_inventories()

    if fsc22 is None or esc50 is None:

        print("\nAnalysis stopped.")

        return

    # --------------------------------------------------------
    # Validate required column
    # --------------------------------------------------------

    if "original_class" not in fsc22.columns:

        print(
            "\nERROR: FSC22 inventory does not contain "
            "'original_class'."
        )

        return

    if "original_class" not in esc50.columns:

        print(
            "\nERROR: ESC-50 inventory does not contain "
            "'original_class'."
        )

        return

    # --------------------------------------------------------
    # Analyze
    # --------------------------------------------------------

    results = analyze_overlap(
        fsc22,
        esc50
    )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    results.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # Print summary
    # --------------------------------------------------------

    print_summary(results)

    # --------------------------------------------------------
    # Final information
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)

    print("\nOutput file:")
    print(OUTPUT_FILE)

    print("\nIMPORTANT:")
    print(
        "The original FSC22 and ESC-50 inventories "
        "were NOT modified."
    )

    print(
        "\nNo audio files were renamed, moved, "
        "deleted, or modified."
    )


if __name__ == "__main__":
    main()