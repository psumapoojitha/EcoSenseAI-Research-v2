# EcoSense-AI Research

Acoustic forest-threat recognition research: CNN and YAMNet baselines, AST,
static and adaptive fusion, and the ATAF-NET hybrid model.

## Layout
- `webapp/`   original web application, API and v1 CNN/YAMNet training
- `common/`   shared config, data preparation, audio processing, acoustic features, verification
- `models/`   one folder per model (`cnn_baseline`, `logmel_baseline`, `yamnet`, `ast`,
              `static_fusion`, `adaptive_fusion`, `ataf_net`), each with code, `results/`, `checkpoints/`
- `analysis/` cross-model comparison, significance, robustness, efficiency, leakage audits
- `paper/`    manuscript, figures, tables, methodology text and the scripts that make them
- `data/`     split files and metadata only (no audio)

## Data (not in this repository)
Download ESC-50 and FSC22 yourself and place them under a data root, e.g.
`<DATA_ROOT>/datasets/ESC50` and `<DATA_ROOT>/datasets/FSC22`.

## Running the scripts
The scripts read and write under `datasets/analysis/<stage_name>/` of the data root.
Point them at it with an environment variable:

    # Windows PowerShell
    $env:ECOSENSE_ROOT = "C:\path\to\your\data_root"
    # Linux / macOS
    export ECOSENSE_ROOT=/path/to/data_root

    pip install -r requirements.txt
