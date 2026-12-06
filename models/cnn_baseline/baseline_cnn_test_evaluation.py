"""
EcoSense-AI v2 - CNN Baseline Test
BASELINE CNN TEST-SET EVALUATION

Purpose:
    Evaluate the best CNN Baseline Training Baseline CNN checkpoint on the
    completely untouched 260-recording test set.

    This step calculates:

        1. Test accuracy
        2. Macro precision
        3. Macro recall
        4. Macro F1
        5. Per-class precision
        6. Per-class recall
        7. Per-class F1
        8. Per-class support
        9. Confusion matrix
       10. Individual prediction results
       11. Test evaluation summary

IMPORTANT:
    The test set is used ONLY for final evaluation.

    The CNN Baseline Training checkpoint is loaded without retraining.
    No model parameters are updated.
    No test information is used for model selection.

No original audio files are modified.
No dataset split files are modified.
No cached audio files are modified.
No cached feature files are modified.
No model checkpoint is modified.
"""


from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ================================================================
# CONFIGURATION
# ================================================================

PROJECT_ROOT = Path(
    __import__("os").environ.get("ECOSENSE_ROOT", ".")
)

FEATURE_CACHE_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "features_logmel"
)

ANALYSIS_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "analysis"
)

MODEL_DIR = (
    PROJECT_ROOT
    / "models"
)

FEATURE_MANIFEST = (
    ANALYSIS_DIR
    / "logmel_feature_manifest.csv"
)

CHECKPOINT = (
    MODEL_DIR
    / "baseline_cnn_best.pt"
)

SUMMARY_FILE = (
    ANALYSIS_DIR
    / "baseline_cnn_test_summary.csv"
)

CLASS_METRICS_FILE = (
    ANALYSIS_DIR
    / "baseline_cnn_test_class_metrics.csv"
)

CONFUSION_MATRIX_FILE = (
    ANALYSIS_DIR
    / "baseline_cnn_confusion_matrix.csv"
)

PREDICTIONS_FILE = (
    ANALYSIS_DIR
    / "baseline_cnn_test_predictions.csv"
)


# ================================================================
# MODEL CONFIGURATION
# ================================================================

N_MELS = 128
TIME_FRAMES = 313

NUM_CLASSES = 13

BATCH_SIZE = 8

RANDOM_SEED = 42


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


CLASS_TO_ID = {

    class_name: index

    for index, class_name
    in enumerate(EXPECTED_CLASSES)

}


ID_TO_CLASS = {

    index: class_name

    for index, class_name
    in enumerate(EXPECTED_CLASSES)

}


# ================================================================
# RANDOM SEED
# ================================================================

np.random.seed(
    RANDOM_SEED
)

torch.manual_seed(
    RANDOM_SEED
)


# ================================================================
# DATASET
# ================================================================

class EcoSenseFeatureDataset(Dataset):

    def __init__(self, dataframe):

        self.df = dataframe.reset_index(
            drop=True
        )


    def __len__(self):

        return len(self.df)


    def __getitem__(self, index):

        row = self.df.iloc[index]

        feature_path = Path(
            str(
                row["feature_path"]
            )
        )

        feature = np.load(
            feature_path
        )

        if feature.dtype != np.float32:

            raise ValueError(
                f"Expected float32 feature, "
                f"got {feature.dtype}"
            )


        if feature.shape != (
            N_MELS,
            TIME_FRAMES
        ):

            raise ValueError(
                f"Expected feature shape "
                f"{(N_MELS, TIME_FRAMES)}, "
                f"got {feature.shape}"
            )


        if not np.all(
            np.isfinite(feature)
        ):

            raise ValueError(
                "Feature contains NaN "
                "or infinite values."
            )


        label_name = row[
            "unified_class"
        ]


        if label_name not in CLASS_TO_ID:

            raise ValueError(
                f"Unknown class: {label_name}"
            )


        label = CLASS_TO_ID[
            label_name
        ]


        feature_tensor = torch.from_numpy(
            feature
        ).float()


        feature_tensor = (
            feature_tensor.unsqueeze(0)
        )


        label_tensor = torch.tensor(
            label,
            dtype=torch.long
        )


        return (
            feature_tensor,
            label_tensor
        )


# ================================================================
# CNN MODEL
# ================================================================

class EcoSenseCNN(nn.Module):

    def __init__(self):

        super().__init__()


        self.features = nn.Sequential(

            # ----------------------------------------------------
            # Block 1
            # ----------------------------------------------------

            nn.Conv2d(
                in_channels=1,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(32),

            nn.ReLU(),

            nn.MaxPool2d(
                kernel_size=2
            ),


            # ----------------------------------------------------
            # Block 2
            # ----------------------------------------------------

            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(64),

            nn.ReLU(),

            nn.MaxPool2d(
                kernel_size=2
            ),


            # ----------------------------------------------------
            # Block 3
            # ----------------------------------------------------

            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(128),

            nn.ReLU(),

            nn.MaxPool2d(
                kernel_size=2
            ),


            # ----------------------------------------------------
            # Global pooling
            # ----------------------------------------------------

            nn.AdaptiveAvgPool2d(
                (1, 1)
            )
        )


        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(
                128,
                64
            ),

            nn.ReLU(),

            nn.Dropout(
                0.30
            ),

            nn.Linear(
                64,
                NUM_CLASSES
            )
        )


    def forward(self, x):

        x = self.features(x)

        x = self.classifier(x)

        return x


# ================================================================
# START
# ================================================================

print("=" * 70)

print(
    "EcoSense-AI v2 - CNN Baseline Test"
)

print("=" * 70)

print(
    "BASELINE CNN TEST-SET EVALUATION"
)

print()


print("Project root:")

print(
    PROJECT_ROOT
)

print()


print("Feature cache:")

print(
    FEATURE_CACHE_DIR
)

print()


print("Feature manifest:")

print(
    FEATURE_MANIFEST
)

print()


print("CNN Baseline Training checkpoint:")

print(
    CHECKPOINT
)

print()


# ================================================================
# DIRECTORY VERIFICATION
# ================================================================

print("=" * 70)

print(
    "DIRECTORY VERIFICATION"
)

print("=" * 70)


if not PROJECT_ROOT.exists():

    raise FileNotFoundError(
        f"Project root not found: "
        f"{PROJECT_ROOT}"
    )


print(
    "PASS: Project root exists."
)


if not FEATURE_CACHE_DIR.exists():

    raise FileNotFoundError(
        f"Feature cache not found: "
        f"{FEATURE_CACHE_DIR}"
    )


print(
    "PASS: Feature cache exists."
)


if not ANALYSIS_DIR.exists():

    raise FileNotFoundError(
        f"Analysis directory not found: "
        f"{ANALYSIS_DIR}"
    )


print(
    "PASS: Analysis directory exists."
)


if not MODEL_DIR.exists():

    raise FileNotFoundError(
        f"Model directory not found: "
        f"{MODEL_DIR}"
    )


print(
    "PASS: Model directory exists."
)


if not FEATURE_MANIFEST.exists():

    raise FileNotFoundError(
        f"Feature manifest not found: "
        f"{FEATURE_MANIFEST}"
    )


print(
    "PASS: Feature manifest exists."
)


if not CHECKPOINT.exists():

    raise FileNotFoundError(
        f"CNN Baseline Training checkpoint not found: "
        f"{CHECKPOINT}"
    )


print(
    "PASS: CNN Baseline Training best checkpoint exists."
)

print()


# ================================================================
# PYTORCH VERIFICATION
# ================================================================

print("=" * 70)

print(
    "PYTORCH VERIFICATION"
)

print("=" * 70)


print(
    f"PyTorch version: "
    f"{torch.__version__}"
)


print(
    f"CUDA available: "
    f"{torch.cuda.is_available()}"
)


if torch.cuda.is_available():

    device = torch.device(
        "cuda"
    )

    print(
        f"Using device: {device}"
    )

else:

    device = torch.device(
        "cpu"
    )

    print(
        "Using device: CPU"
    )


print()

print(
    "PASS: PyTorch is available."
)

print()


# ================================================================
# LOAD FEATURE MANIFEST
# ================================================================

print("=" * 70)

print(
    "LOADING FEATURE MANIFEST"
)

print("=" * 70)


manifest = pd.read_csv(
    FEATURE_MANIFEST
)


print(
    f"Manifest rows: "
    f"{len(manifest)}"
)

print()


# ================================================================
# MANIFEST VERIFICATION
# ================================================================

print("=" * 70)

print(
    "MANIFEST VERIFICATION"
)

print("=" * 70)


required_columns = [

    "dataset",

    "source_filename",

    "filepath",

    "unified_class",

    "split",

    "feature_path",
]


missing_columns = [

    column

    for column in required_columns

    if column not in manifest.columns

]


if missing_columns:

    raise ValueError(
        f"Missing manifest columns: "
        f"{missing_columns}"
    )


print(
    "PASS: All required manifest columns present."
)


if len(manifest) != 1495:

    raise ValueError(
        f"Expected 1495 recordings, "
        f"got {len(manifest)}"
    )


print(
    "PASS: Manifest contains exactly "
    "1495 recordings."
)

print()


# ================================================================
# CLASS VERIFICATION
# ================================================================

print("=" * 70)

print(
    "CLASS VERIFICATION"
)

print("=" * 70)


classes = sorted(

    manifest[
        "unified_class"
    ]
    .dropna()
    .unique()
    .tolist()

)


print(
    f"Number of classes: "
    f"{len(classes)}"
)


print(
    f"Classes: {classes}"
)


if set(classes) != set(
    EXPECTED_CLASSES
):

    raise ValueError(
        "Manifest classes do not match "
        "expected 13 classes."
    )


print(
    "PASS: Exactly the expected 13 classes."
)

print()


# ================================================================
# SPLIT VERIFICATION
# ================================================================

print("=" * 70)

print(
    "SPLIT VERIFICATION"
)

print("=" * 70)


split_counts = (

    manifest[
        "split"
    ]
    .value_counts()

)


print(
    split_counts
)

print()


expected_splits = {

    "train": 988,

    "validation": 247,

    "test": 260,
}


for split_name, expected_count in (

    expected_splits.items()

):

    actual_count = int(

        split_counts.get(
            split_name,
            0
        )

    )


    print(

        f"{split_name}: "
        f"actual={actual_count}, "
        f"expected={expected_count}"

    )


    if actual_count != expected_count:

        raise ValueError(
            f"Incorrect {split_name} "
            f"split count."
        )


print()

print(
    "PASS: All split counts are correct."
)

print()


# ================================================================
# TEST-SET ISOLATION VERIFICATION
# ================================================================

print("=" * 70)

print(
    "TEST-SET ISOLATION VERIFICATION"
)

print("=" * 70)


train_paths = set(

    manifest.loc[
        manifest["split"] == "train",
        "feature_path"
    ]
    .astype(str)

)


validation_paths = set(

    manifest.loc[
        manifest["split"] == "validation",
        "feature_path"
    ]
    .astype(str)

)


test_paths = set(

    manifest.loc[
        manifest["split"] == "test",
        "feature_path"
    ]
    .astype(str)

)


train_test_overlap = (
    train_paths
    &
    test_paths
)


validation_test_overlap = (
    validation_paths
    &
    test_paths
)


train_validation_overlap = (
    train_paths
    &
    validation_paths
)


if train_test_overlap:

    raise ValueError(
        "Feature-path overlap detected "
        "between train and test."
    )


if validation_test_overlap:

    raise ValueError(
        "Feature-path overlap detected "
        "between validation and test."
    )


if train_validation_overlap:

    raise ValueError(
        "Feature-path overlap detected "
        "between train and validation."
    )


print(
    "PASS: No feature-path overlap "
    "between train, validation and test."
)


print(
    "PASS: Test set remains isolated."
)

print()


# ================================================================
# PREPARE TEST DATASET
# ================================================================

print("=" * 70)

print(
    "PREPARING TEST DATASET"
)

print("=" * 70)


test_df = manifest[
    manifest["split"] == "test"
].copy()


print(
    f"Test samples: "
    f"{len(test_df)}"
)


if len(test_df) != 260:

    raise ValueError(
        f"Expected 260 test samples, "
        f"got {len(test_df)}"
    )


print(
    "PASS: Exactly 260 test recordings selected."
)

print()


# ================================================================
# VERIFY TEST FEATURE FILES
# ================================================================

print("=" * 70)

print(
    "TEST FEATURE FILE VERIFICATION"
)

print("=" * 70)


missing_test_features = []


for feature_path in test_df[
    "feature_path"
]:

    path = Path(
        str(feature_path)
    )


    if not path.exists():

        missing_test_features.append(
            str(path)
        )


if missing_test_features:

    raise FileNotFoundError(
        f"Missing test feature files: "
        f"{len(missing_test_features)}"
    )


print(
    "PASS: All 260 test feature files exist."
)

print()


# ================================================================
# CREATE TEST DATASET
# ================================================================

test_dataset = EcoSenseFeatureDataset(
    test_df
)


print(
    "PASS: Test dataset created."
)

print()


# ================================================================
# CREATE TEST DATALOADER
# ================================================================

print("=" * 70)

print(
    "CREATING TEST DATALOADER"
)

print("=" * 70)


test_loader = DataLoader(

    test_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False,

    num_workers=0

)


print(
    "PASS: Test DataLoader created."
)

print()


# ================================================================
# DATALOADER BATCH TEST
# ================================================================

print("=" * 70)

print(
    "TEST DATALOADER BATCH TEST"
)

print("=" * 70)


test_features, test_labels = next(
    iter(test_loader)
)


print(
    f"Batch feature shape: "
    f"{tuple(test_features.shape)}"
)


print(
    f"Batch feature dtype: "
    f"{test_features.dtype}"
)


print(
    f"Batch label shape: "
    f"{tuple(test_labels.shape)}"
)


print(
    f"Batch label dtype: "
    f"{test_labels.dtype}"
)


expected_batch_shape = (

    BATCH_SIZE,

    1,

    N_MELS,

    TIME_FRAMES

)


if tuple(
    test_features.shape
) != expected_batch_shape:

    raise ValueError(

        f"Expected batch shape "
        f"{expected_batch_shape}, "
        f"got {tuple(test_features.shape)}"

    )


if test_features.dtype != torch.float32:

    raise ValueError(
        f"Expected torch.float32, "
        f"got {test_features.dtype}"
    )


if tuple(
    test_labels.shape
) != (BATCH_SIZE,):

    raise ValueError(
        "Incorrect test label batch shape."
    )


if test_labels.dtype != torch.long:

    raise ValueError(
        "Test labels must use torch.long."
    )


print()

print(
    "PASS: Test batch shape is correct."
)

print(
    "PASS: Test batch dtype is correct."
)

print(
    "PASS: Test labels are correct."
)

print()


# ================================================================
# MODEL CONSTRUCTION
# ================================================================

print("=" * 70)

print(
    "LOADING CNN Baseline Training BEST MODEL"
)

print("=" * 70)


model = EcoSenseCNN()


model = model.to(
    device
)


print(
    "PASS: CNN architecture reconstructed."
)

print()


# ================================================================
# LOAD CHECKPOINT
# ================================================================

checkpoint = torch.load(

    CHECKPOINT,

    map_location=device

)


if isinstance(
    checkpoint,
    dict
) and "model_state_dict" in checkpoint:

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

else:

    model.load_state_dict(
        checkpoint
    )


model.eval()


print(
    "PASS: CNN Baseline Training best model checkpoint loaded."
)

print()


# ================================================================
# PARAMETER VERIFICATION
# ================================================================

print("=" * 70)

print(
    "MODEL PARAMETER VERIFICATION"
)

print("=" * 70)


total_parameters = sum(

    parameter.numel()

    for parameter
    in model.parameters()

)


trainable_parameters = sum(

    parameter.numel()

    for parameter
    in model.parameters()

    if parameter.requires_grad

)


print(
    f"Total parameters: "
    f"{total_parameters:,}"
)


print(
    f"Trainable parameters: "
    f"{trainable_parameters:,}"
)


if total_parameters != 102221:

    raise ValueError(
        f"Unexpected parameter count: "
        f"{total_parameters}"
    )


print()

print(
    "PASS: Model parameter count verified."
)

print()


# ================================================================
# TEST-SET EVALUATION
# ================================================================

print("=" * 70)

print(
    "BASELINE CNN TEST-SET EVALUATION"
)

print("=" * 70)


all_true_labels = []

all_predicted_labels = []

all_probabilities = []

all_sample_indices = []


sample_counter = 0


with torch.no_grad():

    for features, labels in test_loader:

        features = features.to(
            device
        )

        labels = labels.to(
            device
        )


        logits = model(
            features
        )


        probabilities = torch.softmax(
            logits,
            dim=1
        )


        predictions = torch.argmax(
            logits,
            dim=1
        )


        if not torch.isfinite(
            logits
        ).all():

            raise ValueError(
                "Model logits contain "
                "NaN or Inf."
            )


        if not torch.isfinite(
            probabilities
        ).all():

            raise ValueError(
                "Model probabilities contain "
                "NaN or Inf."
            )


        batch_size_actual = (
            labels.size(0)
        )


        all_true_labels.extend(
            labels.cpu().numpy().tolist()
        )


        all_predicted_labels.extend(
            predictions.cpu().numpy().tolist()
        )


        all_probabilities.extend(
            probabilities.cpu().numpy().tolist()
        )


        all_sample_indices.extend(

            range(
                sample_counter,
                sample_counter
                + batch_size_actual
            )

        )


        sample_counter += (
            batch_size_actual
        )


print(
    "PASS: Test-set inference completed."
)

print()


# ================================================================
# ARRAY CONVERSION
# ================================================================

y_true = np.asarray(
    all_true_labels,
    dtype=np.int64
)


y_pred = np.asarray(
    all_predicted_labels,
    dtype=np.int64
)


probabilities = np.asarray(
    all_probabilities,
    dtype=np.float32
)


if len(y_true) != 260:

    raise ValueError(
        f"Expected 260 test labels, "
        f"got {len(y_true)}"
    )


if len(y_pred) != 260:

    raise ValueError(
        f"Expected 260 predictions, "
        f"got {len(y_pred)}"
    )


if probabilities.shape != (
    260,
    NUM_CLASSES
):

    raise ValueError(
        f"Unexpected probability shape: "
        f"{probabilities.shape}"
    )


print(
    f"Test predictions: "
    f"{len(y_pred)}"
)


print(
    f"Probability matrix shape: "
    f"{probabilities.shape}"
)


print()

print(
    "PASS: All 260 test recordings evaluated."
)

print()


# ================================================================
# OVERALL METRICS
# ================================================================

print("=" * 70)

print(
    "OVERALL TEST METRICS"
)

print("=" * 70)


test_accuracy = accuracy_score(
    y_true,
    y_pred
)


test_precision = precision_score(

    y_true,

    y_pred,

    labels=range(NUM_CLASSES),

    average="macro",

    zero_division=0

)


test_recall = recall_score(

    y_true,

    y_pred,

    labels=range(NUM_CLASSES),

    average="macro",

    zero_division=0

)


test_macro_f1 = f1_score(

    y_true,

    y_pred,

    labels=range(NUM_CLASSES),

    average="macro",

    zero_division=0

)


test_weighted_f1 = f1_score(

    y_true,

    y_pred,

    labels=range(NUM_CLASSES),

    average="weighted",

    zero_division=0

)


print(
    f"Test Accuracy: "
    f"{test_accuracy:.6f}"
)


print(
    f"Test Accuracy (%): "
    f"{test_accuracy * 100:.4f}"
)


print(
    f"Macro Precision: "
    f"{test_precision:.6f}"
)


print(
    f"Macro Recall: "
    f"{test_recall:.6f}"
)


print(
    f"Macro F1: "
    f"{test_macro_f1:.6f}"
)


print(
    f"Weighted F1: "
    f"{test_weighted_f1:.6f}"
)


print()


# ================================================================
# PER-CLASS METRICS
# ================================================================

print("=" * 70)

print(
    "PER-CLASS TEST METRICS"
)

print("=" * 70)


class_report = classification_report(

    y_true,

    y_pred,

    labels=list(
        range(NUM_CLASSES)
    ),

    target_names=EXPECTED_CLASSES,

    output_dict=True,

    zero_division=0

)


class_metrics = []


for class_id, class_name in enumerate(
    EXPECTED_CLASSES
):

    metrics = class_report[
        class_name
    ]


    class_metrics.append({

        "class_id": class_id,

        "class_name": class_name,

        "precision": metrics[
            "precision"
        ],

        "recall": metrics[
            "recall"
        ],

        "f1_score": metrics[
            "f1-score"
        ],

        "support": int(
            metrics[
                "support"
            ]
        ),

    })


    print(

        f"{class_id:2d} | "
        f"{class_name:16s} | "
        f"Precision: "
        f"{metrics['precision']:.4f} | "
        f"Recall: "
        f"{metrics['recall']:.4f} | "
        f"F1: "
        f"{metrics['f1-score']:.4f} | "
        f"Support: "
        f"{int(metrics['support'])}"

    )


class_metrics_df = pd.DataFrame(
    class_metrics
)


print()


# ================================================================
# CONFUSION MATRIX
# ================================================================

print("=" * 70)

print(
    "CONFUSION MATRIX"
)

print("=" * 70)


cm = confusion_matrix(

    y_true,

    y_pred,

    labels=list(
        range(NUM_CLASSES)
    )

)


confusion_df = pd.DataFrame(

    cm,

    index=EXPECTED_CLASSES,

    columns=EXPECTED_CLASSES

)


print(
    confusion_df
)

print()


# ================================================================
# PREDICTION RESULTS
# ================================================================

print("=" * 70)

print(
    "CREATING TEST PREDICTION RESULTS"
)

print("=" * 70)


prediction_rows = []


for index in range(
    len(test_df)
):

    row = test_df.iloc[index]


    true_id = int(
        y_true[index]
    )


    predicted_id = int(
        y_pred[index]
    )


    prediction_rows.append({

        "test_index": index,

        "dataset": row[
            "dataset"
        ],

        "source_filename": row[
            "source_filename"
        ],

        "feature_path": row[
            "feature_path"
        ],

        "true_class_id": true_id,

        "true_class": ID_TO_CLASS[
            true_id
        ],

        "predicted_class_id":
            predicted_id,

        "predicted_class":
            ID_TO_CLASS[
                predicted_id
            ],

        "correct":
            bool(
                true_id
                == predicted_id
            ),

        "prediction_confidence":
            float(
                probabilities[
                    index,
                    predicted_id
                ]
            ),

    })


predictions_df = pd.DataFrame(
    prediction_rows
)


if len(predictions_df) != 260:

    raise ValueError(
        "Prediction result count "
        "does not equal 260."
    )


print(
    "PASS: Prediction table created "
    "for all 260 test recordings."
)

print()


# ================================================================
# SAVE CLASS METRICS
# ================================================================

class_metrics_df.to_csv(

    CLASS_METRICS_FILE,

    index=False

)


print(
    "Class metrics saved:"
)

print(
    CLASS_METRICS_FILE
)

print()


# ================================================================
# SAVE CONFUSION MATRIX
# ================================================================

confusion_df.to_csv(

    CONFUSION_MATRIX_FILE

)


print(
    "Confusion matrix saved:"
)

print(
    CONFUSION_MATRIX_FILE
)

print()


# ================================================================
# SAVE PREDICTIONS
# ================================================================

predictions_df.to_csv(

    PREDICTIONS_FILE,

    index=False

)


print(
    "Prediction results saved:"
)

print(
    PREDICTIONS_FILE
)

print()


# ================================================================
# SAVE SUMMARY
# ================================================================

summary_rows = [

    {
        "metric":
            "test_recordings",

        "value":
            260
    },

    {
        "metric":
            "test_accuracy",

        "value":
            test_accuracy
    },

    {
        "metric":
            "test_accuracy_percent",

        "value":
            test_accuracy * 100
    },

    {
        "metric":
            "macro_precision",

        "value":
            test_precision
    },

    {
        "metric":
            "macro_recall",

        "value":
            test_recall
    },

    {
        "metric":
            "macro_f1",

        "value":
            test_macro_f1
    },

    {
        "metric":
            "weighted_f1",

        "value":
            test_weighted_f1
    },

    {
        "metric":
            "model_parameters",

        "value":
            total_parameters
    },

    {
        "metric":
            "num_classes",

        "value":
            NUM_CLASSES
    },

    {
        "metric":
            "n_mels",

        "value":
            N_MELS
    },

    {
        "metric":
            "time_frames",

        "value":
            TIME_FRAMES
    },

    {
        "metric":
            "batch_size",

        "value":
            BATCH_SIZE
    },

    {
        "metric":
            "random_seed",

        "value":
            RANDOM_SEED
    },

    {
        "metric":
            "checkpoint",

        "value":
            str(CHECKPOINT)
    },

]


summary_df = pd.DataFrame(
    summary_rows
)


summary_df.to_csv(

    SUMMARY_FILE,

    index=False

)


print(
    "Test summary saved:"
)

print(
    SUMMARY_FILE
)

print()


# ================================================================
# FINAL VERIFICATION
# ================================================================

print("=" * 70)

print(
    "FINAL OUTPUT VERIFICATION"
)

print("=" * 70)


if not SUMMARY_FILE.exists():

    raise FileNotFoundError(
        "Summary file was not created."
    )


if not CLASS_METRICS_FILE.exists():

    raise FileNotFoundError(
        "Class metrics file was not created."
    )


if not CONFUSION_MATRIX_FILE.exists():

    raise FileNotFoundError(
        "Confusion matrix file was not created."
    )


if not PREDICTIONS_FILE.exists():

    raise FileNotFoundError(
        "Prediction file was not created."
    )


if not np.isfinite(
    test_accuracy
):

    raise ValueError(
        "Test accuracy is not finite."
    )


if not np.isfinite(
    test_macro_f1
):

    raise ValueError(
        "Test Macro-F1 is not finite."
    )


if not np.isfinite(
    test_precision
):

    raise ValueError(
        "Test precision is not finite."
    )


if not np.isfinite(
    test_recall
):

    raise ValueError(
        "Test recall is not finite."
    )


print(
    "PASS: Summary file exists."
)


print(
    "PASS: Class metrics file exists."
)


print(
    "PASS: Confusion matrix file exists."
)


print(
    "PASS: Prediction file exists."
)


print(
    "PASS: All overall metrics are finite."
)

print()


# ================================================================
# FINAL RESULT
# ================================================================

print("=" * 70)

print(
    "CNN Baseline Test FINAL RESULT"
)

print("=" * 70)


print(
    "PASS: CNN Baseline Training best CNN checkpoint evaluated."
)


print(
    "PASS: Test set contained exactly 260 recordings."
)


print(
    "PASS: Test set was not used for training."
)


print(
    "PASS: Test set was not used for model selection."
)


print(
    "PASS: Test-set inference completed."
)


print(
    f"PASS: Test Accuracy = "
    f"{test_accuracy:.6f}"
)


print(
    f"PASS: Test Macro-F1 = "
    f"{test_macro_f1:.6f}"
)


print(
    f"PASS: Test Macro Precision = "
    f"{test_precision:.6f}"
)


print(
    f"PASS: Test Macro Recall = "
    f"{test_recall:.6f}"
)


print(
    f"PASS: Test Weighted-F1 = "
    f"{test_weighted_f1:.6f}"
)


print()

print(
    "Files created:"
)

print(
    SUMMARY_FILE
)

print(
    CLASS_METRICS_FILE
)

print(
    CONFUSION_MATRIX_FILE
)

print(
    PREDICTIONS_FILE
)

print()

print(
    "Original audio files were NOT modified."
)

print(
    "Original dataset split files were NOT modified."
)

print(
    "Original audio cache files were NOT modified."
)

print(
    "Original feature cache files were NOT modified."
)

print(
    "CNN Baseline Training model checkpoint was NOT modified."
)

print(
    "No test information was used for model training "
    "or model selection."
)

print()

print("=" * 70)

print(
    "CNN Baseline Test COMPLETE"
)

print("=" * 70)

