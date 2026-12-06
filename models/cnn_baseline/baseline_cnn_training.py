"""
EcoSense-AI v2 - CNN Baseline Training
BASELINE CNN MODEL TRAINING

Purpose:
    Train the verified baseline CNN model using the fixed
    13-class EcoSense-AI experimental dataset.

    This step performs ACTUAL MODEL TRAINING.

    Training data:
        988 recordings

    Validation data:
        247 recordings

    Test data:
        260 recordings

    IMPORTANT:
        The test set is NOT used during training.
        The test set is NOT used for model selection.
        The test set remains untouched until CNN Baseline Test.

    This step tests/performs:

        1. Feature manifest loading
        2. Fixed 13-class label mapping
        3. Train / validation / test separation
        4. DataLoader creation
        5. CNN model construction
        6. Baseline CNN training
        7. Validation evaluation after each epoch
        8. Best-model selection using validation Macro-F1
        9. Best model checkpoint saving
       10. Training history saving
       11. Numerical validity
       12. Reproducibility

    No original audio files are modified.
    No dataset split files are modified.
    No cached audio files are modified.
    No cached feature files are modified.
    The test set is not used for training or model selection.
"""


from pathlib import Path

import copy
import random

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader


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

MODELS_DIR = (
    PROJECT_ROOT
    / "models"
)

FEATURE_MANIFEST = (
    ANALYSIS_DIR
    / "logmel_feature_manifest.csv"
)

HISTORY_FILE = (
    ANALYSIS_DIR
    / "baseline_cnn_training_history.csv"
)

SUMMARY_FILE = (
    ANALYSIS_DIR
    / "baseline_cnn_training_summary.csv"
)

CHECKPOINT_FILE = (
    MODELS_DIR
    / "baseline_cnn_best.pt"
)


# ================================================================
# MODEL / TRAINING CONFIGURATION
# ================================================================

N_MELS = 128

TIME_FRAMES = 313

NUM_CLASSES = 13

BATCH_SIZE = 8

LEARNING_RATE = 0.001

NUM_EPOCHS = 30

RANDOM_SEED = 42

EARLY_STOPPING_PATIENCE = 7


EXPECTED_INPUT_SHAPE = (
    1,
    N_MELS,
    TIME_FRAMES
)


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


# ================================================================
# REPRODUCIBILITY
# ================================================================

random.seed(
    RANDOM_SEED
)

np.random.seed(
    RANDOM_SEED
)

torch.manual_seed(
    RANDOM_SEED
)

if torch.cuda.is_available():

    torch.cuda.manual_seed_all(
        RANDOM_SEED
    )


# ================================================================
# DEVICE
# ================================================================

if torch.cuda.is_available():

    device = torch.device(
        "cuda"
    )

else:

    device = torch.device(
        "cpu"
    )


# ================================================================
# DATASET
# ================================================================

class EcoSenseFeatureDataset(Dataset):

    def __init__(
        self,
        dataframe
    ):

        self.df = dataframe.reset_index(
            drop=True
        )

    def __len__(self):

        return len(self.df)

    def __getitem__(
        self,
        index
    ):

        row = self.df.iloc[
            index
        ]

        feature_path = Path(
            str(
                row["feature_path"]
            )
        )

        if not feature_path.exists():

            raise FileNotFoundError(
                f"Feature file not found: "
                f"{feature_path}"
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
                f"Unknown class: "
                f"{label_name}"
            )

        label = CLASS_TO_ID[
            label_name
        ]

        feature_tensor = (
            torch.from_numpy(
                feature
            ).float()
        )

        # (128, 313)
        # ->
        # (1, 128, 313)

        feature_tensor = (
            feature_tensor.unsqueeze(
                0
            )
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

            nn.BatchNorm2d(
                32
            ),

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

            nn.BatchNorm2d(
                64
            ),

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

            nn.BatchNorm2d(
                128
            ),

            nn.ReLU(),

            nn.MaxPool2d(
                kernel_size=2
            ),

            # ----------------------------------------------------
            # Global Average Pooling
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

    def forward(
        self,
        x
    ):

        x = self.features(
            x
        )

        x = self.classifier(
            x
        )

        return x


# ================================================================
# METRIC FUNCTION
# ================================================================

def calculate_metrics(
    true_labels,
    predicted_labels,
    num_classes
):

    true_labels = np.asarray(
        true_labels
    )

    predicted_labels = np.asarray(
        predicted_labels
    )

    accuracy = float(
        np.mean(
            true_labels
            ==
            predicted_labels
        )
    )

    per_class_f1 = []

    per_class_precision = []

    per_class_recall = []

    for class_id in range(
        num_classes
    ):

        tp = np.sum(
            (
                true_labels
                ==
                class_id
            )
            &
            (
                predicted_labels
                ==
                class_id
            )
        )

        fp = np.sum(
            (
                true_labels
                !=
                class_id
            )
            &
            (
                predicted_labels
                ==
                class_id
            )
        )

        fn = np.sum(
            (
                true_labels
                ==
                class_id
            )
            &
            (
                predicted_labels
                !=
                class_id
            )
        )

        if (
            tp + fp
        ) > 0:

            precision = (
                tp
                /
                (
                    tp + fp
                )
            )

        else:

            precision = 0.0

        if (
            tp + fn
        ) > 0:

            recall = (
                tp
                /
                (
                    tp + fn
                )
            )

        else:

            recall = 0.0

        if (
            precision + recall
        ) > 0:

            f1 = (
                2.0
                *
                precision
                *
                recall
                /
                (
                    precision
                    +
                    recall
                )
            )

        else:

            f1 = 0.0

        per_class_precision.append(
            precision
        )

        per_class_recall.append(
            recall
        )

        per_class_f1.append(
            f1
        )

    macro_precision = float(
        np.mean(
            per_class_precision
        )
    )

    macro_recall = float(
        np.mean(
            per_class_recall
        )
    )

    macro_f1 = float(
        np.mean(
            per_class_f1
        )
    )

    return (
        accuracy,
        macro_precision,
        macro_recall,
        macro_f1
    )


# ================================================================
# VALIDATION FUNCTION
# ================================================================

def evaluate_validation(
    model,
    loader,
    criterion
):

    model.eval()

    total_loss = 0.0

    total_samples = 0

    all_labels = []

    all_predictions = []

    with torch.no_grad():

        for features, labels in loader:

            features = features.to(
                device
            )

            labels = labels.to(
                device
            )

            logits = model(
                features
            )

            loss = criterion(
                logits,
                labels
            )

            if not torch.isfinite(
                loss
            ):

                raise ValueError(
                    "Validation loss "
                    "contains NaN or Inf."
                )

            batch_size = (
                labels.size(0)
            )

            total_loss += (
                loss.item()
                *
                batch_size
            )

            total_samples += (
                batch_size
            )

            predictions = torch.argmax(
                logits,
                dim=1
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

    average_loss = (
        total_loss
        /
        total_samples
    )

    (
        accuracy,
        macro_precision,
        macro_recall,
        macro_f1
    ) = calculate_metrics(
        all_labels,
        all_predictions,
        NUM_CLASSES
    )

    return (
        average_loss,
        accuracy,
        macro_precision,
        macro_recall,
        macro_f1
    )


# ================================================================
# START
# ================================================================

print("=" * 70)
print("EcoSense-AI v2 - CNN Baseline Training")
print("=" * 70)

print(
    "BASELINE CNN MODEL TRAINING"
)

print()

print(
    "Project root:"
)

print(
    PROJECT_ROOT
)

print()

print(
    "Feature cache:"
)

print(
    FEATURE_CACHE_DIR
)

print()

print(
    "Feature manifest:"
)

print(
    FEATURE_MANIFEST
)

print()

print(
    "Checkpoint:"
)

print(
    CHECKPOINT_FILE
)

print()


# ================================================================
# DIRECTORY VERIFICATION
# ================================================================

print("=" * 70)
print("DIRECTORY VERIFICATION")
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


if not FEATURE_MANIFEST.exists():

    raise FileNotFoundError(
        f"Feature manifest not found: "
        f"{FEATURE_MANIFEST}"
    )

print(
    "PASS: Feature manifest exists."
)


MODELS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

print(
    "PASS: Model directory ready."
)

print()


# ================================================================
# CONFIGURATION
# ================================================================

print("=" * 70)
print("TRAINING CONFIGURATION")
print("=" * 70)

print(
    f"Device: {device}"
)

print(
    f"Mel bins: {N_MELS}"
)

print(
    f"Time frames: {TIME_FRAMES}"
)

print(
    f"Number of classes: {NUM_CLASSES}"
)

print(
    f"Batch size: {BATCH_SIZE}"
)

print(
    f"Learning rate: {LEARNING_RATE}"
)

print(
    f"Maximum epochs: {NUM_EPOCHS}"
)

print(
    f"Random seed: {RANDOM_SEED}"
)

print(
    f"Early stopping patience: "
    f"{EARLY_STOPPING_PATIENCE}"
)

print()

print(
    "IMPORTANT:"
)

print(
    "Test set is NOT used for training "
    "or model selection."
)

print()


# ================================================================
# LOAD MANIFEST
# ================================================================

print("=" * 70)
print("LOADING FEATURE MANIFEST")
print("=" * 70)


manifest = pd.read_csv(
    FEATURE_MANIFEST
)


print(
    f"Manifest rows: "
    f"{len(manifest)}"
)

print()


required_columns = [

    "dataset",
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
    "PASS: Required manifest columns present."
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
print("CLASS VERIFICATION")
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
        "the expected 13 classes."
    )


print(
    "PASS: Exactly the expected 13 classes."
)

print()


# ================================================================
# SPLIT VERIFICATION
# ================================================================

print("=" * 70)
print("SPLIT VERIFICATION")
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
# CREATE DATAFRAMES
# ================================================================

print("=" * 70)
print("PREPARING TRAIN / VALIDATION / TEST DATA")
print("=" * 70)


train_df = manifest[
    manifest["split"] == "train"
].copy()

validation_df = manifest[
    manifest["split"] == "validation"
].copy()

test_df = manifest[
    manifest["split"] == "test"
].copy()


print(
    f"Training samples: "
    f"{len(train_df)}"
)

print(
    f"Validation samples: "
    f"{len(validation_df)}"
)

print(
    f"Test samples: "
    f"{len(test_df)}"
)

print()


if len(train_df) != 988:

    raise ValueError(
        "Training split count is incorrect."
    )


if len(validation_df) != 247:

    raise ValueError(
        "Validation split count is incorrect."
    )


if len(test_df) != 260:

    raise ValueError(
        "Test split count is incorrect."
    )


print(
    "PASS: Fixed experimental split "
    "configuration verified."
)

print()


# ================================================================
# TEST-SET ISOLATION CHECK
# ================================================================

print("=" * 70)
print("TEST-SET ISOLATION CHECK")
print("=" * 70)


train_paths = set(
    train_df[
        "feature_path"
    ]
    .astype(str)
)

validation_paths = set(
    validation_df[
        "feature_path"
    ]
    .astype(str)
)

test_paths = set(
    test_df[
        "feature_path"
    ]
    .astype(str
    )
)


if train_paths & validation_paths:

    raise ValueError(
        "Feature path overlap detected "
        "between train and validation."
    )


if train_paths & test_paths:

    raise ValueError(
        "Feature path overlap detected "
        "between train and test."
    )


if validation_paths & test_paths:

    raise ValueError(
        "Feature path overlap detected "
        "between validation and test."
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
# CREATE DATASETS
# ================================================================

print("=" * 70)
print("CREATING DATASETS")
print("=" * 70)


train_dataset = EcoSenseFeatureDataset(
    train_df
)

validation_dataset = EcoSenseFeatureDataset(
    validation_df
)

test_dataset = EcoSenseFeatureDataset(
    test_df
)


print(
    "PASS: Training dataset created."
)

print(
    "PASS: Validation dataset created."
)

print(
    "PASS: Test dataset created."
)

print()


# ================================================================
# CREATE DATALOADERS
# ================================================================

print("=" * 70)
print("CREATING DATALOADERS")
print("=" * 70)


generator = torch.Generator()

generator.manual_seed(
    RANDOM_SEED
)


train_loader = DataLoader(

    train_dataset,

    batch_size=BATCH_SIZE,

    shuffle=True,

    num_workers=0,

    generator=generator
)


validation_loader = DataLoader(

    validation_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False,

    num_workers=0
)


test_loader = DataLoader(

    test_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False,

    num_workers=0
)


print(
    "PASS: Training DataLoader created."
)

print(
    "PASS: Validation DataLoader created."
)

print(
    "PASS: Test DataLoader created."
)

print()


# ================================================================
# DATALOADER TEST
# ================================================================

print("=" * 70)
print("DATALOADER BATCH TEST")
print("=" * 70)


features, labels = next(
    iter(train_loader)
)


print(
    f"Batch feature shape: "
    f"{tuple(features.shape)}"
)

print(
    f"Batch feature dtype: "
    f"{features.dtype}"
)

print(
    f"Batch label shape: "
    f"{tuple(labels.shape)}"
)

print(
    f"Batch label dtype: "
    f"{labels.dtype}"
)

print()


expected_batch_shape = (

    BATCH_SIZE,

    1,

    N_MELS,

    TIME_FRAMES
)


if tuple(
    features.shape
) != expected_batch_shape:

    raise ValueError(
        f"Expected batch shape "
        f"{expected_batch_shape}, "
        f"got {tuple(features.shape)}"
    )


if features.dtype != torch.float32:

    raise ValueError(
        f"Expected torch.float32, "
        f"got {features.dtype}"
    )


if tuple(
    labels.shape
) != (
    BATCH_SIZE,
):

    raise ValueError(
        "Incorrect label batch shape."
    )


if labels.dtype != torch.long:

    raise ValueError(
        "Labels must use torch.long."
    )


if not torch.isfinite(
    features
).all():

    raise ValueError(
        "Training batch contains NaN "
        "or Inf."
    )


print(
    "PASS: Feature batch shape is correct."
)

print(
    "PASS: Feature batch dtype is correct."
)

print(
    "PASS: Label batch shape is correct."
)

print(
    "PASS: Label dtype is correct."
)

print(
    "PASS: Training batch contains "
    "finite numerical values."
)

print()


# ================================================================
# MODEL CONSTRUCTION
# ================================================================

print("=" * 70)
print("MODEL CONSTRUCTION")
print("=" * 70)


model = EcoSenseCNN()

model = model.to(
    device
)


print(
    model
)

print()


total_parameters = sum(

    parameter.numel()

    for parameter in model.parameters()
)


trainable_parameters = sum(

    parameter.numel()

    for parameter in model.parameters()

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

print()


if trainable_parameters <= 0:

    raise ValueError(
        "Model has no trainable parameters."
    )


print(
    "PASS: Baseline CNN constructed."
)

print()


# ================================================================
# LOSS AND OPTIMIZER
# ================================================================

criterion = nn.CrossEntropyLoss()


optimizer = torch.optim.Adam(

    model.parameters(),

    lr=LEARNING_RATE
)


# ================================================================
# TRAINING
# ================================================================

print("=" * 70)
print("BASELINE CNN TRAINING")
print("=" * 70)

print()

print(
    "Training will use:"
)

print(
    "  Training set: 988 recordings"
)

print(
    "  Validation set: 247 recordings"
)

print(
    "  Test set: 260 recordings "
    "(NOT USED)"
)

print()

print(
    "Starting training..."
)

print()


history = []

best_validation_macro_f1 = -1.0

best_validation_loss = float(
    "inf"
)

best_epoch = 0

best_model_state = None

epochs_without_improvement = 0


for epoch in range(
    1,
    NUM_EPOCHS + 1
):

    # ------------------------------------------------------------
    # TRAINING MODE
    # ------------------------------------------------------------

    model.train()

    running_loss = 0.0

    correct = 0

    total = 0

    epoch_predictions = []

    epoch_labels = []


    for batch_features, batch_labels in (
        train_loader
    ):

        batch_features = (
            batch_features.to(
                device
            )
        )

        batch_labels = (
            batch_labels.to(
                device
            )
        )


        optimizer.zero_grad()


        logits = model(
            batch_features
        )


        loss = criterion(
            logits,
            batch_labels
        )


        if not torch.isfinite(
            loss
        ):

            raise ValueError(
                f"Non-finite training loss "
                f"at epoch {epoch}."
            )


        loss.backward()


        for parameter in model.parameters():

            if parameter.grad is not None:

                if not torch.isfinite(
                    parameter.grad
                ).all():

                    raise ValueError(
                        f"Invalid gradient detected "
                        f"at epoch {epoch}."
                    )


        optimizer.step()


        batch_size = (
            batch_labels.size(0)
        )


        running_loss += (
            loss.item()
            *
            batch_size
        )


        predictions = torch.argmax(
            logits,
            dim=1
        )


        correct += int(
            (
                predictions
                ==
                batch_labels
            )
            .sum()
            .item()
        )


        total += batch_size


        epoch_predictions.extend(
            predictions.detach()
            .cpu()
            .numpy()
        )


        epoch_labels.extend(
            batch_labels.detach()
            .cpu()
            .numpy()
        )


    train_loss = (
        running_loss
        /
        total
    )


    train_accuracy = (
        correct
        /
        total
    )


    (
        train_accuracy_check,
        train_precision,
        train_recall,
        train_macro_f1
    ) = calculate_metrics(
        epoch_labels,
        epoch_predictions,
        NUM_CLASSES
    )


    # ------------------------------------------------------------
    # VALIDATION
    # ------------------------------------------------------------

    (
        validation_loss,
        validation_accuracy,
        validation_precision,
        validation_recall,
        validation_macro_f1
    ) = evaluate_validation(
        model,
        validation_loader,
        criterion
    )


    # ------------------------------------------------------------
    # NUMERICAL VALIDITY
    # ------------------------------------------------------------

    values_to_check = [

        train_loss,
        train_accuracy,
        train_macro_f1,
        validation_loss,
        validation_accuracy,
        validation_macro_f1,

    ]


    if not all(
        np.isfinite(
            value
        )
        for value in values_to_check
    ):

        raise ValueError(
            f"Non-finite metric detected "
            f"at epoch {epoch}."
        )


    # ------------------------------------------------------------
    # IMPROVEMENT CHECK
    # ------------------------------------------------------------

    improved = (

        validation_macro_f1
        >
        best_validation_macro_f1

    )


    if improved:

        best_validation_macro_f1 = (
            validation_macro_f1
        )

        best_validation_loss = (
            validation_loss
        )

        best_epoch = epoch

        best_model_state = copy.deepcopy(
            model.state_dict()
        )

        epochs_without_improvement = 0

    else:

        epochs_without_improvement += 1


    # ------------------------------------------------------------
    # SAVE HISTORY
    # ------------------------------------------------------------

    history.append(

        {

            "epoch": epoch,

            "train_loss": train_loss,

            "train_accuracy": train_accuracy,

            "train_precision": train_precision,

            "train_recall": train_recall,

            "train_macro_f1": train_macro_f1,

            "validation_loss": validation_loss,

            "validation_accuracy": (
                validation_accuracy
            ),

            "validation_precision": (
                validation_precision
            ),

            "validation_recall": (
                validation_recall
            ),

            "validation_macro_f1": (
                validation_macro_f1
            ),

            "best_validation_macro_f1": (
                best_validation_macro_f1
            ),

            "learning_rate": (
                optimizer.param_groups[0]["lr"]
            ),

        }

    )


    # ------------------------------------------------------------
    # PRINT EPOCH RESULT
    # ------------------------------------------------------------

    marker = ""

    if improved:

        marker = "  <-- BEST"


    print(

        f"Epoch {epoch:02d}/{NUM_EPOCHS} | "

        f"Train Loss: {train_loss:.4f} | "

        f"Train Acc: {train_accuracy:.4f} | "

        f"Train F1: {train_macro_f1:.4f} | "

        f"Val Loss: {validation_loss:.4f} | "

        f"Val Acc: {validation_accuracy:.4f} | "

        f"Val F1: {validation_macro_f1:.4f}"

        f"{marker}"

    )


    # ------------------------------------------------------------
    # EARLY STOPPING
    # ------------------------------------------------------------

    if (
        epochs_without_improvement
        >=
        EARLY_STOPPING_PATIENCE
    ):

        print()

        print(
            f"Early stopping triggered at "
            f"epoch {epoch}."
        )

        print(
            f"Best validation Macro-F1: "
            f"{best_validation_macro_f1:.6f}"
        )

        print(
            f"Best epoch: "
            f"{best_epoch}"
        )

        break


# ================================================================
# TRAINING COMPLETION
# ================================================================

print()

print("=" * 70)
print("TRAINING COMPLETED")
print("=" * 70)

print()

if best_model_state is None:

    raise RuntimeError(
        "No valid best model was produced."
    )


print(
    f"Best epoch: "
    f"{best_epoch}"
)

print(
    f"Best validation Macro-F1: "
    f"{best_validation_macro_f1:.6f}"
)

print(
    f"Best validation loss: "
    f"{best_validation_loss:.6f}"
)

print()


# ================================================================
# RESTORE BEST MODEL
# ================================================================

model.load_state_dict(
    best_model_state
)

model = model.to(
    device
)

model.eval()


print(
    "PASS: Best validation model restored."
)

print()


# ================================================================
# FINAL VALIDATION CHECK
# ================================================================

print("=" * 70)
print("BEST MODEL VALIDATION CHECK")
print("=" * 70)


(
    final_validation_loss,
    final_validation_accuracy,
    final_validation_precision,
    final_validation_recall,
    final_validation_macro_f1
) = evaluate_validation(
    model,
    validation_loader,
    criterion
)


print(
    f"Validation loss: "
    f"{final_validation_loss:.6f}"
)

print(
    f"Validation accuracy: "
    f"{final_validation_accuracy:.6f}"
)

print(
    f"Validation precision: "
    f"{final_validation_precision:.6f}"
)

print(
    f"Validation recall: "
    f"{final_validation_recall:.6f}"
)

print(
    f"Validation Macro-F1: "
    f"{final_validation_macro_f1:.6f}"
)

print()


if not np.isfinite(
    final_validation_macro_f1
):

    raise ValueError(
        "Final validation Macro-F1 "
        "is not finite."
    )


if abs(
    final_validation_macro_f1
    -
    best_validation_macro_f1
) > 1e-6:

    raise ValueError(
        "Restored model validation "
        "Macro-F1 does not match "
        "the recorded best value."
    )


print(
    "PASS: Best model validation "
    "result verified."
)

print()


# ================================================================
# SAVE CHECKPOINT
# ================================================================

print("=" * 70)
print("SAVING BEST MODEL CHECKPOINT")
print("=" * 70)


checkpoint = {

    "step": 19,

    "model_name": (
        "EcoSenseCNN"
    ),

    "model_state_dict": (
        model.state_dict()
    ),

    "class_to_id": CLASS_TO_ID,

    "classes": EXPECTED_CLASSES,

    "n_mels": N_MELS,

    "time_frames": TIME_FRAMES,

    "num_classes": NUM_CLASSES,

    "batch_size": BATCH_SIZE,

    "learning_rate": LEARNING_RATE,

    "best_epoch": best_epoch,

    "best_validation_macro_f1": (
        best_validation_macro_f1
    ),

    "best_validation_loss": (
        best_validation_loss
    ),

    "random_seed": RANDOM_SEED,

    "train_count": len(train_df),

    "validation_count": len(validation_df),

    "test_count": len(test_df),

}


torch.save(
    checkpoint,
    CHECKPOINT_FILE
)


if not CHECKPOINT_FILE.exists():

    raise FileNotFoundError(
        "Checkpoint was not created."
    )


checkpoint_size = (
    CHECKPOINT_FILE.stat().st_size
)


if checkpoint_size <= 0:

    raise ValueError(
        "Checkpoint file is empty."
    )


print(
    f"Checkpoint saved:"
)

print(
    CHECKPOINT_FILE
)

print(
    f"Checkpoint size: "
    f"{checkpoint_size:,} bytes"
)

print()

print(
    "PASS: Best CNN checkpoint saved."
)

print()


# ================================================================
# SAVE TRAINING HISTORY
# ================================================================

history_df = pd.DataFrame(
    history
)


history_df.to_csv(
    HISTORY_FILE,
    index=False
)


if not HISTORY_FILE.exists():

    raise FileNotFoundError(
        "Training history file was not created."
    )


print(
    "Training history saved:"
)

print(
    HISTORY_FILE
)

print()


# ================================================================
# SAVE SUMMARY
# ================================================================

summary_rows = [

    {
        "item": "step",
        "value": 19
    },

    {
        "item": "model",
        "value": "EcoSenseCNN"
    },

    {
        "item": "training_samples",
        "value": len(train_df)
    },

    {
        "item": "validation_samples",
        "value": len(validation_df)
    },

    {
        "item": "test_samples",
        "value": len(test_df)
    },

    {
        "item": "test_used_for_training",
        "value": False
    },

    {
        "item": "test_used_for_model_selection",
        "value": False
    },

    {
        "item": "num_classes",
        "value": NUM_CLASSES
    },

    {
        "item": "n_mels",
        "value": N_MELS
    },

    {
        "item": "time_frames",
        "value": TIME_FRAMES
    },

    {
        "item": "batch_size",
        "value": BATCH_SIZE
    },

    {
        "item": "learning_rate",
        "value": LEARNING_RATE
    },

    {
        "item": "maximum_epochs",
        "value": NUM_EPOCHS
    },

    {
        "item": "epochs_completed",
        "value": len(history_df)
    },

    {
        "item": "best_epoch",
        "value": best_epoch
    },

    {
        "item": "total_parameters",
        "value": total_parameters
    },

    {
        "item": "trainable_parameters",
        "value": trainable_parameters
    },

    {
        "item": "best_validation_loss",
        "value": best_validation_loss
    },

    {
        "item": "best_validation_accuracy",
        "value": final_validation_accuracy
    },

    {
        "item": "best_validation_precision",
        "value": final_validation_precision
    },

    {
        "item": "best_validation_recall",
        "value": final_validation_recall
    },

    {
        "item": "best_validation_macro_f1",
        "value": final_validation_macro_f1
    },

    {
        "item": "random_seed",
        "value": RANDOM_SEED
    },

    {
        "item": "checkpoint",
        "value": str(CHECKPOINT_FILE)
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
    "Training summary saved:"
)

print(
    SUMMARY_FILE
)

print()


# ================================================================
# IMPORTANT TEST-SET NOTICE
# ================================================================

print("=" * 70)
print("TEST-SET STATUS")
print("=" * 70)

print()

print(
    "Test recordings: 260"
)

print(
    "Test set used for training: NO"
)

print(
    "Test set used for validation: NO"
)

print(
    "Test set used for model selection: NO"
)

print()

print(
    "PASS: Test set remains untouched."
)

print()


# ================================================================
# FINAL RESULT
# ================================================================

print("=" * 70)
print("CNN Baseline Training FINAL RESULT")
print("=" * 70)

print()

print(
    "PASS: Baseline CNN training completed."
)

print(
    f"PASS: Best epoch = {best_epoch}"
)

print(
    f"PASS: Best validation Macro-F1 = "
    f"{final_validation_macro_f1:.6f}"
)

print(
    f"PASS: Best validation accuracy = "
    f"{final_validation_accuracy:.6f}"
)

print(
    f"PASS: Best validation loss = "
    f"{final_validation_loss:.6f}"
)

print(
    "PASS: Best model checkpoint saved."
)

print(
    "PASS: Training history saved."
)

print(
    "PASS: Training summary saved."
)

print(
    "PASS: Test set remained isolated."
)

print()

print(
    "Files created:"
)

print(
    HISTORY_FILE
)

print(
    SUMMARY_FILE
)

print(
    CHECKPOINT_FILE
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
    "Test recordings were NOT used for training "
    "or model selection."
)

print()

print("=" * 70)
print("CNN Baseline Training COMPLETE")
print("=" * 70)