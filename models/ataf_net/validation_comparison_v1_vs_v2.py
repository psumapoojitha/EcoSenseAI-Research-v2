"""
EcoSense-AI v2 - ATAF-NET v1 vs v2 Validation
ATAF-NET v1 vs ATAF-NET v2 TEMPORAL INTERACTION VALIDATION COMPARISON

Frozen validation-only comparison. Test data is not loaded or evaluated.
"""

import json
import hashlib
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

SEED = 42
PROJECT_ROOT = Path(__import__("os").environ.get("ECOSENSE_ROOT", "."))
ANALYSIS_ROOT = PROJECT_ROOT / "datasets" / "analysis"
YAMNET_EMBEDDINGS_DIR = ANALYSIS_ROOT / "yamnet_embeddings"
ACOUSTIC_FEATURE_SCALING_DIR = ANALYSIS_ROOT / "acoustic_feature_scaling"
ACOUSTIC_ADAPTIVE_FUSION_DIR = ANALYSIS_ROOT / "acoustic_adaptive_fusion"
ATAF_NET_V1_TRAINING_DIR = ANALYSIS_ROOT / "ataf_net_v1_training"
ATAF_NET_V2_TRAINING_DIR = ANALYSIS_ROOT / "ataf_net_v2_training"
YAMNET_EMBEDDINGS_MANIFEST = YAMNET_EMBEDDINGS_DIR / "yamnet_embedding_manifest.csv"
ACOUSTIC_FEATURE_SCALING_MATRIX = ACOUSTIC_FEATURE_SCALING_DIR / "features" / "scaled_acoustic_feature_matrix.npy"
ACOUSTIC_ADAPTIVE_FUSION_MANIFEST = ACOUSTIC_ADAPTIVE_FUSION_DIR / "results" / "acoustic_adaptive_fusion_manifest.csv"
ATAF_NET_V1_TRAINING_TEMPORAL_MANIFEST = ATAF_NET_V1_TRAINING_DIR / "results" / "ataf_net_v1_training_ataf_temporal_feature_manifest.csv"
ATAF_NET_V2_TRAINING_TEMPORAL_MANIFEST = ATAF_NET_V2_TRAINING_DIR / "results" / "ataf_net_v2_training_ataf_temporal_feature_manifest.csv"
ATAF_NET_V1_TRAINING_MODEL = ATAF_NET_V1_TRAINING_DIR / "models" / "ataf_net_v1_training_best_ataf_net_model.pt"
ATAF_NET_V2_TRAINING_MODEL = ATAF_NET_V2_TRAINING_DIR / "models" / "ataf_net_v2_training_best_ataf_net_model.pt"
OUTPUT_DIR = ANALYSIS_ROOT / "ataf_net_v1_vs_v2_validation"
RESULT_DIR = OUTPUT_DIR / "results"
CONFIG_DIR = OUTPUT_DIR / "config"
for d in [RESULT_DIR, CONFIG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

EXPECTED_TOTAL = 1495
EXPECTED_TRAIN = 988
EXPECTED_VALIDATION = 247
EXPECTED_TEST = 260
YAMNET_DIM = 1024
AST_DIM = 768
ACOUSTIC_DIM = 52
TEMPORAL_LENGTH = 10
ACOUSTIC_PROJECTION_DIM = 128
GATE_HIDDEN_DIM = 128
TEMPORAL_HIDDEN_DIM = 256
ATTENTION_HIDDEN_DIM = 128
NUM_CLASSES = 13
EXPECTED_CLASSES = [
    "chainsaw", "chirping_birds", "clapping", "fireworks", "footsteps", "frog",
    "hand_saw", "helicopter", "insects", "rain", "thunderstorm", "water_drops", "wind"
]
CLASS_TO_INDEX = {name: i for i, name in enumerate(EXPECTED_CLASSES)}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 16


def banner(text):
    print("\n" + "=" * 78)
    print(text)
    print("=" * 78)


def passed(text):
    print("PASS: " + text)


def fail(text):
    raise RuntimeError("FAIL: " + text)


def require(path, label):
    if not path.exists():
        fail(f"{label} missing: {path}")
    passed(f"{label} located.")


def normalize_split(value):
    text = str(value).strip().lower()
    if text in {"train", "training"}:
        return "train"
    if text in {"val", "valid", "validation"}:
        return "validation"
    if text in {"test", "testing"}:
        return "test"
    return text


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

banner("EcoSense-AI v2 - ATAF-NET v1 vs v2 Validation")
print("ATAF-NET v1 vs ATAF-NET v2 TEMPORAL INTERACTION VALIDATION COMPARISON")
print("Test data is NOT loaded, evaluated, or used in this step.")

banner("SOURCE ARTIFACT VERIFICATION")
for path, label in [
    (YAMNET_EMBEDDINGS_MANIFEST, "YAMNet Embeddings manifest"),
    (ACOUSTIC_FEATURE_SCALING_MATRIX, "Acoustic Feature Scaling acoustic matrix"),
    (ACOUSTIC_ADAPTIVE_FUSION_MANIFEST, "Acoustic Adaptive Fusion fusion manifest"),
    (ATAF_NET_V1_TRAINING_TEMPORAL_MANIFEST, "ATAF-NET v1 Training temporal manifest"),
    (ATAF_NET_V2_TRAINING_TEMPORAL_MANIFEST, "ATAF-NET v2 Training temporal manifest"),
    (ATAF_NET_V1_TRAINING_MODEL, "ATAF-NET v1 Training best model"),
    (ATAF_NET_V2_TRAINING_MODEL, "ATAF-NET v2 Training best model"),
]:
    require(path, label)

banner("LOADING SOURCE ARTIFACTS")
yamnet_df = pd.read_csv(YAMNET_EMBEDDINGS_MANIFEST)
fusion_df = pd.read_csv(ACOUSTIC_ADAPTIVE_FUSION_MANIFEST)
v1_df = pd.read_csv(ATAF_NET_V1_TRAINING_TEMPORAL_MANIFEST)
v2_df = pd.read_csv(ATAF_NET_V2_TRAINING_TEMPORAL_MANIFEST)
acoustic_matrix = np.load(ACOUSTIC_FEATURE_SCALING_MATRIX)

if len(yamnet_df) != EXPECTED_TOTAL:
    fail(f"YAMNet Embeddings manifest row count: {len(yamnet_df)}")
if len(fusion_df) != EXPECTED_TOTAL:
    fail(f"Acoustic Adaptive Fusion manifest row count: {len(fusion_df)}")
if acoustic_matrix.shape != (EXPECTED_TOTAL, ACOUSTIC_DIM):
    fail(f"Acoustic matrix shape mismatch: {acoustic_matrix.shape}")
passed("1495-recording source artifacts verified.")

for df, name in [(v1_df, "ATAF-NET v1 Training"), (v2_df, "ATAF-NET v2 Training")]:
    mapped = df["split"].map(normalize_split)
    counts = mapped.value_counts().to_dict()
    if len(df) != EXPECTED_TRAIN + EXPECTED_VALIDATION:
        fail(f"{name} temporal manifest has {len(df)} rows, expected 1235.")
    if "test" in set(mapped):
        fail(f"{name} temporal manifest contains test recordings.")
    if counts.get("train", 0) != EXPECTED_TRAIN or counts.get("validation", 0) != EXPECTED_VALIDATION:
        fail(f"{name} split counts incorrect: {counts}")
passed("Both temporal caches contain exactly 988 train + 247 validation recordings and no test recordings.")

banner("VALIDATION IDENTITY VERIFICATION")
v1_val = v1_df[v1_df["split"].map(normalize_split) == "validation"].copy()
v2_val = v2_df[v2_df["split"].map(normalize_split) == "validation"].copy()
if set(v1_val["recording_id"]) != set(v2_val["recording_id"]):
    fail("ATAF-NET v1 Training and ATAF-NET v2 Training validation recording IDs do not match.")
if len(v1_val) != EXPECTED_VALIDATION or len(v2_val) != EXPECTED_VALIDATION:
    fail("Validation partition is not 247 recordings.")
passed("Exact same 247 validation recordings verified for ATAF-NET v1 Training and ATAF-NET v2 Training.")

fusion_index = {rid: i for i, rid in enumerate(fusion_df["recording_id"].tolist())}
v2_by_id = v2_val.set_index("recording_id")
rows = []
acoustic_indices = []
for rid in v1_val["recording_id"].tolist():
    r1 = v1_val.set_index("recording_id").loc[rid]
    r2 = v2_by_id.loc[rid]
    if str(r1["unified_class"]) != str(r2["unified_class"]):
        fail(f"Validation class mismatch for recording {rid}")
    if rid not in fusion_index:
        fail(f"Recording {rid} missing from Acoustic Adaptive Fusion manifest")
    rows.append({
        "recording_id": rid,
        "unified_class": str(r1["unified_class"]),
        "v1_path": str(r1["aligned_sequence_path"]),
        "v2_path": str(r2["aligned_sequence_path"]),
    })
    acoustic_indices.append(fusion_index[rid])
validation_alignment = pd.DataFrame(rows)
validation_alignment.to_csv(RESULT_DIR / "validation_recording_alignment.csv", index=False)
passed("Validation classes and acoustic-feature indices aligned exactly.")

# === Exact ATAF-NET v1 Training Dataset/model implementation ===
class ATAFDataset(
    Dataset
):

    def __init__(
        self,
        dataframe,
        acoustic_matrix,
        acoustic_indices,
    ):

        self.dataframe = dataframe.reset_index(
            drop=True
        )

        self.acoustic = torch.tensor(
            acoustic_matrix[
                acoustic_indices
            ],
            dtype=torch.float32,
        )

        self.labels = torch.tensor(
            [
                CLASS_TO_INDEX[
                    str(class_name)
                ]
                for class_name in self.dataframe[
                    "unified_class"
                ]
            ],
            dtype=torch.long,
        )

    def __len__(
        self
    ):

        return len(
            self.dataframe
        )

    def __getitem__(
        self,
        index
    ):

        row = self.dataframe.iloc[
            index
        ]

        temporal = np.load(
            row[
                "aligned_sequence_path"
            ]
        )

        yamnet = torch.tensor(
            temporal[
                "yamnet"
            ],
            dtype=torch.float32,
        )

        ast = torch.tensor(
            temporal[
                "ast"
            ],
            dtype=torch.float32,
        )

        acoustic = self.acoustic[
            index
        ]

        label = self.labels[
            index
        ]

        return (
            yamnet,
            ast,
            acoustic,
            label,
        )



class ATAFNet(
    nn.Module
):

    def __init__(
        self,
        yamnet_dim=YAMNET_DIM,
        ast_dim=AST_DIM,
        acoustic_dim=ACOUSTIC_DIM,
        acoustic_projection_dim=ACOUSTIC_PROJECTION_DIM,
        gate_hidden_dim=GATE_HIDDEN_DIM,
        temporal_hidden_dim=TEMPORAL_HIDDEN_DIM,
        attention_hidden_dim=ATTENTION_HIDDEN_DIM,
        num_classes=NUM_CLASSES,
    ):

        super().__init__()

        self.yamnet_dim = (
            yamnet_dim
        )

        self.ast_dim = (
            ast_dim
        )

        self.acoustic_dim = (
            acoustic_dim
        )

        self.fusion_dim = (
            yamnet_dim
            + ast_dim
        )

        # --------------------------------------------------------------
        # Acoustic projection
        # --------------------------------------------------------------

        self.acoustic_projection = nn.Sequential(
            nn.Linear(
                acoustic_dim,
                acoustic_projection_dim,
            ),
            nn.ReLU(),
            nn.Dropout(0.10),
        )

        # --------------------------------------------------------------
        # Acoustic-conditioned YAMNet gate
        # --------------------------------------------------------------

        self.yamnet_gate = nn.Sequential(
            nn.Linear(
                acoustic_projection_dim,
                gate_hidden_dim,
            ),
            nn.ReLU(),

            nn.Linear(
                gate_hidden_dim,
                yamnet_dim,
            ),
            nn.Sigmoid(),
        )

        # --------------------------------------------------------------
        # Acoustic-conditioned AST gate
        # --------------------------------------------------------------

        self.ast_gate = nn.Sequential(
            nn.Linear(
                acoustic_projection_dim,
                gate_hidden_dim,
            ),
            nn.ReLU(),

            nn.Linear(
                gate_hidden_dim,
                ast_dim,
            ),
            nn.Sigmoid(),
        )

        # --------------------------------------------------------------
        # Temporal fusion projection
        # --------------------------------------------------------------

        self.temporal_projection = nn.Sequential(
            nn.Linear(
                self.fusion_dim,
                temporal_hidden_dim,
            ),
            nn.ReLU(),
            nn.Dropout(0.10),
        )

        # --------------------------------------------------------------
        # Acoustic-guided temporal attention
        # --------------------------------------------------------------

        self.temporal_attention = nn.Sequential(
            nn.Linear(
                temporal_hidden_dim
                + acoustic_projection_dim,
                attention_hidden_dim,
            ),
            nn.Tanh(),

            nn.Linear(
                attention_hidden_dim,
                1,
            ),
        )

        # --------------------------------------------------------------
        # Final classifier
        # --------------------------------------------------------------

        self.classifier = nn.Sequential(
            nn.Linear(
                temporal_hidden_dim,
                256,
            ),
            nn.ReLU(),
            nn.Dropout(0.30),

            nn.Linear(
                256,
                128,
            ),
            nn.ReLU(),
            nn.Dropout(0.20),

            nn.Linear(
                128,
                num_classes,
            ),
        )

    def forward(
        self,
        yamnet,
        ast,
        acoustic,
        return_attention=False,
    ):

        # --------------------------------------------------------------
        # Acoustic representation
        # --------------------------------------------------------------

        acoustic_projected = (
            self.acoustic_projection(
                acoustic
            )
        )

        # --------------------------------------------------------------
        # Acoustic modality gates
        # --------------------------------------------------------------

        yamnet_gate = (
            self.yamnet_gate(
                acoustic_projected
            )
            .unsqueeze(1)
        )

        ast_gate = (
            self.ast_gate(
                acoustic_projected
            )
            .unsqueeze(1)
        )

        # --------------------------------------------------------------
        # Weighted temporal modalities
        # --------------------------------------------------------------

        weighted_yamnet = (
            yamnet
            * yamnet_gate
        )

        weighted_ast = (
            ast
            * ast_gate
        )

        # --------------------------------------------------------------
        # Cross-modal temporal fusion
        # --------------------------------------------------------------

        fused_sequence = torch.cat(
            [
                weighted_yamnet,
                weighted_ast,
            ],
            dim=-1,
        )

        temporal_features = (
            self.temporal_projection(
                fused_sequence
            )
        )

        # --------------------------------------------------------------
        # Acoustic-guided temporal attention
        # --------------------------------------------------------------

        acoustic_sequence = (
            acoustic_projected
            .unsqueeze(1)
            .expand(
                -1,
                temporal_features.shape[1],
                -1,
            )
        )

        attention_input = torch.cat(
            [
                temporal_features,
                acoustic_sequence,
            ],
            dim=-1,
        )

        attention_scores = (
            self.temporal_attention(
                attention_input
            )
            .squeeze(-1)
        )

        attention_weights = torch.softmax(
            attention_scores,
            dim=1,
        )

        # --------------------------------------------------------------
        # Weighted temporal pooling
        # --------------------------------------------------------------

        pooled = torch.sum(
            temporal_features
            * attention_weights.unsqueeze(-1),
            dim=1,
        )

        # --------------------------------------------------------------
        # Classification
        # --------------------------------------------------------------

        logits = self.classifier(
            pooled
        )

        if return_attention:

            return (
                logits,
                attention_weights,
                yamnet_gate.squeeze(1),
                ast_gate.squeeze(1),
            )

        return logits




# === Exact ATAF-NET v2 Training model implementation ===
class ATAFNetV2(nn.Module):
    """
    ATAF-NET v2: Acoustic-Guided Temporal Adaptive Fusion Network
    with a lightweight residual temporal interaction block.

    The ATAF-NET v1 Training inputs, temporal alignment, modality gates, and classifier
    dimensions are preserved. The controlled architectural change is the
    residual depthwise-separable temporal convolution after multimodal fusion.
    """

    def __init__(
        self,
        yamnet_dim=YAMNET_DIM,
        ast_dim=AST_DIM,
        acoustic_dim=ACOUSTIC_DIM,
        acoustic_projection_dim=ACOUSTIC_PROJECTION_DIM,
        gate_hidden_dim=GATE_HIDDEN_DIM,
        temporal_hidden_dim=TEMPORAL_HIDDEN_DIM,
        attention_hidden_dim=ATTENTION_HIDDEN_DIM,
        num_classes=NUM_CLASSES,
    ):
        super().__init__()

        self.yamnet_dim = yamnet_dim
        self.ast_dim = ast_dim
        self.acoustic_dim = acoustic_dim
        self.fusion_dim = yamnet_dim + ast_dim

        # Acoustic representation: unchanged from v1.
        self.acoustic_projection = nn.Sequential(
            nn.Linear(acoustic_dim, acoustic_projection_dim),
            nn.ReLU(),
            nn.Dropout(0.10),
        )

        # Acoustic-conditioned modality gates: unchanged from v1.
        self.yamnet_gate = nn.Sequential(
            nn.Linear(acoustic_projection_dim, gate_hidden_dim),
            nn.ReLU(),
            nn.Linear(gate_hidden_dim, yamnet_dim),
            nn.Sigmoid(),
        )

        self.ast_gate = nn.Sequential(
            nn.Linear(acoustic_projection_dim, gate_hidden_dim),
            nn.ReLU(),
            nn.Linear(gate_hidden_dim, ast_dim),
            nn.Sigmoid(),
        )

        # Multimodal fusion projection: unchanged dimensionality.
        self.temporal_projection = nn.Sequential(
            nn.Linear(self.fusion_dim, temporal_hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.10),
        )

        # --------------------------------------------------------------
        # NEW: lightweight residual temporal interaction
        # --------------------------------------------------------------
        # Input/output: B x T x 256
        # Depthwise temporal convolution models local temporal context
        # without introducing a large recurrent/Transformer module.
        self.temporal_norm = nn.LayerNorm(temporal_hidden_dim)

        self.temporal_depthwise = nn.Conv1d(
            in_channels=temporal_hidden_dim,
            out_channels=temporal_hidden_dim,
            kernel_size=3,
            padding=1,
            groups=temporal_hidden_dim,
            bias=False,
        )

        self.temporal_pointwise = nn.Conv1d(
            in_channels=temporal_hidden_dim,
            out_channels=temporal_hidden_dim,
            kernel_size=1,
            bias=True,
        )

        self.temporal_activation = nn.ReLU()
        self.temporal_dropout = nn.Dropout(0.10)

        # Acoustic-guided temporal attention: same dimensional interface.
        self.temporal_attention = nn.Sequential(
            nn.Linear(
                temporal_hidden_dim + acoustic_projection_dim,
                attention_hidden_dim,
            ),
            nn.Tanh(),
            nn.Linear(attention_hidden_dim, 1),
        )

        # Final classifier: unchanged.
        self.classifier = nn.Sequential(
            nn.Linear(temporal_hidden_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(128, num_classes),
        )

    def forward(
        self,
        yamnet,
        ast,
        acoustic,
        return_attention=False,
    ):
        acoustic_projected = self.acoustic_projection(acoustic)

        yamnet_gate = (
            self.yamnet_gate(acoustic_projected)
            .unsqueeze(1)
        )

        ast_gate = (
            self.ast_gate(acoustic_projected)
            .unsqueeze(1)
        )

        weighted_yamnet = yamnet * yamnet_gate
        weighted_ast = ast * ast_gate

        fused_sequence = torch.cat(
            [weighted_yamnet, weighted_ast],
            dim=-1,
        )

        temporal_features = self.temporal_projection(
            fused_sequence
        )

        # NEW temporal interaction.
        # Conv1d expects B x C x T.
        residual = temporal_features

        x = self.temporal_norm(temporal_features)
        x = x.transpose(1, 2)
        x = self.temporal_depthwise(x)
        x = self.temporal_pointwise(x)
        x = x.transpose(1, 2)
        x = self.temporal_activation(x)
        x = self.temporal_dropout(x)

        temporal_features = residual + x

        acoustic_sequence = (
            acoustic_projected
            .unsqueeze(1)
            .expand(
                -1,
                temporal_features.shape[1],
                -1,
            )
        )

        attention_input = torch.cat(
            [temporal_features, acoustic_sequence],
            dim=-1,
        )

        attention_scores = (
            self.temporal_attention(attention_input)
            .squeeze(-1)
        )

        attention_weights = torch.softmax(
            attention_scores,
            dim=1,
        )

        pooled = torch.sum(
            temporal_features
            * attention_weights.unsqueeze(-1),
            dim=1,
        )

        logits = self.classifier(pooled)

        if return_attention:
            return (
                logits,
                attention_weights,
                yamnet_gate.squeeze(1),
                ast_gate.squeeze(1),
            )

        return logits




class ValidationDataset(Dataset):
    def __init__(self, dataframe, path_col, acoustic_indices):
        self.dataframe = dataframe.reset_index(drop=True)
        self.path_col = path_col
        self.acoustic_indices = list(acoustic_indices)
        self.labels = torch.tensor(
            [CLASS_TO_INDEX[str(x)] for x in self.dataframe["unified_class"]],
            dtype=torch.long,
        )
    def __len__(self):
        return len(self.dataframe)
    def __getitem__(self, index):
        row = self.dataframe.iloc[index]
        temporal = np.load(row[self.path_col])
        return (
            torch.tensor(temporal["yamnet"], dtype=torch.float32),
            torch.tensor(temporal["ast"], dtype=torch.float32),
            torch.tensor(acoustic_matrix[self.acoustic_indices[index]], dtype=torch.float32),
            self.labels[index],
        )

v1_dataset = ValidationDataset(validation_alignment, "v1_path", acoustic_indices)
v2_dataset = ValidationDataset(validation_alignment, "v2_path", acoustic_indices)
v1_loader = DataLoader(v1_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
v2_loader = DataLoader(v2_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

banner("CHECKPOINT LOADING")
v1_model = ATAFNet().to(DEVICE)
v2_model = ATAFNetV2().to(DEVICE)
v1_ckpt = torch.load(ATAF_NET_V1_TRAINING_MODEL, map_location=DEVICE)
v2_ckpt = torch.load(ATAF_NET_V2_TRAINING_MODEL, map_location=DEVICE)
v1_model.load_state_dict(v1_ckpt["model_state_dict"], strict=True)
v2_model.load_state_dict(v2_ckpt["model_state_dict"], strict=True)
passed("ATAF-NET v1 Training ATAF-NET v1 checkpoint loaded with strict=True.")
passed("ATAF-NET v2 Training ATAF-NET v2 checkpoint loaded with strict=True.")


def evaluate_predictions(model, loader):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    y_true = []
    y_pred = []
    loss_sum = 0.0
    total = 0
    with torch.no_grad():
        for yamnet, ast, acoustic, targets in loader:
            yamnet = yamnet.to(DEVICE)
            ast = ast.to(DEVICE)
            acoustic = acoustic.to(DEVICE)
            targets = targets.to(DEVICE)
            logits = model(yamnet, ast, acoustic)
            loss = criterion(logits, targets)
            bs = targets.size(0)
            loss_sum += loss.item() * bs
            total += bs
            pred = torch.argmax(logits, dim=1)
            y_true.extend(targets.cpu().numpy().tolist())
            y_pred.extend(pred.cpu().numpy().tolist())
    return loss_sum / total, np.asarray(y_true), np.asarray(y_pred)


def calculate_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }

banner("VALIDATION EVALUATION")
v1_loss, y_true_v1, y_pred_v1 = evaluate_predictions(v1_model, v1_loader)
v2_loss, y_true_v2, y_pred_v2 = evaluate_predictions(v2_model, v2_loader)
if not np.array_equal(y_true_v1, y_true_v2):
    fail("Validation labels differ between model evaluations.")
m1 = calculate_metrics(y_true_v1, y_pred_v1)
m2 = calculate_metrics(y_true_v2, y_pred_v2)
passed("Both frozen models evaluated on exactly the same 247 validation recordings.")

summary = pd.DataFrame([
    {"model": "ATAF-NET v1 (ATAF-NET v1 Training)", "step": 37, "validation_recordings": EXPECTED_VALIDATION, "loss": v1_loss, **m1},
    {"model": "ATAF-NET v2 Temporal Interaction (ATAF-NET v2 Training)", "step": 43, "validation_recordings": EXPECTED_VALIDATION, "loss": v2_loss, **m2},
])
summary.to_csv(RESULT_DIR / "validation_metric_comparison.csv", index=False)

# Per-class precision/recall/F1.
report1 = []
report2 = []
for name, y_true, y_pred, out in [
    ("v1", y_true_v1, y_pred_v1, report1),
    ("v2", y_true_v2, y_pred_v2, report2),
]:
    for idx, cls in enumerate(EXPECTED_CLASSES):
        yt = (y_true == idx)
        yp = (y_pred == idx)
        tp = int(np.sum(yt & yp))
        fn = int(np.sum(yt & (y_pred != idx)))
        fp = int(np.sum((y_true != idx) & yp))
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        out.append({"class": cls, "precision": precision, "recall": recall, "f1": f1, "support": int(np.sum(yt))})

classwise = pd.DataFrame({
    "class": [r["class"] for r in report1],
    "v1_precision": [r["precision"] for r in report1],
    "v1_recall": [r["recall"] for r in report1],
    "v1_f1": [r["f1"] for r in report1],
    "v2_precision": [r["precision"] for r in report2],
    "v2_recall": [r["recall"] for r in report2],
    "v2_f1": [r["f1"] for r in report2],
    "delta_f1_v2_minus_v1": [r2["f1"] - r1["f1"] for r1, r2 in zip(report1, report2)],
    "v1_support": [r["support"] for r in report1],
    "v2_support": [r["support"] for r in report2],
})
classwise.to_csv(RESULT_DIR / "validation_classwise_comparison.csv", index=False)

cm1 = confusion_matrix(y_true_v1, y_pred_v1, labels=list(range(NUM_CLASSES)))
cm2 = confusion_matrix(y_true_v2, y_pred_v2, labels=list(range(NUM_CLASSES)))
cm_rows = []
for i, true_cls in enumerate(EXPECTED_CLASSES):
    for j, pred_cls in enumerate(EXPECTED_CLASSES):
        cm_rows.append({"true_class": true_cls, "predicted_class": pred_cls, "v1_count": int(cm1[i, j]), "v2_count": int(cm2[i, j]), "delta_v2_minus_v1": int(cm2[i, j] - cm1[i, j])})
pd.DataFrame(cm_rows).to_csv(RESULT_DIR / "validation_confusion_matrix_comparison.csv", index=False)

macro_delta = m2["macro_f1"] - m1["macro_f1"]
accuracy_delta = m2["accuracy"] - m1["accuracy"]
winner = "ATAF-NET v2" if macro_delta > 0 else ("ATAF-NET v1" if macro_delta < 0 else "Tie")
pd.DataFrame([{
    "primary_metric": "validation_macro_f1",
    "v1": m1["macro_f1"],
    "v2": m2["macro_f1"],
    "delta_v2_minus_v1": macro_delta,
    "winner": winner,
    "v1_accuracy": m1["accuracy"],
    "v2_accuracy": m2["accuracy"],
    "accuracy_delta_v2_minus_v1": accuracy_delta,
}]).to_csv(RESULT_DIR / "primary_metric_comparison.csv", index=False)

hash_rows = []
for label, path in [
    ("yamnet_embeddings_manifest", YAMNET_EMBEDDINGS_MANIFEST),
    ("acoustic_matrix", ACOUSTIC_FEATURE_SCALING_MATRIX),
    ("acoustic_adaptive_fusion_manifest", ACOUSTIC_ADAPTIVE_FUSION_MANIFEST),
    ("ataf_net_v1_training_temporal_manifest", ATAF_NET_V1_TRAINING_TEMPORAL_MANIFEST),
    ("ataf_net_v2_training_temporal_manifest", ATAF_NET_V2_TRAINING_TEMPORAL_MANIFEST),
    ("ataf_net_v1_training_best_model", ATAF_NET_V1_TRAINING_MODEL),
    ("ataf_net_v2_training_best_model", ATAF_NET_V2_TRAINING_MODEL),
]:
    hash_rows.append({"artifact": label, "path": str(path), "sha256": sha256_file(path)})
pd.DataFrame(hash_rows).to_csv(RESULT_DIR / "source_artifact_hashes.csv", index=False)

config = {
    "step": 44,
    "purpose": "Frozen validation comparison of ATAF-NET v1 Training ATAF-NET v1 vs ATAF-NET v2 Training ATAF-NET v2 Temporal Interaction",
    "seed": SEED,
    "validation_recordings": EXPECTED_VALIDATION,
    "test_recordings": EXPECTED_TEST,
    "test_loaded": False,
    "test_evaluated": False,
    "primary_metric": "validation_macro_f1",
    "device": str(DEVICE),
    "ataf_net_v1_training_model": str(ATAF_NET_V1_TRAINING_MODEL),
    "ataf_net_v2_training_model": str(ATAF_NET_V2_TRAINING_MODEL),
    "output_directory": str(OUTPUT_DIR),
}
with open(CONFIG_DIR / "validation_comparison_config.json", "w", encoding="utf-8") as f:
    json.dump(config, f, indent=4)

banner("ATAF-NET v1 vs v2 Validation RESULT")
print(f"ATAF-NET v1 validation Macro-F1: {m1['macro_f1']:.6f}")
print(f"ATAF-NET v2 validation Macro-F1: {m2['macro_f1']:.6f}")
print(f"Macro-F1 delta (v2 - v1): {macro_delta:.6f}")
print(f"ATAF-NET v1 validation accuracy: {m1['accuracy']:.6f}")
print(f"ATAF-NET v2 validation accuracy: {m2['accuracy']:.6f}")
print(f"Accuracy delta (v2 - v1): {accuracy_delta:.6f}")
print(f"Primary validation winner: {winner}")
print("Test recordings loaded: 0")
print("Test recordings evaluated: 0")
passed("No test data was loaded, evaluated, or used for model selection in ATAF-NET v1 vs v2 Validation.")
print(f"Output directory: {OUTPUT_DIR}")
print("ATAF-NET v1 vs v2 Validation COMPLETE")
