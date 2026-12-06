# ==============================================================================
# ECO-SENSE AI: CLEAN SCIENTIFIC BASELINE CNN (FINAL + FIGURES)
# ==============================================================================

import tensorflow as tf
import librosa
import numpy as np
import os
import random
import time
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------------------------------------------------------
# REPRODUCIBILITY
# ------------------------------------------------------------------------------

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)
random.seed(SEED)

# ------------------------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------------------------

AUDIO_DIR = "dataset"
MODEL_DIR = "model"
os.makedirs(MODEL_DIR, exist_ok=True)

CLASSES = ["Gunshot", "Chainsaw", "Animal_Call", "Background"]
NUM_CLASSES = len(CLASSES)

SR = 22050
N_MELS = 128
DURATION = 5.0
MAX_FRAMES = 216

# ------------------------------------------------------------------------------
# LOAD FILE PATHS
# ------------------------------------------------------------------------------

filepaths = []
labels = []

for idx, class_name in enumerate(CLASSES):
    class_path = os.path.join(AUDIO_DIR, class_name)
    for root, _, files in os.walk(class_path):
        for file in files:
            if file.lower().endswith(".wav"):
                filepaths.append(os.path.join(root, file))
                labels.append(idx)

filepaths = np.array(filepaths)
labels = np.array(labels)

print("Total files:", len(filepaths))

# ------------------------------------------------------------------------------
# STRATIFIED SPLIT (80-10-10)
# ------------------------------------------------------------------------------

X_train_files, X_temp_files, y_train_num, y_temp_num = train_test_split(
    filepaths, labels, test_size=0.20, stratify=labels, random_state=SEED
)

X_val_files, X_test_files, y_val_num, y_test_num = train_test_split(
    X_temp_files, y_temp_num, test_size=0.50, stratify=y_temp_num, random_state=SEED
)

print("Train:", len(X_train_files))
print("Val:", len(X_val_files))
print("Test:", len(X_test_files))

# ------------------------------------------------------------------------------
# FEATURE EXTRACTION
# ------------------------------------------------------------------------------

def extract_features(file_path, augment=False):
    try:
        y, sr = librosa.load(file_path, sr=SR, duration=DURATION)

        if augment:
            noise = np.random.randn(len(y))
            y = y + 0.005 * noise

            if random.random() > 0.5:
                y = librosa.effects.pitch_shift(y, sr=sr, n_steps=random.randint(-2, 2))

        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS)
        mel_db = librosa.power_to_db(mel, ref=np.max)

        mel_db = np.clip(mel_db, -100, 0)
        mel_norm = (mel_db + 100) / 100

        if mel_norm.shape[1] < MAX_FRAMES:
            pad = MAX_FRAMES - mel_norm.shape[1]
            mel_norm = np.pad(mel_norm, ((0, 0), (0, pad)), constant_values=0)
        else:
            mel_norm = mel_norm[:, :MAX_FRAMES]

        mel_norm = np.expand_dims(mel_norm, axis=-1)
        return mel_norm

    except:
        return None

# ------------------------------------------------------------------------------
# BUILD DATASETS
# ------------------------------------------------------------------------------

def build_dataset(file_list, label_list, augment=False):
    X = []
    y = []

    for fp, label in zip(file_list, label_list):
        feat = extract_features(fp, augment=False)
        if feat is not None:
            X.append(feat)
            y.append(label)

        if augment:
            feat_aug = extract_features(fp, augment=True)
            if feat_aug is not None:
                X.append(feat_aug)
                y.append(label)

    return np.array(X), np.array(y)

print("\nExtracting features...")

X_train, y_train_num = build_dataset(X_train_files, y_train_num, augment=True)
X_val, y_val_num = build_dataset(X_val_files, y_val_num, augment=False)
X_test, y_test_num = build_dataset(X_test_files, y_test_num, augment=False)

print("Input shape:", X_train.shape)

y_train = to_categorical(y_train_num, NUM_CLASSES)
y_val = to_categorical(y_val_num, NUM_CLASSES)
y_test = to_categorical(y_test_num, NUM_CLASSES)

# ------------------------------------------------------------------------------
# CLASS WEIGHTS
# ------------------------------------------------------------------------------

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train_num),
    y=y_train_num
)

class_weights = dict(enumerate(class_weights))
print("Class Weights:", class_weights)

# ------------------------------------------------------------------------------
# MODEL
# ------------------------------------------------------------------------------

model = Sequential([
    Conv2D(32, (3,3), activation="relu", padding="same", input_shape=X_train.shape[1:]),
    BatchNormalization(),
    MaxPooling2D(2),
    Dropout(0.3),

    Conv2D(64, (3,3), activation="relu", padding="same"),
    BatchNormalization(),
    MaxPooling2D(2),
    Dropout(0.3),

    Conv2D(128, (3,3), activation="relu", padding="same"),
    BatchNormalization(),
    MaxPooling2D(2),
    Dropout(0.3),

    Flatten(),
    Dense(256, activation="relu"),
    Dropout(0.5),
    Dense(NUM_CLASSES, activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(0.0005),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()
print("Total Parameters:", model.count_params())

# ------------------------------------------------------------------------------
# TRAIN
# ------------------------------------------------------------------------------

history = model.fit(
    X_train,
    y_train,
    epochs=40,
    batch_size=32,
    validation_data=(X_val, y_val),
    class_weight=class_weights,
    callbacks=[tf.keras.callbacks.EarlyStopping(patience=7, restore_best_weights=True)]
)

# ------------------------------------------------------------------------------
# TRAINING CURVES
# ------------------------------------------------------------------------------

plt.figure(figsize=(8,6))
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('CNN Training vs Validation Accuracy')
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(MODEL_DIR, "cnn_training_accuracy.png"))
plt.close()

plt.figure(figsize=(8,6))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('CNN Training vs Validation Loss')
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(MODEL_DIR, "cnn_training_loss.png"))
plt.close()

model.save(os.path.join(MODEL_DIR, "baseline_cnn_model.h5"))

# ------------------------------------------------------------------------------
# EVALUATE
# ------------------------------------------------------------------------------

loss, acc = model.evaluate(X_test, y_test)
print("Test Accuracy:", acc)

pred = np.argmax(model.predict(X_test), axis=1)
true = np.argmax(y_test, axis=1)

report = classification_report(true, pred, target_names=CLASSES, zero_division=0)
print(report)

with open(os.path.join(MODEL_DIR, "cnn_classification_report.txt"), "w") as f:
    f.write(report)

cm = confusion_matrix(true, pred)

plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d", xticklabels=CLASSES, yticklabels=CLASSES)
plt.title("CNN Confusion Matrix")
plt.savefig(os.path.join(MODEL_DIR, "cnn_confusion_matrix.png"))
plt.close()

# ------------------------------------------------------------------------------
# INFERENCE BENCHMARK
# ------------------------------------------------------------------------------

times = []
for i in range(min(50, len(X_test))):
    sample = np.expand_dims(X_test[i], axis=0)
    start = time.time()
    model.predict(sample, verbose=0)
    end = time.time()
    times.append((end - start) * 1000)

avg_latency = np.mean(times)
max_latency = np.max(times)

print("Average Inference Time (ms):", avg_latency)
print("Max Inference Time (ms):", max_latency)

# Save latency for comparison later
with open(os.path.join(MODEL_DIR, "cnn_latency.txt"), "w") as f:
    f.write(f"Average: {avg_latency}\n")
    f.write(f"Max: {max_latency}\n")

print("\nCNN evaluation complete.")
