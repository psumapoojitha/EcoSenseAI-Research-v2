# ==============================================================================
# ECO-SENSE AI: YAMNet Transfer Learning (FINAL + FIGURES)
# ==============================================================================

import os
import numpy as np
import tensorflow as tf
import librosa
import random
import time
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow_hub as hub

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

DATASET_PATH = "dataset"
MODEL_DIR = "model"
os.makedirs(MODEL_DIR, exist_ok=True)

CLASSES = ["Gunshot", "Chainsaw", "Animal_Call", "Background"]
NUM_CLASSES = len(CLASSES)

# ------------------------------------------------------------------------------
# LOAD PRETRAINED YAMNet
# ------------------------------------------------------------------------------

print("Loading pretrained YAMNet...")
yamnet_model = hub.load("https://tfhub.dev/google/yamnet/1")

# ------------------------------------------------------------------------------
# EMBEDDING FUNCTION
# ------------------------------------------------------------------------------

def extract_yamnet_embedding(wav_file):
    wav, sr = librosa.load(wav_file, sr=16000)
    wav = wav / np.max(np.abs(wav))
    scores, embeddings, _ = yamnet_model(wav)
    embedding = tf.reduce_mean(embeddings, axis=0)
    return embedding.numpy()

# ------------------------------------------------------------------------------
# LOAD FILE PATHS
# ------------------------------------------------------------------------------

filepaths = []
labels = []

for idx, class_name in enumerate(CLASSES):
    class_folder = os.path.join(DATASET_PATH, class_name)
    for root, _, files in os.walk(class_folder):
        for f in files:
            if f.lower().endswith(".wav"):
                filepaths.append(os.path.join(root, f))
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
# EXTRACT EMBEDDINGS
# ------------------------------------------------------------------------------

def build_embeddings(file_list, label_list):
    X = []
    y = []
    for fp, label in zip(file_list, label_list):
        try:
            emb = extract_yamnet_embedding(fp)
            X.append(emb)
            y.append(label)
        except Exception as e:
            print("Error:", fp, e)
    return np.array(X), np.array(y)

print("\nExtracting embeddings...")
X_train, y_train_num = build_embeddings(X_train_files, y_train_num)
X_val, y_val_num = build_embeddings(X_val_files, y_val_num)
X_test, y_test_num = build_embeddings(X_test_files, y_test_num)

y_train = to_categorical(y_train_num, NUM_CLASSES)
y_val = to_categorical(y_val_num, NUM_CLASSES)
y_test = to_categorical(y_test_num, NUM_CLASSES)

# ------------------------------------------------------------------------------
# BUILD CLASSIFIER
# ------------------------------------------------------------------------------

from tensorflow.keras import layers, models

classifier = models.Sequential([
    layers.Input(shape=(X_train.shape[1],)),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.4),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(NUM_CLASSES, activation="softmax")
])

classifier.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

classifier.summary()
print("Total Parameters:", classifier.count_params())

# ------------------------------------------------------------------------------
# TRAIN
# ------------------------------------------------------------------------------

history = classifier.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=40,
    batch_size=32,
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
plt.title('YAMNet Training vs Validation Accuracy')
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(MODEL_DIR, "yamnet_training_accuracy.png"))
plt.close()

plt.figure(figsize=(8,6))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('YAMNet Training vs Validation Loss')
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(MODEL_DIR, "yamnet_training_loss.png"))
plt.close()

# ------------------------------------------------------------------------------
# EVALUATION
# ------------------------------------------------------------------------------

loss, acc = classifier.evaluate(X_test, y_test, verbose=0)
print("\nTest Accuracy:", acc)

y_pred = np.argmax(classifier.predict(X_test), axis=1)
y_true = np.argmax(y_test, axis=1)

report = classification_report(y_true, y_pred, target_names=CLASSES)
print(report)

with open(os.path.join(MODEL_DIR, "yamnet_classification_report.txt"), "w") as f:
    f.write(report)

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d", xticklabels=CLASSES, yticklabels=CLASSES)
plt.title("YAMNet Confusion Matrix")
plt.savefig(os.path.join(MODEL_DIR, "yamnet_confusion_matrix.png"))
plt.close()

# ------------------------------------------------------------------------------
# INFERENCE BENCHMARK
# ------------------------------------------------------------------------------

times = []
for i in range(min(50, len(X_test))):
    sample = np.expand_dims(X_test[i], axis=0)
    start = time.time()
    classifier.predict(sample, verbose=0)
    end = time.time()
    times.append((end - start) * 1000)

avg_latency = np.mean(times)
max_latency = np.max(times)

print("Average Inference Time (ms):", avg_latency)
print("Max Inference Time (ms):", max_latency)

with open(os.path.join(MODEL_DIR, "yamnet_latency.txt"), "w") as f:
    f.write(f"Average: {avg_latency}\n")
    f.write(f"Max: {max_latency}\n")

# ------------------------------------------------------------------------------
# SAVE MODEL
# ------------------------------------------------------------------------------

classifier.save(os.path.join(MODEL_DIR, "ecosense_yamnet_classifier.h5"))

print("\nYAMNet transfer learning evaluation complete.")
