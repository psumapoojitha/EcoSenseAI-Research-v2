# ==============================================================================
# EcoSense AI - Intelligent Acoustic Threat Detection System
# Final YAMNet Surveillance Version
# ==============================================================================

import os
import io
import time
import sqlite3
import numpy as np
import librosa
import tensorflow as tf
import tensorflow_hub as hub
from flask import Flask, request, jsonify
from flask_cors import CORS

# ==============================================================================
# CONFIGURATION
# ==============================================================================

MODEL_PATH = "model/ecosense_yamnet_classifier.h5"
CLASSES = ["Gunshot", "Chainsaw", "Animal_Call", "Background"]
CONFIDENCE_THRESHOLD = 0.6
TARGET_SR = 16000   # YAMNet requires 16kHz

# ==============================================================================
# FLASK APP
# ==============================================================================

app = Flask(__name__)
CORS(app)

# ==============================================================================
# DATABASE INITIALIZATION
# ==============================================================================

def init_db():
    conn = sqlite3.connect("ecosense.db")
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            label TEXT NOT NULL,
            confidence REAL NOT NULL,
            threat_level TEXT NOT NULL,
            latitude REAL NOT NULL,
            longitude REAL NOT NULL,
            inference_time_ms REAL NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    conn.close()

init_db()

def insert_detection(label, confidence, threat_level, lat, lon, inference_time):
    conn = sqlite3.connect("ecosense.db")
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO detections 
        (label, confidence, threat_level, latitude, longitude, inference_time_ms)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (label, confidence, threat_level, lat, lon, inference_time))

    conn.commit()
    conn.close()

# ==============================================================================
# LOAD MODELS
# ==============================================================================

print("Loading YAMNet...")
yamnet = hub.load("https://tfhub.dev/google/yamnet/1")

print("Loading Custom Classifier...")
classifier = tf.keras.models.load_model(MODEL_PATH)

# ==============================================================================
# EMBEDDING EXTRACTION
# ==============================================================================

def extract_embedding(audio_bytes):

    # Load audio at 16kHz
    wav, sr = librosa.load(io.BytesIO(audio_bytes), sr=TARGET_SR)

    # Normalize safely
    max_val = np.max(np.abs(wav))
    if max_val > 0:
        wav = wav / max_val

    # Get YAMNet embeddings
    scores, embeddings, spectrogram = yamnet(wav)

    # Average embeddings across time
    embedding = tf.reduce_mean(embeddings, axis=0)

    return np.expand_dims(embedding.numpy(), axis=0)

# ==============================================================================
# THREAT INTELLIGENCE ENGINE
# ==============================================================================

def evaluate_threat(preds, label, confidence):

    gunshot_prob = float(preds[0][CLASSES.index("Gunshot")])
    chainsaw_prob = float(preds[0][CLASSES.index("Chainsaw")])
    animal_prob = float(preds[0][CLASSES.index("Animal_Call")])
    background_prob = float(preds[0][CLASSES.index("Background")])

    threat_level = "LOW"
    alert_color = "green"

    # HIGH Threat
    if label in ["Gunshot", "Chainsaw"] and confidence >= 0.6:
        threat_level = "HIGH"
        alert_color = "red"

    elif gunshot_prob >= 0.45:
        threat_level = "HIGH"
        alert_color = "red"

    elif chainsaw_prob >= 0.5:
        threat_level = "HIGH"
        alert_color = "red"

    # MEDIUM Threat
    elif label == "Animal_Call" and confidence >= 0.75:
        threat_level = "MEDIUM"
        alert_color = "orange"

    elif label == "Background" and background_prob < 0.5:
        threat_level = "MEDIUM"
        alert_color = "orange"

    return threat_level, alert_color

# ==============================================================================
# PREDICTION ENDPOINT
# ==============================================================================

@app.route("/predict", methods=["POST"])
def predict():

    if "audio" not in request.files:
        return jsonify({"error": "Audio missing"}), 400

    if "location" not in request.form:
        return jsonify({"error": "Location missing (lat,lon)"}), 400

    audio_bytes = request.files["audio"].read()

    start_time = time.time()
    embedding = extract_embedding(audio_bytes)
    preds = classifier.predict(embedding)
    end_time = time.time()

    inference_time = (end_time - start_time) * 1000

    idx = int(np.argmax(preds))
    confidence = float(np.max(preds))
    label = CLASSES[idx]

    if confidence < CONFIDENCE_THRESHOLD:
        label = "Uncertain"

    threat_level, alert_color = evaluate_threat(preds, label, confidence)

    lat, lon = map(float, request.form["location"].split(","))

    insert_detection(label, confidence, threat_level, lat, lon, inference_time)

    return jsonify({
        "prediction": label,
        "confidence": round(confidence, 4),
        "threat_level": threat_level,
        "alert_color": alert_color,
        "inference_time_ms": round(inference_time, 2),
        "lat": lat,
        "lon": lon
    })

# ==============================================================================
# ANALYTICS ENDPOINT
# ==============================================================================

@app.route("/analytics", methods=["GET"])
def analytics():

    conn = sqlite3.connect("ecosense.db")
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM detections")
    total = cursor.fetchone()[0]

    cursor.execute("SELECT threat_level, COUNT(*) FROM detections GROUP BY threat_level")
    distribution = cursor.fetchall()

    cursor.execute("SELECT AVG(inference_time_ms) FROM detections")
    avg_time = cursor.fetchone()[0]

    conn.close()

    return jsonify({
        "total_detections": total,
        "threat_distribution": distribution,
        "average_inference_time_ms": avg_time
    })

# ==============================================================================
# HOME
# ==============================================================================

@app.route("/")
def home():
    return "EcoSense AI YAMNet Surveillance Engine Running"

# ==============================================================================
# RUN SERVER
# ==============================================================================

if __name__ == "__main__":
    app.run(port=5000, debug=True)
