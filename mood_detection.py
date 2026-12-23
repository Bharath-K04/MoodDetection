
import os
import pickle
import numpy as np
import tensorflow as tf

from tensorflow.keras.preprocessing.sequence import pad_sequences


# ==========================================
# FILE PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

MODEL_PATH = os.path.join(MODEL_DIR, "mood_lstm.keras")
TOKENIZER_PATH = os.path.join(MODEL_DIR, "mood_tokenizer.pkl")
LABELS_PATH = os.path.join(MODEL_DIR, "mood_labels.pkl")
CONFIG_PATH = os.path.join(MODEL_DIR, "model_config.pkl")


# ==========================================
# LOAD MODEL COMPONENTS
# ==========================================

def load_model_components():

    required_files = [
        MODEL_PATH,
        TOKENIZER_PATH,
        LABELS_PATH,
        CONFIG_PATH
    ]

    for file_path in required_files:
        if not os.path.exists(file_path):
            raise FileNotFoundError(
                f"Required file not found: {file_path}\n"
                "Please run train_model.py first."
            )

    model = tf.keras.models.load_model(MODEL_PATH)

    with open(TOKENIZER_PATH, "rb") as file:
        tokenizer = pickle.load(file)

    with open(LABELS_PATH, "rb") as file:
        label_encoder = pickle.load(file)

    with open(CONFIG_PATH, "rb") as file:
        config = pickle.load(file)

    max_length = config["max_length"]

    return model, tokenizer, label_encoder, max_length


# Load components once when the program starts
try:
    model, tokenizer, label_encoder, max_length = (
        load_model_components()
    )

except Exception as error:
    print("\nError loading mood detection model:")
    print(error)

    model = None
    tokenizer = None
    label_encoder = None
    max_length = None


# ==========================================
# PREDICT MOOD
# ==========================================

def predict_mood(message):

    if not isinstance(message, str) or not message.strip():
        raise ValueError("Please enter a valid text message.")

    if model is None:
        raise RuntimeError(
            "Mood detection model is not loaded. "
            "Check the models folder and run train_model.py."
        )

    # Convert message into a sequence
    sequence = tokenizer.texts_to_sequences(
        [message.replace("\u2019", "'")]
    )

    # Pad sequence
    padded_sequence = pad_sequences(
        sequence,
        maxlen=max_length,
        padding="post",
        truncating="post"
    )

    # Get model predictions
    # predict_on_batch() is much faster than predict()
    # when there is only one message
    predictions = model.predict_on_batch(
        padded_sequence
    )[0]

    # Find the highest probability
    predicted_index = int(np.argmax(predictions))

    # Convert predicted index into mood name
    mood = label_encoder.inverse_transform(
        [predicted_index]
    )[0]

    # Calculate confidence percentage
    confidence = float(predictions[predicted_index]) * 100

    # Calculate probability of every mood
    mood_probabilities = {
        label_encoder.classes_[i]: round(
            float(predictions[i]) * 100, 2
        )
        for i in range(len(label_encoder.classes_))
    }

    return mood, confidence, mood_probabilities
