
import os
import pickle
import random

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report, accuracy_score, ConfusionMatrixDisplay
)

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding, LSTM, Dense, Dropout, SpatialDropout1D
)
from tensorflow.keras.callbacks import EarlyStopping


# -----------------------------
# 1. Configuration
# -----------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")

MAX_WORDS = 12000
MAX_LENGTH = 50
EMBEDDING_DIM = 64
BATCH_SIZE = 128
EPOCHS = 15

MOODS = ["Happy", "Sad", "Angry", "Fear", "Neutral"]

# GoEmotions has 28 emotion labels. Group them into our 5 moods.
# Labels not listed here (for example "surprise") are not used.
MOOD_GROUPS = {
    "Happy": "admiration amusement excitement gratitude joy love "
             "optimism pride relief",
    "Sad": "sadness grief disappointment remorse",
    "Angry": "anger annoyance disgust",
    "Fear": "fear nervousness",
    "Neutral": "neutral"
}

os.makedirs(MODEL_DIR, exist_ok=True)

random.seed(42)
np.random.seed(42)
tf.keras.utils.set_random_seed(42)


# -----------------------------
# 2. Load the GoEmotions dataset
# -----------------------------

with open(os.path.join(DATA_DIR, "emotions.txt"), encoding="utf-8") as file:
    emotion_names = file.read().split()

# Emotion number -> one of our moods
label_to_mood = {
    emotion_names.index(name): mood
    for mood, names in MOOD_GROUPS.items()
    for name in names.split()
}


def load_split(file_name):

    data = pd.read_csv(
        os.path.join(DATA_DIR, file_name),
        sep="\t",
        header=None,
        names=["text", "labels", "id"],
        quoting=3
    )

    texts, moods = [], []

    for text, labels in zip(data["text"], data["labels"].astype(str)):

        found = {label_to_mood.get(int(i)) for i in labels.split(",")}

        # Keep only messages that clearly belong to one of our moods
        if len(found) == 1 and None not in found:
            texts.append(text.replace("\u2019", "'"))
            moods.append(found.pop())

    return texts, moods


train_texts, train_moods = load_split("train.tsv")
val_texts, val_moods = load_split("dev.tsv")
test_texts, test_moods = load_split("test.tsv")

print("\nDataset loaded successfully!")
print("\nTraining mood distribution:")
print(pd.Series(train_moods).value_counts())


# -----------------------------
# 3. Encode mood labels
# -----------------------------

label_encoder = LabelEncoder()
label_encoder.fit(MOODS)

y_train = label_encoder.transform(train_moods)
y_val = label_encoder.transform(val_moods)
y_test = label_encoder.transform(test_moods)


# -----------------------------
# 4. Tokenize messages
# -----------------------------

tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")

# Learn words from the training messages only
tokenizer.fit_on_texts(train_texts)


def prepare(texts):

    return pad_sequences(
        tokenizer.texts_to_sequences(texts),
        maxlen=MAX_LENGTH,
        padding="post",
        truncating="post"
    )


X_train = prepare(train_texts)
X_val = prepare(val_texts)
X_test = prepare(test_texts)

print("\nTraining samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))

# Some moods have far fewer messages (Fear is the smallest),
# so mistakes on them count for more during training.
counts = np.bincount(y_train)
class_weights = dict(enumerate(np.sqrt(len(y_train) / (len(MOODS) * counts))))


# -----------------------------
# 7. Build LSTM model
# -----------------------------

model = Sequential([
    Embedding(
        input_dim=MAX_WORDS,
        output_dim=EMBEDDING_DIM,
        mask_zero=True
    ),

    SpatialDropout1D(0.3),

    LSTM(64),

    Dropout(0.4),

    Dense(32, activation="relu"),

    Dropout(0.3),

    Dense(len(MOODS), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# -----------------------------
# 8. Train model
# -----------------------------

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

print("\nStarting LSTM training...\n")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    class_weight=class_weights,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stopping],
    verbose=1
)


# -----------------------------
# 9. Evaluate model
# -----------------------------

loss, accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

predictions = model.predict(X_test, verbose=0)
predicted_labels = np.argmax(predictions, axis=1)

print("\nModel evaluation")
print("Test loss:", round(float(loss), 4))
print("Test accuracy:", round(float(accuracy) * 100, 2), "%")

print("\nClassification report:")

print(
    classification_report(
        y_test,
        predicted_labels,
        labels=np.arange(len(label_encoder.classes_)),
        target_names=label_encoder.classes_,
        zero_division=0
    )
)


# Confusion matrix: rows are the true mood,
# columns are the mood the model predicted
display = ConfusionMatrixDisplay.from_predictions(
    y_test,
    predicted_labels,
    display_labels=label_encoder.classes_,
    cmap="Blues"
)

print("\nConfusion matrix:")
print(display.confusion_matrix)

plt.title("LSTM Confusion Matrix (test data)")
plt.savefig(os.path.join(BASE_DIR, "confusion_matrix.png"), dpi=200)
plt.close()


# -----------------------------
# 10. Save all model files
# -----------------------------

model.save(os.path.join(MODEL_DIR, "mood_lstm.keras"))

with open(
    os.path.join(MODEL_DIR, "mood_tokenizer.pkl"),
    "wb"
) as file:
    pickle.dump(tokenizer, file)

with open(
    os.path.join(MODEL_DIR, "mood_labels.pkl"),
    "wb"
) as file:
    pickle.dump(label_encoder, file)

with open(
    os.path.join(MODEL_DIR, "model_config.pkl"),
    "wb"
) as file:
    pickle.dump(
        {
            "max_length": MAX_LENGTH,
            "max_words": MAX_WORDS,
            "moods": list(label_encoder.classes_)
        },
        file
    )

print("\nAll model files saved successfully!")

print("models/mood_lstm.keras")
print("models/mood_tokenizer.pkl")
print("models/mood_labels.pkl")
print("models/model_config.pkl")

print("\nLSTM training completed!")
