# Mood Detection

Type a message you received. An LSTM model predicts the mood, then Gemini
checks it and gives short feedback and three suggested replies.

Moods: Happy, Sad, Angry, Fear, Neutral

## Requirements

- Python 3.12
- Internet connection
- A free Gemini API key from https://aistudio.google.com/apikey

## Install (run once, before executing)

Windows (Command Prompt):

```
git clone https://github.com/Bharath-K04/MoodDetection.git
cd MoodDetection
py -3.12 -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Add your API key

Create a file named `.env` in the project folder with this line:

```
GEMINI_API_KEY=your_key_here
```

Never upload this file.

## Run

```
venv\Scripts\activate
python main.py
```

Type a message and press Enter. Type `exit` to close.

## Retrain the model (optional)

The trained model is already in `models/`. To train it again:

```
python train_model.py
```

This replaces the files in `models/` and `confusion_matrix.png`.

## Results

LSTM test accuracy: 74.93% (macro F1 0.65). It is weakest on Angry, Fear and Sad.

## Dataset

GoEmotions (Demszky et al., ACL 2020), from
https://github.com/google-research/google-research/tree/master/goemotions
