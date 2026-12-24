# Hinglish Sentiment Analysis

This project trains a text classifier for three sentiment classes:

- `Negative`
- `Neutral`
- `Positive`

The repo has been streamlined around a shared model core plus a Streamlit interface, so the UI no longer retrains the model on every interaction.

It now supports:

- Hinglish
- Roman Urdu
- Urdu script input through built-in transliteration before classification

## Quick Start

Install the minimal dependencies:

```powershell
python -m pip install -r requirements.txt
```

Launch the Streamlit app:

```powershell
python app.py
```

You can also run Streamlit directly:

```powershell
python -m streamlit run sentiment_ui.py
```

## CLI Training And Evaluation

Train or reuse the cached model bundle, generate predictions for `FinalTest.csv`, and score one custom sentence:

```powershell
python sentiment_analysis.py --predict-text "Aaj ka din bahut accha tha"
```

Force a fresh retrain:

```powershell
python sentiment_analysis.py --force-retrain
```

## What Changed

- Consolidated preprocessing, training, prediction, and model caching into `sentiment_core.py`
- Removed the old notebook-era runtime dependencies from the CLI path
- Added automatic model refresh when the training CSVs or scikit-learn version change
- Rebuilt the Streamlit UI so it shows polarity, confidence, model metrics, and batch CSV predictions
- Added Urdulish support with Urdu-script detection and transliteration into Roman text

## Urdulish Note

Urdu-script support is implemented through preprocessing and transliteration. That means the app can now accept inputs such as `یہ فلم بہت اچھی ہے`, but the underlying classifier is still trained on the available Roman-script sentiment dataset. For best Urdu accuracy, the next step would be adding labeled Urdu or Roman Urdu training data.

## Main Files

- `sentiment_core.py`: shared training, caching, and inference logic
- `sentiment_analysis.py`: command-line training and evaluation
- `sentiment_ui.py`: Streamlit interface
- `app.py`: convenience launcher for Streamlit
