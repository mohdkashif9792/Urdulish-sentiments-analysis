from __future__ import annotations

import math
import re
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import unicodedata

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import VotingClassifier
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_TRAIN_CSV = BASE_DIR / "FinalTrainingOnly.csv"
DEFAULT_VAL_CSV = BASE_DIR / "ValidationOnly.csv"
DEFAULT_TEST_CSV = BASE_DIR / "FinalTest.csv"
DEFAULT_MODEL_PATH = BASE_DIR / "outputs" / "best_sentiment_model.joblib"
MODEL_BUNDLE_VERSION = 2

LABEL_MAP = {0: "Negative", 1: "Neutral", 2: "Positive"}
TEXT_COLUMN_ALIASES = ("text", "sentence", "tweet", "comment", "content", "review")
URDU_SCRIPT_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
LATIN_SCRIPT_RE = re.compile(r"[A-Za-z]")
URDU_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED]")
URDU_PUNCT_TRANSLATION = str.maketrans(
    {
        "،": " ",
        "۔": " ",
        "؟": " ",
        "؛": " ",
        "٪": " percent ",
        "“": " ",
        "”": " ",
        "‘": " ",
        "’": " ",
    }
)
URDU_CHAR_NORMALIZATION = str.maketrans(
    {
        "ك": "ک",
        "ي": "ی",
        "ى": "ی",
        "ة": "ہ",
        "ۀ": "ہ",
        "ؤ": "ؤ",
        "ئ": "ئ",
        "أ": "ا",
        "إ": "ا",
        "ٱ": "ا",
        "ـ": "",
        "\u200c": " ",
        "\u200d": " ",
    }
)
URDU_WORD_MAP = {
    "یہ": "yeh",
    "وہ": "woh",
    "میں": "mein",
    "ہم": "hum",
    "تم": "tum",
    "آپ": "aap",
    "اور": "aur",
    "لیکن": "lekin",
    "کیونکہ": "kyunke",
    "نہیں": "nahi",
    "نہ": "na",
    "ہے": "hai",
    "ہیں": "hain",
    "تھا": "tha",
    "تھی": "thi",
    "تھے": "thay",
    "کر": "kar",
    "کیا": "kya",
    "کو": "ko",
    "کا": "ka",
    "کی": "ki",
    "کے": "ke",
    "بھی": "bhi",
    "ہی": "hi",
    "تو": "to",
    "جو": "jo",
    "ابھی": "abhi",
    "آج": "aaj",
    "کل": "kal",
    "بہت": "bohat",
    "زیادہ": "zyada",
    "کم": "kam",
    "اچھا": "acha",
    "اچھی": "achi",
    "اچھے": "achay",
    "برا": "bura",
    "بری": "buri",
    "برے": "buray",
    "بہتر": "behtar",
    "بہترین": "behtareen",
    "خراب": "kharab",
    "بدترین": "badtareen",
    "لاجواب": "lajawab",
    "عمدہ": "umda",
    "فضول": "fazool",
    "بیکار": "bekaar",
    "پسند": "pasand",
    "نفرت": "nafrat",
    "محبت": "mohabbat",
    "خوش": "khush",
    "اداس": "udas",
    "مایوس": "mayus",
    "غصہ": "ghussa",
    "مسئلہ": "masla",
    "مسئلے": "maslay",
    "وقت": "waqt",
    "ضائع": "zaya",
    "سروس": "service",
    "فلم": "film",
    "مووی": "movie",
    "میٹنگ": "meeting",
    "کتاب": "kitab",
    "گانا": "gana",
    "دوست": "dost",
    "پیار": "pyar",
    "دل": "dil",
}
ROMAN_TOKEN_NORMALIZATION = {
    "boht": "bohat",
    "bohot": "bohat",
    "bohut": "bohat",
    "bahut": "bohat",
    "bahot": "bohat",
    "accha": "acha",
    "achha": "acha",
    "achaa": "acha",
    "achi": "achi",
    "ache": "achay",
    "nhi": "nahi",
    "nai": "nahi",
    "nahin": "nahi",
    "nhi": "nahi",
    "bekar": "bekaar",
    "bekar": "bekaar",
    "fazul": "fazool",
    "moviee": "movie",
}
URDU_CHAR_TO_ROMAN = {
    "ا": "a",
    "آ": "aa",
    "ب": "b",
    "پ": "p",
    "ت": "t",
    "ٹ": "t",
    "ث": "s",
    "ج": "j",
    "چ": "ch",
    "ح": "h",
    "خ": "kh",
    "د": "d",
    "ڈ": "d",
    "ذ": "z",
    "ر": "r",
    "ڑ": "r",
    "ز": "z",
    "ژ": "zh",
    "س": "s",
    "ش": "sh",
    "ص": "s",
    "ض": "z",
    "ط": "t",
    "ظ": "z",
    "ع": "a",
    "غ": "gh",
    "ف": "f",
    "ق": "q",
    "ک": "k",
    "گ": "g",
    "ل": "l",
    "م": "m",
    "ن": "n",
    "ں": "n",
    "و": "o",
    "ہ": "h",
    "ھ": "h",
    "ء": "",
    "ی": "y",
    "ے": "e",
    "ئ": "e",
    "ؤ": "o",
}
POSITIVE_CUE_WORDS = {
    "acha",
    "achi",
    "achay",
    "behtar",
    "behtareen",
    "zabardast",
    "lajawab",
    "umda",
    "pasand",
    "khush",
    "pyar",
    "mohabbat",
    "awesome",
    "great",
    "excellent",
    "good",
}
NEGATIVE_CUE_WORDS = {
    "kharab",
    "bura",
    "buri",
    "buray",
    "bekaar",
    "fazool",
    "nafrat",
    "ghussa",
    "udas",
    "mayus",
    "zaya",
    "bakwas",
    "waste",
    "bad",
    "worst",
    "poor",
    "awful",
}


def contains_urdu_script(text: str) -> bool:
    return bool(URDU_SCRIPT_RE.search(text or ""))


def detect_script(text: str) -> str:
    raw_text = text or ""
    has_urdu = contains_urdu_script(raw_text)
    has_latin = bool(LATIN_SCRIPT_RE.search(raw_text))
    if has_urdu and has_latin:
        return "Mixed Urdu + Roman"
    if has_urdu:
        return "Urdu script"
    if has_latin:
        return "Roman Urdu / Hinglish"
    return "Other"


def normalize_urdu_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("ۂ", "ہ")
    normalized = normalized.translate(URDU_CHAR_NORMALIZATION)
    normalized = URDU_DIACRITICS_RE.sub("", normalized)
    normalized = normalized.translate(URDU_PUNCT_TRANSLATION)
    return normalized


def romanize_urdu_token(token: str) -> str:
    if token in URDU_WORD_MAP:
        return URDU_WORD_MAP[token]
    return "".join(URDU_CHAR_TO_ROMAN.get(char, "") for char in token)


def canonicalize_roman_token(token: str) -> str:
    normalized = re.sub(r"[^a-z0-9]", "", token.lower())
    normalized = re.sub(r"([a-z])\1{2,}", r"\1\1", normalized)
    return ROMAN_TOKEN_NORMALIZATION.get(normalized, normalized)


def preprocess(text: str) -> str:
    value = "" if pd.isna(text) else str(text)
    value = re.sub(r"http\S+|www\S+", " ", value)
    value = re.sub(r"@\w+", " ", value)
    value = value.replace("#", " ")
    value = normalize_urdu_text(value)

    raw_tokens = re.findall(r"[\u0600-\u06FF]+|[A-Za-z0-9]+", value)
    normalized_tokens = []
    for token in raw_tokens:
        roman_token = romanize_urdu_token(token) if contains_urdu_script(token) else token
        canonical = canonicalize_roman_token(roman_token)
        if canonical:
            normalized_tokens.append(canonical)
    return " ".join(normalized_tokens)


def _validate_labels(frame: pd.DataFrame, path: Path) -> pd.DataFrame:
    frame = frame.copy()
    frame["label"] = pd.to_numeric(frame["label"], errors="coerce")
    frame.dropna(subset=["label"], inplace=True)
    frame["label"] = frame["label"].astype(int)

    invalid_labels = sorted(set(frame["label"]) - set(LABEL_MAP))
    if invalid_labels:
        raise ValueError(f"{path} contains unsupported labels: {invalid_labels}")
    return frame


def load_project_split(path: Path, expect_labels: bool) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")

    frame = pd.read_csv(path, header=None)
    if frame.empty:
        raise ValueError(f"{path} is empty.")

    if expect_labels:
        if frame.shape[1] < 3:
            raise ValueError(f"{path} must have at least 3 columns: id,text,label")
        frame = frame.iloc[:, :3].copy()
        frame.columns = ["id", "text", "label"]
        frame.dropna(subset=["text", "label"], inplace=True)
        frame = _validate_labels(frame, path)
    else:
        if frame.shape[1] >= 3:
            frame = frame.iloc[:, :3].copy()
            frame.columns = ["id", "text", "label"]
            frame.dropna(subset=["text"], inplace=True)
            frame["label"] = pd.to_numeric(frame["label"], errors="coerce")
        elif frame.shape[1] == 2:
            frame = frame.iloc[:, :2].copy()
            frame.columns = ["id", "text"]
        else:
            frame = frame.iloc[:, :1].copy()
            frame.columns = ["text"]
            frame.insert(0, "id", range(1, len(frame) + 1))
        frame.dropna(subset=["text"], inplace=True)

    frame["text"] = frame["text"].fillna("").astype(str).str.strip()
    frame = frame[frame["text"].ne("")]
    frame.reset_index(drop=True, inplace=True)

    if frame.empty:
        raise ValueError(f"{path} has no usable text rows after cleaning.")
    return frame


def detect_text_column(frame: pd.DataFrame) -> str | None:
    normalized_names = {column: str(column).strip().lower() for column in frame.columns}
    for alias in TEXT_COLUMN_ALIASES:
        for column, normalized in normalized_names.items():
            if normalized == alias:
                return column
    return None


def normalize_batch_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        raise ValueError("Uploaded CSV is empty.")

    normalized = frame.copy()
    text_column = detect_text_column(normalized)

    if text_column is not None:
        if text_column != "text":
            normalized = normalized.rename(columns={text_column: "text"})
    elif normalized.shape[1] >= 2:
        normalized = normalized.iloc[:, :2].copy()
        normalized.columns = ["id", "text"]
    elif normalized.shape[1] == 1:
        normalized = normalized.iloc[:, :1].copy()
        normalized.columns = ["text"]
    else:
        raise ValueError("CSV must include a text column or at least one data column.")

    if "id" not in normalized.columns:
        normalized.insert(0, "id", range(1, len(normalized) + 1))

    normalized["text"] = normalized["text"].fillna("").astype(str).str.strip()
    normalized = normalized[normalized["text"].ne("")]
    normalized.reset_index(drop=True, inplace=True)

    if normalized.empty:
        raise ValueError("No non-empty text rows were found in the uploaded CSV.")
    return normalized


def build_candidate_models() -> dict[str, Pipeline | VotingClassifier]:
    tfidf_params = {
        "ngram_range": (1, 3),
        "max_features": 120_000,
        "sublinear_tf": True,
        "min_df": 2,
        "max_df": 0.95,
    }

    nb_pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(**tfidf_params)),
            ("clf", MultinomialNB(alpha=0.1)),
        ]
    )
    lr_pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(**tfidf_params)),
            (
                "clf",
                LogisticRegression(
                    C=2.0,
                    max_iter=3000,
                    class_weight="balanced",
                    solver="saga",
                    n_jobs=-1,
                    random_state=42,
                ),
            ),
        ]
    )
    svm_pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(**tfidf_params)),
            ("clf", LinearSVC(C=0.75, max_iter=6000, class_weight="balanced")),
        ]
    )
    hybrid_svm_pipeline = Pipeline(
        [
            (
                "features",
                FeatureUnion(
                    [
                        ("word", TfidfVectorizer(**tfidf_params)),
                        (
                            "char",
                            TfidfVectorizer(
                                analyzer="char_wb",
                                ngram_range=(3, 5),
                                min_df=2,
                                sublinear_tf=True,
                            ),
                        ),
                    ]
                ),
            ),
            ("clf", LinearSVC(C=0.75, max_iter=8000, class_weight="balanced")),
        ]
    )
    vote_pipeline = VotingClassifier(
        estimators=[("nb", nb_pipeline), ("lr", lr_pipeline), ("svm", svm_pipeline)],
        voting="hard",
        n_jobs=-1,
    )

    return {
        "Naive Bayes": nb_pipeline,
        "Logistic Regression": lr_pipeline,
        "Linear SVM": svm_pipeline,
        "Hybrid Linear SVM": hybrid_svm_pipeline,
        "Ensemble (vote)": vote_pipeline,
    }


def metrics_dataframe(bundle: dict[str, Any]) -> pd.DataFrame:
    metrics = pd.DataFrame(bundle.get("metrics_table", []))
    if metrics.empty:
        return metrics
    return metrics.sort_values(["macro_f1", "accuracy"], ascending=[False, False]).reset_index(
        drop=True
    )


def _required_bundle_keys_present(bundle: dict[str, Any]) -> bool:
    required_keys = {
        "model",
        "model_name",
        "accuracy",
        "macro_f1",
        "bundle_version",
        "metrics_table",
        "sklearn_version",
        "train_csv",
        "val_csv",
    }
    return required_keys.issubset(bundle)


def _bundle_needs_refresh(
    bundle: dict[str, Any],
    model_path: Path,
    train_csv: Path,
    val_csv: Path,
) -> bool:
    if not _required_bundle_keys_present(bundle):
        return True
    if bundle.get("bundle_version") != MODEL_BUNDLE_VERSION:
        return True
    if bundle.get("sklearn_version") != sklearn.__version__:
        return True
    if bundle.get("train_csv") != str(train_csv.resolve()):
        return True
    if bundle.get("val_csv") != str(val_csv.resolve()):
        return True

    model_mtime = model_path.stat().st_mtime
    source_mtimes = [train_csv.stat().st_mtime, val_csv.stat().st_mtime]
    return max(source_mtimes) > model_mtime


def train_and_save_model(
    train_csv: Path = DEFAULT_TRAIN_CSV,
    val_csv: Path = DEFAULT_VAL_CSV,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    train_csv = Path(train_csv)
    val_csv = Path(val_csv)
    model_path = Path(model_path)

    train_frame = load_project_split(train_csv, expect_labels=True)
    val_frame = load_project_split(val_csv, expect_labels=True)

    x_train = train_frame["text"].map(preprocess)
    y_train = train_frame["label"]
    x_val = val_frame["text"].map(preprocess)
    y_val = val_frame["label"]

    trained_models: dict[str, Pipeline | VotingClassifier] = {}
    metrics_table: list[dict[str, Any]] = []

    for model_name, model in build_candidate_models().items():
        model.fit(x_train, y_train)
        predictions = model.predict(x_val)
        accuracy = float(accuracy_score(y_val, predictions))
        macro_f1 = float(f1_score(y_val, predictions, average="macro"))

        trained_models[model_name] = model
        metrics_table.append(
            {
                "model_name": model_name,
                "accuracy": accuracy,
                "macro_f1": macro_f1,
            }
        )

    metrics_table.sort(key=lambda row: (row["macro_f1"], row["accuracy"]), reverse=True)
    best_metrics = metrics_table[0]
    best_name = best_metrics["model_name"]

    bundle = {
        "model_name": best_name,
        "model": trained_models[best_name],
        "accuracy": best_metrics["accuracy"],
        "macro_f1": best_metrics["macro_f1"],
        "bundle_version": MODEL_BUNDLE_VERSION,
        "metrics_table": metrics_table,
        "label_map": LABEL_MAP.copy(),
        "language_support": [
            "Hinglish",
            "Roman Urdu",
            "Urdu script via transliteration",
        ],
        "train_rows": int(len(train_frame)),
        "val_rows": int(len(val_frame)),
        "train_csv": str(train_csv.resolve()),
        "val_csv": str(val_csv.resolve()),
        "sklearn_version": sklearn.__version__,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    return bundle


def load_model_bundle(model_path: Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    model_path = Path(model_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InconsistentVersionWarning)
        bundle = joblib.load(model_path)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError(f"{model_path} does not contain a valid model bundle.")
    return bundle


def ensure_model_bundle(
    train_csv: Path = DEFAULT_TRAIN_CSV,
    val_csv: Path = DEFAULT_VAL_CSV,
    model_path: Path = DEFAULT_MODEL_PATH,
    force_retrain: bool = False,
) -> dict[str, Any]:
    train_csv = Path(train_csv)
    val_csv = Path(val_csv)
    model_path = Path(model_path)

    if force_retrain or not model_path.exists():
        return train_and_save_model(train_csv=train_csv, val_csv=val_csv, model_path=model_path)

    try:
        bundle = load_model_bundle(model_path=model_path)
    except Exception:
        return train_and_save_model(train_csv=train_csv, val_csv=val_csv, model_path=model_path)

    if _bundle_needs_refresh(bundle, model_path=model_path, train_csv=train_csv, val_csv=val_csv):
        return train_and_save_model(train_csv=train_csv, val_csv=val_csv, model_path=model_path)

    return bundle


def _softmax(values: list[float]) -> list[float]:
    max_value = max(values)
    exps = [math.exp(value - max_value) for value in values]
    total = sum(exps) or 1.0
    return [value / total for value in exps]


def score_distribution(model: Any, clean_text: str) -> dict[int, float]:
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba([clean_text])[0].tolist()
        classes = list(getattr(model, "classes_", range(len(probabilities))))
    elif hasattr(model, "decision_function"):
        raw_scores = model.decision_function([clean_text])[0]
        scores = raw_scores.tolist() if hasattr(raw_scores, "tolist") else [float(raw_scores)]
        probabilities = _softmax([float(score) for score in scores])
        classes = list(getattr(model, "classes_", range(len(probabilities))))
    else:
        classes = list(LABEL_MAP.keys())
        probabilities = [0.0 for _ in classes]

    distribution = {label: 0.0 for label in LABEL_MAP}
    for class_label, probability in zip(classes, probabilities):
        distribution[int(class_label)] = float(probability)
    return distribution


def adjust_prediction_from_lexicon(
    predicted_label: int,
    probabilities: dict[int, float],
    clean_text: str,
    detected_script: str,
) -> int:
    confidence = probabilities.get(predicted_label, 0.0)
    neutral_override_threshold = 0.5 if detected_script == "Urdu script" else 0.45
    if predicted_label != 1 or confidence >= neutral_override_threshold:
        return predicted_label

    tokens = clean_text.split()
    positive_hits = sum(token in POSITIVE_CUE_WORDS for token in tokens)
    negative_hits = sum(token in NEGATIVE_CUE_WORDS for token in tokens)
    lexicon_score = positive_hits - negative_hits

    if lexicon_score >= 2:
        return 2
    if lexicon_score <= -2:
        return 0
    return predicted_label


def predict_label_with_metadata(
    model: Any,
    clean_text: str,
    detected_script: str,
) -> tuple[int, dict[int, float]]:
    probabilities = score_distribution(model, clean_text)
    base_label = int(model.predict([clean_text])[0])
    adjusted_label = adjust_prediction_from_lexicon(
        base_label,
        probabilities,
        clean_text,
        detected_script,
    )
    return adjusted_label, probabilities


def predict_text(text: str, bundle: dict[str, Any]) -> dict[str, Any]:
    raw_text = str(text or "").strip()
    if not raw_text:
        raise ValueError("Please enter some text to classify.")

    clean_text = preprocess(raw_text)
    if not clean_text:
        raise ValueError("Text became empty after preprocessing. Try a longer sentence.")

    model = bundle["model"]
    detected_script = detect_script(raw_text)
    predicted_label, probabilities = predict_label_with_metadata(model, clean_text, detected_script)

    return {
        "input_text": raw_text,
        "clean_text": clean_text,
        "detected_script": detected_script,
        "predicted_label": predicted_label,
        "sentiment": LABEL_MAP[predicted_label],
        "confidence": float(probabilities.get(predicted_label, 0.0)),
        "probabilities": {LABEL_MAP[label]: probabilities[label] for label in sorted(LABEL_MAP)},
        "model_name": bundle["model_name"],
        "confidence_note": (
            "Confidence uses model probabilities."
            if hasattr(model, "predict_proba")
            else "Confidence is estimated from the model score distribution."
        ),
    }


def predict_dataframe(
    frame: pd.DataFrame,
    bundle: dict[str, Any],
    text_column: str = "text",
    include_confidence: bool = False,
) -> pd.DataFrame:
    if text_column not in frame.columns:
        raise ValueError(f"Column '{text_column}' was not found in the input data.")

    predictions = frame.copy()
    predictions[text_column] = predictions[text_column].fillna("").astype(str).str.strip()
    predictions = predictions[predictions[text_column].ne("")].copy()
    if predictions.empty:
        raise ValueError("Input data does not contain any non-empty text rows.")

    predictions["clean_text"] = predictions[text_column].map(preprocess)
    predictions["detected_script"] = predictions[text_column].map(detect_script)
    predictions = predictions[predictions["clean_text"].ne("")].copy()
    if predictions.empty:
        raise ValueError("Input data has no rows left after preprocessing.")

    model = bundle["model"]
    predicted_metadata = [
        predict_label_with_metadata(model, clean_text, detected_script)
        for clean_text, detected_script in zip(
            predictions["clean_text"], predictions["detected_script"], strict=False
        )
    ]
    predictions["predicted_label"] = [label for label, _ in predicted_metadata]
    predictions["sentiment"] = predictions["predicted_label"].map(LABEL_MAP)

    if include_confidence:
        predictions["confidence"] = [
            round(probabilities.get(predicted_label, 0.0), 4)
            for predicted_label, probabilities in predicted_metadata
        ]

    return predictions.reset_index(drop=True)


def build_submission_frame(frame: pd.DataFrame, bundle: dict[str, Any]) -> pd.DataFrame:
    predicted = predict_dataframe(frame, bundle, include_confidence=False)
    submission = pd.DataFrame()
    if "id" in predicted.columns:
        submission["id"] = predicted["id"]
    if "label" in predicted.columns and predicted["label"].notna().all():
        submission["true_label"] = predicted["label"].astype(int)
    submission["predicted_label"] = predicted["predicted_label"].astype(int)
    submission["sentiment"] = predicted["sentiment"]
    return submission


def evaluate_frame(frame: pd.DataFrame, bundle: dict[str, Any]) -> tuple[float, float]:
    if "label" not in frame.columns or frame["label"].isna().any():
        raise ValueError("A numeric 'label' column is required for evaluation.")

    predicted = predict_dataframe(frame, bundle, include_confidence=False)
    y_true = predicted["label"].astype(int)
    y_pred = predicted["predicted_label"].astype(int)

    return (
        float(accuracy_score(y_true, y_pred)),
        float(f1_score(y_true, y_pred, average="macro")),
    )
