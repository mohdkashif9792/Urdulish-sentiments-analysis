from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st

from sentiment_core import (
    DEFAULT_MODEL_PATH,
    DEFAULT_TEST_CSV,
    DEFAULT_TRAIN_CSV,
    DEFAULT_VAL_CSV,
    build_submission_frame,
    ensure_model_bundle,
    metrics_dataframe,
    normalize_batch_frame,
    predict_dataframe,
    predict_text,
)


SENTIMENT_THEME = {
    "Positive": {"accent": "#157f5b", "glow": "rgba(21, 127, 91, 0.16)"},
    "Neutral": {"accent": "#b7791f", "glow": "rgba(183, 121, 31, 0.16)"},
    "Negative": {"accent": "#c2413a", "glow": "rgba(194, 65, 58, 0.16)"},
}


@st.cache_resource(show_spinner=False)
def get_cached_bundle(train_csv: str, val_csv: str, model_path: str) -> dict:
    return ensure_model_bundle(
        train_csv=Path(train_csv),
        val_csv=Path(val_csv),
        model_path=Path(model_path),
        force_retrain=False,
    )


def inject_styles() -> None:
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

            :root {
                --paper: #f6efe6;
                --mist: #e3f0eb;
                --ink: #19363b;
                --muted: #557279;
                --card: rgba(255, 255, 255, 0.78);
                --line: rgba(25, 54, 59, 0.12);
                --teal: #0c7c86;
            }

            .stApp {
                background:
                    radial-gradient(circle at top left, rgba(212, 111, 77, 0.18), transparent 30%),
                    radial-gradient(circle at bottom right, rgba(12, 124, 134, 0.16), transparent 28%),
                    linear-gradient(145deg, var(--paper), var(--mist));
                color: var(--ink);
                font-family: "IBM Plex Sans", sans-serif;
            }

            h1, h2, h3 {
                font-family: "Space Grotesk", sans-serif;
                color: var(--ink);
            }

            .hero-card,
            .metric-card,
            .result-card {
                background: var(--card);
                border: 1px solid var(--line);
                border-radius: 24px;
                box-shadow: 0 22px 50px rgba(31, 62, 68, 0.08);
            }

            .hero-card {
                padding: 1.8rem 1.9rem;
                margin-bottom: 1rem;
                display: flex;
                align-items: center;
                justify-content: center;
                text-align: center;
                min-height: 180px;
            }

            .hero-kicker {
                text-transform: uppercase;
                letter-spacing: 0.16em;
                font-size: 0.78rem;
                color: var(--teal);
                font-weight: 700;
                margin-bottom: 0.45rem;
            }

            .hero-title {
                font-size: 2.4rem;
                line-height: 1.05;
                margin: 0;
                width: 100%;
                text-transform: uppercase;
                letter-spacing: 0.08em;
            }

            .hero-copy {
                color: var(--muted);
                max-width: 48rem;
                margin-top: 0.8rem;
                margin-bottom: 0;
                font-size: 1rem;
            }

            .metric-card {
                padding: 1rem 1.1rem;
                min-height: 118px;
            }

            .metric-label {
                color: var(--muted);
                font-size: 0.84rem;
                text-transform: uppercase;
                letter-spacing: 0.08em;
            }

            .metric-value {
                font-family: "Space Grotesk", sans-serif;
                font-size: 1.9rem;
                margin-top: 0.35rem;
            }

            .metric-sub {
                color: var(--muted);
                font-size: 0.9rem;
                margin-top: 0.4rem;
            }

            .result-card {
                padding: 1.4rem 1.5rem;
                border-left: 8px solid var(--teal);
                margin-top: 1rem;
            }

            .result-label {
                color: var(--muted);
                text-transform: uppercase;
                letter-spacing: 0.08em;
                font-size: 0.78rem;
            }

            .result-sentiment {
                font-family: "Space Grotesk", sans-serif;
                font-size: 2.1rem;
                margin: 0.15rem 0 0.3rem;
            }

            .result-copy {
                color: var(--muted);
                margin-bottom: 0;
            }

            .sidebar-note {
                color: var(--muted);
                font-size: 0.92rem;
                line-height: 1.45;
            }

            div[data-testid="stDataFrame"] {
                background: rgba(255, 255, 255, 0.58);
                border-radius: 18px;
                border: 1px solid var(--line);
                padding: 0.25rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, subtext: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction_card(prediction: dict) -> None:
    theme = SENTIMENT_THEME[prediction["sentiment"]]
    st.markdown(
        f"""
        <div class="result-card" style="border-left-color: {theme['accent']}; background: linear-gradient(135deg, {theme['glow']}, rgba(255,255,255,0.92));">
            <div class="result-label">Detected polarity</div>
            <div class="result-sentiment" style="color: {theme['accent']};">{prediction['sentiment']}</div>
            <p class="result-copy">
                Label {prediction['predicted_label']} from {prediction['model_name']} with confidence {prediction['confidence']:.2%}.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def load_uploaded_batch(uploaded_file) -> pd.DataFrame:
    raw_bytes = uploaded_file.getvalue()
    try:
        return normalize_batch_frame(pd.read_csv(BytesIO(raw_bytes)))
    except Exception:
        return normalize_batch_frame(pd.read_csv(BytesIO(raw_bytes), header=None))


def main() -> None:
    st.set_page_config(page_title="Urdulish Insight Engine", layout="wide")
    inject_styles()

    st.markdown(
        """
        <section class="hero-card">
            <h1 class="hero-title">URDULISH INSIGHT ENGINE</h1>
        </section>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Run Setup")
        train_path = st.text_input("Train CSV", value=str(DEFAULT_TRAIN_CSV.resolve()))
        val_path = st.text_input("Validation CSV", value=str(DEFAULT_VAL_CSV.resolve()))
        test_path = st.text_input("Project test CSV", value=str(DEFAULT_TEST_CSV.resolve()))
        model_path = st.text_input("Model bundle", value=str(DEFAULT_MODEL_PATH.resolve()))
        retrain_clicked = st.button("Retrain model", use_container_width=True)
        st.markdown(
            '<p class="sidebar-note">The saved bundle is reused until the train or validation CSV changes, or until you force a retrain here.</p>',
            unsafe_allow_html=True,
        )

    if retrain_clicked:
        with st.spinner("Retraining and refreshing the saved bundle..."):
            ensure_model_bundle(
                train_csv=Path(train_path),
                val_csv=Path(val_path),
                model_path=Path(model_path),
                force_retrain=True,
            )
        get_cached_bundle.clear()
        st.rerun()

    try:
        with st.spinner("Loading model bundle..."):
            bundle = get_cached_bundle(train_path, val_path, model_path)
    except Exception as exc:
        st.error(f"Unable to load the sentiment model: {exc}")
        return

    metrics = metrics_dataframe(bundle)
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_metric_card("Selected model", bundle["model_name"], "Best validation macro-F1")
    with col2:
        render_metric_card("Validation accuracy", f"{bundle['accuracy']:.2%}", "Saved model bundle")
    with col3:
        render_metric_card("Validation macro-F1", f"{bundle['macro_f1']:.2%}", "Balanced across all classes")
    with col4:
        render_metric_card(
            "Dataset rows",
            f"{bundle['train_rows'] + bundle['val_rows']:,}",
            f"Train {bundle['train_rows']:,} / Val {bundle['val_rows']:,}",
        )

    st.subheader("Model comparison")
    if metrics.empty:
        st.info("No validation metrics were found in the saved bundle.")
    else:
        display_metrics = metrics.rename(
            columns={
                "model_name": "Model",
                "accuracy": "Accuracy",
                "macro_f1": "Macro F1",
            }
        )
        st.dataframe(
            display_metrics.style.format({"Accuracy": "{:.4f}", "Macro F1": "{:.4f}"}),
            use_container_width=True,
            hide_index=True,
        )

    single_tab, batch_tab = st.tabs(["Single Text", "Batch CSV"])

    with single_tab:
        st.subheader("Predict a sentence")
        sample_options = {
            "Use your own text": "",
            "Positive example": "Aaj ka din bahut accha tha aur service bhi fast thi.",
            "Neutral example": "Meeting thik thi, kuch khas nahi tha aur kuch bura bhi nahi.",
            "Negative example": "Movie ka second half bilkul bakwas tha aur time waste ho gaya.",
            "Positive Urdu script": "یہ سروس بہت اچھی ہے اور مجھے بہت پسند آئی۔",
            "Neutral Urdu script": "میٹنگ ٹھیک تھی، نہ بہت اچھی نہ بہت بری۔",
            "Negative Urdu script": "یہ فلم بہت خراب تھی اور وقت ضائع ہو گیا۔",
        }
        selected_sample = st.selectbox("Quick sample", options=list(sample_options.keys()))
        default_text = sample_options[selected_sample]
        text_value = st.text_area(
            "Enter Hinglish or Urdulish text",
            value=default_text,
            height=140,
            placeholder="Type the sentence you want to classify...",
        )
        st.caption("Urdu script is automatically transliterated into Roman form before prediction.")

        if st.button("Analyze polarity", use_container_width=True):
            try:
                prediction = predict_text(text_value, bundle)
            except Exception as exc:
                st.warning(str(exc))
            else:
                render_prediction_card(prediction)

                info_col1, info_col2 = st.columns([1.1, 1.2])
                with info_col1:
                    st.write("Score breakdown")
                    probability_frame = pd.DataFrame(
                        {
                            "Sentiment": list(prediction["probabilities"].keys()),
                            "Confidence": list(prediction["probabilities"].values()),
                        }
                    )
                    st.bar_chart(probability_frame.set_index("Sentiment"))
                with info_col2:
                    st.write("Prediction details")
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "Model": prediction["model_name"],
                                    "Detected script": prediction["detected_script"],
                                    "Predicted label": prediction["predicted_label"],
                                    "Confidence": round(prediction["confidence"], 4),
                                    "Clean text": prediction["clean_text"],
                                }
                            ]
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )
                    st.caption(prediction["confidence_note"])

    with batch_tab:
        st.subheader("Predict a CSV in one shot")
        st.caption(
            "Upload a CSV with a `text` column, or with the text in the first or second column. Rows can contain Hinglish, Roman Urdu, or Urdu script."
        )
        uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
        run_project_test = st.button("Generate predictions for the project test split")

        if uploaded_file is not None:
            try:
                batch_frame = load_uploaded_batch(uploaded_file)
                batch_predictions = predict_dataframe(batch_frame, bundle, include_confidence=True)
            except Exception as exc:
                st.warning(str(exc))
            else:
                preview = batch_predictions[
                    ["id", "text", "detected_script", "predicted_label", "sentiment", "confidence"]
                ]
                st.dataframe(preview, use_container_width=True, hide_index=True)
                csv_bytes = preview.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download predictions",
                    data=csv_bytes,
                    file_name=f"{Path(uploaded_file.name).stem}_predictions.csv",
                    mime="text/csv",
                )

        if run_project_test:
            try:
                project_test = pd.read_csv(Path(test_path), header=None)
                project_test = normalize_batch_frame(project_test)
                submission = build_submission_frame(project_test, bundle)
                output_path = Path("./submission_ui.csv")
                submission.to_csv(output_path, index=False)
            except Exception as exc:
                st.warning(f"Unable to generate project test predictions: {exc}")
            else:
                st.success(f"Project predictions saved to {output_path.resolve()}")
                st.dataframe(submission.head(20), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
