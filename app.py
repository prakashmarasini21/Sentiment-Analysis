import html
import json
import re
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).parent
MODEL_PATH = APP_DIR / "sentiment_analysis_model.pkl"
RESULTS_DIR = APP_DIR / "results"
METRICS_PATH = RESULTS_DIR / "model_evaluation_metrics.csv"
CM_PATH = RESULTS_DIR / "confusion_matrix.json"
ERRORS_PATH = RESULTS_DIR / "incorrect_predictions.csv"
TEST_RESULTS_PATH = RESULTS_DIR / "new_text_sentiment_testing.csv"
GEMINI_REPORT_PATH = RESULTS_DIR / "gemini_sentiment_analysis_review.txt"

st.set_page_config(page_title="IMDb Sentiment Analyzer | CS 661", page_icon="🎬", layout="wide")

def preprocess_text(text):
    """Keep preprocessing consistent with the Colab training notebook."""
    text = str(text)
    text = html.unescape(text).lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

def predict_one(model, text):
    cleaned = preprocess_text(text)
    prediction = model.predict([cleaned])[0]
    probabilities = model.predict_proba([cleaned])[0]
    probability_map = {str(label).lower(): float(prob) for label, prob in zip(model.classes_, probabilities)}
    pred_key = str(prediction).lower()
    return str(prediction), probability_map, probability_map.get(pred_key, max(probability_map.values()))

st.title("🎬 IMDb Movie Review Sentiment Analyzer")
st.write("**CS 661 – Week 5 | NLP Sentiment Analysis**")
st.write("Classifies text as **Positive** or **Negative** using TF-IDF and Logistic Regression.")

model = load_model()

with st.sidebar:
    st.header("Project information")
    st.write("**Dataset:** IMDb movie reviews")
    st.write("**Text representation:** TF-IDF (unigrams and bigrams)")
    st.write("**Classifier:** Logistic Regression")
    st.write("**Supported classes:** Positive and Negative")
    st.warning("Neutral, mixed, and sarcastic meanings are not separate trained classes. Review predictions carefully.")
    if model is None:
        st.error("Model file not found. Add `sentiment_analysis_model.pkl` beside `app.py`.")

tab_analyze, tab_batch, tab_evaluation, tab_chatbot = st.tabs(
    ["Analyze text", "Batch testing", "Model evaluation", "Gemini assistant"]
)

with tab_analyze:
    st.subheader("Analyze one review")
    text_input = st.text_area("Enter a movie review:", placeholder="The movie was fantastic and the acting was excellent.", height=140)
    if st.button("Analyze sentiment", type="primary"):
        if not text_input.strip():
            st.warning("Enter a review first.")
        elif model is None:
            st.error("The trained model file is missing. Add `sentiment_analysis_model.pkl` to the project folder.")
        else:
            prediction, probs, confidence = predict_one(model, text_input)
            if prediction.lower() == "positive":
                st.success(f"Predicted sentiment: {prediction.upper()}")
            else:
                st.error(f"Predicted sentiment: {prediction.upper()}")
            c1, c2, c3 = st.columns(3)
            c1.metric("Prediction confidence", f"{confidence*100:.2f}%")
            c2.metric("Positive probability", f"{probs.get('positive', 0)*100:.2f}%")
            c3.metric("Negative probability", f"{probs.get('negative', 0)*100:.2f}%")
            st.caption("These are model-estimated probabilities, not guarantees of correctness.")

with tab_batch:
    st.subheader("Batch sentiment testing")
    st.write("Enter one review per line or upload a CSV with a `text` column.")
    multiline = st.text_area("Reviews", height=130, placeholder="I loved this movie.\nThe plot was boring.")
    upload = st.file_uploader("Optional CSV file", type=["csv"])
    if st.button("Run batch analysis"):
        if model is None:
            st.error("Add the trained model file before running predictions.")
        else:
            texts = []
            if upload is not None:
                try:
                    input_df = pd.read_csv(upload)
                    if "text" not in input_df.columns:
                        st.error("CSV must contain a column named `text`.")
                    else:
                        texts = input_df["text"].dropna().astype(str).tolist()
                except Exception as exc:
                    st.error(f"Could not read CSV: {exc}")
            else:
                texts = [line.strip() for line in multiline.splitlines() if line.strip()]
            if texts:
                rows = []
                for item in texts:
                    pred, probs, conf = predict_one(model, item)
                    rows.append({
                        "Text": item,
                        "Predicted sentiment": pred.title(),
                        "Confidence (%)": round(conf*100, 2),
                        "Positive probability (%)": round(probs.get("positive", 0)*100, 2),
                        "Negative probability (%)": round(probs.get("negative", 0)*100, 2)
                    })
                result_df = pd.DataFrame(rows)
                st.dataframe(result_df, use_container_width=True)
                st.download_button("Download predictions CSV", result_df.to_csv(index=False).encode("utf-8"),
                                   "streamlit_sentiment_predictions.csv", "text/csv")
            else:
                st.info("Enter reviews or upload a valid CSV.")

with tab_evaluation:
    st.subheader("Measured model performance")
    if METRICS_PATH.exists():
        metrics = pd.read_csv(METRICS_PATH)
        st.dataframe(metrics, use_container_width=True)
        if {"Metric", "Score"}.issubset(metrics.columns):
            chart = metrics.set_index("Metric")[["Score"]]
            st.bar_chart(chart)
        elif {"Metric", "Percentage"}.issubset(metrics.columns):
            st.bar_chart(metrics.set_index("Metric")[["Percentage"]])
    else:
        st.info("Add your actual `model_evaluation_metrics.csv` in the results folder.")

    if CM_PATH.exists():
        st.subheader("Confusion matrix")
        cm_data = json.loads(CM_PATH.read_text(encoding="utf-8"))
        cm_df = pd.DataFrame(cm_data["values"],
            index=[f"Actual {x.title()}" for x in cm_data["labels"]],
            columns=[f"Predicted {x.title()}" for x in cm_data["labels"]])
        st.dataframe(cm_df, use_container_width=True)
        st.caption("Rows are actual labels; columns are predicted labels.")
    else:
        st.info("Add `confusion_matrix.json` to display the confusion matrix.")

    if ERRORS_PATH.exists():
        st.subheader("Misclassified review examples")
        st.dataframe(pd.read_csv(ERRORS_PATH), use_container_width=True)
    else:
        st.info("Add the actual `incorrect_predictions.csv` exported from Colab.")

    if TEST_RESULTS_PATH.exists():
        st.subheader("Five new-text tests")
        st.dataframe(pd.read_csv(TEST_RESULTS_PATH), use_container_width=True)

with tab_chatbot:
    st.subheader("Gemini analysis")
    if GEMINI_REPORT_PATH.exists():
        st.markdown(GEMINI_REPORT_PATH.read_text(encoding="utf-8"))
    st.write("You can also request a fresh Gemini interpretation using the saved evaluation files.")
    if st.button("Ask Gemini to interpret the results"):
        if not METRICS_PATH.exists() or not CM_PATH.exists():
            st.warning("Add the actual metrics CSV and confusion matrix JSON first.")
        else:
            try:
                from google import genai
                api_key = st.secrets.get("GEMINI_API_KEY", "")
                if not api_key:
                    st.error("GEMINI_API_KEY is missing from Streamlit Secrets.")
                else:
                    model_name = st.secrets.get("GEMINI_MODEL", "gemini-3.5-flash")
                    metrics = pd.read_csv(METRICS_PATH).to_dict(orient="records")
                    cm_data = json.loads(CM_PATH.read_text(encoding="utf-8"))
                    errors = pd.read_csv(ERRORS_PATH).head(10).to_dict(orient="records") if ERRORS_PATH.exists() else []
                    prompt = f"""Analyze this CS 661 IMDb sentiment project using only supplied results.
Metrics: {json.dumps(metrics)}
Confusion matrix (actual rows, predicted columns): {json.dumps(cm_data)}
Misclassified examples: {json.dumps(errors, default=str)}
Explain metrics, matrix, error examples, limitations (sarcasm, ambiguity, negation, context),
improvements, and practical suitability. Distinguish evidence from hypotheses.
The classifier supports only positive and negative. Do not invent results."""
                    client = genai.Client(api_key=api_key)
                    with st.spinner("Gemini is analyzing the supplied results..."):
                        response = client.models.generate_content(model=model_name, contents=prompt)
                    st.markdown(response.text or "Gemini returned an empty response.")
            except Exception as exc:
                st.error(f"Gemini analysis failed: {exc}")

st.divider()
st.caption("CS 661 Week 5 | IMDb reviews | TF-IDF + Logistic Regression")
