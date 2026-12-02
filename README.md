# CS 661 Week 5 – IMDb Sentiment Analysis

A Streamlit demonstration app for the Week 5 NLP sentiment analysis project. The classifier uses TF-IDF features and Logistic Regression to predict **Positive** or **Negative** sentiment.

## Project results included

The `results/` folder contains the reported evaluation metrics, confusion matrix, and five new-text test results:

- Accuracy: **90.52%**
- Positive precision: **89.37%**
- Positive recall: **92.06%**
- Positive F1-score: **90.70%**
- Confusion matrix (actual rows, predicted columns): `[[4395, 545], [395, 4582]]`

The supplied evaluation files reflect the results reported from the project notebook. The trained model and full misclassified-review CSV must be exported from your own Colab run and added separately.

## Files to add from Google Colab

Required for live predictions:
- `sentiment_analysis_model.pkl` (place beside `app.py`)

Recommended:
- `results/incorrect_predictions.csv`
- `results/gemini_sentiment_analysis_review.txt`

Do **not** upload the IMDb source dataset or any API key to GitHub. The model pickle may be large and can be sensitive to scikit-learn version differences.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push this project folder to your own GitHub repository.
2. In Streamlit Community Cloud, create an app from that repository.
3. Set the main file path to `app.py`.
4. Ensure `sentiment_analysis_model.pkl` is available beside `app.py` for live predictions.
5. Add Gemini secrets only if you want the app's optional Gemini button:

```toml
GEMINI_API_KEY = "your_actual_api_key"
GEMINI_MODEL = "gemini-3.5-flash"
```

Use a model identifier available to your Google AI Studio API key. Never commit the key to GitHub.

## Important limitations

- The model supports only Positive and Negative output classes. Neutral and mixed sentiment are not trained classes.
- Probabilities are model estimates, not guarantees of correctness.
- Use the same scikit-learn version in Colab and deployment where possible.
- Do not claim the app is fully operational until you add the trained model and test the deployed application.
