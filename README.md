# PlayReview NLP Analyzer

Beginner-level NLP project for Google Play Store reviews.

## 1) Train in Colab
Open `Google_Play_Reviews_NLP_Project.ipynb` in Google Colab. Run cells in order. Check Google's current terms/policies and the collection package documentation before collecting. The notebook uses a community-maintained scraper, not an official Google API.

## 2) Project files
After training, place these files in this repository:
- `models/sentiment_pipeline.joblib`
- `models/lda_vectorizer.joblib`
- `models/lda_model.joblib`
- `data/model_metrics.csv`
- `data/reviews_for_dashboard.csv` only if your data-use terms permit redistribution

Keep raw review data private if reuse or redistribution is not allowed. You can remove the dashboard CSV and adjust the app to show aggregate metrics only.

## 3) Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 4) Deploy on Streamlit Community Cloud
1. Push this folder to a GitHub repository.
2. Open https://share.streamlit.io/ and sign in.
3. Select the repository, branch, and `app.py`.
4. Deploy. Check app logs if dependency or missing-artifact errors appear.

## Methodology
- Labels: 1–2 stars negative, 4–5 stars positive; 3-star reviews excluded.
- Representations: BoW and TF-IDF.
- Topic modelling: LDA on count vectors.
- Classifiers: Multinomial Naive Bayes, Logistic Regression, Linear SVM.
- Evaluation: accuracy, macro precision, macro recall, macro-F1, confusion matrix.

This is rating-based weak supervision, not manually annotated sentiment.
