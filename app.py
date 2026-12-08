import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import matplotlib.pyplot as plt
from google_play_scraper import reviews, Sort

st.set_page_config(page_title="PlayReview NLP", page_icon="📱", layout="wide")
ROOT = Path(__file__).parent
MODEL_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"

@st.cache_resource
def load_pipeline():
    return joblib.load(MODEL_DIR / "sentiment_pipeline.joblib")

@st.cache_data
def load_reviews():
    path = DATA_DIR / "reviews_for_dashboard.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()

@st.cache_data
def load_metrics():
    path = DATA_DIR / "model_metrics.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()

st.title("📱 PlayReview NLP Analyzer")
st.caption("Google Play review mining, LDA topic exploration and rating-based sentiment prediction")

page = st.sidebar.radio(
    "Navigate",
    [
        "Overview",
        "Explore Reviews",
        "Sentiment Prediction",
        "LDA Topics",
        "Model Evaluation",
        "Live Review Scraper"
    ]
)

df = load_reviews()
metrics = load_metrics()

if page == "Overview":
    st.header("Project overview")
    if df.empty:
        st.warning("No dashboard dataset found. Add data/reviews_for_dashboard.csv if its redistribution is permitted.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Reviews in sample", f"{len(df):,}")
        if "label" in df:
            c2.metric("Positive share", f"{(df['label'].mean()*100):.1f}%")
        if "rating" in df:
            c3.metric("Average rating", f"{df['rating'].mean():.2f}/5")
        if "label" in df:
            counts = df["label"].map({0:"Negative", 1:"Positive"}).value_counts()
            st.subheader("Sentiment distribution")
            st.bar_chart(counts)
        st.subheader("Sample reviews")
        cols = [c for c in ["review", "rating", "label"] if c in df.columns]
        st.dataframe(df[cols].head(20), use_container_width=True)
    st.info("Labels are derived from star ratings: 1–2 negative, 4–5 positive; 3-star reviews excluded.")

elif page == "Explore Reviews":
    st.header("Explore collected reviews")
    if df.empty:
        st.warning("Add the permitted dashboard CSV under data/.")
    else:
        query = st.text_input("Search review text")
        view = df.copy()
        if query:
            view = view[view["review"].astype(str).str.contains(query, case=False, na=False)]
        if "rating" in view:
            selected = st.multiselect("Filter by rating", sorted(view["rating"].dropna().unique()))
            if selected:
                view = view[view["rating"].isin(selected)]
        st.write(f"{len(view):,} matching reviews")
        st.dataframe(view, use_container_width=True)

elif page == "Sentiment Prediction":
    st.header("Predict review sentiment")
    text = st.text_area("Paste an English app review", height=160, placeholder="The app is easy to use...")
    if st.button("Analyze sentiment", type="primary"):
        if not text.strip():
            st.error("Enter a review first.")
        else:
            pipeline = load_pipeline()
            pred = int(pipeline.predict([text])[0])
            if pred == 1:
                st.success("Predicted sentiment: Positive")
            else:
                st.error("Predicted sentiment: Negative")
            st.caption("This is a model prediction trained on rating-derived labels, not a guarantee of the reviewer's true sentiment.")

elif page == "LDA Topics":
    st.header("LDA topic modelling")
    model_path = MODEL_DIR / "lda_model.joblib"
    vectorizer_path = MODEL_DIR / "lda_vectorizer.joblib"
    if model_path.exists() and vectorizer_path.exists():
        lda = joblib.load(model_path)
        vectorizer = joblib.load(vectorizer_path)
        terms = vectorizer.get_feature_names_out()
        n_words = st.slider("Top terms per topic", 5, 20, 10)
        for i, topic in enumerate(lda.components_):
            top = topic.argsort()[-n_words:][::-1]
            st.markdown(f"**Topic {i+1}**")
            st.write(", ".join(terms[j] for j in top))
    else:
        st.warning("LDA artifacts not found. Run the Colab notebook and add both model files.")

elif page == "Model Evaluation":
    st.header("Model evaluation")
    if metrics.empty:
        st.warning("Add data/model_metrics.csv exported from Colab.")
    else:
        st.dataframe(metrics, use_container_width=True)
        if "macro_f1" in metrics:
            st.bar_chart(metrics.set_index("model")[["macro_f1"]])
        st.caption("Use macro-F1 as well as accuracy, especially if positive and negative classes are imbalanced.")


elif page == "Live Review Scraper":
    st.header("🔴 Live Google Play Review Scraper")
    st.write("Fetch recent reviews and analyze their sentiment using your trained ML model.")

    app_id = st.text_input(
        "Google Play App Package ID",
        value="com.spotify.music",
        help="Example: com.spotify.music"
    )

    country = st.selectbox(
        "Select country",
        ["us", "in", "gb", "ca", "au"]
    )

    language = st.selectbox(
        "Select language",
        ["en", "hi"]
    )

    review_count = st.slider(
        "Number of reviews to fetch",
        min_value=50,
        max_value=1000,
        value=200,
        step=50
    )

    if st.button("🚀 Scrape Live Reviews", type="primary"):

        if not app_id.strip():
            st.error("Please enter a valid app package ID.")

        else:
            try:
                with st.spinner("Fetching latest Google Play reviews..."):

                    result, continuation_token = reviews(
                        app_id.strip(),
                        lang=language,
                        country=country,
                        sort=Sort.NEWEST,
                        count=review_count
                    )

                if not result:
                    st.warning("No reviews found.")

                else:
                    live_df = pd.DataFrame(result)

                    live_df = live_df.rename(columns={
                        "content": "review",
                        "score": "rating",
                        "at": "date"
                    })

                    live_df = live_df.dropna(subset=["review"])
                    live_df = live_df.drop_duplicates(subset=["review"])

                    # Load trained sentiment model
                    pipeline = load_pipeline()

                    # Predict sentiment
                    live_df["predicted_label"] = pipeline.predict(
                        live_df["review"].astype(str)
                    )

                    live_df["predicted_sentiment"] = (
                        live_df["predicted_label"]
                        .map({0: "Negative", 1: "Positive"})
                    )

                    st.success(
                        f"Successfully fetched {len(live_df):,} reviews!"
                    )

                    # Summary metrics
                    c1, c2, c3 = st.columns(3)

                    c1.metric("Reviews fetched", len(live_df))

                    positive = (
                        live_df["predicted_sentiment"] == "Positive"
                    ).sum()

                    negative = (
                        live_df["predicted_sentiment"] == "Negative"
                    ).sum()

                    c2.metric("Positive reviews", int(positive))
                    c3.metric("Negative reviews", int(negative))

                    # Sentiment chart
                    st.subheader("Live Sentiment Distribution")

                    sentiment_counts = (
                        live_df["predicted_sentiment"].value_counts()
                    )

                    st.bar_chart(sentiment_counts)

                    # Display reviews
                    st.subheader("Scraped Reviews")

                    display_cols = [
                        "review",
                        "rating",
                        "date",
                        "predicted_sentiment"
                    ]

                    st.dataframe(
                        live_df[display_cols],
                        use_container_width=True
                    )

                    # Download CSV
                    csv = live_df.to_csv(index=False).encode("utf-8")

                    st.download_button(
                        label="⬇️ Download Live Reviews CSV",
                        data=csv,
                        file_name="live_google_play_reviews.csv",
                        mime="text/csv"
                    )

            except Exception as e:
                st.error(f"Unable to fetch reviews: {e}")
                st.info(
                    "Check the package ID, internet connection, "
                    "and Google Play access. Try again later if "
                    "the source is temporarily unavailable."
                )
