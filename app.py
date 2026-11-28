"""
SMS Spam Detection - Streamlit Web App
Student: Hafiz Zohaib Arshad (FA24-BED-029) | Submitted To: Miss Ifra Saeed
Loads tfidf_vectorizer.pkl and best_model.pkl produced by the notebook and
cleans user input with exactly the same clean_text() used in training.
"""
import re
from pathlib import Path

import joblib
import pandas  # noqa: F401
import numpy as np
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

st.set_page_config(page_title="SMS Spam Detector", page_icon="📩", layout="centered")

HERE = Path(__file__).parent
stop_words = set(ENGLISH_STOP_WORDS)


DATA_URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"


@st.cache_resource
def load_artifacts():
    # Use the saved model files if they are in the repo; otherwise rebuild the same
    # model exactly as in the notebook (same data, cleaning, split and settings).
    if (HERE / "best_model.pkl").exists() and (HERE / "tfidf_vectorizer.pkl").exists():
        return joblib.load(HERE / "tfidf_vectorizer.pkl"), joblib.load(HERE / "best_model.pkl")
    import pandas as pd
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.model_selection import train_test_split
    from sklearn.svm import LinearSVC
    data = pd.read_csv(DATA_URL, sep="\t", header=None, names=["Label", "Message"])
    data = data.dropna(subset=["Message"]).drop_duplicates(subset=["Message"]).reset_index(drop=True)
    data["Message"] = data["Message"].apply(clean_text)
    data = data[data["Message"].str.strip() != ""].reset_index(drop=True)
    X_train, _, y_train, _ = train_test_split(data["Message"], data["Label"], test_size=0.2,
                                              random_state=42, stratify=data["Label"])
    vec = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), sublinear_tf=True).fit(X_train)
    model = LinearSVC(random_state=42).fit(vec.transform(X_train), y_train)
    return vec, model


def clean_text(text):
    text = re.sub(r'(https?://\S+|www\.\S+)', ' urltoken ', text)
    text = re.sub(r'[£$€]', ' moneytoken ', text)
    text = re.sub(r'\d+', ' numtoken ', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = text.lower()
    return ' '.join(w for w in text.split() if w not in stop_words)


vectorizer, model = load_artifacts()

st.title("📩 SMS Spam Detection System")
st.markdown(
    "Type or paste an SMS message and the trained **Linear SVM** model "
    "(TF-IDF features, trained on the full SMS Spam Collection dataset) will tell "
    "you whether it is **Spam** or **Ham** (normal).\n\n"
    "*Test results: Accuracy **98.9%**, Spam F1-Score **0.957***"
)
st.divider()

examples = {
    "— choose an example —": "",
    "Spam example": "URGENT! You have won a £1000 cash prize. Call 09061701461 now to claim.",
    "Ham example": "Hey, are we still meeting for lunch tomorrow at 1?",
}
choice = st.selectbox("Try an example (optional)", list(examples))
message = st.text_area("SMS message", value=examples[choice], height=120,
                       placeholder="Enter an SMS message here...")

if st.button("Check Message", type="primary", use_container_width=True):
    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        cleaned = clean_text(message)
        vec = vectorizer.transform([cleaned])
        pred = model.predict(vec)[0]
        score = float(model.decision_function(vec)[0])
        confidence = 1 / (1 + np.exp(-abs(score) * 2))  # rough confidence from SVM margin
        st.divider()
        if pred == "spam":
            st.error(f"### 🚫 SPAM  \nConfidence ≈ {confidence:.0%}")
        else:
            st.success(f"### ✅ HAM (Not Spam)  \nConfidence ≈ {confidence:.0%}")
        with st.expander("See the cleaned text sent to the model"):
            st.code(cleaned or "(empty after cleaning)")

st.divider()
st.caption("Assignment 4 – Machine Learning Fundamentals (AIC354), COMSATS University Islamabad, Lahore Campus. "
           "Developed by Hafiz Zohaib Arshad (FA24-BED-029).")
