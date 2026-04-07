import streamlit as st
import pickle
import re
import string

# Page settings
st.set_page_config(page_title="Spam vs Ham Detector", page_icon="📩")

# Load model and vectorizer
with open("model.pkl", "rb") as model_file:
    model = pickle.load(model_file)

with open("vectorizer.pkl", "rb") as vectorizer_file:
    vectorizer = pickle.load(vectorizer_file)

# Text cleaning function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text

# Title
st.title("📩 Spam vs Ham Detector")
st.write("This application predicts whether a message is spam or ham using NLP and machine learning.")

# Input
user_input = st.text_area("Enter a message:")

# Predict button
if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter a message first.")
    else:
        cleaned = clean_text(user_input)
        vectorized = vectorizer.transform([cleaned])
        prediction = model.predict(vectorized)[0]

        st.subheader("Prediction Result")
        if prediction == "spam":
            st.error("This message is predicted as: SPAM")
        else:
            st.success("This message is predicted as: HAM")

# Example messages
st.markdown("---")
st.subheader("Try these example messages")
st.code("Congratulations! You won a free gift card. Click now!")
st.code("Hey, are we still meeting after class today?")