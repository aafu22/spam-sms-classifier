import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Load dataset
data = pd.read_csv("spam.csv")

# Train model
X = data["message"]
y = data["label"]

vectorizer = TfidfVectorizer()
X_vec = vectorizer.fit_transform(X)

model = MultinomialNB()
model.fit(X_vec, y)

# Streamlit UI
st.title("📩 Spam SMS Classifier")

user_sms = st.text_area("Enter message to classify:")

if st.button("Predict"):
    if user_sms.strip() == "":
        st.warning("Please enter a message.")
    else:
        input_vec = vectorizer.transform([user_sms])
        prediction = model.predict(input_vec)[0]
        if prediction == "spam":
            st.error("🚨 This SMS is SPAM!")
        else:
            st.success("✅ This SMS is NOT Spam.")
