import joblib

import streamlit as st

# Load trained files
logistic_model = joblib.load("logistic_model.pkl")
tfidf_vectorizer = joblib.load("tfidf_vectorizer.pkl")
emotion_numbers = joblib.load("emotion_mapping.pkl")

# Reverse mapping: number -> emotion
reverse_emotion_numbers = {
    value: key
    for key, value in emotion_numbers.items()
}

# Page configuration
st.set_page_config(
    page_title="Emotion Analyzer",
    page_icon="😊"
)

st.title("😊 Emotion Analyzer")
st.write("Enter a sentence and let the AI predict its emotion.")

# User input
text = st.text_area(
    "Enter your text:",
    placeholder="I absolutely loved this movie!"
)

# Prediction
if st.button("Predict Emotion"):

    if text.strip():

        # Convert text to TF-IDF
        text_tfidf = tfidf_vectorizer.transform([text])

        # Predict
        prediction = logistic_model.predict(text_tfidf)[0]

        # Probabilities
        probabilities = logistic_model.predict_proba(text_tfidf)[0]

        # Convert number to emotion
        emotion = reverse_emotion_numbers[prediction]

        st.success(f"Predicted Emotion: {emotion.upper()}")

        st.subheader("Model Confidence")

        for number, probability in zip(
            logistic_model.classes_,
            probabilities
        ):
            emotion_name = reverse_emotion_numbers[number]

            st.write(
                f"{emotion_name.capitalize()}: {probability:.2%}"
            )

    else:
        st.warning("Please enter some text.")