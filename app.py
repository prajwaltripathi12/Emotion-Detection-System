import streamlit as st
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import string

# First-time setup (run once)
# nltk.download('punkt')
# nltk.download('stopwords')

# Load model and vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Preprocessing tools
translator = str.maketrans('', '', string.punctuation)
stop_words = set(stopwords.words('english'))

def remove_num(txt):
    return ''.join([i for i in txt if not i.isdigit()])

def remove_emojis(txt):
    return ''.join([i for i in txt if i.isascii()])

def remove_stopwords(txt):
    words = word_tokenize(txt)
    cleaned = [i for i in words if i not in stop_words]
    return ' '.join(cleaned)

# Emotion mapping (adjust if needed)
emotion_map = {
    0: "sad",
    1: "anger",
    2: "love",
    3: "surprise",
    4: "fear",
    5: "Ooh!!"
}

# Emoji mapping
emoji_map = {
    "happy": "😄",
    "sad": "😢",
    "angry": "😡",
    "love": "❤️",
    "fear": "😨",
    "surprise": "😲"
}

# UI Design
st.set_page_config(page_title="Emotion Detector", layout="centered")

st.markdown("""
    <style>
    .main {
        background-color: #f5f7fa;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        border-radius: 10px;
        height: 3em;
        width: 100%;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🧠 Emotion Detection from Text")
st.write("Enter text and detect emotion instantly!")

# Input
user_input = st.text_area("✍️ Enter your text here:", height=150)

# Prediction
if st.button("🔍 Predict Emotion"):
    if user_input.strip():
        # Preprocess input
        processed = user_input.lower()
        processed = processed.translate(translator)
        processed = remove_num(processed)
        processed = remove_emojis(processed)
        processed = remove_stopwords(processed)

        # Transform and predict
        vec = vectorizer.transform([processed])
        pred = model.predict(vec)[0]

        # Map result
        emotion = emotion_map.get(pred, "Unknown")
        emoji = emoji_map.get(emotion, "")

        # Output
        st.success(f"{emoji} Emotion: **{emotion.upper()}**")

    else:
        st.error("⚠️ Please enter some text")

# Footer
st.write("---")
st.caption("Built with ❤️ using Streamlit | NLP Emotion Detection Project")