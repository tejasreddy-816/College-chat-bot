import json
import random
import nltk
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from joblib import dump

# Download tokenizer (only first time)
nltk.download('punkt')

# Load intents
with open("intents.json", "r") as file:
    data = json.load(file)

# Prepare training data
X = []
y = []

for intent in data["intents"]:
    for pattern in intent["patterns"]:
        X.append(pattern)
        y.append(intent["tag"])

# Create a simple text classification pipeline
model = Pipeline([
    ("vectorizer", CountVectorizer(tokenizer=nltk.word_tokenize)),
    ("classifier", MultinomialNB())
])

# Train model
model.fit(X, y)

# Save model
dump(model, "chatbot_model.joblib")

print("✅ Model trained and saved as chatbot_model.joblib")
