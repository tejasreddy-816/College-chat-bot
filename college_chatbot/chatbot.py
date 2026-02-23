import json
from joblib import load
import random

# Load trained model
model = load("chatbot_model.joblib")

# Load intents
with open("intents.json", "r") as file:
    data = json.load(file)

# Get a random response from the predicted tag
def get_response(tag):
    for intent in data["intents"]:
        if intent["tag"] == tag:
            return random.choice(intent["responses"])
    return "Sorry, I don't understand. Please contact the admin."

# Exit keywords you can use
exit_commands = ["exit", "quit", "bye", "x", "end"]

# Start chatting
print("🤖 AI College Chatbot: Hi! Ask me anything about the college (type 'exit' or 'x' to quit)")

while True:
    user_input = input("You: ")
    
    if user_input.lower() in exit_commands:
        print("🤖 AI College Chatbot: Goodbye!")
        break

    predicted_tag = model.predict([user_input])[0]
    response = get_response(predicted_tag)
    print("🤖 AI College Chatbot:", response)
