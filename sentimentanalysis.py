# Import Hugging Face pipeline for sentiment analysis
from transformers import pipeline

# Load pre-trained sentiment analysis model
classifier = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

# Start a loop to continuously take user input
while True:
    # Take input from user
    text = input("Enter text (or 'exit' to quit): ")

    # Check if input is empty
    if text.strip() == "":
        print("Please enter some text.\n")
        continue  # Ask again

    # Check if user wants to exit
    if text.lower() == 'exit':
        print("Exiting sentiment analyzer...")
        break  # Stop the loop

    # Predict sentiment
    result = classifier(text)[0]  # classifier returns a list, take first element

    # Display result
    print(f"Sentiment: {result['label']}, Confidence: {result['score']:.2f}\n")


        
        
        