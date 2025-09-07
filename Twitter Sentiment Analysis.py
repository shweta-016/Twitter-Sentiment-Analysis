import pandas as pd
import matplotlib.pyplot as plt
from textblob import TextBlob

# Load dataset 
data = pd.read_csv("C:/Users/Admin/Desktop/Twitter sentiment analysis/Tweets.csv")  

# Show available columns
print("Available columns:", data.columns)

# Pick the first text-like column
text_column = None
for col in data.columns:
    if col.lower() in ["text", "tweet", "review", "content", "message"]:
        text_column = col
        break

if text_column is None:
    raise KeyError("No text column found! Please check your CSV headers.")

# Function to classify sentiment
def get_sentiment(text):
    polarity = TextBlob(str(text)).sentiment.polarity
    if polarity > 0:
        return "Positive"
    elif polarity < 0:
        return "Negative"
    else:
        return "Neutral"

# Apply sentiment analysis
data["Sentiment"] = data[text_column].apply(get_sentiment)

# Count results
sentiment_counts = data["Sentiment"].value_counts()
print("\nSentiment Distribution:\n", sentiment_counts)

#  Bar Chart
plt.figure(figsize=(6,4))
sentiment_counts.plot(kind="bar", color=["green", "red", "blue"])
plt.title("Twitter Sentiment Analysis (Bar Chart)")
plt.xlabel("Sentiment")
plt.ylabel("Number of Tweets")
plt.xticks(rotation=0)
plt.show()

#Pie Chart 
plt.figure(figsize=(5,5))
sentiment_counts.plot(kind="pie", autopct="%1.1f%%", colors=["green", "red", "blue"])
plt.title("Twitter Sentiment Analysis (Pie Chart)")
plt.ylabel("")
plt.show()
