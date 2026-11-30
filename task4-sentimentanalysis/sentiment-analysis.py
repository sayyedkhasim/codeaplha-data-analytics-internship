import pandas as pd

# STEP 3: CREATE BOOK REVIEW DATASET

reviews = {
    "Review": [
        "This book is amazing and very interesting",
        "I really enjoyed reading this book",
        "Excellent story and wonderful characters",
        "I love this book",
        "The book is fantastic",
        "Very useful and informative book",
        "This is the best book I have read",
        "The story is beautiful and engaging",
        "I am happy with this book",
        "Highly recommended book",
        "This book is terrible",
        "I hate this book",
        "Very boring and disappointing story",
        "The book is very bad",
        "Waste of money and time",
        "Poor writing and terrible content",
        "I did not enjoy reading this book",
        "The story is confusing and dull",
        "Not worth buying",
        "I am disappointed with this book",
        "The book has 200 pages",
        "This book contains five chapters",
        "The story is about a young student",
        "The book was published recently",
        "I read this book yesterday"
    ]
}

df = pd.DataFrame(reviews)

# Save dataset as CSV
df.to_csv("reviews.csv", index=False)

print("Book review dataset created successfully!")
print("\nFirst five reviews:")
print(df.head())

print("\nTotal reviews:", len(df))
# STEP 4: SENTIMENT ANALYSIS

import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

# Download VADER sentiment dictionary
nltk.download("vader_lexicon")

# Initialize sentiment analyzer
sia = SentimentIntensityAnalyzer()

# Function to classify sentiment
def analyze_sentiment(review):

    score = sia.polarity_scores(review)

    compound = score["compound"]

    if compound >= 0.05:
        return "Positive"

    elif compound <= -0.05:
        return "Negative"

    else:
        return "Neutral"


# Apply sentiment analysis
df["Sentiment"] = df["Review"].apply(analyze_sentiment)

# Display results
print("\nSENTIMENT ANALYSIS RESULTS")

print(df[["Review", "Sentiment"]])

# Save results
df.to_csv("sentiment_results.csv", index=False)

print("\nSentiment analysis completed!")
print("Results saved successfully!")
# STEP 5: SENTIMENT DISTRIBUTION GRAPH

import matplotlib.pyplot as plt
import seaborn as sns

# Count each sentiment
sentiment_counts = df["Sentiment"].value_counts()

print("\nSENTIMENT COUNTS")
print(sentiment_counts)

# Create bar chart
plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Sentiment",
    order=["Positive", "Negative", "Neutral"]
)

plt.title("Book Review Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")

plt.tight_layout()

# Save graph
plt.savefig("sentiment_distribution.png", dpi=300)

plt.show()
# STEP 6: SENTIMENT PERCENTAGE ANALYSIS

# Count each sentiment
sentiment_counts = df["Sentiment"].value_counts()

# Calculate percentages
sentiment_percentage = df["Sentiment"].value_counts(normalize=True) * 100

print("\nSENTIMENT ANALYSIS REPORT")

for sentiment in ["Positive", "Negative", "Neutral"]:

    count = sentiment_counts.get(sentiment, 0)
    percentage = sentiment_percentage.get(sentiment, 0)

    print(f"{sentiment}: {count} reviews ({percentage:.2f}%)")


# Identify overall sentiment
overall_sentiment = sentiment_counts.idxmax()

print("\nOVERALL SENTIMENT:", overall_sentiment)

# Save report
with open("sentiment_report.txt", "w") as file:

    file.write("BOOK REVIEW SENTIMENT ANALYSIS REPORT\n")
    file.write("-------------------------------------\n")

    for sentiment in ["Positive", "Negative", "Neutral"]:

        count = sentiment_counts.get(sentiment, 0)
        percentage = sentiment_percentage.get(sentiment, 0)

        file.write(
            f"{sentiment}: {count} reviews ({percentage:.2f}%)\n"
        )

    file.write(f"\nOverall Sentiment: {overall_sentiment}")

print("\nReport saved as sentiment_report.txt")
# STEP 7: INDIVIDUAL SENTIMENT SCORES

# Calculate sentiment scores for every review
df["Positive_Score"] = df["Review"].apply(
    lambda x: sia.polarity_scores(x)["pos"]
)

df["Negative_Score"] = df["Review"].apply(
    lambda x: sia.polarity_scores(x)["neg"]
)

df["Neutral_Score"] = df["Review"].apply(
    lambda x: sia.polarity_scores(x)["neu"]
)

df["Compound_Score"] = df["Review"].apply(
    lambda x: sia.polarity_scores(x)["compound"]
)

# Display sentiment scores
print("\nINDIVIDUAL REVIEW SENTIMENT SCORES")

print(df[
    ["Review", "Positive_Score", "Negative_Score",
     "Neutral_Score", "Compound_Score", "Sentiment"]
].head(10))

# Save updated results
df.to_csv("sentiment_results.csv", index=False)

print("\nUpdated sentiment scores saved successfully!")
# STEP 8: PROFESSIONAL SENTIMENT DASHBOARD

import matplotlib.pyplot as plt
import seaborn as sns

fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Chart 1: Sentiment Distribution
sns.countplot(
    data=df,
    x="Sentiment",
    order=["Positive", "Negative", "Neutral"],
    ax=axes[0, 0]
)
axes[0, 0].set_title("Sentiment Distribution")
axes[0, 0].set_xlabel("Sentiment")
axes[0, 0].set_ylabel("Number of Reviews")

# Chart 2: Sentiment Percentage
sentiment_percentage = (
    df["Sentiment"].value_counts(normalize=True) * 100
)

axes[0, 1].pie(
    sentiment_percentage,
    labels=sentiment_percentage.index,
    autopct="%1.1f%%",
    startangle=90
)
axes[0, 1].set_title("Sentiment Percentage")

# Chart 3: Compound Score Distribution
sns.histplot(
    data=df,
    x="Compound_Score",
    bins=10,
    ax=axes[1, 0]
)
axes[1, 0].set_title("Compound Sentiment Score Distribution")
axes[1, 0].set_xlabel("Compound Score")

# Chart 4: Sentiment Score Comparison
score_columns = [
    "Positive_Score",
    "Negative_Score",
    "Neutral_Score"
]

score_average = df[score_columns].mean()

sns.barplot(
    x=score_average.index,
    y=score_average.values,
    ax=axes[1, 1]
)
axes[1, 1].set_title("Average Sentiment Scores")
axes[1, 1].set_xlabel("Sentiment Type")
axes[1, 1].set_ylabel("Average Score")
axes[1, 1].tick_params(axis="x", rotation=20)

# Main dashboard title
fig.suptitle(
    "BOOK REVIEW SENTIMENT ANALYSIS DASHBOARD",
    fontsize=17
)

plt.tight_layout()

# Save dashboard
plt.savefig(
    "sentiment_dashboard.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nDashboard saved as sentiment_dashboard.png")
# STEP 9: FINAL PROJECT VALIDATION

print("\n========== PROJECT VALIDATION ==========")

# Total number of reviews
print("Total Reviews:", len(df))

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate reviews
print("\nDuplicate Reviews:", df["Review"].duplicated().sum())

# Check sentiment categories
print("\nSentiment Categories:")
print(df["Sentiment"].value_counts())

# Check sentiment scores
print("\nSentiment Score Summary:")
print(df[
    ["Positive_Score", "Negative_Score",
     "Neutral_Score", "Compound_Score"]
].describe())

# Check final CSV
df.to_csv("sentiment_results.csv", index=False)

print("\nValidation completed successfully!")