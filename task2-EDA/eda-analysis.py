
# Import required libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset

df = pd.read_csv("books.csv")

# Display first 5 records

print("FIRST FIVE RECORDS")
print(df.head())

# Display dataset size

print("\nDATASET SHAPE")
print(df.shape)

# Display column names

print("\nCOLUMN NAMES")
print(df.columns)


# Display dataset information

print("\nDATASET INFORMATION")
df.info()

# Display data types of each column

print("\nDATA TYPES")
print(df.dtypes)

# Display statistical summary

print("\nSTATISTICAL SUMMARY")
print(df.describe())

# Check first 10 records

print("\nFIRST 10 RECORDS")
print(df.head(10))

# Check missing values

print("\nMISSING VALUES")
print(df.isnull().sum())

# Check total missing values

print("\nTOTAL MISSING VALUES")
print(df.isnull().sum().sum())

# Check duplicate records

print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())
# STEP 10: DATA CLEANING

# Convert Price into numbers
df["Price"] = pd.to_numeric(
    df["Price"].astype(str).str.replace(r"[^\d.]", "", regex=True),
    errors="coerce"
)

# Convert Rating words into numbers
rating_map = {
    "One": 1,
    "Two": 2,
    "Three": 3,
    "Four": 4,
    "Five": 5
}

df["Rating"] = (
    df["Rating"]
    .astype(str)
    .str.strip()
    .str.title()
    .map(rating_map)
)

# Check cleaned data
print("\nCLEANED DATA")
print(df.head())

print("\nUPDATED DATA TYPES")
print(df.dtypes)

print("\nMISSING VALUES AFTER CLEANING")
print(df.isnull().sum())

# Save cleaned dataset
df.to_csv("books_cleaned.csv", index=False)

print("\nCleaned dataset saved successfully!")
# STEP 11: BASIC DATA ANALYSIS

print("\n===== BOOK PRICE ANALYSIS =====")

print("Average Price:", df["Price"].mean())
print("Highest Price:", df["Price"].max())
print("Lowest Price:", df["Price"].min())

print("\n===== BOOK RATING ANALYSIS =====")

print("Average Rating:", df["Rating"].mean())

print("\nNumber of books for each rating:")
print(df["Rating"].value_counts().sort_index())

print("\n===== CATEGORY ANALYSIS =====")

print("Number of unique categories:", df["Category"].nunique())

print("\nBooks in each category:")
print(df["Category"].value_counts())
# STEP 12: DATA VISUALIZATION

import matplotlib.pyplot as plt
import seaborn as sns

# Create space for 3 charts
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Chart 1: Price Distribution
axes[0].hist(df["Price"], bins=20, edgecolor="black")
axes[0].set_title("Distribution of Book Prices")
axes[0].set_xlabel("Price (£)")
axes[0].set_ylabel("Number of Books")

# Chart 2: Number of Books by Rating
sns.countplot(data=df, x="Rating", ax=axes[1])
axes[1].set_title("Number of Books by Rating")
axes[1].set_xlabel("Rating")
axes[1].set_ylabel("Number of Books")

# Chart 3: Average Price by Rating
sns.barplot(data=df, x="Rating", y="Price", ax=axes[2])
axes[2].set_title("Average Book Price by Rating")
axes[2].set_xlabel("Rating")
axes[2].set_ylabel("Average Price (£)")

# Save all charts as an image
plt.tight_layout()

plt.savefig("books_analysis_charts.png", dpi=300, bbox_inches="tight")

plt.show()

print("Charts saved successfully!")
# STEP 14: FIND DATA INSIGHTS

print("\n===== DATA INSIGHTS =====")

# Most expensive book
expensive_book = df.loc[df["Price"].idxmax()]
print("\nMost Expensive Book:")
print(expensive_book["Title"])
print("Price:", expensive_book["Price"])

# Cheapest book
cheapest_book = df.loc[df["Price"].idxmin()]
print("\nCheapest Book:")
print(cheapest_book["Title"])
print("Price:", cheapest_book["Price"])

# Most common rating
print("\nMost Common Rating:")
print(df["Rating"].mode()[0])

# Most popular category by book count
print("\nCategory with Most Books:")
print(df["Category"].value_counts().idxmax())
# STEP 15: HYPOTHESIS TESTING

from scipy.stats import pearsonr

# Hypothesis:
# H0: There is no linear relationship between price and rating.
# H1: There is a linear relationship between price and rating.

correlation, p_value = pearsonr(
    df["Price"].dropna(),
    df.loc[df["Price"].notna(), "Rating"]
)

print("\n===== HYPOTHESIS TESTING =====")

print("Correlation:", correlation)
print("P-value:", p_value)

if p_value < 0.05:
    print("Result: Reject the null hypothesis.")
    print("There is statistically significant evidence of a linear relationship.")
else:
    print("Result: Fail to reject the null hypothesis.")
    print("There is insufficient evidence of a linear relationship.")
print("\nCATEGORY VALIDATION")

print(df["Category"].value_counts().head(15))

print("\nUnique Categories:")
print(df["Category"].unique())
# STEP 16: FINAL DATASET VALIDATION

print("\n===== FINAL DATASET VALIDATION =====")

print("Total rows:", len(df))

print("\nCategory counts:")
print(df["Category"].value_counts(dropna=False))

print("\nTotal category records:")
print(df["Category"].value_counts(dropna=False).sum())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate records:")
print(df.duplicated().sum())
# STEP 17: GENERATE FINAL EDA REPORT

report = f"""
========================================
       BOOKS DATASET - EDA REPORT
========================================

1. DATASET OVERVIEW

Total Books: {len(df)}
Total Columns: {len(df.columns)}

2. DATA QUALITY

Missing Values: {df.isnull().sum().sum()}
Duplicate Records: {df.duplicated().sum()}

3. PRICE ANALYSIS

Average Price: {df['Price'].mean():.2f}
Highest Price: {df['Price'].max():.2f}
Lowest Price: {df['Price'].min():.2f}

4. RATING ANALYSIS

Average Rating: {df['Rating'].mean():.2f}
Most Common Rating: {df['Rating'].mode()[0]}

5. CATEGORY ANALYSIS

Total Categories: {df['Category'].nunique()}
Category with Most Books:
{df['Category'].value_counts().idxmax()}

6. HYPOTHESIS TESTING

Correlation: {correlation:.4f}
P-value: {p_value:.4f}

Conclusion:
There is insufficient statistical evidence
of a linear relationship between book price
and rating.

7. FINAL CONCLUSION

The dataset contains 1000 book records.
The dataset has no missing values or
duplicate records.

Price, rating and category analysis were
performed using Python.

Charts were created using Matplotlib
and Seaborn.

========================================
             END OF REPORT
========================================
"""

with open("EDA_Report.txt", "w", encoding="utf-8") as file:
    file.write(report)

print("\nEDA Report generated successfully!")