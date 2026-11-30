import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("books.csv")

# Display first five records
print("FIRST FIVE RECORDS")
print(df.head())

# Dataset information
print("\nDATASET INFORMATION")
print(df.info())

# Dataset dimensions
print("\nDATASET SHAPE")
print(df.shape)

# Column names
print("\nCOLUMN NAMES")
print(df.columns)
# STEP 5: BOOK PRICE DISTRIBUTION

# Remove currency symbols and convert price to numbers
df["Price"] = pd.to_numeric(
    df["Price"].astype(str).str.replace(r"[^\d.]", "", regex=True),
    errors="coerce"
)

# Create histogram
plt.figure(figsize=(10, 6))

plt.hist(
    df["Price"].dropna(),
    bins=20,
    edgecolor="black"
)

plt.title("Distribution of Book Prices", fontsize=16)
plt.xlabel("Book Price (£)", fontsize=12)
plt.ylabel("Number of Books", fontsize=12)

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.show()
# STEP 6: BOOK RATING DISTRIBUTION

# Convert text ratings into numbers
rating_map = {
    "One": 1,
    "Two": 2,
    "Three": 3,
    "Four": 4,
    "Five": 5
}

if pd.api.types.is_numeric_dtype(df["Rating"]):
    df["Rating_Number"] = pd.to_numeric(df["Rating"], errors="coerce")
else:
    df["Rating_Number"] = (
        df["Rating"].astype(str).str.strip().str.title().map(rating_map)
    )

# Create bar chart
plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Rating_Number",
    order=[1, 2, 3, 4, 5]
)

plt.title("Distribution of Book Ratings")
plt.xlabel("Book Rating (1 to 5)")
plt.ylabel("Number of Books")

plt.tight_layout()
plt.show()
# STEP 7: CATEGORY-WISE BOOK COUNT

# Count books in each category
category_counts = df["Category"].value_counts()

# Create bar chart
plt.figure(figsize=(12, 6))

sns.barplot(
    x=category_counts.index,
    y=category_counts.values
)

plt.title("Number of Books in Each Category")
plt.xlabel("Book Category")
plt.ylabel("Number of Books")

plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.show()
# STEP 8: AVERAGE BOOK PRICE BY CATEGORY

# Calculate average price for each category
average_price = df.groupby("Category")["Price"].mean().sort_values(ascending=False)

# Create bar chart
plt.figure(figsize=(12, 6))

sns.barplot(
    x=average_price.index,
    y=average_price.values
)

plt.title("Average Book Price by Category")
plt.xlabel("Book Category")
plt.ylabel("Average Price (£)")

plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.show()
# STEP 9: PRICE VS RATING SCATTER PLOT

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="Price",
    y="Rating_Number",
    hue="Rating_Number",
    palette="viridis",
    s=60
)

plt.title("Relationship Between Book Price and Rating")
plt.xlabel("Book Price (£)")
plt.ylabel("Book Rating (1 to 5)")

plt.tight_layout()
plt.show()
# STEP 10: COMBINED DATA VISUALIZATION DASHBOARD

fig, axes = plt.subplots(2, 2, figsize=(16, 10))

# Chart 1: Book Price Distribution
axes[0, 0].hist(df["Price"].dropna(), bins=20, edgecolor="black")
axes[0, 0].set_title("Book Price Distribution")
axes[0, 0].set_xlabel("Price (£)")
axes[0, 0].set_ylabel("Number of Books")

# Chart 2: Book Rating Distribution
sns.countplot(
    data=df,
    x="Rating_Number",
    order=[1, 2, 3, 4, 5],
    ax=axes[0, 1]
)
axes[0, 1].set_title("Book Rating Distribution")
axes[0, 1].set_xlabel("Rating")
axes[0, 1].set_ylabel("Number of Books")

# Chart 3: Books by Category
sns.barplot(
    x=category_counts.index,
    y=category_counts.values,
    ax=axes[1, 0]
)
axes[1, 0].set_title("Books by Category")
axes[1, 0].set_xlabel("Category")
axes[1, 0].set_ylabel("Number of Books")
axes[1, 0].tick_params(axis="x", rotation=45)

# Chart 4: Average Price by Category
sns.barplot(
    x=average_price.index,
    y=average_price.values,
    ax=axes[1, 1]
)
axes[1, 1].set_title("Average Price by Category")
axes[1, 1].set_xlabel("Category")
axes[1, 1].set_ylabel("Average Price (£)")
axes[1, 1].tick_params(axis="x", rotation=45)

# Dashboard title and spacing
fig.suptitle("BOOKS DATA ANALYSIS DASHBOARD", fontsize=18)

plt.tight_layout()
plt.savefig("books_dashboard.png", dpi=300, bbox_inches="tight")
plt.show()