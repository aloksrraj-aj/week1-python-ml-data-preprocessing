"""
Week 1: Python for Machine Learning & Data Preprocessing
Run: python preprocess.py
Install: pip install pandas numpy matplotlib scikit-learn
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

# 1. Load data
df = pd.read_csv("student_performance.csv")
print("FIRST FIVE ROWS")
print(df.head())
print("\nDATA TYPES AND NON-NULL COUNTS")
df.info()
print("\nMISSING VALUES BEFORE CLEANING")
print(df.isnull().sum())

# 2. Basic data inspection
print("\nNUMERICAL SUMMARY")
print(df.describe())
print("\nDUPLICATE ROWS:", df.duplicated().sum())

# 3. Remove duplicate rows (if any)
df = df.drop_duplicates()

# 4. Handle missing numerical values with each column's median
numeric_cols = ["age", "math_score", "reading_score", "writing_score"]
for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

# 5. Handle missing categorical values with the most frequent value
categorical_cols = ["gender", "stream", "completed_course"]
for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

print("\nMISSING VALUES AFTER CLEANING")
print(df.isnull().sum())

# 6. Feature selection: remove identifiers and names because they
# identify a student but are not useful numeric predictors in this demo.
features = df.drop(columns=["student_id", "name"])
print("\nSELECTED FEATURES")
print(features.head())

# 7. Encode categorical variables using one-hot encoding
encoded = pd.get_dummies(
    features,
    columns=["gender", "stream", "completed_course"],
    dtype=int
)
print("\nENCODED DATA")
print(encoded.head())

# 8. Normalize numerical columns to the 0-to-1 range
scale_cols = ["age", "math_score", "reading_score", "writing_score"]
scaler = MinMaxScaler()
encoded[scale_cols] = scaler.fit_transform(encoded[scale_cols])

# 9. Exploratory data analysis (EDA)
df["average_score"] = df[["math_score", "reading_score", "writing_score"]].mean(axis=1)
print("\nAVERAGE SCORE BY STREAM")
print(df.groupby("stream")["average_score"].mean().round(2))
print("\nOVERALL AVERAGE SCORE:", round(df["average_score"].mean(), 2))

# 10. Save cleaned outputs
df.to_csv("cleaned_student_performance.csv", index=False)
encoded.to_csv("preprocessed_features.csv", index=False)
print("\nSaved cleaned_student_performance.csv and preprocessed_features.csv")

# 11. Create a simple EDA chart
df.groupby("stream")["average_score"].mean().plot(kind="bar", title="Average score by stream")
plt.ylabel("Average score")
plt.tight_layout()
plt.savefig("average_score_by_stream.png")
print("Saved average_score_by_stream.png")
