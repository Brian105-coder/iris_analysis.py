# Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
import os
import sys

# -----------------------------
# Task 1: Load and Explore the Dataset
# -----------------------------

# Check if the file exists
if not os.path.exists("iris.csv"):
    print("Error: 'iris.csv' not found in the current directory.")
    sys.exit(1)

# Load dataset (example: Iris dataset)
df = pd.read_csv("iris.csv")

# Check for required columns
required_columns = {"sepal_length", "petal_length", "species"}
if not required_columns.issubset(df.columns):
    print(f"Error: The dataset must contain columns: {required_columns}")
    sys.exit(1)

# Show first 5 rows
print(df.head())

# Check structure and missing values
print(df.info())
print(df.isnull().sum())

# Clean dataset (drop missing values if any)
df = df.dropna()

# -----------------------------
# Task 2: Basic Data Analysis
# -----------------------------

# Compute basic statistics
print(df.describe())

# Example: group by species and compute mean of numerical columns
grouped = df.groupby("species").mean(numeric_only=True)
print(grouped)

# -----------------------------
# Task 3: Data Visualization
# -----------------------------

# 1. Line chart (example: petal length of first 30 samples)
plt.figure()
plt.plot(df["petal_length"][:30])
plt.title("Line Chart of Petal Length")
plt.xlabel("Sample Index")
plt.ylabel("Petal Length")
plt.tight_layout()
plt.show()

# 2. Bar chart (average petal length per species)
plt.figure()
grouped["petal_length"].plot(kind="bar")
plt.title("Average Petal Length by Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length")
plt.tight_layout()
plt.show()

# 3. Histogram (distribution of sepal length)
plt.figure()
plt.hist(df["sepal_length"], bins=10, edgecolor="black")
plt.title("Histogram of Sepal Length")
plt.xlabel("Sepal Length")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# 4. Scatter plot (sepal length vs petal length)
plt.figure()
plt.scatter(df["sepal_length"], df["petal_length"], alpha=0.7)
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length")
plt.ylabel("Petal Length")
plt.tight_layout()
plt.show()
