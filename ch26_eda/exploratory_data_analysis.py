"""
Chapter 26 - Exploratory Data Analysis (EDA)
Book: Machine Learning: The Complete Beginner's Guide
Author: Md Shafiqul Baten Sumon

EDA = understanding your data before modeling.
Run these checks before you train any model.

Requirements: pip install pandas matplotlib seaborn scikit-learn
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer

# Load a sample dataset
data = load_breast_cancer()
df   = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target

print("=" * 50)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 50)

# 1. First look
print(f"\n1. Shape: {df.shape[0]} rows, {df.shape[1]} columns")
print("\nFirst 3 rows:")
print(df.head(3))

# 2. Missing values
print("\n2. Missing values:")
missing = df.isnull().sum()
if missing.sum() == 0:
    print("None. Good to go.")
else:
    print(missing[missing > 0])

# 3. Target distribution
print("\n3. Target distribution:")
print(df['target'].value_counts())

# 4. Feature correlations with target
print("\n4. Top correlated features with target:")
correlations = df.corr()['target'].drop('target').sort_values()
print("Bottom 3:", correlations.head(3).round(3).to_dict())
print("Top 3:   ", correlations.tail(3).round(3).to_dict())

# 5. Distribution plots
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, col in zip(axes.flatten(), df.columns[:6]):
    df[col].hist(ax=ax, bins=30, edgecolor='white')
    ax.set_title(col, fontsize=8)
plt.suptitle('Feature Distributions')
plt.tight_layout()
plt.savefig('distributions.png')
print("\nSaved distributions.png")

# 6. Correlation heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(df.iloc[:, :10].corr(), annot=True, fmt='.2f',
            cmap='coolwarm', center=0)
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.savefig('correlation_heatmap.png')
print("Saved correlation_heatmap.png")
