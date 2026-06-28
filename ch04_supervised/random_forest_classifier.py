"""
Chapter 4 - Supervised Learning: Random Forest Classifier
Book: Machine Learning: The Complete Beginner's Guide
Author: Md Shafiqul Baten Sumon

We predict loan defaults using a Random Forest.
Random Forest = many decision trees working together.
Replace 'loan_data.csv' with your own dataset to try it.
"""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Load data
# Replace this with your own CSV file
df = pd.read_csv('loan_data.csv')

# Features (inputs) and label (what we want to predict)
X = df[['income', 'credit_score', 'loan_amount', 'emp_years', 'num_debts']]
y = df['defaulted']   # 0 = did not default, 1 = defaulted

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,        # 20% for testing
    stratify=y,           # Keep class balance in both splits
    random_state=42       # Same result every time
)

# Train the model
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# Evaluate on test data
y_pred = clf.predict(X_test)
print(classification_report(y_test, y_pred))

# Which features matter most?
importances = pd.Series(clf.feature_importances_, index=X.columns)
print("\nFeature Importance (most to least):")
print(importances.sort_values(ascending=False))
