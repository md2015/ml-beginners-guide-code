"""
Chapter 1 - Your First ML Program
Book: Machine Learning: The Complete Beginner's Guide
Author: Md Shafiqul Baten Sumon

A 10-line ML program that actually works.
We use the famous Iris flower dataset.
Run this in Google Colab or your terminal.
"""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

# 1. Load data (150 flowers with 4 measurements each)
X, y = load_iris(return_X_y=True)

# 2. Split: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Create and train a model
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)

# 4. Evaluate on test data
accuracy = model.score(X_test, y_test)
print(f"Accuracy: {accuracy:.1%}")
# Typically prints: Accuracy: 96.7%
