"""
Chapter 27 - Cross-Validation
Book: Machine Learning: The Complete Beginner's Guide
Author: Md Shafiqul Baten Sumon

Cross-validation gives you a reliable estimate of how well your model works.
It trains and tests on different splits of your data, then averages the results.

Requirements: pip install scikit-learn numpy
"""

import numpy as np
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_breast_cancer

# Load data
data = load_breast_cancer()
X, y = data.data, data.target

# Set up the model and cross-validation strategy
model = RandomForestClassifier(n_estimators=100, random_state=42)
cv    = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
# Stratified means each fold has the same class balance

# Run 5-fold cross-validation
results = cross_validate(
    model, X, y,
    cv=cv,
    scoring=['accuracy', 'f1', 'roc_auc'],
    return_train_score=True   # Compare training vs test to spot overfitting
)

print("Cross-Validation Results (5 folds)")
print("=" * 40)
print(f"Accuracy:  {results['test_accuracy'].mean():.3f} +/- {results['test_accuracy'].std():.3f}")
print(f"F1 Score:  {results['test_f1'].mean():.3f} +/- {results['test_f1'].std():.3f}")
print(f"AUC-ROC:   {results['test_roc_auc'].mean():.3f} +/- {results['test_roc_auc'].std():.3f}")

# Check for overfitting
print("\nOverfitting check:")
print(f"Train accuracy: {results['train_accuracy'].mean():.3f}")
print(f"Test accuracy:  {results['test_accuracy'].mean():.3f}")
gap = results['train_accuracy'].mean() - results['test_accuracy'].mean()
if gap > 0.05:
    print(f"Gap: {gap:.3f} — possible overfitting (try regularization or more data)")
else:
    print(f"Gap: {gap:.3f} — looks healthy")
