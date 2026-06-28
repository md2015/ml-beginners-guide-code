"""
Chapter 4 - Generate Sample Loan Data
Book: Machine Learning: The Complete Beginner's Guide
Author: Md Shafiqul Baten Sumon

Run this first to create loan_data.csv so the classifier has data to work with.
"""

import numpy as np
import pandas as pd

np.random.seed(42)
n = 1000

income = np.random.randint(30000, 150000, n)
credit_score = np.random.randint(400, 850, n)
loan_amount = np.random.randint(5000, 50000, n)
emp_years = np.random.randint(0, 30, n)
num_debts = np.random.randint(0, 10, n)

# Simple rule: low income + low credit + high debt = more likely to default
default_prob = (
    0.3 * (1 - income / 150000) +
    0.3 * (1 - credit_score / 850) +
    0.2 * (num_debts / 10) +
    0.2 * (loan_amount / 50000)
)
defaulted = (np.random.rand(n) < default_prob).astype(int)

df = pd.DataFrame({
    'income': income,
    'credit_score': credit_score,
    'loan_amount': loan_amount,
    'emp_years': emp_years,
    'num_debts': num_debts,
    'defaulted': defaulted
})

df.to_csv('loan_data.csv', index=False)
print(f"Saved loan_data.csv with {n} rows")
print(f"Default rate: {defaulted.mean():.1%}")
