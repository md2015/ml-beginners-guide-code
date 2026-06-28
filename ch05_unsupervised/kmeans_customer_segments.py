"""
Chapter 5 - Unsupervised Learning: K-Means Clustering
Book: Machine Learning: The Complete Beginner's Guide
Author: Md Shafiqul Baten Sumon

We group customers into segments without any labels.
The model discovers the groups on its own.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Generate sample customer data
np.random.seed(42)
n = 500

df = pd.DataFrame({
    'age': np.random.randint(18, 70, n),
    'annual_spend': np.random.randint(500, 10000, n),
    'purchase_frequency': np.random.randint(1, 50, n),
    'avg_order_value': np.random.randint(20, 500, n),
})

features = df[['age', 'annual_spend', 'purchase_frequency', 'avg_order_value']]

# Normalize — K-Means is sensitive to scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(features)

# Find the best number of clusters using the elbow method
inertias = []
K_range = range(1, 11)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)

# Plot the elbow curve
plt.figure(figsize=(8, 5))
plt.plot(K_range, inertias, 'bo-')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method — Find the Right k')
plt.savefig('elbow_curve.png')
print("Saved elbow_curve.png — look for the bend in the curve")

# Fit with k=4 clusters
km = KMeans(n_clusters=4, random_state=42, n_init=10)
df['segment'] = km.fit_predict(X_scaled)

# Understand each segment
print("\nSegment Profiles:")
print(df.groupby('segment').mean().round(1))

# Label each segment based on the profile
segment_names = {
    0: "Casual Browsers",
    1: "Premium Loyalists",
    2: "Budget Regulars",
    3: "Dormant Accounts"
}
df['segment_name'] = df['segment'].map(segment_names)
print("\nCustomers per segment:")
print(df['segment_name'].value_counts())
