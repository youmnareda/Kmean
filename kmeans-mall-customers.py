import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load the dataset
df = pd.read_csv('Mall_Customers.csv')

# Feature Selection value for Standardization
X = df[['Annual Income (k$)', 'Spending Score (1-100)']].values

# Feature Standardization
# mean=0 and variance=1
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 4:find k Determine Optimal Number of Clusters (Elbow Method)
def elbow_method(data):
    # Initialize a list to store WCSS (within clusters sum of squares) 
    wcss = []
    
    # Try clustering with 1 to 10 clusters
    for i in range(1, 11):
        # Use K-means++ initialization for better initial centroid placement
        kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
        kmeans.fit(data)
        # Store the inertia (WCSS) for each number of clusters
        wcss.append(kmeans.inertia_)
    
    # Visualize the Elbow Curve
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, 11), wcss, marker='o')
    plt.title('Elbow Method')
    plt.xlabel('Number of Clusters')
    plt.ylabel('WCSS (Within-Cluster Sum of Squares)')
    plt.show()

elbow_method(X_scaled)

# Perform K-means Clustering
# initial centroid placement
kmeans = KMeans(n_clusters=5, init='k-means++', random_state=42)
# Predict labels to each data point
df['Cluster'] = kmeans.fit_predict(X_scaled)

# Step 6: Visualize the Clusters
plt.figure(figsize=(10, 6))
# Define a colors different clusters
colors = ['red', 'blue', 'green', 'cyan', 'magenta']

# Plot each cluster with a different color
for i in range(5):
    # Select data points for the current cluster
    cluster_data = df[df['Cluster'] == i]
    plt.scatter(
        cluster_data['Annual Income (k$)'], 
        cluster_data['Spending Score (1-100)'], 
        s=50,  # Point size
        c=colors[i],  # Color for this cluster
        label=f'Cluster {i+1}'  # Label for legend
    )

# Add plot details
plt.title('Customer Clusters')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.legend()
plt.show()

# Step 7: Analyze Cluster Centroids
# Convert centroids to original scale
print("Cluster Centroids:")
centroids = scaler.inverse_transform(kmeans.cluster_centers_)
for i, centroid in enumerate(centroids):
    print(f"Cluster {i+1}: Income = {centroid[0]:.2f}, Spending Score = {centroid[1]:.2f}")

# Step 8: Detailed Cluster Characteristics
# Provide additional insights about each cluster
print("\nCluster Characteristics:")
for i in range(5):
    # Select data for the current cluster
    cluster_data = df[df['Cluster'] == i]
    
    print(f"\nCluster {i+1}:")
    print(f"Number of customers: {len(cluster_data)}")
    print(f"Average Age: {cluster_data['Age'].mean():.2f}")
    
    # Gender distribution within the cluster
    print(f"Gender Distribution:")
    print(cluster_data['Genre'].value_counts(normalize=True))