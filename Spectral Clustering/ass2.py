# Author: Daud Khan Sherwani
# Date: 05/03/2025
# Description: Implementation of Spectral Clustering for community detection in graphs
# using NetworkX and Scikit-Learn. The program constructs a graph, computes the Laplacian,
# performs eigen decomposition, applies K-Means clustering, and compares results with Scikit-Learn.

import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans
from sklearn.cluster import SpectralClustering
from sklearn.metrics import silhouette_score, normalized_mutual_info_score
from networkx.algorithms.community import girvan_newman

# Step 1: Generate a synthetic graph (Erdős-Rényi model)
n_nodes = 50
edge_prob = 0.1
G = nx.erdos_renyi_graph(n_nodes, edge_prob, seed=42)

# Visualizing the generated graph
plt.figure(figsize=(8, 6))
pos = nx.spring_layout(G, seed=42)
nx.draw(G, pos, with_labels=True, node_color='lightblue', edge_color='gray')
plt.title("Generated Erdős-Rényi Graph")
plt.show()

# Step 2: Compute Adjacency Matrix (A) and Degree Matrix (D)
A = nx.adjacency_matrix(G).toarray()
D = np.diag(A.sum(axis=1))

# Step 3: Compute the Graph Laplacian (L = D - A) and Normalized Laplacian
L = D - A
L_norm = np.linalg.inv(D) @ L

# Step 4: Compute eigenvalues and eigenvectors (excluding the first trivial eigenvector)
num_clusters = 3
eigvals, eigvecs = eigsh(L_norm, k=num_clusters + 1, which="SM")
eigvecs = eigvecs[:, 1:]  # Exclude the first trivial eigenvector

# Step 5: Apply K-Means clustering on the eigenvectors
kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
labels = kmeans.fit_predict(eigvecs)

# Step 6: Visualize the clustered graph
plt.figure(figsize=(8, 6))
for i in range(num_clusters):
    nx.draw_networkx_nodes(G, pos, nodelist=[node for node, label in zip(G.nodes(), labels) if label == i],
                           node_color=f"C{i}", label=f"Cluster {i+1}", node_size=100)
nx.draw_networkx_edges(G, pos, alpha=0.5)
nx.draw_networkx_labels(G, pos, font_size=8)
plt.legend()
plt.title("Spectral Clustering of Graph using K-Means")
plt.show()

# Step 7: Compare with Scikit-Learn Spectral Clustering
sc_clustering = SpectralClustering(n_clusters=num_clusters, affinity='nearest_neighbors', random_state=42)
sklearn_labels = sc_clustering.fit_predict(A)

# Step 8: Compute Evaluation Metrics
silhouette = silhouette_score(eigvecs, labels)
nmi = normalized_mutual_info_score(labels, sklearn_labels)
print(f"Silhouette Score: {silhouette:.4f}")
print(f"Normalized Mutual Information (NMI) Score: {nmi:.4f}")

# Step 9: Girvan-Newman Algorithm for Community Detection
comp = girvan_newman(G)
top_level_communities = next(comp)
gn_labels = {node: i for i, community in enumerate(top_level_communities) for node in community}

# Step 10: Visualize Girvan-Newman Clustering
plt.figure(figsize=(8, 6))
for i in range(len(top_level_communities)):
    nx.draw_networkx_nodes(G, pos, nodelist=top_level_communities[i],
                           node_color=f"C{i}", label=f"Community {i+1}", node_size=100)
nx.draw_networkx_edges(G, pos, alpha=0.5)
nx.draw_networkx_labels(G, pos, font_size=8)
plt.legend()
plt.title("Girvan-Newman Community Detection")
plt.show()

# Step 11: Apply Spectral Clustering on a Real-World Dataset (Zachary's Karate Club Graph)
karate_graph = nx.karate_club_graph()
karate_A = nx.adjacency_matrix(karate_graph).toarray()
karate_D = np.diag(karate_A.sum(axis=1))
karate_L = karate_D - karate_A
karate_L_norm = np.linalg.inv(karate_D) @ karate_L

eigvals, eigvecs = eigsh(karate_L_norm, k=3, which="SM")
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
karate_labels = kmeans.fit_predict(eigvecs)

# Visualizing Karate Club Clustering
plt.figure(figsize=(8, 6))
pos = nx.spring_layout(karate_graph, seed=42)
for i in range(3):
    nx.draw_networkx_nodes(karate_graph, pos, nodelist=[node for node, label in zip(karate_graph.nodes(), karate_labels) if label == i],
                           node_color=f"C{i}", label=f"Cluster {i+1}", node_size=200)
nx.draw_networkx_edges(karate_graph, pos, alpha=0.5)
nx.draw_networkx_labels(karate_graph, pos, font_size=8)
plt.legend()
plt.title("Spectral Clustering on Zachary's Karate Club Graph")
plt.show()


print("Spectral Clustering successfully completed and visualized.")
