
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score

# Membaca data hasil preprocessing
df = pd.read_csv("dataset/data_bersih.csv")

# Standardisasi data
scaler = StandardScaler()
data_scaled = scaler.fit_transform(df)

# Menampung nilai evaluasi K-Means
inertia = []
silhouette = []

# Menguji jumlah cluster 2 sampai 6
for k in range(2, 7):
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(data_scaled)

    inertia.append(model.inertia_)
    silhouette.append(silhouette_score(data_scaled, labels))

    print(f"K-Means Cluster {k}: Silhouette Score = {silhouette[-1]:.4f}")

# Grafik Elbow Method
plt.figure(figsize=(8, 5))
plt.plot(range(2, 7), inertia, marker="o")
plt.title("Elbow Method")
plt.xlabel("Jumlah Cluster")
plt.ylabel("Inertia")
plt.grid()
plt.savefig("elbow_method.png")
plt.show()

# Grafik Silhouette Score K-Means
plt.figure(figsize=(8, 5))
plt.plot(range(2, 7), silhouette, marker="o")
plt.title("Silhouette Score K-Means")
plt.xlabel("Jumlah Cluster")
plt.ylabel("Silhouette Score")
plt.grid()
plt.savefig("silhouette_score.png")
plt.show()

# Perbandingan dua algoritma dengan 3 cluster
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
kmeans_labels = kmeans.fit_predict(data_scaled)
kmeans_score = silhouette_score(data_scaled, kmeans_labels)

agglomerative = AgglomerativeClustering(n_clusters=3)
agg_labels = agglomerative.fit_predict(data_scaled)
agg_score = silhouette_score(data_scaled, agg_labels)

# Menampilkan hasil perbandingan
print("\n=== PERBANDINGAN MODEL ===")
print(f"K-Means Silhouette Score: {kmeans_score:.4f}")
print(f"Agglomerative Clustering Silhouette Score: {agg_score:.4f}")

if kmeans_score > agg_score:
    print("Model terbaik: K-Means")
else:
    print("Model terbaik: Agglomerative Clustering")

print("\nEVALUASI CLUSTERING SELESAI")
