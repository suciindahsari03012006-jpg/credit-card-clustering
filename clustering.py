import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Membaca data hasil preprocessing
df = pd.read_csv("dataset/data_bersih.csv")

# Standardisasi data
scaler = StandardScaler()
data_scaled = scaler.fit_transform(df)

# Menampung nilai evaluasi
inertia = []
silhouette = []

# Menguji jumlah cluster 2 sampai 6
for k in range(2, 7):
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(data_scaled)

    inertia.append(model.inertia_)
    silhouette.append(silhouette_score(data_scaled, labels))

    print(f"Cluster {k}: Silhouette Score = {silhouette[-1]:.4f}")

# Grafik Elbow Method
plt.figure(figsize=(8, 5))
plt.plot(range(2, 7), inertia, marker="o")
plt.title("Elbow Method")
plt.xlabel("Jumlah Cluster")
plt.ylabel("Inertia")
plt.grid()
plt.savefig("elbow_method.png")
plt.show()

# Grafik Silhouette Score
plt.figure(figsize=(8, 5))
plt.plot(range(2, 7), silhouette, marker="o")
plt.title("Silhouette Score")
plt.xlabel("Jumlah Cluster")
plt.ylabel("Silhouette Score")
plt.grid()
plt.savefig("silhouette_score.png")
plt.show()

print("\nEVALUASI CLUSTERING SELESAI")
