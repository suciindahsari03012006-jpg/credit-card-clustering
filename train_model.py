import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Membaca dataset bersih
df = pd.read_csv("dataset/data_bersih.csv")

# Standardisasi data
scaler = StandardScaler()
data_scaled = scaler.fit_transform(df)

# Membuat model K-Means
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

# Melakukan clustering
labels = kmeans.fit_predict(data_scaled)

# Menambahkan hasil cluster
df["CLUSTER"] = labels

# Menghitung Silhouette Score
score = silhouette_score(data_scaled, labels)

# Menyimpan model dan scaler
joblib.dump(kmeans, "model_clustering.pkl")
joblib.dump(scaler, "scaler.pkl")

# Menyimpan hasil clustering
df.to_csv("dataset/hasil_clustering.csv", index=False)

print("MODEL K-MEANS BERHASIL DIBUAT")
print("Jumlah Cluster:", 3)
print("Silhouette Score:", round(score, 4))

print("\nJUMLAH PELANGGAN SETIAP CLUSTER")
print(df["CLUSTER"].value_counts().sort_index())

print("\nMODEL DAN HASIL CLUSTERING BERHASIL DISIMPAN")
