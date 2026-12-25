
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from pathlib import Path
from sklearn.metrics import silhouette_score
from sklearn.cluster import AgglomerativeClustering

# ==========================================
# MEMUAT DATA DAN MODEL
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "dataset" / "hasil_clustering.csv"
SCALER_PATH = BASE_DIR / "scaler.pkl"

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def load_scaler():
    return joblib.load(SCALER_PATH)

df = load_data()
scaler = load_scaler()

# ==========================================
# JUDUL HALAMAN
# ==========================================

st.title("📈 Evaluasi Model K-Means")

st.write(
    "Evaluasi dilakukan untuk mengetahui kualitas "
    "hasil pengelompokan pelanggan kartu kredit "
    "menggunakan metode Silhouette Score."
)

st.divider()

# ==========================================
# PERHITUNGAN SILHOUETTE SCORE
# ==========================================

X = df.drop(columns=["CLUSTER"])
X_scaled = scaler.transform(X)

score = silhouette_score(
    X_scaled,
    df["CLUSTER"]
)

jumlah_cluster = df["CLUSTER"].nunique()

# ==========================================
# PERBANDINGAN DUA ALGORITMA
# ==========================================

@st.cache_data
def evaluasi_agglomerative(data):
    model = AgglomerativeClustering(n_clusters=3)
    labels = model.fit_predict(data)
    return silhouette_score(data, labels)

agg_score = evaluasi_agglomerative(X_scaled)

# ==========================================
# HASIL EVALUASI
# ==========================================

st.subheader("Hasil Evaluasi")

col1, col2 = st.columns(2)

col1.metric(
    "Jumlah Cluster",
    jumlah_cluster
)

col2.metric(
    "Silhouette Score",
    f"{score:.4f}"
)

st.divider()

# ==========================================
# INTERPRETASI HASIL
# ==========================================

st.subheader("Interpretasi Hasil")

st.write(
    f"Model K-Means menghasilkan Silhouette Score "
    f"sebesar {score:.4f}. Nilai ini menunjukkan "
    "bahwa pemisahan antarcluster pada data pelanggan "
    "masih belum terlalu kuat."
)

st.info(
    "Jumlah cluster dipilih berdasarkan pengujian "
    "Elbow Method dan Silhouette Score. "
    "Berdasarkan hasil pengujian sebelumnya, "
    "jumlah cluster yang dipilih adalah K = 3."
)

st.divider()

# ==========================================
# PERBANDINGAN MODEL
# ==========================================

st.subheader("Perbandingan Dua Algoritma")

perbandingan = pd.DataFrame({
    "Algoritma": [
        "K-Means",
        "Agglomerative Clustering"
    ],
    "Silhouette Score": [
        score,
        agg_score
    ]
})

st.dataframe(
    perbandingan,
    hide_index=True,
    width="stretch"
)

if score > agg_score:
    st.success(
        f"K-Means dipilih sebagai model terbaik "
        f"dengan Silhouette Score {score:.4f}."
    )
else:
    st.success(
        f"Agglomerative Clustering dipilih sebagai "
        f"model terbaik dengan Silhouette Score {agg_score:.4f}."
    )

st.divider()

# ==========================================
# DISTRIBUSI ANGGOTA CLUSTER
# ==========================================

st.subheader("Distribusi Anggota Cluster")

distribusi = (
    df["CLUSTER"]
    .value_counts()
    .sort_index()
)

persentase = (
    df["CLUSTER"]
    .value_counts(normalize=True)
    .sort_index() * 100
)

warna_cluster = {
    0: "#176B9B",
    1: "#F59E0B",
    2: "#16A085"
}

warna = [
    warna_cluster.get(int(i), "#64748B")
    for i in distribusi.index
]

# Grafik batang
fig, ax = plt.subplots(figsize=(10, 5))

bars = ax.bar(
    distribusi.index.astype(str),
    distribusi.values,
    color=warna,
    width=0.5
)

ax.bar_label(
    bars,
    fmt="%.0f",
    padding=5,
    fontsize=11
)

ax.set_xlabel("Cluster")
ax.set_ylabel("Jumlah Pelanggan")
ax.set_title(
    "Distribusi Pelanggan Setiap Cluster",
    pad=15
)

ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

fig.tight_layout()

st.pyplot(fig, width="stretch")
plt.close(fig)

st.divider()

# ==========================================
# TABEL DISTRIBUSI
# ==========================================

st.subheader("Rincian Jumlah Pelanggan")

tabel_distribusi = pd.DataFrame({
    "Jumlah Pelanggan": distribusi,
    "Persentase (%)": persentase.round(2)
})

tabel_distribusi.index = [
    f"Cluster {i}"
    for i in tabel_distribusi.index
]

st.dataframe(
    tabel_distribusi,
    width="stretch"
)
