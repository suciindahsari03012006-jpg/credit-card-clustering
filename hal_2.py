
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# MEMUAT DATA HASIL CLUSTERING
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "hasil_clustering.csv"

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

df = load_data()

# ==========================================
# JUDUL HALAMAN
# ==========================================

st.title("👥 Hasil Clustering Pelanggan")

st.write(
    "Halaman ini menampilkan hasil pengelompokan "
    "pelanggan kartu kredit menggunakan algoritma K-Means."
)

st.divider()

# ==========================================
# INFORMASI HASIL CLUSTERING
# ==========================================

st.subheader("Informasi Hasil Clustering")

distribusi = (
    df["CLUSTER"]
    .value_counts()
    .sort_index()
)

col1, col2 = st.columns(2)

col1.metric(
    "Total Pelanggan",
    f"{len(df):,}"
)

col2.metric(
    "Jumlah Cluster",
    df["CLUSTER"].nunique()
)

st.divider()

# ==========================================
# DISTRIBUSI PELANGGAN
# ==========================================

st.subheader("Distribusi Pelanggan Setiap Cluster")

warna_cluster = {
    0: "#176B9B",
    1: "#F59E0B",
    2: "#16A085"
}

warna = [
    warna_cluster.get(int(i), "#64748B")
    for i in distribusi.index
]

fig, ax = plt.subplots(figsize=(8, 4))

bars = ax.bar(
    [f"Cluster {i}" for i in distribusi.index],
    distribusi.values,
    color=warna,
    width=0.55
)

ax.bar_label(
    bars,
    fmt="%.0f",
    padding=4
)

ax.set_xlabel("Kelompok Pelanggan")
ax.set_ylabel("Jumlah Pelanggan")
ax.set_title("Jumlah Pelanggan Setiap Cluster")

ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

fig.tight_layout()

st.pyplot(fig, width="stretch")
plt.close(fig)

st.divider()

# ==========================================
# TABEL JUMLAH PELANGGAN
# ==========================================

st.subheader("Rincian Anggota Cluster")

persentase = (
    df["CLUSTER"]
    .value_counts(normalize=True)
    .sort_index() * 100
)

tabel_cluster = pd.DataFrame({
    "Jumlah Pelanggan": distribusi,
    "Persentase (%)": persentase.round(2)
})

tabel_cluster.index = [
    f"Cluster {i}" for i in tabel_cluster.index
]

st.dataframe(
    tabel_cluster,
    width="stretch"
)

st.divider()

# ==========================================
# MENAMPILKAN DATA BERDASARKAN CLUSTER
# ==========================================

st.subheader("Data Pelanggan Berdasarkan Cluster")

pilihan = st.selectbox(
    "Pilih Cluster",
    ["Semua Cluster"] + [
        f"Cluster {i}" for i in sorted(df["CLUSTER"].unique())
    ]
)

if pilihan == "Semua Cluster":
    data_tampil = df
else:
    nomor_cluster = int(pilihan.split(" ")[1])
    data_tampil = df[df["CLUSTER"] == nomor_cluster]

st.write(f"Jumlah data: {len(data_tampil):,} pelanggan")

st.dataframe(
    data_tampil,
    width="stretch",
    hide_index=True
)

# ==========================================
# DOWNLOAD HASIL CLUSTERING
# ==========================================

st.download_button(
    label="📥 Download Hasil Clustering (CSV)",
    data=data_tampil.to_csv(index=False).encode("utf-8"),
    file_name="hasil_clustering.csv",
    mime="text/csv"
)
