
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# MEMUAT DATA
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "hasil_clustering.csv"

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

df = load_data()

# ==========================================
# JUDUL DASHBOARD
# ==========================================

st.title("💳 Dashboard Analisis Pelanggan")

st.write(
    "Selamat datang di aplikasi analisis dan segmentasi "
    "pelanggan kartu kredit menggunakan algoritma "
    "K-Means Clustering."
)

st.divider()

# ==========================================
# INFORMASI UTAMA
# ==========================================

st.subheader("Ringkasan Data Pelanggan")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Pelanggan",
    f"{len(df):,}"
)

col2.metric(
    "Jumlah Cluster",
    df["CLUSTER"].nunique()
)

col3.metric(
    "Jumlah Atribut",
    len(df.columns) - 1
)

st.divider()

# ==========================================
# DISTRIBUSI PELANGGAN
# ==========================================

st.subheader("Distribusi Pelanggan")

distribusi = (
    df["CLUSTER"]
    .value_counts()
    .sort_index()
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

col1, col2 = st.columns(2)

# Grafik batang
with col1:
    st.write("Jumlah Pelanggan Setiap Cluster")

    fig, ax = plt.subplots(figsize=(6, 4))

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

    ax.set_ylabel("Jumlah Pelanggan")
    ax.set_title("Distribusi Cluster")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    fig.tight_layout()

    st.pyplot(fig, width="stretch")
    plt.close(fig)

# Grafik lingkaran
with col2:
    st.write("Persentase Pelanggan Setiap Cluster")

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.pie(
        distribusi.values,
        labels=[
            f"Cluster {i}"
            for i in distribusi.index
        ],
        autopct="%1.1f%%",
        startangle=90,
        colors=warna
    )

    ax.axis("equal")
    fig.tight_layout()

    st.pyplot(fig, width="stretch")
    plt.close(fig)

st.divider()

# ==========================================
# PREVIEW DATA CLUSTERING
# ==========================================

st.subheader("Preview Data Hasil Clustering")

st.caption(
    "Berikut 10 data pelanggan pertama yang telah "
    "dikelompokkan menggunakan K-Means."
)

st.dataframe(
    df.head(10),
    width="stretch",
    hide_index=True
)
