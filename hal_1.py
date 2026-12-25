
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# MEMUAT DATASET
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "CC GENERAL.csv"

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

df = load_data()

# ==========================================
# JUDUL HALAMAN
# ==========================================

st.title("📊 Exploratory Data Analysis")

st.write(
    "Halaman ini menampilkan eksplorasi data pelanggan "
    "kartu kredit sebelum dilakukan proses clustering."
)

st.divider()

# ==========================================
# INFORMASI DATASET
# ==========================================

st.subheader("Informasi Dataset")

col1, col2, col3 = st.columns(3)

col1.metric("Total Data", f"{df.shape[0]:,}")
col2.metric("Jumlah Atribut", df.shape[1])
col3.metric("Data Kosong", f"{df.isnull().sum().sum():,}")

st.divider()

# ==========================================
# PREVIEW DATASET
# ==========================================

st.subheader("Preview Dataset")

st.dataframe(
    df.head(10),
    width="stretch"
)

st.divider()

# ==========================================
# STATISTIK DESKRIPTIF
# ==========================================

st.subheader("Statistik Deskriptif")

st.dataframe(
    df.describe().round(2),
    width="stretch"
)

st.divider()

# ==========================================
# DISTRIBUSI BALANCE
# ==========================================

st.subheader("Distribusi Atribut Pelanggan")

col1, col2 = st.columns(2)

with col1:
    st.write("Distribusi Balance")

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.hist(
        df["BALANCE"].dropna(),
        bins=30,
        edgecolor="black"
    )

    ax.set_xlabel("Balance")
    ax.set_ylabel("Frekuensi")
    ax.set_title("Distribusi Balance")

    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)

# ==========================================
# DISTRIBUSI PURCHASES
# ==========================================

with col2:
    st.write("Distribusi Purchases")

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.hist(
        df["PURCHASES"].dropna(),
        bins=30,
        edgecolor="black"
    )

    ax.set_xlabel("Purchases")
    ax.set_ylabel("Frekuensi")
    ax.set_title("Distribusi Purchases")

    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)

st.divider()

# ==========================================
# HUBUNGAN BALANCE DAN PURCHASES
# ==========================================

st.subheader("Hubungan Balance dan Purchases")

sampel = df.sample(
    n=min(3000, len(df)),
    random_state=42
)

fig, ax = plt.subplots(figsize=(8, 5))

ax.scatter(
    sampel["BALANCE"],
    sampel["PURCHASES"],
    alpha=0.4
)

ax.set_xlabel("Balance")
ax.set_ylabel("Purchases")
ax.set_title("Hubungan Balance dan Purchases")

fig.tight_layout()
st.pyplot(fig, width="stretch")
plt.close(fig)

st.divider()

# ==========================================
# KORELASI ANTARATRIBUT
# ==========================================

st.subheader("Korelasi Antaratribut")

data_korelasi = df.drop(
    columns=["CUST_ID"],
    errors="ignore"
)

korelasi = data_korelasi.corr(numeric_only=True)

fig, ax = plt.subplots(figsize=(12, 8))

gambar = ax.imshow(
    korelasi,
    cmap="coolwarm",
    aspect="auto",
    vmin=-1,
    vmax=1
)

ax.set_xticks(range(len(korelasi.columns)))
ax.set_yticks(range(len(korelasi.columns)))

ax.set_xticklabels(
    korelasi.columns,
    rotation=90,
    fontsize=8
)

ax.set_yticklabels(
    korelasi.columns,
    fontsize=8
)

ax.set_title("Correlation Heatmap")

fig.colorbar(gambar, ax=ax)

fig.tight_layout()
st.pyplot(fig, width="stretch")
plt.close(fig)

st.divider()

# ==========================================
# PEMERIKSAAN DATA KOSONG
# ==========================================

st.subheader("Pemeriksaan Data Kosong")

data_kosong = df.isnull().sum()

tabel_kosong = pd.DataFrame({
    "Atribut": data_kosong.index,
    "Jumlah Data Kosong": data_kosong.values
})

tabel_kosong = tabel_kosong[
    tabel_kosong["Jumlah Data Kosong"] > 0
]

if tabel_kosong.empty:
    st.success("Tidak terdapat data kosong.")
else:
    st.dataframe(
        tabel_kosong,
        width="stretch",
        hide_index=True
    )
