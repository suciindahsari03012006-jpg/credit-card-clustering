
import streamlit as st

st.set_page_config(
    page_title="Sistem Clustering Kartu Kredit",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.markdown("""
<style>

/* Memperbesar tulisan menu sidebar */
[data-testid="stSidebar"] [data-testid="stPageLink"] p {
    font-size: 18px !important;
    font-weight: 500 !important;
}

/* Memperbesar ikon menu */
[data-testid="stSidebar"] [data-testid="stPageLink"] span {
    font-size: 20px !important;
}

/* Memberi ruang antar-menu */
[data-testid="stSidebar"] [data-testid="stPageLink"] {
    padding-top: 5px;
    padding-bottom: 5px;
}


/* Warna latar sidebar */
[data-testid="stSidebar"] > div:first-child {
    background-color: #EAF3FC;
}

/* Warna judul aplikasi */
[data-testid="stSidebar"] h2 {
    color: #173B57;
}

/* Warna deskripsi */
[data-testid="stSidebar"] p {
    color: #40566B;
}

/* Garis pemisah */
[data-testid="stSidebar"] hr {
    border-color: #B8D0E5;
}

/* Efek menu saat diarahkan */
[data-testid="stSidebar"] a:hover {
    background-color: #D4E6F7;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)


# DEFINISI HALAMAN
halaman_utama = st.Page(
    "halaman_utama.py",
    title="Dashboard",
    icon="💳"
)

hal_1 = st.Page(
    "hal_1.py",
    title="Exploratory Data Analysis",
    icon="📊"
)

hal_2 = st.Page(
    "hal_2.py",
    title="Hasil Clustering",
    icon="👥"
)

hal_3 = st.Page(
    "hal_3.py",
    title="Evaluasi Model",
    icon="📈"
)

# NAVIGASI TERSEMBUNYI
pg = st.navigation(
    [halaman_utama, hal_1, hal_2, hal_3],
    position="hidden"
)


# MENU FITUR
st.sidebar.page_link(halaman_utama, label="Dashboard", icon="💳")
st.sidebar.page_link(hal_1, label="Exploratory Data Analysis", icon="📊")
st.sidebar.page_link(hal_2, label="Hasil Clustering", icon="👥")
st.sidebar.page_link(hal_3, label="Evaluasi Model", icon="📈")

st.sidebar.divider()
st.sidebar.caption("Proyek Data Mining")

# MENJALANKAN HALAMAN
pg.run()
