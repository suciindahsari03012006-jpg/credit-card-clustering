
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Membaca dataset
df = pd.read_csv("dataset/CC GENERAL.csv")

# Menghapus data duplikat berdasarkan seluruh kolom
df = df.drop_duplicates()

# Menghapus kolom identitas pelanggan
df = df.drop(columns=["CUST_ID"])

# Mengisi nilai kosong dengan median
df = df.fillna(df.median(numeric_only=True))

# Memeriksa nilai kosong
print("JUMLAH DATA KOSONG SETELAH PEMBERSIHAN")
print(df.isnull().sum().sum())

# Standardisasi data
scaler = StandardScaler()
data_scaled = scaler.fit_transform(df)

# Menyimpan data hasil preprocessing
df.to_csv("dataset/data_bersih.csv", index=False)

print("\nUKURAN DATA SETELAH PREPROCESSING")
print(df.shape)

print("\nUKURAN DATA SETELAH STANDARDISASI")
print(data_scaled.shape)

print("\nPREPROCESSING BERHASIL")
