
import pandas as pd

# Membaca dataset
df = pd.read_csv("dataset/CC GENERAL.csv")

# Menampilkan informasi dataset
print("UKURAN DATASET")
print(df.shape)

print("\nDAFTAR KOLOM")
print(df.columns.tolist())

print("\n5 DATA PERTAMA")
print(df.head())

print("\nINFORMASI DATASET")
df.info()

print("\nJUMLAH DATA KOSONG")
print(df.isnull().sum())
