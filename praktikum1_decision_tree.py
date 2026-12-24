
# 1. LIBRARY

import math
import random
from collections import Counter
import pandas as pd



# 2. FUNGSI DAN PROSEDUR


# Entropy
def entropy(data):
    n = len(data)
    nGrup = Counter(data)
    ent = 0.0
    for c in nGrup.values():
        p = c / n
        ent -= p * math.log2(p)
    return ent


# Gain
def gain(data_input, data_output, fitur):
    base_ent = entropy(data_output)
    base_n = len(data_output)

    # kelompokkan berdasarkan nilai atribut
    subsets = {}
    for x, label in zip(data_input, data_output):
        key = x[fitur]
        subsets.setdefault(key, []).append(label)

    subset_ent = 0.0
    for labels in subsets.values():
        subset_ent += (len(labels) / base_n) * entropy(labels)

    return base_ent - subset_ent


# Tree
def buat_tree(data_input, data_output, feature_indices):
    # semua output (label) sama -> leaf
    if len(set(data_output)) == 1:
        return data_output[0]

    # fitur kosong -> habis
    if not feature_indices:
        return Counter(data_output).most_common(1)[0][0]

    # pilih fitur terbaik berdasarkan gain
    gains = [(gain(data_input, data_output, idx), idx) for idx in feature_indices]
    gains.sort(reverse=True)
    best_gain, best_fitur = gains[0]

    # jika gain = 0 -> tidak ada peningkatan
    if best_gain == 0:
        return Counter(data_output).most_common(1)[0][0]

    tree = {best_fitur: {}}

    # nilai-nilai unik fitur pada data saat ini
    values = set(x[best_fitur] for x in data_input)
    for val in values:
        # buat subset data untuk nilai fitur = val
        sub_input = [x for x, label in zip(data_input, data_output) if x[best_fitur] == val]
        sub_output = [label for x, label in zip(data_input, data_output) if x[best_fitur] == val]

        # jika subset kosong
        if not sub_input:
            tree[best_fitur][val] = Counter(data_output).most_common(1)[0][0]
        else:
            sisa_fitur = [i for i in feature_indices if i != best_fitur]
            tree[best_fitur][val] = buat_tree(sub_input, sub_output, sisa_fitur)

    return tree


# ---------- TAMBAHAN UNTUK PENGUJIAN ----------

# Prediksi satu data dengan menelusuri pohon
def prediksi_tree(tree, x, default):
    node = tree
    while isinstance(node, dict):
        fitur_idx = next(iter(node))
        nilai = x[fitur_idx]
        # nilai fitur belum pernah muncul di data latih -> pakai kelas mayoritas
        if nilai not in node[fitur_idx]:
            return default
        node = node[fitur_idx][nilai]
    return node


# Bagi data menjadi data latih dan data uji
def bagi_data(x, y, rasio_latih=0.8, seed=42):
    idx = list(range(len(x)))
    random.Random(seed).shuffle(idx)
    batas = int(len(idx) * rasio_latih)
    idx_latih, idx_uji = idx[:batas], idx[batas:]
    x_latih = [x[i] for i in idx_latih]
    y_latih = [y[i] for i in idx_latih]
    x_uji = [x[i] for i in idx_uji]
    y_uji = [y[i] for i in idx_uji]
    return x_latih, y_latih, x_uji, y_uji


# Akurasi
def hitung_akurasi(y_asli, y_prediksi):
    benar = sum(1 for a, p in zip(y_asli, y_prediksi) if a == p)
    return benar / len(y_asli)


# RMSE
def hitung_rmse(y_asli, y_prediksi):
    mse = sum((a - p) ** 2 for a, p in zip(y_asli, y_prediksi)) / len(y_asli)
    return math.sqrt(mse)


# Cetak pohon dengan nama fitur supaya mudah dibaca
def cetak_tree(tree, nama_fitur, kamus_balik, indent=0):
    if not isinstance(tree, dict):
        print("  " * indent + f"-> {tree}")
        return
    fitur_idx = next(iter(tree))
    for nilai, cabang in sorted(tree[fitur_idx].items()):
        teks_nilai = kamus_balik[nama_fitur[fitur_idx]][nilai]
        print("  " * indent + f"[{nama_fitur[fitur_idx]} = {teks_nilai}]")
        cetak_tree(cabang, nama_fitur, kamus_balik, indent + 1)



# 3. INISIALISASI

file_excel = "dataset_pinjaman_120.xlsx"

# Membaca Excel
df = pd.read_excel(file_excel)

fitur = ["Pekerjaan", "Pendapatan", "Riwayat", "Jaminan", "Pendidikan"]
target = "Disetujui"

# Hapus baris kosong dan rapikan spasi
df = df[fitur + [target]].dropna().copy()
for kolom in fitur + [target]:
    df[kolom] = df[kolom].astype(str).str.strip()



# 4. PRAPROSESING

# Encoding setiap fitur kategorikal
kamus = {
    "Pekerjaan": {"Tetap": 1, "Kontrak": 2, "Wiraswasta": 3},
    "Pendapatan": {"Rendah": 1, "Sedang": 2, "Tinggi": 3},
    "Riwayat": {"Baik": 1, "Buruk": 2},
    "Jaminan": {"Ada": 1, "Tidak": 2},
    "Pendidikan": {"SMA": 1, "D3": 2, "S1": 3, "S2": 4},
    "Disetujui": {"Tidak": 0, "Ya": 1}
}

# Mengubah kategori menjadi angka
for kolom, kamus_kolom in kamus.items():
    df[kolom] = df[kolom].map(kamus_kolom)

# Cek: kalau ada NaN berarti ada nilai di Excel yang tidak ada di kamus
if df.isna().any().any():
    print(df[df.isna().any(axis=1)])
    raise ValueError("Ada nilai yang tidak cocok dengan kamus (lihat baris di atas).")

# Mengambil fitur dan target sebagai list integer
x = [[int(v) for v in row] for row in df[fitur].values.tolist()]
y = [int(v) for v in df[target].tolist()]



# 5. MAIN PROGRAM


# Pembagian data latih (80%) dan data uji (20%)
x_latih, y_latih, x_uji, y_uji = bagi_data(x, y, rasio_latih=0.8, seed=42)
print(f"Jumlah data   : {len(x)}")
print(f"Data latih    : {len(x_latih)}")
print(f"Data uji      : {len(x_uji)}")

# Membangun pohon dari data latih
feature_indices = list(range(len(fitur)))
tree = buat_tree(x_latih, y_latih, feature_indices)

print("\nDecision Tree:", tree)

kamus_balik = {k: {v: nama for nama, v in d.items()} for k, d in kamus.items()}
print("\nStruktur pohon:")
cetak_tree(tree, fitur, kamus_balik)

# Pengujian
kelas_mayoritas = Counter(y_latih).most_common(1)[0][0]
y_prediksi = [prediksi_tree(tree, xi, kelas_mayoritas) for xi in x_uji]

print("\nHasil pengujian:")
print(f"{'No':<4}{'Asli':<8}{'Prediksi':<10}{'Status'}")
for i, (a, p) in enumerate(zip(y_uji, y_prediksi), start=1):
    status = "Benar" if a == p else "Salah"
    print(f"{i:<4}{a:<8}{p:<10}{status}")

akurasi = hitung_akurasi(y_uji, y_prediksi)
rmse = hitung_rmse(y_uji, y_prediksi)
print(f"\nAkurasi : {akurasi:.4f} ({akurasi * 100:.2f}%)")
print(f"RMSE    : {rmse:.4f}")