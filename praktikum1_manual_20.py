# ============================================================
# Pembanding perhitungan manual - Decision Tree (20 data)
# Semua 20 data dipakai untuk membangun pohon (tanpa pembagian latih/uji)
# ============================================================
import math
from collections import Counter
import pandas as pd


def entropy(data):
    n = len(data)
    ent = 0.0
    for c in Counter(data).values():
        p = c / n
        ent -= p * math.log2(p)
    return ent


def gain(data_input, data_output, fitur):
    base_ent = entropy(data_output)
    base_n = len(data_output)
    subsets = {}
    for x, label in zip(data_input, data_output):
        subsets.setdefault(x[fitur], []).append(label)
    subset_ent = 0.0
    for labels in subsets.values():
        subset_ent += (len(labels) / base_n) * entropy(labels)
    return base_ent - subset_ent


def buat_tree(data_input, data_output, feature_indices):
    if len(set(data_output)) == 1:
        return data_output[0]
    if not feature_indices:
        return Counter(data_output).most_common(1)[0][0]
    gains = [(gain(data_input, data_output, idx), idx) for idx in feature_indices]
    gains.sort(reverse=True)
    best_gain, best_fitur = gains[0]
    if best_gain == 0:
        return Counter(data_output).most_common(1)[0][0]
    tree = {best_fitur: {}}
    for val in set(x[best_fitur] for x in data_input):
        sub_input = [x for x, l in zip(data_input, data_output) if x[best_fitur] == val]
        sub_output = [l for x, l in zip(data_input, data_output) if x[best_fitur] == val]
        sisa = [i for i in feature_indices if i != best_fitur]
        tree[best_fitur][val] = buat_tree(sub_input, sub_output, sisa)
    return tree


def cetak_tree(tree, nama_fitur, kamus_balik, indent=0):
    if not isinstance(tree, dict):
        print("  " * indent + f"-> {kamus_balik['Disetujui'][tree]}")
        return
    idx = next(iter(tree))
    for nilai, cabang in sorted(tree[idx].items()):
        print("  " * indent + f"[{nama_fitur[idx]} = {kamus_balik[nama_fitur[idx]][nilai]}]")
        cetak_tree(cabang, nama_fitur, kamus_balik, indent + 1)


# ---------- Data ----------
fitur = ["Pekerjaan", "Pendapatan", "Riwayat", "Jaminan", "Pendidikan"]
target = "Disetujui"

kamus = {
    "Pekerjaan": {"Tetap": 1, "Kontrak": 2, "Wiraswasta": 3},
    "Pendapatan": {"Rendah": 1, "Sedang": 2, "Tinggi": 3},
    "Riwayat": {"Baik": 1, "Buruk": 2},
    "Jaminan": {"Ada": 1, "Tidak": 2},
    "Pendidikan": {"SMA": 1, "D3": 2, "S1": 3, "S2": 4},
    "Disetujui": {"Tidak": 0, "Ya": 1}
}
kamus_balik = {k: {v: n for n, v in d.items()} for k, d in kamus.items()}

df = pd.read_excel("dataset_manual_20.xlsx")
for kolom, kam in kamus.items():
    df[kolom] = df[kolom].map(kam)

x = [[int(v) for v in row] for row in df[fitur].values.tolist()]
y = [int(v) for v in df[target].tolist()]

# ---------- Langkah 1: Entropy awal ----------
jumlah = Counter(y)
print(f"Jumlah data : {len(y)}")
print(f"Ya = {jumlah[1]}, Tidak = {jumlah[0]}")
print(f"Entropy awal (S) = {entropy(y):.4f}")

# ---------- Langkah 2: Gain tiap fitur pada akar ----------
print("\nGain tiap fitur (akar):")
hasil = []
for i, nama in enumerate(fitur):
    g = gain(x, y, i)
    hasil.append((g, nama))
    print(f"  Gain({nama}) = {g:.4f}")
print(f"\nFitur akar = {max(hasil)[1]}")

# ---------- Langkah 3: Pohon akhir ----------
tree = buat_tree(x, y, list(range(len(fitur))))
print("\nStruktur pohon:")
cetak_tree(tree, fitur, kamus_balik)