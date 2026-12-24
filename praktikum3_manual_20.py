# ============================================================
# Pembanding perhitungan manual - K-Means dan K-NN (20 data)
# ============================================================
import math
import pandas as pd
from collections import Counter


def euclidean(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(len(a))))


def cluster(x, centroid):
    klaster = []
    for i in x:
        jarak = [euclidean(i, c) for c in centroid]
        klaster.append(jarak.index(min(jarak)))
    return klaster


def update_centroid(x, clusters, k):
    new_centroid = []
    for i in range(k):
        anggota = [x[j] for j in range(len(x)) if clusters[j] == i]
        new_centroid.append([sum(col) / len(col) for col in zip(*anggota)])
    return new_centroid


# ---------- Data ----------
kolom_fitur = ["Pengeluaran (Juta)", "Transaksi Bulanan",
               "Rata-rata Barang", "Lama Pelanggan Tahun"]
df = pd.read_excel("dt_pelanggan.xlsx").dropna(subset=kolom_fitur).copy()
x = df[kolom_fitur].astype(float).values.tolist()
ids = df["ID"].tolist()

# Centroid awal: data pertama dan terakhir
centroid = [x[0], x[-1]]
print(f"Jumlah data: {len(x)}")
print("Centroid awal:")
print("  C1 =", centroid[0])
print("  C2 =", centroid[1])

# ============================================================
# BAGIAN A. K-MEANS (tabel jarak tiap iterasi)
# ============================================================
for iterasi in range(1, 11):
    print(f"\n{'=' * 60}\nITERASI {iterasi}")
    print(f"{'ID':<6}{'Jarak ke C1':<14}{'Jarak ke C2':<14}{'Klaster'}")
    klaster = []
    for idp, xi in zip(ids, x):
        j1, j2 = euclidean(xi, centroid[0]), euclidean(xi, centroid[1])
        c = 0 if j1 <= j2 else 1
        klaster.append(c)
        print(f"{idp:<6}{j1:<14.4f}{j2:<14.4f}C{c + 1}")
    baru = update_centroid(x, klaster, 2)
    print("Centroid baru:")
    for i, c in enumerate(baru):
        print(f"  C{i + 1} = {[round(v, 4) for v in c]}")
    if baru == centroid:
        print("Centroid tidak berubah -> konvergen.")
        break
    centroid = baru

klaster = cluster(x, centroid)
print("\nAnggota akhir:",
      {f"C{c + 1}": [i for i, k_ in zip(ids, klaster) if k_ == c] for c in (0, 1)})

# ============================================================
# BAGIAN B. K-NN dan jarak ke centroid untuk data baru
# Label data = klaster hasil K-Means di atas
# ============================================================
K_NN = 3
data_baru = {
    "A": [2.0, 3, 2, 2],
    "B": [5.5, 6, 5, 5],
}

for nama, xb in data_baru.items():
    print(f"\n{'=' * 60}\nDATA BARU {nama}: {xb}")

    # --- jarak ke centroid ---
    print("Jarak ke centroid:")
    for i, c in enumerate(centroid):
        print(f"  Jarak ke C{i + 1} = {euclidean(xb, c):.4f}")
    hasil_centroid = cluster([xb], centroid)[0]
    print(f"  Hasil (centroid terdekat): C{hasil_centroid + 1}")

    # --- K-NN ---
    jarak = sorted(((euclidean(xb, xi), idp, c) for xi, idp, c in zip(x, ids, klaster)),
                   key=lambda t: t[0])
    print(f"\nJarak ke seluruh data (urut dari terdekat), k = {K_NN}:")
    print(f"{'Peringkat':<11}{'ID':<6}{'Jarak':<10}{'Label'}")
    for r, (j, idp, c) in enumerate(jarak, start=1):
        tanda = "  <- tetangga" if r <= K_NN else ""
        print(f"{r:<11}{idp:<6}{j:<10.4f}C{c + 1}{tanda}")
    suara = Counter(c for _, _, c in jarak[:K_NN])
    print("Voting:", {f"C{c + 1}": n for c, n in sorted(suara.items())})
    hasil_knn = max(suara, key=suara.get)
    print(f"  Hasil K-NN: C{hasil_knn + 1}")
    print("  Hasil centroid dan K-NN", "SAMA" if hasil_knn == hasil_centroid else "BERBEDA")