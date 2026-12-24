# ============================================================
# 1. LIBRARY
# ============================================================
import math
import random
import pandas as pd
from collections import Counter


# ============================================================
# 2. FUNGSI DAN PROSEDUR
# ============================================================

# ---------- K-MEANS (dari praktikum sebelumnya, tidak diubah) ----------

# inisialisasi centroid
def init_centroid(c1, c2):
    return [c1, c2]


# Jarak
def euclidean(a, b):
    return math.sqrt(
        sum((a[i] - b[i])**2 for i in range(len(a)))
    )


# Clustering
def cluster(x, centroid):
    klaster = []

    for i in x:
        jarak = [euclidean(i, c) for c in centroid]
        klaster.append(jarak.index(min(jarak)))
    return klaster


# Update centroid
def update_centroid(x, clusters, k):
    new_centroid = []

    for i in range(k):
        anggota = [
            x[j] for j in range(len(x))
            if clusters[j] == i
        ]
        centroid = [
            sum(col) / len(col)
            for col in zip(*anggota)
        ]
        new_centroid.append(centroid)
    return new_centroid


# Jalankan K-Means sampai konvergen (isi sama dengan loop di Main Program lama)
def jalankan_kmeans(x, centroid, k, max_iter=10, tampil=True):
    for iterasi in range(max_iter):
        centroid_lama = [c.copy() for c in centroid]
        klaster = cluster(x, centroid)
        centroid = update_centroid(x, klaster, k)

        if tampil:
            print(f"\nIterasi ke-{iterasi + 1}")
            for i, c in enumerate(centroid):
                print(f"Centroid C{i + 1}: {[round(v, 4) for v in c]}")

        if centroid == centroid_lama:
            if tampil:
                print("Centroid konvergen.")
            break
    klaster = cluster(x, centroid)
    return klaster, centroid


# ---------- K-NN (dari nol, tanpa library ML) ----------

def knn_prediksi(x_latih, y_latih, x_baru, k=3):
    # hitung jarak data baru ke semua data latih
    jarak = [(euclidean(x_baru, xl), yl) for xl, yl in zip(x_latih, y_latih)]
    jarak.sort(key=lambda t: t[0])

    # ambil k tetangga terdekat, lalu voting mayoritas
    tetangga = jarak[:k]
    suara = Counter(label for _, label in tetangga)
    tertinggi = max(suara.values())
    kandidat = [lbl for lbl, jml in suara.items() if jml == tertinggi]

    # jika seri, pilih label dari tetangga yang paling dekat
    for _, label in tetangga:
        if label in kandidat:
            return label


# ---------- PENGUJIAN ----------

def bagi_data(x, y, rasio_latih=0.8, seed=42):
    idx = list(range(len(x)))
    random.Random(seed).shuffle(idx)
    batas = int(len(idx) * rasio_latih)
    il, iu = idx[:batas], idx[batas:]
    return ([x[i] for i in il], [y[i] for i in il],
            [x[i] for i in iu], [y[i] for i in iu])


def hitung_akurasi(y_asli, y_prediksi):
    return sum(1 for a, p in zip(y_asli, y_prediksi) if a == p) / len(y_asli)


def hitung_rmse(y_asli, y_prediksi):
    return math.sqrt(sum((a - p) ** 2 for a, p in zip(y_asli, y_prediksi)) / len(y_asli))


def confusion(y_asli, y_prediksi):
    tp = sum(1 for a, p in zip(y_asli, y_prediksi) if a == 1 and p == 1)
    tn = sum(1 for a, p in zip(y_asli, y_prediksi) if a == 0 and p == 0)
    fp = sum(1 for a, p in zip(y_asli, y_prediksi) if a == 0 and p == 1)
    fn = sum(1 for a, p in zip(y_asli, y_prediksi) if a == 1 and p == 0)
    return tp, tn, fp, fn


# Kualitas klaster: SSE dan RMSE jarak data ke centroid-nya
def kualitas_klaster(x, klaster, centroid):
    sse = sum(euclidean(xi, centroid[c]) ** 2 for xi, c in zip(x, klaster))
    rmse = math.sqrt(sse / len(x))
    return sse, rmse


# ============================================================
# 3. INISIALISASI
# ============================================================
df = pd.read_excel("dt_pelanggan_120.xlsx")

kolom_fitur = [
    "Pengeluaran (Juta)",
    "Transaksi Bulanan",
    "Rata-rata Barang",
    "Lama Pelanggan Tahun"
]

df = df.dropna(subset=kolom_fitur).copy()
x = df[kolom_fitur].astype(float).values.tolist()
id_pelanggan = df["ID"].tolist()

k = 2
max_iter = 10

# Menggunakan data pelanggan pertama dan terakhir
c1 = x[0]
c2 = x[-1]
centroid = init_centroid(c1, c2)


# ============================================================
# 4. MAIN PROGRAM
# ============================================================

# ----- Tahap 1: K-Means pada seluruh data (menghasilkan label klaster) -----
print(f"Jumlah data: {len(x)}")
klaster, centroid_akhir = jalankan_kmeans(x, centroid, k, max_iter)

print("\nCentroid akhir:")
for i, c in enumerate(centroid_akhir):
    print(f"C{i + 1}: {[round(v, 4) for v in c]}")

sse, rmse_km = kualitas_klaster(x, klaster, centroid_akhir)
print(f"\nKualitas K-Means: SSE = {sse:.4f}, RMSE jarak ke centroid = {rmse_km:.4f}")
print("Jumlah anggota tiap klaster:", dict(sorted(Counter(klaster).items())))

df["Klaster"] = [f"C{n + 1}" for n in klaster]
df.to_excel("dt_klaster_pelanggan_120.xlsx", index=False)
print("Hasil klaster disimpan ke: dt_klaster_pelanggan_120.xlsx")

# ----- Tahap 2: pembagian data latih dan data uji -----
# Label klaster hasil K-Means dipakai sebagai label data
x_latih, y_latih, x_uji, y_uji = bagi_data(x, klaster, rasio_latih=0.8, seed=42)
print(f"\nData latih: {len(x_latih)}, data uji: {len(x_uji)}")

# Centroid dihitung HANYA dari data latih (data uji diperlakukan sebagai data baru)
centroid_latih = update_centroid(x_latih, y_latih, k)
print("Centroid dari data latih:")
for i, c in enumerate(centroid_latih):
    print(f"C{i + 1}: {[round(v, 4) for v in c]}")

# ----- Tahap 3: K-NN -----
K_NN = 3
y_pred_knn = [knn_prediksi(x_latih, y_latih, xu, K_NN) for xu in x_uji]

# ----- Tahap 4: klasifikasi dengan jarak ke centroid -----
y_pred_cen = cluster(x_uji, centroid_latih)

# ----- Hasil per data uji -----
print(f"\nHasil pengujian per data uji (K-NN dengan k = {K_NN}):")
print(f"{'No':<4}{'Label(K-Means)':<16}{'K-NN':<10}{'Centroid':<10}")
for i, (a, pk, pc) in enumerate(zip(y_uji, y_pred_knn, y_pred_cen), start=1):
    tk = "" if pk == a else " (salah)"
    tc = "" if pc == a else " (salah)"
    print(f"{i:<4}{'C' + str(a + 1):<16}{'C' + str(pk + 1) + tk:<10}{'C' + str(pc + 1) + tc:<10}")

# ----- Perbandingan metrik -----
print("\nPerbandingan metrik (label C1 = 0, C2 = 1; kelas positif = C2):")
print(f"{'Metode':<22}{'Akurasi':<12}{'RMSE':<10}{'TP':<5}{'TN':<5}{'FP':<5}{'FN':<5}")
for nama, yp in [(f"K-NN (k={K_NN})", y_pred_knn), ("Jarak ke centroid", y_pred_cen)]:
    tp, tn, fp, fn = confusion(y_uji, yp)
    print(f"{nama:<22}{hitung_akurasi(y_uji, yp):<12.4f}{hitung_rmse(y_uji, yp):<10.4f}"
          f"{tp:<5}{tn:<5}{fp:<5}{fn:<5}")

# ----- Pengaruh nilai k pada K-NN -----
print("\nPengaruh nilai k pada K-NN:")
print(f"{'k':<5}{'Akurasi':<12}{'RMSE':<10}")
for kk in [1, 3, 5, 7, 9]:
    yp = [knn_prediksi(x_latih, y_latih, xu, kk) for xu in x_uji]
    print(f"{kk:<5}{hitung_akurasi(y_uji, yp):<12.4f}{hitung_rmse(y_uji, yp):<10.4f}")

# ----- Contoh klasifikasi satu data baru -----
data_baru = [5.0, 6, 5, 5]
print(f"\nContoh data baru: {data_baru}")
for i, c in enumerate(centroid_latih):
    print(f"  Jarak ke C{i + 1}: {euclidean(data_baru, c):.4f}")
print("  Hasil centroid:", "C" + str(cluster([data_baru], centroid_latih)[0] + 1))
print(f"  Hasil K-NN (k={K_NN}):", "C" + str(knn_prediksi(x_latih, y_latih, data_baru, K_NN) + 1))


# ----- Uji tambahan: data baru acak di seluruh rentang data -----
# Pada data uji biasa, kedua metode bisa sama-sama sempurna karena label berasal
# dari K-Means itu sendiri. Di sini dibuat 1000 titik baru acak (termasuk area
# dekat batas klaster) untuk melihat seberapa sering K-NN berbeda dari centroid.
rng = random.Random(7)
batas_min = [min(col) for col in zip(*x)]
batas_max = [max(col) for col in zip(*x)]
titik_baru = [[rng.uniform(lo, hi) for lo, hi in zip(batas_min, batas_max)]
              for _ in range(1000)]
pred_centroid_baru = cluster(titik_baru, centroid_latih)

print("\nUji 1000 data baru acak: persentase K-NN berbeda dari jarak ke centroid")
print(f"{'k':<5}{'Berbeda':<10}{'Persen'}")
for kk in [1, 3, 5, 7, 9]:
    beda = sum(1 for t, pc in zip(titik_baru, pred_centroid_baru)
               if knn_prediksi(x_latih, y_latih, t, kk) != pc)
    print(f"{kk:<5}{beda:<10}{beda / len(titik_baru):.2%}")