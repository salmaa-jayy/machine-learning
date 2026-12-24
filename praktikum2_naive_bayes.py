
# 1. LIBRARY

import math
import random
from collections import Counter
import pandas as pd



# 2. FUNGSI DAN PROSEDUR


# ---------- NAIVE BAYES (dari praktikum sebelumnya, tidak diubah) ----------

# Buat Model Naive Bayes
def naiveBayes(x, y):
    model = {}
    output = Counter(y)
    N = len(y)
    probabilitas_fitur = {}  # likelihood

    model["prior"] = {
        k: output[k] / N
        for k in output}

    for k in output:
        probabilitas_fitur[k] = {}
        x_k = [x[i] for i in range(len(x)) if y[i] == k]  # ambil semua data dengan output k

        for f in range(len(x[0])):
            probabilitas_fitur[k][f] = {}  # kelas K, fitur f
            fitur_f = [xf[f] for xf in x_k]  # ambil semua fitur f dari kelas k
            kategori_count = Counter(fitur_f)  # hitung jumlah kemunculan setiap kategori
            n_kategori = len(fitur_f)

            for v in kategori_count:
                probabilitas_fitur[k][f][v] = kategori_count[v] / n_kategori

    model["likelihood"] = probabilitas_fitur
    model["jumlah_kelas"] = output
    model["jumlah_data"] = N

    return model


# Prediksi
def prediksi_naiveBayes(model, x):
    probabilitas = {}

    # Menghitung prior x likelihood untuk setiap kelas
    for k in model["prior"]:
        probabilitas_x = model["prior"][k]

        for f in range(len(x)):
            likelihood = model["likelihood"][k][f].get(x[f], 1e-6)
            probabilitas_x *= likelihood
        probabilitas[k] = probabilitas_x

    # Normalisasi agar menjadi probabilitas posterior
    total = sum(probabilitas.values())

    if total == 0:
        posterior = {k: 0 for k in probabilitas}
    else:
        posterior = {
            k: probabilitas[k] / total
            for k in probabilitas
        }

    # Kelas dengan probabilitas terbesar
    kelas_prediksi = max(posterior, key=posterior.get)

    return kelas_prediksi, probabilitas, posterior


# ---------- DECISION TREE (dari Praktikum 1, untuk perbandingan) ----------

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


def prediksi_tree(tree, x, default):
    node = tree
    while isinstance(node, dict):
        idx = next(iter(node))
        if x[idx] not in node[idx]:
            return default
        node = node[idx][x[idx]]
    return node


# ---------- PENGUJIAN ----------

# Bagi data (seed dan rasio sama dengan Praktikum 1 supaya adil)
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


# Confusion matrix untuk kelas positif = 1 (Ya)
def confusion(y_asli, y_prediksi):
    tp = sum(1 for a, p in zip(y_asli, y_prediksi) if a == 1 and p == 1)
    tn = sum(1 for a, p in zip(y_asli, y_prediksi) if a == 0 and p == 0)
    fp = sum(1 for a, p in zip(y_asli, y_prediksi) if a == 0 and p == 1)
    fn = sum(1 for a, p in zip(y_asli, y_prediksi) if a == 1 and p == 0)
    return tp, tn, fp, fn



# 3. INISIALISASI

file_excel = "dataset_pinjaman_120.xlsx"
df = pd.read_excel(file_excel)

fitur = ["Pekerjaan", "Pendapatan", "Riwayat", "Jaminan", "Pendidikan"]
target = "Disetujui"

# Memastikan data tidak memiliki nilai kosong dan rapikan spasi
df = df[fitur + [target]].dropna().copy()
for kolom in fitur + [target]:
    df[kolom] = df[kolom].astype(str).str.strip()

# Encoding (sama dengan Praktikum 1 supaya pembagian data identik)
kamus = {
    "Pekerjaan": {"Tetap": 1, "Kontrak": 2, "Wiraswasta": 3},
    "Pendapatan": {"Rendah": 1, "Sedang": 2, "Tinggi": 3},
    "Riwayat": {"Baik": 1, "Buruk": 2},
    "Jaminan": {"Ada": 1, "Tidak": 2},
    "Pendidikan": {"SMA": 1, "D3": 2, "S1": 3, "S2": 4},
    "Disetujui": {"Tidak": 0, "Ya": 1}
}
for kolom, kam in kamus.items():
    df[kolom] = df[kolom].map(kam)

if df.isna().any().any():
    print(df[df.isna().any(axis=1)])
    raise ValueError("Ada nilai yang tidak cocok dengan kamus (lihat baris di atas).")

x = [[int(v) for v in row] for row in df[fitur].values.tolist()]
y = [int(v) for v in df[target].tolist()]



# 4. MAIN PROGRAM

x_latih, y_latih, x_uji_all, y_uji = bagi_data(x, y, rasio_latih=0.8, seed=42)
print(f"Jumlah data : {len(x)}")
print(f"Data latih  : {len(x_latih)}")
print(f"Data uji    : {len(x_uji_all)}")

# ----- Naive Bayes -----
model_nb = naiveBayes(x_latih, y_latih)
print("\nPrior:", {k: round(v, 4) for k, v in model_nb["prior"].items()})

# Contoh satu data uji (sebagai teks, lalu di-encode)
contoh = ["Tetap", "Sedang", "Baik", "Ada", "S1"]
x_contoh = [kamus[f][v] for f, v in zip(fitur, contoh)]
print("\nData uji contoh:")
for f, v in zip(fitur, contoh):
    print(f"  {f} = {v}")
pred, prob, post = prediksi_naiveBayes(model_nb, x_contoh)
print("Probabilitas posterior:")
for kelas, p in sorted(post.items()):
    print(f"  {target} = {'Ya' if kelas == 1 else 'Tidak'}: {p:.4%}")
print("Prediksi:", "Ya" if pred == 1 else "Tidak")

# Pengujian seluruh data uji
y_pred_nb = [prediksi_naiveBayes(model_nb, xi)[0] for xi in x_uji_all]

# ----- Decision Tree (data latih dan data uji yang sama) -----
tree = buat_tree(x_latih, y_latih, list(range(len(fitur))))
mayoritas = Counter(y_latih).most_common(1)[0][0]
y_pred_dt = [prediksi_tree(tree, xi, mayoritas) for xi in x_uji_all]

# ----- Hasil per data uji -----
print("\nHasil pengujian per data uji:")
print(f"{'No':<4}{'Asli':<7}{'NaiveBayes':<12}{'DecTree':<10}")
for i, (a, pn, pd_) in enumerate(zip(y_uji, y_pred_nb, y_pred_dt), start=1):
    tn = "" if pn == a else " (salah)"
    td = "" if pd_ == a else " (salah)"
    print(f"{i:<4}{a:<7}{str(pn) + tn:<12}{str(pd_) + td:<10}")

# ----- Perbandingan metrik -----
print("\nPerbandingan metrik:")
print(f"{'Metode':<16}{'Akurasi':<12}{'RMSE':<10}{'TP':<5}{'TN':<5}{'FP':<5}{'FN':<5}")
for nama, yp in [("Naive Bayes", y_pred_nb), ("Decision Tree", y_pred_dt)]:
    tp, tn, fp, fn = confusion(y_uji, yp)
    print(f"{nama:<16}{hitung_akurasi(y_uji, yp):<12.4f}{hitung_rmse(y_uji, yp):<10.4f}"
          f"{tp:<5}{tn:<5}{fp:<5}{fn:<5}")