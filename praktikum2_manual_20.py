# Pembanding perhitungan manual - Naive Bayes (20 data)
# Semua 20 data dipakai sebagai data latih

from collections import Counter
import pandas as pd


def naiveBayes(x, y):
    model = {}
    output = Counter(y)
    N = len(y)
    probabilitas_fitur = {}
    model["prior"] = {k: output[k] / N for k in output}
    for k in output:
        probabilitas_fitur[k] = {}
        x_k = [x[i] for i in range(len(x)) if y[i] == k]
        for f in range(len(x[0])):
            probabilitas_fitur[k][f] = {}
            fitur_f = [xf[f] for xf in x_k]
            kategori_count = Counter(fitur_f)
            n_kategori = len(fitur_f)
            for v in kategori_count:
                probabilitas_fitur[k][f][v] = kategori_count[v] / n_kategori
    model["likelihood"] = probabilitas_fitur
    model["jumlah_kelas"] = output
    model["jumlah_data"] = N
    return model


def prediksi_naiveBayes(model, x):
    probabilitas = {}
    for k in model["prior"]:
        px = model["prior"][k]
        for f in range(len(x)):
            px *= model["likelihood"][k][f].get(x[f], 1e-6)
        probabilitas[k] = px
    total = sum(probabilitas.values())
    posterior = {k: (probabilitas[k] / total if total else 0) for k in probabilitas}
    return max(posterior, key=posterior.get), probabilitas, posterior


# ---------- Data ----------
fitur = ["Pekerjaan", "Pendapatan", "Riwayat", "Jaminan", "Pendidikan"]
target = "Disetujui"

df = pd.read_excel("dataset_manual_20.xlsx")
df = df[fitur + [target]].dropna().copy()
for kolom in fitur + [target]:
    df[kolom] = df[kolom].astype(str).str.strip()

x = df[fitur].values.tolist()   # langsung pakai teks kategori (tanpa encoding)
y = df[target].tolist()

model = naiveBayes(x, y)

# ---------- Langkah 1: Prior ----------
print(f"Jumlah data: {len(y)}")
print("\nPRIOR")
for k, jumlah in model["jumlah_kelas"].items():
    print(f"  P({target}={k}) = {jumlah}/{len(y)} = {model['prior'][k]:.4f}")

# ---------- Langkah 2: Tabel frekuensi dan likelihood ----------
print("\nFREKUENSI DAN LIKELIHOOD (jumlah / jumlah data kelas)")
for f, nama in enumerate(fitur):
    print(f"\n{nama}")
    semua_nilai = sorted(set(row[f] for row in x))
    for nilai in semua_nilai:
        baris = f"  {nilai:<12}"
        for k in sorted(model["jumlah_kelas"]):
            n_k = model["jumlah_kelas"][k]
            jml = sum(1 for xi, yi in zip(x, y) if yi == k and xi[f] == nilai)
            baris += f"| {k}: {jml}/{n_k} = {jml / n_k:.4f}  "
        print(baris)

# ---------- Langkah 3: Prediksi dua data uji ----------
data_uji = {
    "A": ["Kontrak", "Sedang", "Baik", "Ada", "SMA"],
    "B": ["Tetap", "Tinggi", "Buruk", "Ada", "S2"],
}

for nama, xu in data_uji.items():
    print(f"\n{'=' * 50}\nDATA UJI {nama}: " + ", ".join(f"{f}={v}" for f, v in zip(fitur, xu)))
    pred, prob, post = prediksi_naiveBayes(model, xu)
    for k in sorted(prob):
        print(f"  P({target}={k}) x likelihood = {prob[k]:.10f}")
    for k in sorted(post):
        print(f"  Posterior {target}={k}: {post[k]:.4%}")
    print(f"  Prediksi: {pred}")