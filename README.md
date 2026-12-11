# Klasifikasi Sentimen Ulasan GTA VI

Proyek Data Mining untuk membandingkan **Multinomial Naive Bayes, Logistic Regression, dan Support Vector Machine (Linear SVM)** dalam mengklasifikasikan teks ulasan pengguna Grand Theft Auto VI menjadi **Negative, Neutral, atau Positive**.

Teks direpresentasikan menggunakan TF-IDF. Setiap model dalam satu eksperimen menerima dataset, pembagian data, dan fitur yang sama. Hasil analisis disajikan melalui dashboard Streamlit untuk eksplorasi data, perbandingan model, evaluasi, serta prediksi ulasan baru.

**Hasil utama:** Logistic Regression memperoleh Macro F1 **70,36%** pada eksperimen V2 Controlled. Pengembangan V3 menambahkan SVM terkalibrasi dan ensemble, yang memperoleh Macro F1 **71,08%** pada populasi berbeda. Kedua angka tersebut tidak boleh diperlakukan sebagai peningkatan pada data uji yang sama.

## Tujuan proyek

- Memeriksa karakteristik dataset, nilai kosong, duplikasi, dan distribusi rating.
- Membersihkan teks dan membentuk label sentimen berdasarkan rating.
- Membandingkan tiga classifier menggunakan fitur serta data uji yang konsisten.
- Mengevaluasi Accuracy, Precision, Recall, Macro F1, Weighted F1, dan confusion matrix.
- Menyediakan dashboard interaktif dan jalur reproduksi hasil penelitian.

## Dataset dan label

Sumber dataset yang dicatat dalam penelitian adalah [GTA VI User Reviews di Kaggle](https://www.kaggle.com/datasets/ektarr/gta-vi-user-reviews). Penelitian memakai salinan dataset sekunder; keaslian setiap ulasan dan identitas versi unduhannya belum diverifikasi secara independen.

Data awal berisi **51.385 ulasan** dengan lima kolom:

| Kolom | Penggunaan |
|---|---|
| `platform` | Eksplorasi platform dan pemeriksaan identitas |
| `review_id` | Pemeriksaan profil/identitas serta duplikasi |
| `published_date` | Eksplorasi rentang tanggal |
| `score` | Pembentuk target sentimen |
| `review_text` | Teks sumber untuk klasifikasi |

Proses pengolahan menambahkan `clean_text` dan `sentiment`.

| Rating | Label |
|---|---|
| 0-4 | Negative |
| 5-7 | Neutral |
| 8-10 | Positive |

Label merupakan **proksi berdasarkan rating**, bukan anotasi sentimen manusia yang telah diverifikasi untuk seluruh dataset. Model hanya memakai teks; rating, platform, ID, dan tanggal tidak dimasukkan sebagai fitur prediksi.

`data/raw/paper_snapshot.csv` adalah input beku untuk reproduksi penelitian. `data/raw/gta_vi_reviews.csv` merupakan salinan workspace yang tetap disimpan untuk pemeriksaan perbedaan sumber.

## Alur pengolahan

```mermaid
flowchart LR
    A[Dataset ulasan] --> B[Validasi dan deduplikasi]
    B --> C[Cleaning dan label rating]
    C --> D[Pemisahan train dan test]
    D --> E[TF-IDF dari training]
    E --> F[Training classifier]
    F --> G[Evaluasi dan penyimpanan]
    G --> H[Dashboard dan prediksi]
```

Pembersihan mencakup penghapusan URL/tag HTML, perluasan kontraksi, lowercase, penghapusan simbol dan angka mandiri, serta normalisasi spasi. Kata negasi dipertahankan. Konfigurasi Unicode juga mempertahankan tanda diakritik. Stopword removal, stemming, dan lemmatization tidak diterapkan. Filter minimal dua kata berdasarkan pemisah spasi mengikuti metode historis beserta keterbatasannya.

Pembagian luar menggunakan `StratifiedGroupKFold` dengan lima fold, pengacakan, dan `random_state=42`. Fold pertama menjadi test set. Teks bersih identik dikelompokkan agar tidak melintasi train/test. TF-IDF di-fit hanya pada training luar dan digunakan untuk mentransformasi test.

## Empat skenario eksperimen

| Skenario | Jumlah ulasan | Training | Testing | Representasi | Kedudukan |
|---|---:|---:|---:|---|---|
| V1 | 49.981 | 39.985 | 9.996 | 20.000 fitur kata | Eksperimen awal |
| V2 Controlled | 49.981 | 39.985 | 9.996 | 25.000 kata + 30.000 karakter | Perbandingan utama |
| V2 | 50.589 | 40.471 | 10.118 | 25.000 kata + 30.000 karakter | Pengembangan populasi |
| V3 | 50.589 | 40.471 | 10.118 | Fitur V2, kalibrasi dan ensemble | Pengembangan dashboard |

V1 memakai deduplikasi ID saja dan cleaning `legacy-v1`. V2 Controlled mempertahankan populasi serta keanggotaan split V1, lalu menggunakan `unicode-v2` dan fitur gabungan. V2 memperbaiki kunci deduplikasi menjadi pasangan platform dan ID; V3 memakai populasi serta fitur V2.

Fitur kata mencakup unigram/bigram. Fitur karakter menggunakan `char_wb` dengan rentang 3-5 karakter. Kedua cabang fitur gabungan dinormalisasi L2 secara terpisah, kemudian digabung tanpa normalisasi ulang.

Konfigurasi classifier mengikuti laporan: Naive Bayes menggunakan `alpha=1` dan prior empiris. LR menggunakan `C=1`, dengan bobot seimbang pada V1 dan bobot Negative:Neutral:Positive sebesar 1:4:1 pada versi berikutnya. SVM menggunakan bobot seimbang; `C=1` pada V1 dan `C=0.25` pada versi berikutnya.

V3 menambahkan kalibrasi sigmoid SVM dengan lima fold serta ensemble berbobot SVM:LR = 1:2 dan pengali skor Neutral sebesar 1,3. Registry [src/experiments.py](src/experiments.py) mengikat setiap skenario pada dataset, fitur, model, dan hasil evaluasinya.

## Hasil evaluasi

### Perbandingan utama: V2 Controlled

Evaluasi pada **9.996 ulasan uji** dengan populasi dan membership yang dipertahankan dari V1.

| Model | Accuracy | Precision macro | Recall macro | Macro F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 84,14% | 70,00% | 70,83% | 70,36% |
| Linear SVM | 85,23% | 70,41% | 69,05% | 69,60% |
| Multinomial Naive Bayes | 80,68% | 62,14% | 59,25% | 58,20% |

**Logistic Regression dipilih berdasarkan Macro F1**, sedangkan SVM memiliki accuracy tertinggi. Macro F1 menjadi acuan karena memberi kontribusi setara kepada ketiga kelas, termasuk Neutral yang jumlahnya lebih sedikit.

### Pengembangan eksploratif: V3

Evaluasi pada **10.118 ulasan uji** dari populasi pengembangan.

| Model | Accuracy | Precision macro | Recall macro | Macro F1 |
|---|---:|---:|---:|---:|
| Ensemble SVM + LR | 85,05% | 70,96% | 71,20% | 71,08% |
| Logistic Regression | 84,41% | 70,43% | 71,51% | 70,89% |
| SVM terkalibrasi | 86,86% | 74,40% | 64,54% | 64,27% |
| Multinomial Naive Bayes | 80,18% | 60,04% | 58,93% | 58,00% |

Ensemble memperoleh Macro F1 tertinggi pada V3, sementara SVM terkalibrasi memiliki accuracy tertinggi. Nilai tertinggi pada satu metrik tidak berarti unggul pada semua kelas. Hasil lengkap 13 kombinasi model/eksperimen tersedia pada [tabel seluruh eksperimen](reports/paper/all_experiment_metrics.csv).

## Dashboard

| Halaman | Isi |
|---|---|
| Ringkasan | Jumlah data, distribusi label, dan ikhtisar hasil |
| Jelajahi data | Rating, platform, kelas, panjang ulasan, dan frekuensi token |
| Perbandingan model | Tabel dan grafik metrik serta perbandingan utama |
| Rincian hasil model | Confusion matrix dan classification report |
| Coba prediksi | Input ulasan, persiapan bahasa, pilihan model, dan hasil prediksi |

Dashboard memakai **V3 sebagai pilihan bawaan**. Pemilih eksperimen di sidebar mengganti dataset, cleaning, model, dan hasil secara bersama. Model serta vectorizer dimuat dari artefak tersimpan; membuka aplikasi tidak menjalankan training.

Untuk input non-Inggris, pengguna dapat memilih bahasa atau deteksi otomatis, menyiapkan terjemahan Inggris, memperbaiki maknanya, lalu memberikan konfirmasi sebelum analisis. Layanan bawaan adalah MyMemory. Jika kuota penerjemahan habis, aplikasi dapat memakai teks asli dengan penanda khusus; kegagalan lainnya menghentikan persiapan. Input tanpa fitur yang dikenali ditolak.

SVM tanpa kalibrasi menampilkan **margin keputusan**, bukan probabilitas. Skor ensemble setelah penyesuaian Neutral juga bukan jaminan probabilitas yang terkalibrasi.

## Instalasi dan menjalankan aplikasi

Instruksi berikut menggunakan PowerShell pada Windows. Gunakan **Python 3.13.0**, Git, dan Git LFS. Loader memeriksa kecocokan versi Python dan paket inti dengan lingkungan model tersimpan.

### 1. Ambil repository dan artefak besar

```powershell
git lfs install
git clone https://github.com/fauzilxx/gta-vi-reviews-sentiment-analysis.git
cd gta-vi-reviews-sentiment-analysis
git lfs pull
```

Jika repository sudah tersedia, lewati langkah clone dan jalankan `git lfs pull` dari root proyek. Matriks `.npz` yang digunakan eksperimen disimpan melalui Git LFS.

### 2. Buat environment dan pasang dependensi

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Pastikan interpreter yang dipilih adalah Python 3.13.0. Paket utama meliputi Pandas, NumPy, SciPy, scikit-learn, Joblib, Streamlit, Altair, dan Matplotlib. Versi paket serta dependensi bahasa tersedia di [requirements.txt](requirements.txt).

### 3. Verifikasi artefak

```powershell
.\.venv\Scripts\python.exe -B -m src.evaluate --experiment all
```

Perintah ini memuat model dan mencocokkan seluruh prediksi, metrik, urutan data, serta fitur tersimpan tanpa training ulang.

### 4. Jalankan dashboard

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

Buka alamat yang ditampilkan terminal, biasanya `http://localhost:8501`. Untuk port lain:

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py --server.port 8502
```

Pilih bahasa Inggris untuk mencoba prediksi tanpa layanan penerjemah online. Google Cloud Translation tersedia sebagai alternatif opsional melalui variabel lingkungan `GTA_TRANSLATION_GOOGLE_API_KEY`; kunci tidak disimpan dalam source.

## Reproduksi eksperimen dan pengujian

Reproduksi penuh dari raw sampai model dilakukan ke **folder baru**:

```powershell
.\.venv\Scripts\python.exe -B -m src.reproduce run --experiment all --output-root output/reproduksi_baru
```

Untuk satu skenario, ganti `all` dengan `v1`, `v2_controlled`, `v2`, atau `v3`. Proses membandingkan nilai dataset, membership, fitur, dan seluruh prediksi dengan referensi. Folder yang sudah ada ditolak agar hasil tidak tertimpa. Waktu training baru tidak menggantikan catatan historis laporan. Reproduksi V3 memakai konfigurasi terpilih yang dibekukan, tanpa mengulang pencarian bobot dan threshold.

Jalankan suite pengujian:

```powershell
.\.venv\Scripts\python.exe -B scripts/verify_project.py
```

Pemeriksaan tambahan:

```powershell
.\.venv\Scripts\python.exe -B -m src.audit
.\.venv\Scripts\python.exe -B -m src.label_alignment
```

Catatan verifikasi pada 11 Desember 2026: **40 tes lulus**, seluruh **13 kombinasi model/eksperimen** cocok dengan referensi, dan kelima notebook berhasil dijalankan. Pengujian server nyata juga memeriksa lima halaman pada empat pilihan eksperimen. Rincian tersedia pada [hasil tes](reports/paper/validation.json), [verifikasi evaluasi](reports/paper/evaluation_verification.json), dan [ringkasan reproduksi](reports/paper/reproduction_summary.json).

## Struktur proyek

```text
gta-vi-reviews-sentiment-analysis/
|-- dashboard/            # Lima halaman Streamlit dan komponen tampilan
|-- data/
|   |-- raw/             # Snapshot penelitian dan salinan workspace
|   |-- processed/       # Dataset bersih, membership, label, matriks, manifest
|   `-- annotations/     # Sampel serta anotasi tersimpan
|-- models/              # Classifier, vectorizer, dan metadata tiap eksperimen
|-- notebooks/           # EDA, preprocessing, fitur, training, evaluasi
|-- reports/             # Prediksi, metrik, confusion matrix, bukti verifikasi
|-- scripts/
|   `-- verify_project.py
|-- src/                 # Pipeline dan logika aplikasi
|-- tests/               # Tes regresi data, model, inferensi, dan dashboard
|-- .gitattributes       # Aturan byte artefak dan Git LFS
|-- requirements.txt
`-- README.md
```

Alur source utama: `src/audit.py` memeriksa data; `src/preprocessing.py` menyediakan cleaning dan validasi rating; `src/reproduce.py` menyusun dataset, fitur, serta training; `src/modeling.py` mendefinisikan konfigurasi model. Pemuatan/inferensi ada pada `src/predict.py`, dan pemeriksaan hasil pada `src/evaluate.py`. `src/artifacts.py` menjaga integritas melalui checksum dan validasi matriks.

## Keterbatasan penelitian

- Label mengikuti rating; asal dan protokol anotator pada sampel belum terverifikasi. Audit sampel bukan validasi manusia untuk seluruh dataset.
- Perbandingan controlled bersifat retrospektif. Hasil pengembangan berkaitan dengan riwayat pemilihan konfigurasi dan belum merupakan pengujian independen.
- TF-IDF dipelajari sebelum validasi internal historis; kalibrasi internal belum memakai pengelompokan teks. Profil yang sama juga dapat melintasi train/test pengembangan.
- Cleaning dapat menghilangkan informasi simbol/emoji. Filter berdasarkan spasi membatasi penanganan bahasa tanpa pemisah kata.
- Metrik klasifikasi tidak mengukur kualitas penerjemahan atau seluruh alur multilingual. Skor tinggi tidak menjamin prediksi benar.

Reproduksi mempertahankan metode historis agar hasil dapat ditelusuri. Penilaian generalisasi yang lebih kuat membutuhkan protokol baru dan data uji independen. Instalasi lintas sistem belum diuji menyeluruh; lingkungan yang sesuai tetap diperlukan.

## Jika terjadi kendala

| Kendala | Langkah pemeriksaan |
|---|---|
| `.npz` tidak terbaca atau masih berupa pointer teks | Jalankan `git lfs pull` dan pastikan unduhan selesai. |
| Environment ditolak loader | Periksa versi Python serta paket inti terhadap `requirements.txt`. |
| Checksum berbeda | Periksa perubahan lokal dan pulihkan artefak yang benar; jangan mengganti hash untuk menutupi selisih. |
| Folder reproduksi sudah ada | Gunakan nama folder output baru. |
| Penerjemah tidak tersedia | Coba lagi atau gunakan teks Inggris; perhatikan pesan jalur fallback. |
