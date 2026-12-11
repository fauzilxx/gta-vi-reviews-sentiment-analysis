# Klasifikasi sentimen ulasan GTA VI

Implementasi pendamping laporan PDF: Multinomial Naive Bayes, Logistic Regression, dan Linear SVM dengan TF-IDF. V2 Controlled adalah perbandingan utama; V3 merupakan pengembangan eksploratif dan pilihan bawaan dashboard.

## Menjalankan

Gunakan Python 3.13.0 dan Git LFS. Dari root proyek:

```powershell
git lfs install
git lfs pull
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B -m src.evaluate --experiment all
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

Pilih eksperimen pada sidebar. Perpindahan versi mengganti data, cleaning, model, dan metrik bersama. Dashboard tidak melakukan training. Matriks fitur ketiga populasi fitur disimpan melalui Git LFS; jika berkas masih berupa pointer teks, jalankan `git lfs pull`. Ketersediaan objek pada remote belum diuji ulang setelah perubahan lokal.

## Alur source code

| Berkas | Fungsi |
|---|---|
| src/experiments.py | Registry empat eksperimen dan lokasi artefak |
| src/preprocessing.py | Cleaning historis dan validasi rating |
| src/reproduce.py | Dataset, split, TF-IDF, training dan pencocokan prediksi |
| src/modeling.py | Konfigurasi classifier, ensemble, dan metrik |
| src/artifacts.py | SHA-256, lingkungan, urutan matriks/label, validasi fitur |
| src/predict.py | Pemuatan dan inferensi tanpa fit |
| src/evaluate.py | Verifikasi hasil empat eksperimen dan tabel perbandingan |
| src/audit.py | Inspeksi dataset dan overlap split |
| src/label_alignment.py | Evaluasi anotasi tersimpan dengan asal belum terverifikasi |
| src/translation.py | Persiapan terjemahan dan penanganan kuota/gagal |
| src/review_prediction.py | Prediksi dan perbedaan keputusan model |
| dashboard/ | Lima halaman Streamlit |
| notebooks/ | Lima tahap eksperimen dan evaluasi |
| scripts/verify_project.py | Pengujian serta pencatatan hasil aktual |
| tests/ | Tes regresi data, model, inferensi dan dashboard |

## Empat eksperimen laporan

V1 memakai 49.981 ulasan, cleaning legacy-v1, 20.000 fitur kata. Controlled mempertahankan populasi dan split V1, dengan unicode-v2 serta 55.000 fitur kata/karakter. V2 memperbaiki key menjadi platform+ID dan memakai 50.589 ulasan. V3 memakai populasi/fitur V2 dengan SVM terkalibrasi serta ensemble. Identitas lengkap ada pada registry dan manifest.

| Eksperimen | Model | Data uji | accuracy | precision_macro | recall_macro | f1_macro | f1_weighted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v1 | Multinomial Naive Bayes | 9996 | 82.11% | 65.08% | 59.34% | 57.26% | 79.00% |
| v1 | Logistic Regression | 9996 | 81.53% | 69.09% | 72.68% | 69.85% | 82.94% |
| v1 | LinearSVC | 9996 | 83.81% | 68.50% | 67.82% | 68.12% | 83.52% |
| v2_controlled | Logistic Regression | 9996 | 84.14% | 70.00% | 70.83% | 70.36% | 84.45% |
| v2_controlled | LinearSVC | 9996 | 85.23% | 70.41% | 69.05% | 69.60% | 84.78% |
| v2_controlled | Multinomial Naive Bayes | 9996 | 80.68% | 62.14% | 59.25% | 58.20% | 78.22% |
| v2 | Logistic Regression | 10118 | 84.41% | 70.43% | 71.51% | 70.89% | 84.77% |
| v2 | LinearSVC | 10118 | 85.73% | 71.44% | 70.78% | 71.08% | 85.51% |
| v2 | Multinomial Naive Bayes | 10118 | 80.18% | 60.04% | 58.93% | 58.00% | 77.94% |
| v3 | Multinomial Naive Bayes | 10118 | 80.18% | 60.04% | 58.93% | 58.00% | 77.94% |
| v3 | Logistic Regression | 10118 | 84.41% | 70.43% | 71.51% | 70.89% | 84.77% |
| v3 | LinearSVC | 10118 | 86.86% | 74.40% | 64.54% | 64.27% | 84.38% |
| v3 | Soft-Voting Ensemble (SVM+LR) | 10118 | 85.05% | 70.96% | 71.20% | 71.08% | 85.12% |

Angka dibaca dari hasil tersimpan dan dicocokkan kembali dengan prediksi model. LR pada perbandingan utama mempunyai Macro F1 70,36%; ensemble V3 71,08% pada populasi berbeda. Selisih tersebut bukan peningkatan pada test yang sama.

## Reproduksi dan pengujian

```powershell
.\.venv\Scripts\python.exe -B -m src.reproduce run --experiment all --output-root output/reproduksi_baru
.\.venv\Scripts\python.exe -B scripts/verify_project.py
.\.venv\Scripts\python.exe -B -m src.audit
.\.venv\Scripts\python.exe -B -m src.label_alignment
```

Reproduksi penuh hanya menulis folder baru dan menolak penimpaan. Raw beku `data/raw/paper_snapshot.csv` menghasilkan dataset, membership, fitur, dan seluruh prediksi yang cocok dengan referensi empat skenario. Raw workspace pengguna tetap disimpan untuk pemeriksaan perbedaan sumber. Model dan hasil penelitian tidak diganti dengan hasil training baru. Waktu baru bukan pengganti waktu historis PDF. Pencarian bobot V3 tidak diulang; konfigurasi terpilih dibekukan sesuai laporan.

Hasil tes aktual, log, pencocokan 13 kombinasi model/eksperimen, ringkasan reproduksi, serta pemeriksaan notebook tersedia di `reports/paper/`. Data anotasi tersimpan ada di `data/annotations/`. Metadata `.release.json` V1 mencatat pemisahan path dataset dari metadata historis; byte dataset dan matriks cocok SHA asli.

## Prediksi dan keterbatasan

Rating 0-4/5-7/8-10 menjadi Negative/Neutral/Positive; rating tidak menjadi fitur. Label adalah proksi rating. Identitas/protokol anotator dan autentisitas seluruh review belum terverifikasi. Perbandingan controlled retrospektif; test pengembangan berkaitan dengan riwayat pemilihan konfigurasi. TF-IDF dan kalibrasi internal historis belum sepenuhnya terisolasi per fold; profil dapat melintasi train/test. Reproduksi ini tidak menjadi eksperimen baru bebas leakage. Evaluasi generalisasi membutuhkan test independen dan protokol baru.

Untuk prediksi, pilih Inggris agar tidak memakai layanan online. Bahasa lain dapat disiapkan melalui MyMemory; koreksi dan konfirmasi makna sebelum analisis. Kuota habis memakai teks asli dengan penanda khusus. Google Cloud bersifat opsional melalui variabel lingkungan `GTA_TRANSLATION_GOOGLE_API_KEY`. Jangan simpan kunci dalam source. Metrik klasifikasi lama tidak mengukur kualitas seluruh alur terjemahan.

SVM tanpa kalibrasi menampilkan margin keputusan, bukan probabilitas. Skor ensemble setelah pengali Neutral belum dijamin terkalibrasi. Kelulusan tes fungsi tidak membuktikan ketepatan semua bahasa atau generalisasi eksternal. Lihat `reports/paper/validation.json`.
