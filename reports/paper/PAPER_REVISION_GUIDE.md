# Panduan Revisi Naskah Paper & Checklist Tindak Lanjut Audit

Dokumen ini merangkum revisi yang perlu dimasukkan ke **naskah paper (Word/PDF)** agar 100% konsisten dengan repository aktif (commit `f3644db` / `9a7527c` ke atas) serta menjawab temuan Bagian B (Poin 9–18) dan Bagian C (Poin 26–27) pada `AUDIT_REVIEW_GAMBAR_2026-12-11.md`.

---

## 1. Tabel Identitas 4 Skenario Eksperimen (Wajib Dicantumkan di Paper — Poin 9–18)

Jangan mencampur angka V1, V2 Controlled, V2, dan V3 dalam satu tabel tanpa identitas populasi & fitur. Gunakan struktur 4 skenario berikut (sumber: `reports/paper/all_experiment_metrics.csv`):

| Skenario | Jumlah Ulasan | Train / Test | Cleaning & Dedup | Fitur TF-IDF | Kedudukan di Paper |
|---|---:|---:|---|---|---|
| **V1** | 49.981 | 39.985 / 9.996 | `legacy-v1`, dedup `review_id` | 20.000 word (1–2 gram) | Eksperimen awal (*baseline*) |
| **V2 Controlled** | 49.981 | 39.985 / 9.996 | `unicode-v2`, populasi & split V1 tetap | 25.000 word + 30.000 `char_wb` (3–5) | **Perbandingan utama** (uji identik) |
| **V2** | 50.589 | 40.471 / 10.118 | `unicode-v2`, dedup `(platform, review_id)` | 25.000 word + 30.000 `char_wb` (3–5) | Pengembangan populasi |
| **V3** | 50.589 | 40.471 / 10.118 | Sama dengan V2 | Fitur V2 + kalibrasi SVM & ensemble | **Pengembangan eksploratif (dashboard)** |

---

## 2. Tabel Hasil Evaluasi Resmi (Jangan Mengurangkan 71,08% - 70,36%)

### A. Perbandingan Utama — V2 Controlled (9.996 Ulasan Uji Identik dengan V1)

| Model | Accuracy | Precision Macro | Recall Macro | **Macro F1** | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression** *(Terbaik Macro F1)* | 84,14% | 70,00% | **70,83%** | **70,36%** | 84,45% |
| **LinearSVC** *(Terbaik Accuracy)* | **85,23%** | **70,41%** | 69,05% | 69,60% | **84,78%** |
| **Multinomial Naive Bayes** | 80,68% | 62,14% | 59,25% | 58,20% | 78,22% |

*(Perbandingan terhadap V1 pada 9.996 uji yang sama: NB `57,26% → 58,20%`, LR `69,85% → 70,36%`, SVM `68,12% → 69,60%`.)*

### B. Pengembangan Eksploratif — V3 (10.118 Ulasan Uji)

| Model | Accuracy | Precision Macro | Recall Macro | **Macro F1** | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| **Soft-Voting Ensemble (SVM+LR)** | 85,05% | 70,96% | 71,20% | **71,08%** | **85,12%** |
| **Logistic Regression** | 84,41% | 70,43% | **71,51%** | 70,89% | 84,77% |
| **LinearSVC (Terkalibrasi)** | **86,86%** | **74,40%** | 64,54% | 64,27% | 84,38% |
| **Multinomial Naive Bayes** | 80,18% | 60,04% | 58,93% | 58,00% | 77,94% |

> **Catatan wajib di naskah:** Selisih `71,08%` (V3) vs `70,36%` (V2 Controlled) **bukan** peningkatan pada ujian yang sama karena populasi dan data ujinya berbeda, serta data uji V3 memiliki riwayat keterlibatan CV terdahulu.

---

## 3. Penyesuaian Narasi Metode & Dashboard di Paper (Poin 11–17)

1. **Konfigurasi Model:** Sebutkan secara eksplisit bahwa V1 memakai `LinearSVC(C=1, class_weight='balanced')` dan `LogisticRegression(C=1, class_weight='balanced')`, sedangkan V2/V2 Controlled memakai `LinearSVC(C=0.25, class_weight='balanced')` dan `LogisticRegression(C=1, class_weight={'Negative':1, 'Neutral':4, 'Positive':1})`, dan V3 membungkus `LinearSVC` dalam `CalibratedClassifierCV(method='sigmoid', cv=5)` serta `ThresholdCalibratedEnsemble(weights=(1,2), neutral_multiplier=1.3)`.
2. **Alur Prediksi Dashboard:** Perbarui diagram alur prediksi untuk mencerminkan **alur 2 langkah** (input bahasa bebas → deteksi lokal + terjemahan MyMemory / opsional Google Cloud API → konfirmasi makna oleh pengguna → inferensi, dengan *fallback* otomatis ke teks asli saat kuota habis).
3. **Screenshot Dashboard:** Pastikan screenshot menggunakan tampilan V3 terbaru (judul menu berbahasa Indonesia: *Ringkasan*, *Jelajahi data*, *Perbandingan model*, *Rincian hasil model*, *Coba prediksi*, dengan pemilih eksperimen di sidebar).
4. **Rujukan Berkas Kode:** Perbarui rujukan file dari `src/train.py` / `src/feature_extraction.py` menjadi `src/reproduce.py`, `src/experiments.py`, `src/evaluate.py`, `src/predict.py`, dan `scripts/verify_project.py`.

---

## 4. Protokol Anotasi Manusia Independen (Jika Akan Diklaim di Paper — Poin 26–27)

Saat ini `reports/paper/label_alignment_report.md` secara jujur menyatakan bahwa asal/protokol anotator pada 60 sampel **belum terverifikasi** (55/60 sama dengan pra-audit AI). Jika tim ingin mengklaim **validasi manusia independen** di paper, lakukan prosedur berikut:

1. Buat salinan `data/annotations/label_review_sample.csv` **tanpa kolom `score` dan `sentiment`** (blind review) agar anotator tidak terpengaruh rating.
2. Minta minimal **2 anggota tim** memberi label (`Negative`, `Neutral`, `Positive`) secara terpisah, catat nama anotator, tanggal, dan bahasa yang dikuasai.
3. Hitung **inter-annotator agreement (Cohen's kappa antar 2 manusia)** terlebih dahulu, selesaikan perbedaan lewat diskusi (*adjudication*), baru bandingkan label konsensus manusia terhadap label proksi rating.
4. Simpan hasil akhir beserta metadata protokol di file terpisah (misal `data/annotations/human_verified_60.csv`), tanpa menimpa file historis.
