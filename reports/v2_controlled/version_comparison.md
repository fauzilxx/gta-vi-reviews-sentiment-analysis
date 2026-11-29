# Perbandingan terkontrol v1 dan v2

Versi aktif: **v2_controlled**. Model utama: **Logistic Regression**, dipilih dari CV training sebelum perbandingan test ini.

## Koreksi eksperimen sebelumnya

Test v2 awal berisi 10.118 ulasan; **7.939** teksnya pernah dipakai dalam CV pemilihan hyperparameter. Selain itu populasi dan split berubah. Angka awal 71,08% bukan bukti peningkatan yang valid; artefak `v2` dipertahankan sebagai bukti audit dan tidak dimuat dashboard.

## Protokol

Gunakan persis 49.981 baris v1, 39.985 train dan 9.996 test, serta label rating yang sama (0–4 Negative, 5–7 Neutral, 8–10 Positive). Membership historis dibaca dari Git dan dibekukan. Tidak ada teks identik setelah cleaning unicode-v2 yang melintasi train/test. TF-IDF di-fit hanya pada train; ketiga classifier memakai fitur yang sama. Konfigurasi v2 dibekukan dari CV training lama; MultinomialNB alpha=1 adalah baseline tanpa tuning, bukan pemenang pencarian CV.

| Model | Macro F1 v1 | Macro F1 v2 | Delta (poin persentase) | Accuracy v1 | Accuracy v2 | Neutral F1 v1 | Neutral F1 v2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Multinomial Naive Bayes | 57.26% | 58.20% | +0.94 | 82.11% | 80.68% | 1.05% | 6.44% |
| Logistic Regression | 69.85% | 70.36% | +0.51 | 81.53% | 84.14% | 35.48% | 33.60% |
| LinearSVC | 68.12% | 69.60% | +1.48 | 83.81% | 85.23% | 28.04% | 30.10% |

## Alasan penggantian

Macro F1 naik pada ketiga algoritma di test yang sama. Logistic Regression v2 juga menaikkan accuracy dan menjadi peringkat pertama pada test terkontrol, konsisten dengan pemilihan CV. Unicode NFC mempertahankan combining marks; fitur kata 1–2 gram dan karakter char_wb 3–5 gram memperluas representasi dari 20.000 menjadi 55.000 fitur. LR memakai bobot Negative=1, Neutral=4, Positive=1; SVM memakai C=0,25 dan class_weight=balanced. Perubahan ini dievaluasi sebagai satu paket; jangan mengatribusikan seluruh kenaikan pada satu komponen.

V1 tidak lagi tersedia di direktori aktif saat audit dimulai. Direktori v1 tidak diaktifkan kembali; prediksi, metrik, manifest, dan membership historis disimpan di laporan ini untuk audit. Riwayat Git dan dataset sumber tetap dipertahankan.

## Batas kesimpulan

CI bootstrap berpasangan 95% untuk delta Macro F1 Logistic Regression: **[-0.31, +1.33] poin persentase** (2.000 resampling berstrata, seed=42). Ini bukan jaminan generalisasi atau uji independen baru. Test historis sudah pernah dilihat; estimasi ini tidak memasukkan variasi training maupun proses pemilihan model.

Peningkatan agregat memiliki tradeoff: bandingkan Neutral F1 pada tabel, dan accuracy NB justru turun. Label tetap proksi rating. Unicode/char_wb belum menyelesaikan segmentasi semua bahasa. Subset historis masih membawa deduplikasi ID dan pembuangan teks pendek. Sumber, lisensi, dan arti ID belum diverifikasi independen dalam audit ini. Kelompok teks identik belum melindungi dari seluruh ulasan penulis yang sama atau near-duplicate.

## Ide versi berikutnya — belum dijalankan

1. Prioritas: audit manusia pada label Neutral dan konflik teks/rating, lalu sediakan test eksternal baru.
2. V3: perbaiki deduplikasi dan pertahankan teks pendek multilingual; bekukan split berdasarkan grup penulis dan kemiripan sebelum CV.
3. Setelah data/label lebih kuat: bandingkan embedding multilingual atau transformer terhadap TF-IDF dengan protokol identik. Biaya komputasi lebih tinggi.

Pengguna memutuskan eksperimen berikutnya; tidak ada eksperimen V3 yang otomatis dijalankan.
