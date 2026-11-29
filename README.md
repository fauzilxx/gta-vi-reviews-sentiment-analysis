# Analisis sentimen ulasan GTA VI

Aplikasi membaca ulasan lalu memperkirakan **Negative, Neutral, atau Positive**. Versi yang digunakan sekarang adalah **V3**.

## Mulai dari sini

- [Panduan instalasi dari awal](RUN_GUIDE.md).
- [Laporan lengkap dengan bahasa sederhana](reports/LAPORAN_LENGKAP_PROYEK_GTA_VI.md).
- [Perkembangan V1, V2, dan V3](reports/PROGRES_PERKEMBANGAN_VERSI.md).

## Menjalankan aplikasi

Dari folder proyek pada PowerShell:

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```

Buka alamat yang ditampilkan, biasanya http://localhost:8501. Jika aplikasi sudah berjalan, cukup buka alamatnya.

Tersedia ringkasan, eksplorasi data, perbandingan, rincian evaluasi, dan prediksi ulasan baru. Model sudah disimpan, sehingga membuka aplikasi tidak melatihnya kembali.

## Data dan hasil

Data awal **51.385 ulasan**. Setelah pembersihan, versi terbaru memakai **50.589 ulasan**: 40.471 untuk belajar dan 10.118 untuk ujian.

Kategori mengikuti rating: **0–4 Negative, 5–7 Neutral, 8–10 Positive**. Model hanya membaca teks, bukan rating. Kategori ini belum menggantikan penilaian manusia.

| Pertanyaan | Jawaban |
| --- | --- |
| Terbaik dari tiga metode pada perbandingan yang disamakan? | Logistic Regression, Macro F1 70,36% |
| Skor tertinggi pada V3? | Gabungan SVM dan Logistic Regression, Macro F1 71,08% |
| Accuracy gabungan V3? | 85,05% |
| Kategori paling sulit? | Neutral |

**Accuracy** adalah bagian jawaban benar. **Macro F1** membantu menilai keseimbangan tiga kategori, bukan persentase jawaban benar.

V1–V2 dibandingkan pada ujian sama. V3 memakai data dan pembagian berbeda serta masih memiliki masalah riwayat penggunaan data. Jadi, skor V3 belum membuktikan peningkatan yang pasti pada data baru. Penjelasan ada di laporan perkembangan.

## Kode aktif

| Berkas | Kegunaan |
| --- | --- |
| src/preprocessing.py | Aturan pembersihan bersama yang dipakai versi terbaru |
| src/modeling.py | Model gabungan dan perhitungan hasil |
| src/predict.py | Memuat model dan memprediksi ulasan |
| src/evaluate.py | Memeriksa hasil V3 yang tersimpan |
| src/artifacts.py | Memeriksa kesesuaian berkas |
| src/translation.py | Menyiapkan terjemahan Inggris dan memeriksa format masukan |
| src/review_prediction.py | Menganalisis teks Inggris dan menampilkan perbedaan model |
| src/pipeline_v3.py | Proses eksperimen versi terbaru |
| dashboard/ | Aplikasi lima halaman |
| notebooks/ | Penjelasan pengerjaan dari hasil V3 |

Skrip eksperimen lama dihapus. Data dan pengubah teks dalam folder v2 masih dipakai V3, sehingga dipertahankan. Hasil lama disimpan sebagai bukti perkembangan.

## Pemeriksaan

```powershell
# Memeriksa hasil tanpa melatih ulang
.\.venv\Scripts\python.exe -B -m src.evaluate

# Memeriksa aplikasi
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v

# Memperbarui notebook dari hasil tersimpan
.\.venv\Scripts\python.exe -B scripts/refresh_notebooks.py
```

Bukti setelah pembersihan: [log tes](reports/v3/cleanup_test_log.txt), [hasil model](reports/v3/cleanup_evaluation.json), dan [pemeriksaan server](reports/v3/cleanup_live_checks.json).

Jangan menjalankan pelatihan hanya untuk membuka dashboard. Proses V3 menolak menimpa hasil yang sudah ada.

## Lingkungan Python

Model dibuat memakai Python 3.13.0. Gunakan paket pada requirements.txt agar sesuai. Pada komputer baru, buat lingkungan terpisah; jangan mengganti lingkungan yang sedang digunakan dashboard. Instalasi baru lintas sistem belum diuji.

Sumber yang dicatat pemilik adalah dataset Kaggle ektarr/gta-vi-user-reviews. Versi unduhan, lisensi, dan asal lengkap belum diverifikasi independen dalam pekerjaan ini.


## Hasil pemeriksaan setelah pembersihan

**16 tes lulus tanpa kegagalan**, dalam **45,375 detik**. Kelima halaman dan interaksi model juga berhasil diperiksa pada server nyata. Hasil model tetap sama dan tidak dilakukan pelatihan ulang.


## Pembaruan: menerima ulasan berbagai bahasa tanpa training ulang

Halaman Coba Prediksi sekarang menggunakan dua langkah:

1. Masukkan ulasan asli dan pilih bahasa atau deteksi otomatis. Program menyiapkan teks Inggris.
2. Baca dan, bila perlu, perbaiki teks Inggris. Centang bahwa maknanya sesuai, kemudian jalankan analisis.

Bahasa tersedia mengikuti daftar layanan penerjemah; bukan jaminan seluruh bahasa di dunia atau seluruh variasi slang. Teks asli tidak dibersihkan sebelum dikirim agar tanda baca dan penyangkalan tidak hilang. Pembersihan model dilakukan sesudah teks Inggris diperiksa.

Periksa terutama kata tidak/bukan/belum, perbandingan seperti tidak sebagus harapan, dan kalimat bagus tetapi sering macet. Aplikasi memberi petunjuk untuk beberapa pola tersebut. Petunjuk otomatis belum membuktikan terjemahan mempunyai makna persis sama.

Jika **kuota penerjemah habis**, aplikasi otomatis meneruskan teks asli ke **model langsung tanpa terjemahan**, sesuai pilihan pengguna. Tidak diperlukan konfirmasi terjemahan pada jalur ini. Layar menandai bahwa ketepatan untuk bahasa yang kurang dikenal model bisa lebih rendah. Teks asli tidak disebut sebagai teks Inggris. Jika model sama sekali tidak mengenali pola teksnya, aplikasi tetap memberi peringatan dan tidak membuat jawaban sembarang.

Untuk kesalahan lain, seperti bahasa ambigu, input tidak valid, atau koneksi gagal, pengguna diminta memperbaiki input atau mencoba lagi. Hasil lama dibersihkan ketika ulasan baru disiapkan. Jika model berbeda pendapat, aplikasi menampilkan perbedaannya. Skor tinggi bukan jaminan benar. Sarkasme bukan target utama penanganan ini.

Pilih Inggris jika ulasan sudah berbahasa Inggris; teks tidak dikirim ke penerjemah. Bahasa lain dan deteksi otomatis memerlukan internet, dan teks dikirim ke layanan yang tercantum pada halaman.

Pilihan gratis sekarang memakai **MyMemory**, menggantikan jalur Google gratis yang menolak permintaan 429/403. Deteksi bahasa awal dilakukan secara lokal. Jika bahasa ambigu, pengguna diminta memilih bahasa asal. Teks asli dikirim ke MyMemory hanya ketika menyiapkan terjemahan.

Layanan gratis memiliki kuota sekitar 5.000 karakter per hari dan batas 500 byte per permintaan. Program membagi teks berdasarkan kalimat utuh; kalimat terlalu panjang ditolak dengan petunjuk yang jelas, bukan dipotong diam-diam. Kuota dan batas ini mengikuti [ketentuan MyMemory](https://mymemory.translated.net/doc/usagelimits.php) serta [spesifikasi API](https://mymemory.translated.net/doc/spec.php). Layanan gratis tetap dapat mengalami gangguan atau kehabisan kuota.

Untuk memakai API resmi, aktifkan Google Cloud Translation Basic pada akun Anda, lalu atur kunci secara lokal sebelum menjalankan dashboard:

```powershell
$env:GTA_TRANSLATION_GOOGLE_API_KEY = 'ISI_API_KEY_ANDA_DI_KOMPUTER_SENDIRI'
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```

Jangan masukkan kunci ke kode, laporan, atau chat. Penggunaan API mengikuti kuota dan tarif akun layanan. Jika dashboard sudah berjalan, hentikan instance tersebut lalu jalankan lagi dari terminal yang memuat pengaturan ini. [Dokumentasi Google Cloud Translation](https://docs.cloud.google.com/translate/docs/reference/rest/v2/translate) menjelaskan deteksi bahasa dan penerjemahan ke bahasa tujuan.

**Tidak ada training ulang.** Dataset, pembagian data, model, dan angka eksperimen V3 tidak diubah. Nilai Macro F1 lama belum mengukur ketepatan terjemahan maupun ketepatan alur baru ini. Model bisa tetap salah walaupun terjemahan benar.

Tes fungsi menggunakan respons penerjemah terkontrol agar dapat memeriksa penanganan gagal, penyangkalan, konfirmasi, koreksi teks, dan perbedaan model. Hasilnya tersedia di `reports/v3/translation_test_log.txt`. Percobaan layanan sungguhan dicatat terpisah di `reports/v3/translation_live_examples.json`; contoh buatan tersebut bukan pengukuran akurasi semua bahasa.


### Status pemeriksaan fitur bahasa

**35 tes otomatis lulus**. Alur dua tahap lulus pada server nyata, termasuk satu contoh terjemahan Indonesia sampai prediksi. Terjemahan online telah berhasil diuji pada contoh nyata beberapa bahasa. API resmi belum diuji dengan kunci nyata. Kelulusan tes fungsi tidak disamakan dengan jaminan kesetaraan makna.
