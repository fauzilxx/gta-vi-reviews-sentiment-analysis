# Panduan menjalankan proyek GTA VI

Panduan ini mengikuti **versi aktif V3** di main. Model sudah tersedia; tidak perlu training ulang atau membangun ulang angka teks.

## 1. Siapkan Git, Git LFS, dan Python

Gunakan Python **3.13.0**, sesuai lingkungan model yang disimpan. Versi Python/paket inti berbeda dapat ditolak oleh pemeriksaan model.

Pastikan perintah berikut tersedia di PowerShell:

```powershell
git --version
git lfs version
py -3.13 --version
```

Jika Python belum tersedia, gunakan [installer Python 3.13.0](https://www.python.org/downloads/release/python-3130/). Git LFS tersedia dari [git-lfs.com](https://git-lfs.com/).

## 2. Ambil proyek beserta berkas besarnya

```powershell
git lfs install
git clone https://github.com/fauzilxx/gta-vi-reviews-sentiment-analysis.git
cd gta-vi-reviews-sentiment-analysis
git lfs pull
```

Dua matriks fitur aktif disimpan melalui Git LFS karena salah satunya sekitar 199 MB. Tunggu unduhan selesai. Jika berkas .npz hanya berisi teks pointer, jalankan git lfs pull lagi sebelum membuka aplikasi.

Matriks sudah disediakan. Tidak perlu menjalankan fit, membuat split baru, atau mengganti checksum.

## 3. Buat lingkungan Python

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Periksa versi Python:

```powershell
.\.venv\Scripts\python.exe --version
```

Hasilnya harus Python 3.13.0. Instalasi baru di semua jenis komputer belum diuji; versi paket inti mengikuti requirements.txt.

## 4. Periksa model dan aplikasi

```powershell
.\.venv\Scripts\python.exe -B -m src.evaluate
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

Pemeriksa hasil membaca **10.118 ulasan uji V3** dan mencocokkan keempat model dengan hasil tersimpan. Pemeriksaan tidak melatih ulang model. Suite saat pengembangan terakhir berisi 35 tes; baca hasil aktual pada komputermu.

Git attributes menjaga byte CSV, JSON, dan kode pembersihan yang diperiksa checksum. Jika ada berkas tidak cocok, ambil ulang berkas asli dari Git/LFS; jangan mengubah manifest untuk menutupi masalah.

## 5. Buka dashboard

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```

Buka http://localhost:8501. Tekan Ctrl+C di terminal untuk menghentikan aplikasi.

Jika port tersebut dipakai:

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py --server.port 8502
```

Lalu buka http://localhost:8502.

## 6. Mencoba ulasan berbagai bahasa

1. Buka halaman Coba prediksi.
2. Pilih bahasa asal atau Deteksi otomatis, lalu masukkan ulasan.
3. Tekan Siapkan teks Inggris.
4. Periksa terjemahan, perbaiki jika perlu, centang konfirmasi, lalu analisis.

Layanan bawaan adalah **MyMemory**. Terjemahan perlu internet dan mengikuti kuota serta batas panjang kalimat. Jika kuota habis, aplikasi otomatis memakai teks asli langsung ke model dan memberi penanda tanpa terjemahan. Kategori bisa kurang tepat pada bahasa yang kurang dikenal model. Jika model sama sekali tidak mengenali pola teks, aplikasi memberi peringatan.

Untuk ulasan Inggris, pilih Inggris agar teks tidak perlu dikirim ke penerjemah. Jika teks campuran sulit dideteksi, pilih bahasa asal secara manual.

## 7. Pilihan Google Cloud Translation

Ini opsional. Jika API resmi sudah aktif dan kamu memiliki kunci, masukkan di terminal sebelum menjalankan aplikasi:

```powershell
$env:GTA_TRANSLATION_GOOGLE_API_KEY = Read-Host 'Tempel API key Google Cloud'
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py --server.port 8502
```

Aplikasi otomatis memilih Google Cloud saat variabel tersebut terisi. Jangan simpan kunci di source, laporan, atau commit. Pengaturan berlaku untuk terminal tersebut. API resmi memakai kuota dan penagihan akunmu; pengujiannya dengan kunci nyata belum dilakukan di proyek ini.

## 8. Lokasi hasil dan dokumentasi

- Model terbaru: models/v3.
- Data serta fitur yang masih dipakai V3: data/processed/v2.
- Pengubah teks menjadi angka: models/v2/tfidf_vectorizer.pkl.
- [Ringkasan perkembangan versi](reports/PROGRES_PERKEMBANGAN_VERSI.md).
- [Laporan lengkap](reports/LAPORAN_LENGKAP_PROYEK_GTA_VI.md).
- Bukti pemeriksaan: reports/v3/translation_verification.json.

Nama folder v2 pada data bukan berarti aplikasi menjalankan kode eksperimen lama. Kode lama telah dihapus; hasil historis yang dibutuhkan untuk perbandingan tetap disimpan.

Audit sampel label dari riwayat remote tetap tersedia di reports/label_alignment_report.md dan src/label_alignment.py. Asal anotasi pada audit tersebut tidak diverifikasi ulang saat penggabungan ini; jangan menganggapnya penilaian manusia untuk seluruh dataset.
