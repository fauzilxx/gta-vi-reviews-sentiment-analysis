# Perkembangan proyek dari versi ke versi

Dokumen ini menjelaskan apa yang berubah, apa hasilnya, dan apa yang belum dapat disimpulkan. Kode percobaan lama sudah dibersihkan. Bukti hasil tetap disimpan agar angka dapat diperiksa kembali.

## 1. Versi awal: membangun dasar

Proyek dimulai dengan membersihkan data dan mencoba tiga model: Naive Bayes, Logistic Regression, dan SVM. Setelah pembersihan, tersedia 49.981 ulasan.

Pada pembagian pertama, ditemukan **12 teks ujian yang juga ada pada data belajar**. Ini seperti siswa mendapat soal ujian yang pernah dipakai untuk belajar. Nilainya bisa terlihat lebih baik daripada kemampuan sebenarnya.

Pembagian diperbaiki dengan menempatkan teks yang sama pada sisi yang sama. Hasil V1 yang dibandingkan di bawah berasal dari pembagian yang telah diperbaiki.

## 2. V1 ke V2: memperbaiki cara membaca teks

V1 terutama membaca kata dan pasangan kata. V2 menambahkan potongan huruf serta memperbaiki penanganan karakter berbagai bahasa. Dengan potongan huruf, beberapa variasi penulisan masih dapat memiliki ciri yang sama.

Percobaan V2 awal memakai kumpulan dan pembagian data baru. Setelah diperiksa, sebagian data ujinya pernah ikut dalam pemilihan pengaturan model sebelumnya. Karena itu, nilai percobaan awal tidak dipakai sebagai bukti peningkatan yang pasti.

Dibuatlah **V2 dengan perbandingan yang disamakan**, disebut `v2_controlled` pada folder proyek. V1 dan V2 ini memakai **49.981 ulasan yang sama**, dengan **39.985 untuk belajar dan 9.996 untuk ujian**.

### Hasil pada ujian yang sama

Macro F1 membantu menilai keseimbangan model pada ketiga kategori. Semakin tinggi umumnya semakin baik. Nilai ini berbeda dari persentase jawaban benar.

| Model | Macro F1 V1 | Macro F1 V2 | Kenaikan |
| --- | --- | --- | --- |
| Naive Bayes | 57,26% | 58,20% | +0,94 poin |
| Logistic Regression | 69,85% | 70,36% | +0,51 poin |
| SVM | 68,12% | 69,60% | +1,48 poin |

Ketiga model naik pada Macro F1. SVM mengalami kenaikan terbesar, tetapi Logistic Regression tetap mempunyai nilai akhir tertinggi.

Namun, tidak semua bagian membaik. Accuracy Naive Bayes turun dari **82,11% ke 80,68%**. F1 Neutral Logistic Regression turun dari **35,48% ke 33,60%**, walaupun nilai gabungannya naik. Jadi, kenaikan satu ukuran tidak berarti semua kemampuan meningkat.

Kenaikan Logistic Regression **0,51 poin persentase** masih kecil. Pemeriksaan tambahan menunjukkan belum cukup bukti untuk memastikan kenaikan akan selalu muncul pada data lain.

## 3. V3: menggabungkan dua model

V3 menyesuaikan skor keluaran SVM melalui proses yang disebut kalibrasi, kemudian menggabungkan penilaian SVM dan Logistic Regression. Sederhananya, dua model memberikan penilaian lalu menghasilkan satu keputusan bersama. Porsi Logistic Regression lebih besar.

V3 menggunakan **50.589 ulasan**, dengan **40.471 untuk belajar dan 10.118 untuk ujian**. Ini berbeda dari ujian V1–V2 di atas. Selisih nilai antarujian berbeda tidak otomatis membuktikan peningkatan.

### Hasil pada ujian V3 yang sama

| Model | Accuracy | Precision rata-rata | Recall rata-rata | Macro F1 |
| --- | --- | --- | --- | --- |
| Gabungan SVM + Logistic Regression | 85,05% | 70,96% | 71,20% | 71,08% |
| Logistic Regression | 84,41% | 70,43% | 71,51% | 70,89% |
| SVM | 86,86% | 74,40% | 64,54% | 64,27% |
| Naive Bayes | 80,18% | 60,04% | 58,93% | 58,00% |

Gabungan mendapat Macro F1 **71,08%**, dibanding Logistic Regression **70,89%**. Selisihnya **0,19 poin persentase**, dengan **64 kesalahan lebih sedikit** dari 10.118 ulasan ujian.

Tetapi F1 Neutral gabungan **34,48%**, sedikit di bawah Logistic Regression **34,65%**. Gabungan belum menang pada semua ukuran.

### Mengapa hasil V3 masih perlu dibatasi?

V3 memakai kembali pembagian dari V2 awal. Sebagian ulasan ujian pernah terlibat dalam pemilihan pengaturan sebelumnya. Cara memeriksa pengaturan di bagian data belajar juga belum sepenuhnya memisahkan persiapan teks dari kelompok pemeriksaannya.

Artinya, angka V3 memang berasal dari program, tetapi ujiannya belum cukup independen untuk membuktikan kemampuan pada ulasan baru. **V3 merupakan pengembangan yang menjanjikan, bukan bukti bahwa semua masalah sudah selesai.**

## 4. Perbaikan aplikasi dan pembersihan proyek

Lima halaman dashboard dibuat untuk membaca data, membandingkan hasil, melihat kesalahan, dan mencoba ulasan baru. Label prediksi dipisahkan dari skor agar lebih mudah dibaca. Penjelasan skor diperbaiki supaya angka tinggi tidak dianggap jaminan kebenaran.

Sebelum pembersihan kode, **16 tes lulus** dan kelima halaman berhasil diperiksa pada server nyata. Setelah pembersihan, pengujian dijalankan kembali; hasil akhirnya tersedia pada [log pengujian](v3/cleanup_test_log.txt), [pemeriksaan hasil model](v3/cleanup_evaluation.json), dan [pemeriksaan dashboard](v3/cleanup_live_checks.json).

Kode percobaan V1–V2 dihapus. Notebook, tes, dan pemeriksa hasil sekarang mengikuti V3. Data serta pengubah teks dalam folder `v2` tetap disimpan karena masih dibutuhkan V3; nama folder tersebut bukan jalur kode versi lama yang dijalankan kembali.

## 5. Kesimpulan singkat

- **Pilihan utama untuk membandingkan tiga metode penelitian:** Logistic Regression pada perbandingan yang memakai ujian sama.
- **Skor tertinggi pada percobaan terbaru:** gabungan SVM dan Logistic Regression.
- **Prioritas perbaikan:** Neutral, pemeriksaan kategori oleh manusia, dan ujian baru yang benar-benar terpisah.
- **Versi aplikasi sekarang:** V3. Riwayat lama disajikan sebagai perkembangan dan bukti hasil.

[Laporan lengkap](LAPORAN_LENGKAP_PROYEK_GTA_VI.md) · [Petunjuk aplikasi](../README.md).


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
