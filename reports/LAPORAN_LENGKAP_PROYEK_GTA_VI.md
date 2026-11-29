# Laporan lengkap analisis sentimen ulasan GTA VI

**Versi aplikasi saat ini: V3.** Laporan menggunakan bahasa sederhana dan hasil program yang benar-benar tersedia. Angka model tidak dibuat-buat.

## Ringkasan

Proyek ini membaca ulasan lalu memperkirakan kategorinya: **Negative, Neutral, atau Positive**. Dataset awal memiliki **51.385 ulasan**. Setelah pembersihan, versi terbaru memakai **50.589 ulasan**.

Tiga model utama yang dibandingkan adalah Naive Bayes, Logistic Regression, dan SVM. V3 juga menyediakan gabungan SVM dan Logistic Regression.

**Logistic Regression menjadi pilihan utama dalam perbandingan tiga model yang memakai ujian sama**, dengan Macro F1 **70,36%**. Pada ujian V3, **model gabungan memiliki Macro F1 tertinggi, 71,08%**. Perbedaan cara pengujian dan batas hasilnya dijelaskan di bawah.

Macro F1 bukan persentase jawaban benar. Ukuran ini membantu melihat keseimbangan model pada ketiga kategori. Persentase jawaban benar disebut accuracy.

## Isi laporan

1. Tujuan dan batas proyek.
2. Dataset dan pemeriksaan awal.
3. Pembentukan kategori sentimen.
4. Pembersihan teks dan hasil tiap tahap.
5. Pembagian data serta cara model membaca teks.
6. Model dan hasil eksperimen.
7. Kesalahan serta perkembangan antarversi.
8. Dashboard dan pengujian.
9. Kesimpulan, keterbatasan, saran, dan petunjuk penggunaan.

## 1. Tujuan dan batas proyek

Membaca puluhan ribu ulasan satu per satu membutuhkan waktu. Program membantu melihat gambaran penilaian dan mengelompokkan ulasan baru berdasarkan pola teks yang dipelajari.

Tujuan proyek adalah memahami dataset, menyiapkan teks, membandingkan tiga metode, menilai hasilnya, serta menyajikan aplikasi interaktif. Penelitian juga memeriksa kesalahan agar model tidak dipilih hanya karena satu angka terlihat tinggi.

Pertanyaan penelitian mencakup kualitas data, cara membentuk kategori dari rating, cara menyiapkan teks, model dengan hasil paling seimbang, dan jenis kategori yang masih sulit dikenali.

Model memprediksi **kategori berdasarkan rating**, bukan membaca pikiran pengguna. Satu ulasan bisa memuat kritik dan pujian sekaligus. Proyek belum memberikan kategori terpisah untuk cerita, grafis, atau performa. Kemampuan memahami sarkasme dan semua bahasa belum dibuktikan.

## 2. Dataset dan pemeriksaan awal

### Asal data

Sumber yang dicatat pemilik proyek adalah dataset Kaggle **GTA VI User Reviews**, milik `ektarr`. Laporan menggunakan salinan lokal yang tersedia. Versi unduhan, cara pengumpulan, keaslian seluruh ulasan, serta ketentuan penggunaan datanya belum diperiksa secara independen dalam pekerjaan ini.

Judul dan tanggal dalam file tidak otomatis membuktikan bahwa seluruh teks berasal dari pengalaman bermain asli. Kesimpulan dibatasi pada isi dataset yang diberikan.

### Kolom yang tersedia

| Kolom | Arti sederhana | Dipakai untuk |
| --- | --- | --- |
| platform | Platform yang tercatat | Melihat distribusi platform |
| review_id | Penanda dari sumber | Memeriksa kemungkinan ulasan berulang |
| published_date | Tanggal yang tercatat | Melihat rentang waktu |
| score | Rating 0–10 | Membentuk kategori jawaban |
| review_text | Isi ulasan | Bahan yang dibaca model |

Raw atau data awal belum memiliki kategori sentimen. Tanggal yang tercatat berada pada **19–24 November 2026**. Ini adalah isi file, bukan verifikasi waktu pengumpulan dari luar.

### Kualitas data awal

| Pemeriksaan | Hasil |
| --- | ---: |
| Jumlah ulasan | 51.385 |
| Jumlah kolom | 5 |
| Bagian kosong pada kelima kolom | 0 |
| Baris yang sama seluruh isinya | 0 |
| Ulasan tambahan dengan ID sama | 1.156 |
| Ulasan tambahan dengan teks sama | 651 |
| Rating tersedia | Semua integer 0–10 |

ID sama belum tentu berarti ulasan sama. Ada ID yang muncul pada platform berbeda dengan teks atau rating berbeda. Di antara kelompok ID berulang, 613 memiliki teks berbeda dan 160 mempunyai rating berbeda. Menghapus hanya berdasarkan ID dapat membuang informasi yang masih berguna.

### Sebaran rating

| Rating | Jumlah | Persentase dari data awal |
| --- | --- | --- |
| 0 | 14956 | 29,11% |
| 1 | 4167 | 8,11% |
| 2 | 2594 | 5,05% |
| 3 | 2186 | 4,25% |
| 4 | 2234 | 4,35% |
| 5 | 1657 | 3,22% |
| 6 | 1080 | 2,10% |
| 7 | 1107 | 2,15% |
| 8 | 1198 | 2,33% |
| 9 | 2109 | 4,10% |
| 10 | 18097 | 35,22% |

Rating 10 dan 0 paling banyak muncul. Data menunjukkan banyak penilaian sangat tinggi dan sangat rendah, tetapi belum menjelaskan penyebabnya. Klaim bot atau kampanye penilaian tertentu memerlukan bukti tambahan.

### Sebaran platform

| Platform | Data awal | Data terbaru setelah pembersihan |
| --- | ---: | ---: |
| PlayStation 5 | 46.317 | 45.852 |
| Xbox Series X | 5.068 | 4.737 |

Mayoritas berasal dari PlayStation 5. Hasil keseluruhan bisa lebih mencerminkan pola pada platform tersebut.

### Panjang ulasan dan kata yang sering muncul

Pada teks bersih terbaru, median panjangnya **39 kata berdasarkan spasi**. Separuh ulasan panjangnya tidak lebih dari nilai tersebut. Rata-ratanya **75,26 kata**, dengan kisaran 2–1.019 kata. Ulasan panjang membuat rata-rata lebih tinggi daripada median.

Contoh kata terbanyak adalah `the` 158.010 kali, `a` 94.960 kali, `and` 94.357 kali, `is` 87.261 kali, dan `game` 68.355 kali. Kata `not` muncul 44.567 kali. Kata sering muncul belum tentu paling menentukan prediksi.

Pemisahan spasi belum cocok untuk semua bahasa. Data belum memiliki penanda bahasa yang diperiksa kebenarannya, sehingga laporan tidak mengarang persentase bahasa.

## 3. Cara memberi kategori sentimen

| Rating | Kategori | Makna dalam proyek |
| --- | --- | --- |
| 0–4 | Negative | Kelompok rating rendah |
| 5–7 | Neutral | Kelompok rating menengah |
| 8–10 | Positive | Kelompok rating tinggi |

Ini adalah aturan penelitian agar proses konsisten. Bukan berarti semua teks dengan rating 5–7 pasti netral menurut setiap pembaca. Kategori belum diperiksa manusia satu per satu.

Rating di luar rentang, pecahan, dan nilai tidak valid ditolak. Nilai tidak dibulatkan diam-diam.

**Rating tidak menjadi bahan prediksi.** Ibarat ujian, rating adalah dasar jawaban yang benar, sehingga tidak boleh diberikan sebagai petunjuk jawaban kepada model. Model hanya membaca teks.

### Jumlah setiap kategori

| Kategori | Data awal berdasarkan rating | Data terbaru | Persentase terbaru |
| --- | --- | --- | --- |
| Negative | 26137 | 25694 | 50,79% |
| Neutral | 3844 | 3789 | 7,49% |
| Positive | 21404 | 21106 | 41,72% |

Neutral hanya sekitar **7,49%**. Jumlah yang sedikit membuat kategori ini lebih sulit dipelajari dan menjadi alasan untuk tidak menilai model dari accuracy saja.

## 4. Pembersihan teks dan hasil setiap tahap

Prosesnya meliputi memeriksa data kosong, memeriksa pasangan platform dan ID, membuang teks sama persis, membersihkan alamat situs/kode tampilan web, mengubah huruf kecil, merapikan spasi, dan menyaring teks terlalu pendek. Kata penyangkalan seperti `not` dipertahankan agar makna tidak terbalik.

Contoh dari fungsi program:

```text
Sebelum: I don't like this game! Visit https://example.com 10/10
Sesudah: i do not like this game visit
```

`don't` menjadi `do not`; penyangkalan tetap ada. Alamat situs dan angka berdiri sendiri dibuang.

| Tahap versi terbaru | Jumlah tersisa | Dibuang pada tahap ini |
| --- | ---: | ---: |
| Data awal | 51.385 | — |
| Memeriksa bagian kosong | 51.385 | 0 |
| Memeriksa pasangan platform dan ID | 51.385 | 0 |
| Membuang teks sama persis | 50.734 | 651 |
| Membersihkan dan menyaring teks terlalu pendek | 50.589 | 145 |

Total **796 ulasan** dikeluarkan. Data akhir memiliki tujuh kolom: lima kolom asli ditambah teks bersih dan kategori. Tidak ditemukan bagian kosong pada ketujuh kolom.

Ada **101 kelebihan teks yang menjadi sama setelah pembersihan**. Saat membagi data, teks sama ditempatkan bersama agar tidak menjadi bahan belajar dan soal ujian sekaligus.

### Keterbatasan pembersihan

Ulasan satu kata bisa tetap bermakna. Aturan minimum dua potongan teks berdasarkan spasi dapat membuang ulasan valid, terutama pada bahasa tanpa banyak spasi. Penghapusan emoji dan tanda baca juga dapat membuang petunjuk emosi. Pembersihan perlu dinilai dari dampaknya, bukan dianggap selalu membantu.

## 5. Data belajar dan data ujian

Data belajar membantu model mengenali pola. Data ujian digunakan untuk memeriksa jawaban setelah pelatihan terakhir. V3 memakai **40.471 ulasan belajar dan 10.118 ulasan ujian**.

| Kategori | Belajar | Ujian |
| --- | ---: | ---: |
| Negative | 20.555 | 5.139 |
| Neutral | 3.031 | 758 |
| Positive | 16.885 | 4.221 |
| Total | 40.471 | 10.118 |

Pemeriksaan menemukan **nol teks bersih identik yang melintasi kedua sisi**. Namun teks mirip, penulis sama, dan penggunaan sebagian data pada pemilihan pengaturan terdahulu masih membatasi kemandirian ujian V3.

## 6. Cara komputer membaca teks

Komputer memerlukan angka. Proyek memakai **TF-IDF**, yaitu cara mengubah kata dan potongan huruf menjadi angka. Kata yang muncul hampir di semua ulasan biasanya kurang membantu membedakan kategori.

V3 memakai kata, pasangan kata, dan potongan huruf. Pasangan `not good` dapat memberi informasi berbeda dari `good` saja. Potongan huruf membantu menangkap variasi penulisan, tetapi belum menyelesaikan semua bahasa atau konteks.

Terdapat **55.000 ciri teks**: maksimal 25.000 ciri kata/pasangan kata dan 30.000 ciri potongan huruf. Semua model V3 menerima bahan angka yang sama.

Aturan pengubahan teks dipelajari pada data belajar, lalu digunakan pada ujian dan input baru pengguna. Ada **23 ulasan belajar dan 8 ulasan ujian** yang tidak menghasilkan ciri dikenal. Delapan ulasan ujian tetap dihitung agar angka hasil tidak diperbaiki dengan membuang kasus sulit. Untuk input baru, aplikasi memberi peringatan jika teks tidak dapat dikenali.

## 7. Model yang dibandingkan

### Naive Bayes

Memperkirakan kategori dari pola kemunculan kata. Menjadi pembanding sederhana dan cepat. Pada proyek ini, kelemahan utamanya adalah Neutral.

### Logistic Regression

Mempelajari hubungan ciri teks dengan kategori. Neutral diberi perhatian lebih besar saat belajar karena jumlahnya sedikit. Model ini menjadi pilihan utama pada perbandingan tiga model dengan ujian yang disamakan.

### SVM

Mencari batas pembeda antar kategori. Pada V3, skor SVM disesuaikan melalui kalibrasi agar bisa digabungkan dengan model lain. Penyesuaian ini berbeda dari SVM biasa pada perbandingan V1–V2.

### Gabungan SVM dan Logistic Regression

Dua model memberikan penilaian lalu digabungkan. Porsi SVM satu bagian dan Logistic Regression dua bagian. Skor Neutral disesuaikan lagi. Naive Bayes tidak menjadi bagian model gabungan.

Pengaturan dipilih melalui percobaan di bagian training V3, tetapi pemeriksaan internalnya masih memiliki batas. Perlakuan penyeimbangan kategori juga tidak persis sama antaralgoritma. Maka hasil adalah perbandingan model beserta pengaturannya, bukan nama algoritma saja.

### Waktu belajar yang tercatat

| Model | Waktu belajar |
| --- | --- |
| Naive Bayes | 0,13 detik |
| Logistic Regression | 10,76 detik |
| SVM | 16,32 detik |
| Gabungan SVM + Logistic Regression | 27,53 detik |

Waktu berasal dari perangkat saat eksperimen dijalankan. Belum termasuk seluruh pencarian pengaturan dan persiapan data. Perangkat lain dapat memberi waktu berbeda. Penulisan laporan serta pembersihan kode tidak melatih ulang model.

## 8. Membaca hasil versi terbaru

- **Accuracy:** bagian jawaban benar dari seluruh ulasan ujian.
- **Precision:** ketika model memilih suatu kategori, seberapa sering pilihannya benar.
- **Recall:** dari ulasan yang sebenarnya termasuk suatu kategori, berapa banyak yang ditemukan.
- **F1:** ringkasan keseimbangan precision dan recall.
- **Macro F1:** rata-rata F1 ketiga kategori dengan perhatian setara pada setiap kategori.

Precision dan recall tabel utama juga merupakan rata-rata dengan perhatian setara untuk ketiga kategori. Semakin tinggi biasanya semakin baik, tetapi setiap ukuran menjawab pertanyaan berbeda.

### Hasil 10.118 ulasan ujian V3

| Model | Accuracy | Precision rata-rata | Recall rata-rata | Macro F1 |
| --- | --- | --- | --- | --- |
| Gabungan SVM + Logistic Regression | 85,05% | 70,96% | 71,20% | 71,08% |
| Logistic Regression | 84,41% | 70,43% | 71,51% | 70,89% |
| SVM | 86,86% | 74,40% | 64,54% | 64,27% |
| Naive Bayes | 80,18% | 60,04% | 58,93% | 58,00% |

![Perbandingan model terbaru](v3/figures/model_comparison.png)

Sebagai pembanding sederhana, program yang selalu menjawab Negative mendapat accuracy **50,79%** dan Macro F1 **22,46%**. Semua model melampaui pembanding tersebut.

### Rincian setiap kategori

| Model | Kategori | Precision | Recall | F1 | Jumlah ulasan sebenarnya |
| --- | --- | --- | --- | --- | --- |
| Naive Bayes | Negative | 81,01% | 85,83% | 83,35% | 5139 |
| Naive Bayes | Neutral | 17,54% | 3,96% | 6,46% | 758 |
| Naive Bayes | Positive | 81,56% | 86,99% | 84,19% | 4221 |
| Logistic Regression | Negative | 88,00% | 86,30% | 87,14% | 5139 |
| Logistic Regression | Neutral | 32,03% | 37,73% | 34,65% | 758 |
| Logistic Regression | Positive | 91,28% | 90,50% | 90,89% | 4221 |
| SVM | Negative | 85,72% | 93,58% | 89,48% | 5139 |
| SVM | Neutral | 48,18% | 6,99% | 12,21% | 758 |
| SVM | Positive | 89,29% | 93,03% | 91,12% | 4221 |
| Gabungan SVM + Logistic Regression | Negative | 87,92% | 87,55% | 87,73% | 5139 |
| Gabungan SVM + Logistic Regression | Neutral | 33,89% | 35,09% | 34,48% | 758 |
| Gabungan SVM + Logistic Regression | Positive | 91,08% | 90,97% | 91,03% | 4221 |

### Tabel jawaban benar dan salah

Tabel ini biasa disebut confusion matrix. **Baris menunjukkan kategori sebenarnya, kolom menunjukkan jawaban model.** Angka pada diagonal adalah jawaban benar. Baris Neutral dan kolom Negative berarti ulasan Neutral dijawab Negative.

#### Naive Bayes

| Sebenarnya / Jawaban | Negative | Neutral | Positive |
| --- | --- | --- | --- |
| Negative | 4411 | 95 | 633 |
| Neutral | 531 | 30 | 197 |
| Positive | 503 | 46 | 3672 |

#### Logistic Regression

| Sebenarnya / Jawaban | Negative | Neutral | Positive |
| --- | --- | --- | --- |
| Negative | 4435 | 453 | 251 |
| Neutral | 358 | 286 | 114 |
| Positive | 247 | 154 | 3820 |

#### SVM

| Sebenarnya / Jawaban | Negative | Neutral | Positive |
| --- | --- | --- | --- |
| Negative | 4809 | 36 | 294 |
| Neutral | 528 | 53 | 177 |
| Positive | 273 | 21 | 3927 |

#### Gabungan SVM + Logistic Regression

| Sebenarnya / Jawaban | Negative | Neutral | Positive |
| --- | --- | --- | --- |
| Negative | 4499 | 387 | 253 |
| Neutral | 369 | 266 | 123 |
| Positive | 249 | 132 | 3840 |

| Model | Jawaban benar | Jawaban salah |
| --- | --- | --- |
| Naive Bayes | 8113 | 2005 |
| Logistic Regression | 8541 | 1577 |
| SVM | 8789 | 1329 |
| Gabungan SVM + Logistic Regression | 8605 | 1513 |

## 9. Makna hasil dan kesalahan yang sering terjadi

### Mengapa accuracy SVM tertinggi tetapi tidak dipilih dari Macro F1?

Accuracy SVM V3 **86,86%**, tetapi hanya mengenali **53 dari 758 ulasan Neutral**. Recall Neutral hanya **6,99%**. Sebanyak 528 Neutral menjadi Negative dan 177 menjadi Positive.

Karena Neutral sedikit, kesalahan itu tidak terlalu menurunkan accuracy keseluruhan. Macro F1 memberi perhatian setara kepada Neutral, sehingga kelemahannya lebih terlihat.

### Apakah model gabungan lebih baik?

Pada ujian V3 sama, gabungan mempunyai Macro F1 **71,08%**, sedangkan LR **70,89%**. Selisihnya **0,19 poin persentase**. Accuracy gabungan lebih tinggi sekitar **0,63 poin persentase**, dengan **64 kesalahan lebih sedikit**.

Namun F1 Neutral gabungan **34,48%**, sedikit di bawah LR **34,65%**. Gabungan memberi nilai keseluruhan lebih tinggi pada percobaan ini, tetapi tidak menang di semua kategori. Selisih kecil ini belum membuktikan gabungan selalu lebih baik pada data lain.

### Mengapa Neutral sulit?

Yang terbukti adalah jumlah Neutral kecil dan kategorinya sering tertukar. Pada gabungan, 266 Neutral dikenali benar, 369 dijawab Negative, dan 123 dijawab Positive.

Belum dapat dipastikan penyebabnya sarkasme, bahasa tertentu, ulasan campuran, atau rating yang tidak sesuai teks. Menentukan penyebab perlu pemeriksaan manusia. Dugaan tidak diperlakukan sebagai hasil penelitian.

## 10. Perkembangan dari versi awal

V1 membangun dasar klasifikasi dan memperbaiki pembagian yang sempat berisi teks sama pada belajar dan ujian. V2 memperbaiki pembacaan karakter dan menambahkan potongan huruf.

Percobaan V2 awal memiliki perubahan kumpulan data dan masalah riwayat pemilihan pengaturan. Karena itu, dibuat perbandingan V1–V2 yang memakai **49.981 ulasan sama**, terdiri dari **39.985 belajar dan 9.996 ujian**.

| Model | Macro F1 V1 | Macro F1 V2 | Kenaikan |
| --- | --- | --- | --- |
| Naive Bayes | 57,26% | 58,20% | +0,94 poin |
| Logistic Regression | 69,85% | 70,36% | +0,51 poin |
| SVM | 68,12% | 69,60% | +1,48 poin |

Ketiganya naik pada Macro F1. SVM meningkat paling besar, tetapi LR tetap tertinggi. Kenaikan LR **0,51 poin persentase** masih kecil; pemeriksaan tambahan belum cukup kuat untuk memastikan kenaikan berlaku pada data lain.

Peningkatan juga memiliki tradeoff: accuracy Naive Bayes turun dari 82,11% ke 80,68%, dan F1 Neutral LR turun dari 35,48% ke 33,60%. Skor keseluruhan naik bukan berarti semua kemampuan naik.

V3 menggabungkan SVM dan LR, tetapi memakai **50.589 ulasan dengan pembagian berbeda**. Maka **70,36% pada V2 dan 71,08% pada V3 bukan hasil ujian yang sama**. Selisihnya tidak boleh langsung disebut peningkatan yang terbukti adil.

V3 juga memakai pembagian V2 awal yang sebagian ulasan ujiannya pernah ikut pemilihan pengaturan sebelumnya. Pada percobaan internal V3, persiapan angka teks telah membaca seluruh data belajar sebelum dibagi menjadi kelompok pemeriksaan kecil. Artinya, pemisahan bahan belajar dan bahan pemeriksaan belum sepenuhnya ketat.

Analogi sederhananya, soal ujian serta cara menyusun bahan belajar belum sepenuhnya terpisah dari proses mencari pengaturan terbaik. Angka hasil tetap nyata, tetapi ujian baru yang independen masih dibutuhkan.

[Ringkasan perkembangan versi](PROGRES_PERKEMBANGAN_VERSI.md).

## 11. Dashboard dan pengujian aplikasi

Dashboard dibuat dengan Streamlit, alat Python untuk menampilkan data serta formulir interaktif.

| Halaman | Isi atau kegunaan |
| --- | --- |
| Ringkasan | Tujuan proyek, jumlah data, dan nilai tertinggi |
| Eksplorasi data | Distribusi rating, kategori, platform, dan panjang ulasan |
| Perbandingan model | Nilai model dalam tabel dan grafik |
| Evaluasi model | Kategori yang benar dan sering tertukar |
| Prediksi ulasan | Mengetik ulasan baru dan memilih model |

Untuk ulasan baru, pengguna menyiapkan dan memeriksa teks Inggris terlebih dahulu. Setelah dikonfirmasi, program membersihkan teks Inggris, mengubahnya menjadi angka dengan aturan tersimpan, meminta jawaban model, lalu menampilkan kategori serta skor pendukung. **Model tidak belajar ulang pada setiap klik.**

Skor tinggi tidak menjamin jawaban benar. Kategori mengikuti rating penelitian, bukan kepastian penilaian sentimen manusia.

Sebelum pembersihan kode, seluruh **16 tes lulus** dan lima halaman berhasil diperiksa pada server nyata. Semua 10.118 prediksi per model juga cocok dengan file hasil eksperimen.

Setelah pembersihan, pengujian dijalankan kembali. Hasil terbaru tersedia pada [log tes](v3/cleanup_test_log.txt), [pemeriksaan model](v3/cleanup_evaluation.json), dan [pemeriksaan server](v3/cleanup_live_checks.json). Pemeriksaan meliputi pemuatan model, prediksi, penolakan input tidak valid, perpindahan halaman, serta kesesuaian tabel.

Pemeriksaan fungsi belum menggantikan penilaian visual pengguna pada berbagai ukuran layar.

## 12. Hasil setiap tahap pengerjaan

| Tahap | Pekerjaan | Hasil |
| --- | --- | --- |
| Mengenali data | Memeriksa kolom, rating, bagian kosong | 51.385 ulasan, lima kolom; tidak ada bagian kosong |
| Membersihkan | Membuang teks berulang dan terlalu pendek | 50.589 ulasan terbaru |
| Memberi kategori | Mengelompokkan rating | Negative 25.694, Neutral 3.789, Positive 21.106 |
| Membagi data | Memisahkan belajar dan ujian | 40.471 belajar, 10.118 ujian |
| Menyiapkan angka | Mengubah teks melalui TF-IDF | 55.000 ciri kata dan huruf |
| Melatih model | Mempelajari pola | Tiga model utama dan satu gabungan tersimpan |
| Menilai hasil | Menghitung jawaban dan keseimbangan kelas | LR pilihan utama tiga model; gabungan tertinggi pada V3 |
| Menampilkan hasil | Membuat dashboard | Lima halaman aplikasi |
| Memeriksa aplikasi | Mencocokkan hasil dan interaksi | Tes otomatis serta server nyata |
| Merapikan proyek | Menghapus jalur percobaan lama | Kode aktif V3, riwayat dijelaskan melalui dokumen |

## 13. Kesimpulan penelitian

**Untuk perbandingan Naive Bayes, Logistic Regression, dan SVM, Logistic Regression menjadi pilihan utama berdasarkan Macro F1 pada ujian yang disamakan.** Nilainya **70,36%**, dibanding SVM **69,60%** dan NB **58,20%**.

**Untuk percobaan terbaru yang memasukkan gabungan, gabungan SVM dan LR mendapat nilai tertinggi pada ujian V3 yang tersedia:** Macro F1 **71,08%**, accuracy **85,05%**.

Dua kesimpulan ini tidak bertentangan. Pertama membandingkan tiga metode pada ujian yang disamakan; kedua melaporkan pengembangan tambahan dengan kumpulan data dan batas pemeriksaan berbeda.

### Paragraf siap dipakai dalam laporan

> Penelitian ini mengelompokkan teks ulasan menjadi tiga kategori berdasarkan rating pengguna. Pada perbandingan yang memakai data belajar dan data uji sama, Logistic Regression memperoleh Macro F1 tertinggi sebesar 70,36%, diikuti SVM sebesar 69,60% dan Naive Bayes sebesar 58,20%. Logistic Regression dipilih sebagai model utama karena memberikan keseimbangan hasil lebih baik pada ketiga kategori. Pengembangan V3 melalui gabungan SVM dan Logistic Regression memperoleh Macro F1 71,08% pada percobaan terbaru. Hasil V3 masih perlu diperiksa pada data baru yang benar-benar terpisah sebelum disimpulkan sebagai peningkatan yang pasti. Neutral tetap menjadi kategori yang paling perlu diperbaiki.

Proyek menghasilkan pengolahan teks, perbandingan berdasarkan hasil nyata, model tersimpan, serta aplikasi untuk membaca hasil dan mencoba ulasan baru. Proyek juga menunjukkan bahwa kualitas data serta cara menguji sama pentingnya dengan pilihan model.

## 14. Keterbatasan dan saran

Keterbatasan utama adalah kategori yang belum diperiksa manusia, Neutral yang sedikit, dominasi satu platform, rentang tanggal singkat, dan kemungkinan hilangnya informasi saat cleaning. Asal lengkap dataset, ulasan mirip, serta identitas penulis juga perlu diperiksa lebih jauh.

V3 masih terpengaruh penggunaan sebagian data pada pemilihan pengaturan terdahulu. Nilai tertinggi pada satu percobaan belum menjamin hasil sama pada kumpulan ulasan lain.

Prioritas berikutnya adalah pemeriksaan contoh ulasan oleh manusia, terutama Neutral, lalu menyediakan ujian baru yang dikunci sebelum memilih pengaturan model. Pemisahan sebaiknya mempertimbangkan penulis dan teks sangat mirip. Setelah kualitas data serta ujian lebih kuat, model yang lebih rumit boleh dibandingkan pada ujian sama.

## 15. Susunan proyek setelah dirapikan

| Bagian | Isi yang digunakan |
| --- | --- |
| data/raw | Data awal |
| data/processed/v2 | Data bersih dan angka teks yang masih dipakai V3 |
| models/v2/tfidf_vectorizer.pkl | Pengubah teks menjadi angka untuk V3 |
| models/v3 | Empat model terbaru |
| src | Pembersihan bersama, model, prediksi, pemeriksaan, serta proses V3 |
| dashboard | Aplikasi lima halaman |
| notebooks | Penjelasan lima tahap dari hasil V3 |
| reports | Laporan serta bukti hasil |
| tests | Pemeriksaan versi aktif |

Nama v2 pada data dan pengubah teks tetap ada karena dibutuhkan V3. Ini bukan berarti aplikasi menjalankan ulang skrip percobaan V2. Hasil lama disimpan sebagai bukti sejarah; kode percobaannya sudah dibersihkan.

## 16. Cara menjalankan

Dari folder proyek pada PowerShell:

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```

Buka alamat yang ditampilkan, biasanya http://localhost:8501. Jika dashboard sudah berjalan, cukup buka alamat tersebut.

Memeriksa hasil tersimpan tanpa training ulang:

```powershell
.\.venv\Scripts\python.exe -B -m src.evaluate
```

Memeriksa aplikasi secara otomatis:

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

Tidak perlu melatih ulang untuk menggunakan aplikasi. Proses V3 dilindungi agar hasil yang tersedia tidak tertimpa secara tidak sengaja.

## 17. Kamus istilah sederhana

| Istilah | Arti |
| --- | --- |
| Dataset | Kumpulan data ulasan |
| Preprocessing | Menyiapkan dan membersihkan data |
| Label | Kategori jawaban yang dipakai belajar dan menilai |
| Training | Model mempelajari contoh |
| Testing | Memeriksa jawaban model |
| TF-IDF | Mengubah teks menjadi angka |
| Fitur | Ciri teks untuk perhitungan model |
| Accuracy | Bagian jawaban benar dari seluruh ujian |
| Macro F1 | Ukuran keseimbangan hasil semua kategori |
| Ensemble | Gabungan beberapa model |
| Kalibrasi | Penyesuaian cara skor model dinyatakan |
| Data leakage | Informasi ujian ikut memengaruhi belajar atau pemilihan model |
| Dashboard | Halaman aplikasi untuk membaca hasil dan mencoba prediksi |

## 18. Bukti angka dan sumber

- [Audit dataset](dataset_audit.json).
- [Perbandingan V1–V2](v2_controlled/version_comparison.csv).
- [Hasil terkontrol](v2_controlled/evaluation.json).
- [Hasil V3](v3/evaluation.json) dan [prediksi setiap ulasan](v3/predictions.csv).
- [Riwayat versi](PROGRES_PERKEMBANGAN_VERSI.md).
- [Petunjuk aplikasi](../README.md).

Identitas penulis, institusi, pembimbing, daftar pustaka, dan screenshot dapat disesuaikan dengan pedoman kampus. Laporan tidak membuat rujukan atau hasil eksperimen yang belum diperiksa.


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
