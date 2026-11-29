"""Susun laporan mudah dibaca dari bukti hasil tersimpan; tanpa training."""

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NAMES = {'naive_bayes': 'Naive Bayes', 'logistic_regression': 'Logistic Regression',
         'linear_svm': 'SVM', 'soft_voting_ensemble': 'Gabungan SVM + Logistic Regression'}


def read(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8-sig'))


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '| ' + ' | '.join(['---'] * len(headers)) + ' |']
                     + ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def pct(value):
    return f'{value * 100:.2f}%'.replace('.', ',')


def write_reports():
    latest = read('reports/v3/evaluation.json')
    controlled = read('reports/v2_controlled/evaluation.json')
    audit = read('reports/dataset_audit.json')
    old = pd.read_csv(ROOT / 'reports/v2_controlled/v1_metrics.csv').set_index('model')
    versions = table(['Model', 'Macro F1 V1', 'Macro F1 V2', 'Kenaikan'], [
        [NAMES[name], pct(old.loc[name, 'f1_macro']), pct(controlled['models'][name]['metrics']['f1_macro']),
         f"{100 * (controlled['models'][name]['metrics']['f1_macro'] - old.loc[name, 'f1_macro']):+.2f}".replace('.', ',') + ' poin']
        for name in ['naive_bayes', 'logistic_regression', 'linear_svm']])
    results = table(['Model', 'Accuracy', 'Precision rata-rata', 'Recall rata-rata', 'Macro F1'], [
        [NAMES[name]] + [pct(latest['models'][name]['metrics'][key])
                        for key in ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']]
        for name in latest['ranking_macro_f1']])

    history = '''# Perkembangan proyek dari versi ke versi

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

{versions}

Ketiga model naik pada Macro F1. SVM mengalami kenaikan terbesar, tetapi Logistic Regression tetap mempunyai nilai akhir tertinggi.

Namun, tidak semua bagian membaik. Accuracy Naive Bayes turun dari **82,11% ke 80,68%**. F1 Neutral Logistic Regression turun dari **35,48% ke 33,60%**, walaupun nilai gabungannya naik. Jadi, kenaikan satu ukuran tidak berarti semua kemampuan meningkat.

Kenaikan Logistic Regression **0,51 poin persentase** masih kecil. Pemeriksaan tambahan menunjukkan belum cukup bukti untuk memastikan kenaikan akan selalu muncul pada data lain.

## 3. V3: menggabungkan dua model

V3 menyesuaikan skor keluaran SVM melalui proses yang disebut kalibrasi, kemudian menggabungkan penilaian SVM dan Logistic Regression. Sederhananya, dua model memberikan penilaian lalu menghasilkan satu keputusan bersama. Porsi Logistic Regression lebih besar.

V3 menggunakan **50.589 ulasan**, dengan **40.471 untuk belajar dan 10.118 untuk ujian**. Ini berbeda dari ujian V1–V2 di atas. Selisih nilai antarujian berbeda tidak otomatis membuktikan peningkatan.

### Hasil pada ujian V3 yang sama

{results}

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
'''.replace('{versions}', versions).replace('{results}', results)
    (ROOT / 'reports/PROGRES_PERKEMBANGAN_VERSI.md').write_text(history, encoding='utf-8')

    parts = []

    def add(text):
        parts.append(text.strip())

    add('''# Laporan lengkap analisis sentimen ulasan GTA VI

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
''')
    add(table(['Rating', 'Jumlah', 'Persentase dari data awal'], [
        [rating, audit['raw']['score_counts'][str(rating)], pct(audit['raw']['score_counts'][str(rating)] / 51385)]
        for rating in range(11)]))
    add('''Rating 10 dan 0 paling banyak muncul. Data menunjukkan banyak penilaian sangat tinggi dan sangat rendah, tetapi belum menjelaskan penyebabnya. Klaim bot atau kampanye penilaian tertentu memerlukan bukti tambahan.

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
''')
    add(table(['Kategori', 'Data awal berdasarkan rating', 'Data terbaru', 'Persentase terbaru'], [
        [label, sum(audit['raw']['score_counts'][str(s)] for s in scores), count, pct(count / 50589)]
        for label, scores, count in [('Negative', range(5), 25694), ('Neutral', range(5, 8), 3789),
                                    ('Positive', range(8, 11), 21106)]]))
    add('''Neutral hanya sekitar **7,49%**. Jumlah yang sedikit membuat kategori ini lebih sulit dipelajari dan menjadi alasan untuk tidak menilai model dari accuracy saja.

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
''')
    training = read('models/v3/training_manifest.json')
    add(table(['Model', 'Waktu belajar'], [[NAMES[name], str(info['training_seconds']).replace('.', ',') + ' detik']
                                         for name, info in training['models'].items()]))
    add('''Waktu berasal dari perangkat saat eksperimen dijalankan. Belum termasuk seluruh pencarian pengaturan dan persiapan data. Perangkat lain dapat memberi waktu berbeda. Penulisan laporan serta pembersihan kode tidak melatih ulang model.

## 8. Membaca hasil versi terbaru

- **Accuracy:** bagian jawaban benar dari seluruh ulasan ujian.
- **Precision:** ketika model memilih suatu kategori, seberapa sering pilihannya benar.
- **Recall:** dari ulasan yang sebenarnya termasuk suatu kategori, berapa banyak yang ditemukan.
- **F1:** ringkasan keseimbangan precision dan recall.
- **Macro F1:** rata-rata F1 ketiga kategori dengan perhatian setara pada setiap kategori.

Precision dan recall tabel utama juga merupakan rata-rata dengan perhatian setara untuk ketiga kategori. Semakin tinggi biasanya semakin baik, tetapi setiap ukuran menjawab pertanyaan berbeda.

### Hasil 10.118 ulasan ujian V3
''')
    add(results)
    add('''![Perbandingan model terbaru](v3/figures/model_comparison.png)

Sebagai pembanding sederhana, program yang selalu menjawab Negative mendapat accuracy **50,79%** dan Macro F1 **22,46%**. Semua model melampaui pembanding tersebut.

### Rincian setiap kategori
''')
    add(table(['Model', 'Kategori', 'Precision', 'Recall', 'F1', 'Jumlah ulasan sebenarnya'], [
        [NAMES[name], label] + [pct(info['classification_report'][label][key])
                               for key in ['precision', 'recall', 'f1-score']]
        + [int(info['classification_report'][label]['support'])]
        for name, info in latest['models'].items() for label in latest['classes']]))
    add('''### Tabel jawaban benar dan salah

Tabel ini biasa disebut confusion matrix. **Baris menunjukkan kategori sebenarnya, kolom menunjukkan jawaban model.** Angka pada diagonal adalah jawaban benar. Baris Neutral dan kolom Negative berarti ulasan Neutral dijawab Negative.
''')
    for name, info in latest['models'].items():
        add('#### ' + NAMES[name] + '\n\n' + table(['Sebenarnya / Jawaban'] + latest['classes'],
                                                  [[label] + row for label, row in zip(latest['classes'], info['confusion_matrix'])]))
    add(table(['Model', 'Jawaban benar', 'Jawaban salah'], [[NAMES[name], 10118 - info['error_count'], info['error_count']]
                                                          for name, info in latest['models'].items()]))
    add('''## 9. Makna hasil dan kesalahan yang sering terjadi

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
''')
    add(versions)
    add(r'''Ketiganya naik pada Macro F1. SVM meningkat paling besar, tetapi LR tetap tertinggi. Kenaikan LR **0,51 poin persentase** masih kecil; pemeriksaan tambahan belum cukup kuat untuk memastikan kenaikan berlaku pada data lain.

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
''')
    (ROOT / 'reports/LAPORAN_LENGKAP_PROYEK_GTA_VI.md').write_text('\n\n'.join(parts) + '\n', encoding='utf-8')

    readme = r'''# Analisis sentimen ulasan GTA VI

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
'''
    (ROOT / 'README.md').write_text(readme, encoding='utf-8')
    test_log = ROOT / 'reports/v3/cleanup_test_log.txt'
    live_path = ROOT / 'reports/v3/cleanup_live_checks.json'
    if test_log.exists() and live_path.exists():
        match = re.search(r'Ran (\d+) tests in ([\d.]+)s\s+OK', test_log.read_text(encoding='utf-8'))
        live = json.loads(live_path.read_text(encoding='utf-8'))
        if match and live.get('dashboard_metrics_match_experiment'):
            status = ('\n\n## Hasil pemeriksaan setelah pembersihan\n\n'
                      f'**{match[1]} tes lulus tanpa kegagalan**, dalam '
                      f'**{match[2].replace(".", ",")} detik**. '
                      'Kelima halaman dan interaksi model juga berhasil diperiksa pada server nyata. '
                      'Hasil model tetap sama dan tidak dilakukan pelatihan ulang.\n')
            for target in ['README.md', 'reports/PROGRES_PERKEMBANGAN_VERSI.md',
                           'reports/LAPORAN_LENGKAP_PROYEK_GTA_VI.md']:
                path = ROOT / target
                path.write_text(path.read_text(encoding='utf-8') + status, encoding='utf-8')
    for path in ['README.md', 'reports/PROGRES_PERKEMBANGAN_VERSI.md', 'reports/LAPORAN_LENGKAP_PROYEK_GTA_VI.md']:
        section = r'''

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
'''
        target = ROOT / path
        target.write_text(target.read_text(encoding='utf-8') + section, encoding='utf-8')
        verification = ROOT / 'reports/v3/translation_verification.json'
        if verification.exists():
            verified = json.loads(verification.read_text(encoding='utf-8'))
            latest_status = ('\n\n### Status pemeriksaan fitur bahasa\n\n'
                             f'**{verified["unit_tests_passed"]} tes otomatis lulus**. '
                             'Alur dua tahap lulus pada server nyata, termasuk satu contoh terjemahan Indonesia sampai prediksi. '
                             + ('Terjemahan online telah berhasil diuji pada contoh nyata beberapa bahasa. '
                                if verified.get('online_translation_status') == 'verified_on_examples' else
                                'Terjemahan online belum terverifikasi berhasil pada contoh terbaru. ')
                             + 'API resmi belum diuji dengan kunci nyata. '
                             'Kelulusan tes fungsi tidak disamakan dengan jaminan kesetaraan makna.\n')
            target.write_text(target.read_text(encoding='utf-8') + latest_status, encoding='utf-8')
        print(path, len((ROOT / path).read_text(encoding='utf-8').split()), 'kata')


if __name__ == '__main__':
    write_reports()
