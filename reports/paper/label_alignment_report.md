# Kesesuaian proksi rating dan anotasi tersimpan

Asal, identitas, dan protokol anotator belum terverifikasi; bukan validasi manusia menyeluruh.
Sampel berstrata seimbang; hasil bukan estimasi kesesuaian label seluruh populasi atau reliabilitas antarpenilai.

- **Sample size:** 60 reviews (20 per rating bucket from training split)
- **Exact agreement:** 45/60 (75.0%)
- **Cohen's kappa:** 0.6250

## Per-Bucket Alignment

| Kategori rating | Sampel | Cocok | Kesesuaian | Distribusi anotasi |
|---|---:|---:|---:|---|
| Negative | 20 | 18 | 90.0% | Negative: 18, Neutral: 2 |
| Neutral | 20 | 7 | 35.0% | Negative: 12, Neutral: 7, Positive: 1 |
| Positive | 20 | 20 | 100.0% | Positive: 20 |

## Confusion matrix (baris proksi rating, kolom anotasi tersimpan)

| Proxy \\ Human | Negative | Neutral | Positive |
|---|---:|---:|---:|
| Negative | 18 | 2 | 0 |
| Neutral | 12 | 7 | 1 |
| Positive | 0 | 0 | 20 |

## Key Finding

- Pada sampel ini, **Positive (8–10)** dan **Negative (0–4)** cocok dengan anotasi tersimpan (100% and 90%).
- **Neutral (5–7)** aligns only **35%** of the time; Hasil ini tidak membuktikan asal anotasi atau penyebab kesalahan model.
