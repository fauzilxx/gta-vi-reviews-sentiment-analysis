# Eksperimen Metodologi Bersih (V4 Clean Protocol)

Eksperimen terpisah ini dijalankan untuk menjawab temuan metodologi Bagian C (Poin 19–24) **tanpa mengubah atau menimpa artefak V1, V2 Controlled, V2, maupun V3**.

## Jaminan Protokol Bersih

- **Populasi:** 50,589 ulasan (`unicode-v2`, dedup `(platform, review_id)` + teks identik)
- **Split baru independen (`random_state=2026`):** 40,471 train / 10,118 test (belum pernah dipakai di V1/V2/V3)
- **Overlap `clean_text` train/test:** `0`
- **Overlap `review_id` (profil penulis) train/test:** `0` (connected-component grouping)
- **TF-IDF dalam CV:** di-fit ulang secara ketat di dalam setiap fold CV (3-fold StratifiedGroupKFold)
- **Kalibrasi SVM:** group-preserving 3-fold CV yang **identik** antara tahap tuning dan model final
- **Konfigurasi Ensemble terpilih dari train-CV:** weights=`[1, 2]`, neutral_multiplier=`1.45` (OOF Macro F1: 70.88%)

## Hasil pada Test Set Independen

| Model | Accuracy | Precision Macro | Recall Macro | **Macro F1** | Weighted F1 | Neutral F1 |
|---|---:|---:|---:|---:|---:|---:|
| soft_voting_ensemble_clean | 84.22% | 70.25% | 71.52% | **70.75%** | 84.69% | 34.40% |
| logistic_regression | 84.12% | 70.15% | 71.46% | **70.66%** | 84.60% | 34.30% |
| linear_svm_group_calibrated | 86.93% | 73.92% | 64.55% | **64.26%** | 84.45% | 11.95% |
| naive_bayes | 80.55% | 61.22% | 59.42% | **58.67%** | 78.36% | 7.69% |

Catatan: label tetap berupa proksi rating (0–4 / 5–7 / 8–10); skor ensemble setelah pengali Neutral adalah skor keputusan, bukan probabilitas terkalibrasi.
