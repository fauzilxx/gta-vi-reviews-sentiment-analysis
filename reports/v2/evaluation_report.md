# Hasil Evaluasi Pipeline v2 vs grouped_v1

Evaluasi satu kali pada held-out test set v2 (**10,118** ulasan; zero vectors: **8**).
Perbaikan v2: deduplikasi `(platform, review_id)`, cleaning `unicode-v2`, fitur `FeatureUnion(Word 1-2 + Char-WB 3-5)`, dan hyperparameter beku hasil 5-fold CV pada train set.

| Model | Accuracy v2 (%) | Macro F1 v2 (%) | Neutral F1 v2 (%) | Macro F1 v1 (%) | Delta Macro F1 |
|---|---:|---:|---:|---:|---:|
| LinearSVC | 85.73 | 71.08 | 33.50 | 68.12 | +2.96 |
| Logistic Regression | 84.41 | 70.89 | 34.65 | 69.85 | +1.04 |
| Multinomial Naive Bayes | 80.18 | 58.00 | 6.46 | 57.26 | +0.74 |
