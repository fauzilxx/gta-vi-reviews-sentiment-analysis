"""Clean-methodology sentiment experiment (V4 Clean Protocol).

Addresses Section C methodological audit findings (Points 19-24) without
modifying or overwriting any frozen V1, V2 Controlled, V2, or V3 artifacts:
- Point 19: Fresh held-out test split (random_state=2026) never touched during CV.
- Point 20: FeatureUnion TF-IDF fit strictly inside every CV fold (no pre-CV fit).
- Point 21: Group-preserving splits inside CalibratedClassifierCV (0 text/profile overlap).
- Point 22: Connected-component grouping linking identical review_id AND identical clean_text.
- Point 23: Identical 3-fold group-preserving calibration in both OOF tuning and final fit.
- Point 24: Explicit input validation, checksums, and overlap assertions before training.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

from src.artifacts import environment, sha256
from src.experiments import PROJECT_ROOT
from src.modeling import CLASSES, compute_metrics, write_json
from src.preprocessing import assign_sentiment, clean_text

RAW_SNAPSHOT = "data/raw/paper_snapshot.csv"
SEED = 2026
CANDIDATE_WEIGHTS = [(1, 1), (1, 2), (1, 3), (2, 1)]
CANDIDATE_NEUTRAL_MULTS = [1.0, 1.15, 1.3, 1.45]


def connected_component_groups(review_ids, clean_texts):
    """Link rows sharing EITHER the same review_id OR the same clean_text."""
    n = len(review_ids)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    seen_id = {}
    seen_text = {}
    for idx, (rid, txt) in enumerate(zip(review_ids, clean_texts)):
        if rid in seen_id:
            union(idx, seen_id[rid])
        else:
            seen_id[rid] = idx
        if txt in seen_text:
            union(idx, seen_text[txt])
        else:
            seen_text[txt] = idx

    return np.array([find(i) for i in range(n)], dtype=np.int64)


def make_union_vectorizer():
    common = dict(
        ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True,
        smooth_idf=True, norm="l2", stop_words=None,
    )
    return FeatureUnion([
        ("word", TfidfVectorizer(max_features=25000, **common)),
        ("char", TfidfVectorizer(
            max_features=30000, analyzer="char_wb", ngram_range=(3, 5),
            min_df=3, max_df=0.95, sublinear_tf=True, smooth_idf=True, norm="l2",
        )),
    ])


def make_group_calibrated_svm(X, y, groups, n_splits=3, seed=SEED):
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(splitter.split(X, y, groups=groups))
    # Verify zero group overlap inside every calibration fold
    for tr_idx, cal_idx in splits:
        if set(groups[tr_idx]) & set(groups[cal_idx]):
            raise ValueError("Group overlap detected inside calibration fold")
    base = LinearSVC(C=0.25, class_weight="balanced", dual="auto", max_iter=10000, tol=1e-4, random_state=42)
    cal = CalibratedClassifierCV(base, method="sigmoid", cv=splits)
    cal.fit(X, y)
    return cal


def ensemble_predict(p_svm, p_lr, weights, neutral_mult):
    w_svm, w_lr = weights
    proba = (w_svm * p_svm + w_lr * p_lr) / (w_svm + w_lr)
    adj = proba.copy()
    adj[:, 1] *= neutral_mult
    adj /= adj.sum(axis=1, keepdims=True)
    return np.array(CLASSES)[np.argmax(adj, axis=1)], adj


def run_clean_experiment(output_dir: Path, root: Path = PROJECT_ROOT):
    output_dir = Path(output_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory already exists and is non-empty: {output_dir}")

    raw_path = root / RAW_SNAPSHOT
    raw = pd.read_csv(raw_path)
    required = ["platform", "review_id", "published_date", "score", "review_text"]
    if not set(required).issubset(raw.columns) or raw[required].isna().any().any():
        raise ValueError("Invalid raw snapshot schema or unexpected nulls")
    raw["score"].map(assign_sentiment)

    frame = raw[required].copy()
    frame = frame.drop_duplicates(["platform", "review_id"], keep="first")
    frame = frame.drop_duplicates(["review_text"], keep="first")
    frame["clean_text"] = frame["review_text"].map(lambda t: clean_text(t, version="unicode-v2"))
    frame = frame[frame["clean_text"].str.split().str.len().ge(2)].copy()
    frame["sentiment"] = frame["score"].map(assign_sentiment)
    frame["score"] = frame["score"].astype(int)
    frame = frame.reset_index(drop=True)

    groups = connected_component_groups(frame["review_id"].to_numpy(), frame["clean_text"].to_numpy())
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_idx, test_idx = next(outer.split(frame["clean_text"], frame["sentiment"], groups=groups))

    # Strict zero-overlap checks for BOTH clean_text and review_id
    overlap_text = len(set(frame.iloc[train_idx]["clean_text"]) & set(frame.iloc[test_idx]["clean_text"]))
    overlap_id = len(set(frame.iloc[train_idx]["review_id"]) & set(frame.iloc[test_idx]["review_id"]))
    if overlap_text != 0 or overlap_id != 0:
        raise ValueError(f"Leakage detected: text_overlap={overlap_text}, profile_overlap={overlap_id}")

    train_texts = frame.iloc[train_idx]["clean_text"].to_numpy()
    train_y = frame.iloc[train_idx]["sentiment"].to_numpy()
    train_groups = groups[train_idx]
    test_texts = frame.iloc[test_idx]["clean_text"].to_numpy()
    test_y = frame.iloc[test_idx]["sentiment"].to_numpy()

    # 3-fold leak-free CV on training data ONLY (TF-IDF fit inside each fold + group-calibrated SVM)
    cv_start = time.perf_counter()
    inner_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    oof_lr = np.zeros((len(train_idx), len(CLASSES)), dtype=np.float64)
    oof_svm = np.zeros((len(train_idx), len(CLASSES)), dtype=np.float64)
    for fold_i, (ftr, fval) in enumerate(inner_cv.split(train_texts, train_y, groups=train_groups)):
        if set(train_groups[ftr]) & set(train_groups[fval]):
            raise ValueError(f"CV fold {fold_i} group overlap")
        vec_fold = make_union_vectorizer()
        X_ftr = vec_fold.fit_transform(train_texts[ftr])
        X_fval = vec_fold.transform(train_texts[fval])

        lr_fold = LogisticRegression(
            C=1.0, class_weight={"Negative": 1, "Neutral": 4, "Positive": 1},
            solver="lbfgs", max_iter=2000, tol=1e-4, random_state=42,
        )
        lr_fold.fit(X_ftr, train_y[ftr])
        oof_lr[fval] = lr_fold.predict_proba(X_fval)

        svm_fold = make_group_calibrated_svm(X_ftr, train_y[ftr], train_groups[ftr], n_splits=3, seed=SEED + fold_i)
        oof_svm[fval] = svm_fold.predict_proba(X_fval)

    best_cfg = None
    best_cv_f1 = -1.0
    cv_grid = []
    for w in CANDIDATE_WEIGHTS:
        for mult in CANDIDATE_NEUTRAL_MULTS:
            pred_oof, _ = ensemble_predict(oof_svm, oof_lr, w, mult)
            m_oof, _, _ = compute_metrics(train_y, pred_oof)
            cv_grid.append({"weights": list(w), "neutral_multiplier": mult, "cv_f1_macro": m_oof["f1_macro"], "cv_accuracy": m_oof["accuracy"]})
            if m_oof["f1_macro"] > best_cv_f1:
                best_cv_f1 = m_oof["f1_macro"]
                best_cfg = {"weights": list(w), "neutral_multiplier": mult, "cv_f1_macro": m_oof["f1_macro"]}
    cv_seconds = time.perf_counter() - cv_start

    # Fit final models on full outer training set (same 3-fold group calibration as CV)
    fit_start = time.perf_counter()
    vec_final = make_union_vectorizer()
    X_train = vec_final.fit_transform(train_texts)
    X_test = vec_final.transform(test_texts)

    nb = MultinomialNB(alpha=1.0, fit_prior=True).fit(X_train, train_y)
    lr = LogisticRegression(
        C=1.0, class_weight={"Negative": 1, "Neutral": 4, "Positive": 1},
        solver="lbfgs", max_iter=2000, tol=1e-4, random_state=42,
    ).fit(X_train, train_y)
    svm_cal = make_group_calibrated_svm(X_train, train_y, train_groups, n_splits=3, seed=SEED)

    preds = {
        "naive_bayes": nb.predict(X_test),
        "logistic_regression": lr.predict(X_test),
        "linear_svm_group_calibrated": svm_cal.predict(X_test),
        "soft_voting_ensemble_clean": ensemble_predict(
            svm_cal.predict_proba(X_test), lr.predict_proba(X_test),
            tuple(best_cfg["weights"]), best_cfg["neutral_multiplier"],
        )[0],
    }
    fit_seconds = time.perf_counter() - fit_start

    results = {}
    for name, pred in preds.items():
        m, rep, cm = compute_metrics(test_y, pred)
        results[name] = {
            "metrics": m,
            "neutral_f1": rep["Neutral"]["f1-score"],
            "neutral_recall": rep["Neutral"]["recall"],
            "neutral_precision": rep["Neutral"]["precision"],
            "confusion_matrix": cm.tolist(),
        }

    summary = {
        "experiment": "v4_clean_protocol",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "environment": environment(),
        "raw_snapshot": RAW_SNAPSHOT,
        "raw_sha256": sha256(raw_path),
        "rows_total": int(len(frame)),
        "train_rows": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
        "zero_vector_test_rows": int((X_test.getnnz(axis=1) == 0).sum()),
        "overlap_clean_text": overlap_text,
        "overlap_profile_ids": overlap_id,
        "outer_split_seed": SEED,
        "calibration_cv_folds": 3,
        "calibration_group_preserving": True,
        "tfidf_fit_inside_cv_folds": True,
        "selected_ensemble_config": best_cfg,
        "cv_seconds": round(cv_seconds, 2),
        "final_fit_seconds": round(fit_seconds, 2),
        "models": results,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "clean_experiment_summary.json", summary)

    lines = [
        "# Eksperimen Metodologi Bersih (V4 Clean Protocol)",
        "",
        "Eksperimen terpisah ini dijalankan untuk menjawab temuan metodologi Bagian C (Poin 19–24) "
        "**tanpa mengubah atau menimpa artefak V1, V2 Controlled, V2, maupun V3**.",
        "",
        "## Jaminan Protokol Bersih",
        "",
        f"- **Populasi:** {summary['rows_total']:,} ulasan (`unicode-v2`, dedup `(platform, review_id)` + teks identik)",
        f"- **Split baru independen (`random_state={SEED}`):** {summary['train_rows']:,} train / {summary['test_rows']:,} test (belum pernah dipakai di V1/V2/V3)",
        f"- **Overlap `clean_text` train/test:** `{overlap_text}`",
        f"- **Overlap `review_id` (profil penulis) train/test:** `{overlap_id}` (connected-component grouping)",
        "- **TF-IDF dalam CV:** di-fit ulang secara ketat di dalam setiap fold CV (3-fold StratifiedGroupKFold)",
        "- **Kalibrasi SVM:** group-preserving 3-fold CV yang **identik** antara tahap tuning dan model final",
        f"- **Konfigurasi Ensemble terpilih dari train-CV:** weights=`{best_cfg['weights']}`, neutral_multiplier=`{best_cfg['neutral_multiplier']}` (OOF Macro F1: {best_cfg['cv_f1_macro']:.2%})",
        "",
        "## Hasil pada Test Set Independen",
        "",
        "| Model | Accuracy | Precision Macro | Recall Macro | **Macro F1** | Weighted F1 | Neutral F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ["soft_voting_ensemble_clean", "logistic_regression", "linear_svm_group_calibrated", "naive_bayes"]:
        info = results[name]
        m = info["metrics"]
        lines.append(
            f"| {name} | {m['accuracy']:.2%} | {m['precision_macro']:.2%} | "
            f"{m['recall_macro']:.2%} | **{m['f1_macro']:.2%}** | {m['f1_weighted']:.2%} | {info['neutral_f1']:.2%} |"
        )
    lines.extend([
        "",
        "Catatan: label tetap berupa proksi rating (0–4 / 5–7 / 8–10); skor ensemble setelah pengali Neutral adalah skor keputusan, bukan probabilitas terkalibrasi.",
    ])
    (output_dir / "clean_experiment_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="reports/v4_clean")
    args = parser.parse_args()
    summary = run_clean_experiment(PROJECT_ROOT / args.output_dir)
    print(json.dumps({
        "rows": summary["rows_total"],
        "overlap_clean_text": summary["overlap_clean_text"],
        "overlap_profile_ids": summary["overlap_profile_ids"],
        "selected_ensemble_config": summary["selected_ensemble_config"],
        "models": {k: {mk: round(mv, 4) for mk, mv in v["metrics"].items() if mk in ("accuracy", "f1_macro")}
                   for k, v in summary["models"].items()},
    }, indent=2))


if __name__ == "__main__":
    main()
