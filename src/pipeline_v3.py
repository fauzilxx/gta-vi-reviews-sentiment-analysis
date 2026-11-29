"""Pipeline v3: Ide A (Calibrated LinearSVC + Probability Threshold Tuning via Train-Only CV)
& Ide B (Soft-Voting Ensemble combining Calibrated LinearSVC + Logistic Regression).

Reuses the exact v2 TF-IDF matrices (data/processed/v2/) for a strict apples-to-apples
comparison with v2. Never touches test data during CV weight/threshold selection.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import time
import warnings

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from src.artifacts import environment, sha256
from src.modeling import CLASSES, MODEL_NAMES, ThresholdCalibratedEnsemble, compute_metrics, write_json


MODEL_NAMES_V3 = {
    **MODEL_NAMES,
    'soft_voting_ensemble': 'Soft-Voting Ensemble (SVM+LR)',
}


def select_v3_hyperparams_via_train_cv(X_train, y_train, train_groups):
    """Run 5-fold StratifiedGroupKFold CV strictly on X_train to select ensemble weights & neutral multiplier."""
    print("\n[1] Menjalankan 5-Fold CV pada TRAIN SET saja untuk memilih bobot Ensemble & Threshold...")
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    weight_candidates = [(1, 1), (2, 1), (1, 2), (3, 2)]
    mult_candidates = [1.0, 1.15, 1.3, 1.5]

    # Collect OOF probabilities for SVM-Calibrated and LogReg once per fold
    oof_svm = np.zeros((len(y_train), len(CLASSES)))
    oof_lr = np.zeros((len(y_train), len(CLASSES)))

    for fold, (tr_idx, val_idx) in enumerate(cv.split(X_train, y_train, groups=train_groups)):
        svm_cal = CalibratedClassifierCV(
            LinearSVC(C=0.25, class_weight='balanced', dual='auto', max_iter=10000, tol=1e-4, random_state=42),
            method='sigmoid',
            cv=3,
        )
        lr = LogisticRegression(
            C=1.0,
            class_weight={'Negative': 1.0, 'Neutral': 4.0, 'Positive': 1.0},
            solver='lbfgs',
            max_iter=2000,
            tol=1e-4,
            random_state=42,
        )
        svm_cal.fit(X_train[tr_idx], y_train[tr_idx])
        lr.fit(X_train[tr_idx], y_train[tr_idx])
        oof_svm[val_idx] = svm_cal.predict_proba(X_train[val_idx])
        oof_lr[val_idx] = lr.predict_proba(X_train[val_idx])
        print(f"    Fold {fold+1}/5 selesai.")

    classes_arr = np.array(CLASSES)
    neu_idx = CLASSES.index('Neutral')

    # Single-model OOF baselines
    for m_name, oof_p in [('Calibrated LinearSVC (OOF)', oof_svm), ('LogisticRegression cw_neu4 (OOF)', oof_lr)]:
        pred = classes_arr[np.argmax(oof_p, axis=1)]
        met, rep, _ = compute_metrics(y_train, pred)
        print(f"    {m_name}: Macro F1={met['f1_macro']*100:.2f}% | Neutral F1={rep['Neutral']['f1-score']*100:.2f}% | Acc={met['accuracy']*100:.2f}%")

    cv_rows = []
    for w_svm, w_lr in weight_candidates:
        blend = (w_svm * oof_svm + w_lr * oof_lr) / (w_svm + w_lr)
        for mult in mult_candidates:
            p = blend.copy()
            p[:, neu_idx] *= mult
            p /= p.sum(axis=1, keepdims=True)
            pred = classes_arr[np.argmax(p, axis=1)]
            met, rep, _ = compute_metrics(y_train, pred)
            cv_rows.append({
                'w_svm': w_svm,
                'w_lr': w_lr,
                'neutral_multiplier': mult,
                'macro_f1': met['f1_macro'],
                'neutral_f1': rep['Neutral']['f1-score'],
                'neutral_prec': rep['Neutral']['precision'],
                'neutral_rec': rep['Neutral']['recall'],
                'accuracy': met['accuracy'],
            })

    cv_df = pd.DataFrame(cv_rows).sort_values(['macro_f1', 'neutral_f1'], ascending=False)
    best = cv_df.iloc[0]
    print("\n    Top-5 Konfigurasi Ensemble di Train-Only CV:")
    print(cv_df.head(5).to_string(index=False))
    return (int(best['w_svm']), int(best['w_lr'])), float(best['neutral_multiplier']), cv_df


def json_safe_params(params):
    return {k: (v if isinstance(v, (str, int, float, bool, list, dict, type(None))) else repr(v))
            for k, v in params.items()}


def run_v3():
    data_dir = Path('data/processed/v2')
    models_dir = Path('models/v3')
    reports_dir = Path('reports/v3')
    if (models_dir / 'training_manifest.json').exists() or (reports_dir / 'evaluation.json').exists():
        raise FileExistsError('Hasil v3 sudah tersedia. Gunakan dashboard atau src.evaluate untuk memeriksanya; jangan menimpa hasil.')
    fig_dir = reports_dir / 'figures'
    models_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    X_train = sparse.load_npz(data_dir / 'X_train_tfidf.npz')
    X_test = sparse.load_npz(data_dir / 'X_test_tfidf.npz')
    y_train = pd.read_csv(data_dir / 'y_train.csv')['sentiment'].to_numpy()
    y_test = pd.read_csv(data_dir / 'y_test.csv')['sentiment'].to_numpy()
    membership = pd.read_csv(data_dir / 'split_membership.csv')
    df_proc = pd.read_csv(data_dir / 'processed_reviews_v2.csv', usecols=['clean_text'])

    train_mem = membership[membership.split == 'train'].sort_values('matrix_row')
    test_mem = membership[membership.split == 'test'].sort_values('matrix_row').reset_index(drop=True)
    train_groups = df_proc.iloc[train_mem['row_index'].to_numpy()]['clean_text'].to_numpy()

    best_weights, best_mult, cv_df = select_v3_hyperparams_via_train_cv(X_train, y_train, train_groups)
    cv_df.to_csv(reports_dir / 'cv_ensemble_tuning.csv', index=False)

    models = {
        'naive_bayes': MultinomialNB(alpha=1.0, fit_prior=True),
        'logistic_regression': LogisticRegression(
            C=1.0, class_weight={'Negative': 1.0, 'Neutral': 4.0, 'Positive': 1.0},
            solver='lbfgs', max_iter=2000, tol=1e-4, random_state=42,
        ),
        'linear_svm': CalibratedClassifierCV(
            LinearSVC(C=0.25, class_weight='balanced', dual='auto', max_iter=10000, tol=1e-4, random_state=42),
            method='sigmoid', cv=5,
        ),
        'soft_voting_ensemble': ThresholdCalibratedEnsemble(
            weights=best_weights, neutral_multiplier=best_mult,
        ),
    }

    plan = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'configuration_basis': 'Ide A (Calibrated LinearSVC + Threshold Tuning) & Ide B (Soft-Voting Ensemble) tuned strictly on v2 train-only 5-fold CV.',
        'selection_metric': 'f1_macro',
        'ensemble_weights': list(best_weights),
        'neutral_multiplier': best_mult,
        'models': {name: json_safe_params(est.get_params()) for name, est in models.items()},
        'classes': CLASSES,
        'training_shape': list(X_train.shape),
        'test_shape': list(X_test.shape),
        'environment': environment(),
    }
    write_json(reports_dir / 'model_plan.json', plan)

    preds_df = test_mem[['matrix_row', 'row_index', 'platform', 'review_id']].copy()
    preds_df['y_true'] = y_test
    empty_mask = X_test.getnnz(axis=1) == 0
    preds_df['zero_vector'] = empty_mask

    metrics_rows, per_class_rows = [], []
    eval_models, cms, train_manifest_models = {}, {}, {}

    print("\n[2] Melatih seluruh model v3 pada Full Training Set & Evaluasi 1x pada Held-Out Test Set...")
    for name, est in models.items():
        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter('always')
            est.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0
        if any(issubclass(w.category, ConvergenceWarning) for w in captured):
            raise RuntimeError(f"{name} belum konvergen!")

        pkl_path = models_dir / f'{name}.pkl'
        joblib.dump(est, pkl_path)
        reloaded = joblib.load(pkl_path)

        y_pred = reloaded.predict(X_test)
        y_prob = reloaded.predict_proba(X_test)
        if not np.array_equal(est.predict(X_test), y_pred):
            raise ValueError(f"Prediksi {name} berubah setelah reload!")

        preds_df[name] = y_pred
        nll = float(log_loss(y_test, y_prob, labels=CLASSES))
        metrics, report, cm = compute_metrics(y_test, y_pred)
        metrics['log_loss'] = nll
        cms[name] = cm

        metrics_rows.append({'model': name, **metrics})
        for label in CLASSES:
            per_class_rows.append({
                'model': name, 'class': label,
                'precision': report[label]['precision'],
                'recall': report[label]['recall'],
                'f1-score': report[label]['f1-score'],
                'support': report[label]['support'],
            })

        pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(reports_dir / f'{name}_confusion_matrix.csv')
        write_json(reports_dir / f'{name}_classification_report.json', report)

        train_manifest_models[name] = {
            'path': pkl_path.as_posix(),
            'sha256': sha256(pkl_path),
            'estimator': type(est).__name__,
            'parameters': json_safe_params(est.get_params()),
            'training_seconds': round(elapsed, 2),
            'reload_test_predictions_identical': True,
        }

        subsets = {}
        for subgroup, mask in [('zero_vector', empty_mask), ('nonzero_vector', ~empty_mask)]:
            subsets[subgroup] = {'rows': int(mask.sum())}
            if mask.any():
                subsets[subgroup]['metrics'] = compute_metrics(y_test[mask], y_pred[mask])[0]

        mismatch = y_pred != y_test
        pairs = [
            {'actual': a, 'predicted': p, 'count': int(cm[i, j])}
            for i, a in enumerate(CLASSES) for j, p in enumerate(CLASSES)
            if i != j and cm[i, j] > 0
        ]
        pairs.sort(key=lambda x: -x['count'])
        eval_models[name] = {
            'metrics': metrics,
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'error_count': int(mismatch.sum()),
            'error_pairs': pairs,
            'subgroups': subsets,
        }
        print(f"    [v3 Test] {MODEL_NAMES_V3[name]}: Macro F1={metrics['f1_macro']*100:.2f}% | "
              f"Neutral F1={report['Neutral']['f1-score']*100:.2f}% | "
              f"Acc={metrics['accuracy']*100:.2f}% | LogLoss={nll:.4f} ({elapsed:.1f}s)")

    tm = {
        'schema_version': 3,
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'classes': CLASSES,
        'feature_manifest_sha256': sha256(data_dir / 'manifest.json'),
        'plan_path': 'reports/v3/model_plan.json',
        'plan_sha256': sha256(reports_dir / 'model_plan.json'),
        'training_class_counts': pd.Series(y_train).value_counts().to_dict(),
        'models': train_manifest_models,
        'environment': environment(),
    }
    write_json(models_dir / 'training_manifest.json', tm)

    metrics_df = pd.DataFrame(metrics_rows).sort_values('f1_macro', ascending=False)
    per_class_df = pd.DataFrame(per_class_rows)
    metrics_df.to_csv(reports_dir / 'metrics.csv', index=False)
    per_class_df.to_csv(reports_dir / 'per_class_metrics.csv', index=False)
    preds_df.to_csv(reports_dir / 'predictions.csv', index=False)

    maj_class = pd.Series(y_train).value_counts().idxmax()
    maj_metrics, _, _ = compute_metrics(y_test, np.full(len(y_test), maj_class))
    ev = {
        'experiment': 'v3',
        'classes': CLASSES,
        'selection_metric': 'f1_macro',
        'zero_division': 0,
        'test_rows': int(len(y_test)),
        'zero_vector_test_rows': int(empty_mask.sum()),
        'feature_manifest_sha256': tm['feature_manifest_sha256'],
        'training_manifest_sha256': sha256(models_dir / 'training_manifest.json'),
        'majority_baseline': {'class': str(maj_class), 'metrics': maj_metrics},
        'ranking_macro_f1': sorted(eval_models, key=lambda n: (-eval_models[n]['metrics']['f1_macro'], n)),
        'models': eval_models,
    }
    write_json(reports_dir / 'evaluation.json', ev)

    ver = {
        'verified': True,
        'experiment': 'v3',
        'files': {
            'reports/v3/predictions.csv': sha256(reports_dir / 'predictions.csv'),
            'reports/v3/metrics.csv': sha256(reports_dir / 'metrics.csv'),
            'reports/v3/per_class_metrics.csv': sha256(reports_dir / 'per_class_metrics.csv'),
            'reports/v3/evaluation.json': sha256(reports_dir / 'evaluation.json'),
        },
    }
    write_json(reports_dir / 'evaluation_verification.json', ver)

    # Plots
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    x = np.arange(len(metrics_df))
    w = 0.25
    ax.bar(x - w, metrics_df['accuracy'] * 100, width=w, label='Accuracy')
    ax.bar(x, metrics_df['f1_macro'] * 100, width=w, label='Macro F1')
    ax.bar(x + w, metrics_df['f1_weighted'] * 100, width=w, label='Weighted F1')
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_NAMES_V3[m] for m in metrics_df['model']], rotation=10)
    ax.set_ylim(0, 100)
    ax.set_ylabel('Skor (%)')
    ax.set_title('Perbandingan Performa Model v3 (Calibrated & Ensemble)')
    ax.legend()
    plt.tight_layout()
    fig.savefig(fig_dir / 'model_comparison.png', dpi=150)
    plt.close(fig)

    print(f"\n[v3 Selesai] Semua artefak v3 tersimpan di models/v3 dan reports/v3.")


if __name__ == '__main__':
    run_v3()
