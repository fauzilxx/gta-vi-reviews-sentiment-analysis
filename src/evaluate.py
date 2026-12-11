"""Verifikasi prediksi dan metrik semua skenario PDF tanpa melatih ulang."""

import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import log_loss

from src.modeling import CLASSES, compute_metrics
from src.predict import PROJECT_ROOT, load_model_bundle
from src.artifacts import validate_artifacts
from src.experiments import DEFAULT_EXPERIMENT, EXPERIMENTS, get_experiment
from src.modeling import MODEL_NAMES


def verify_evaluation(root=PROJECT_ROOT, experiment=DEFAULT_EXPERIMENT):
    root = Path(root)
    spec = get_experiment(experiment)
    bundle = load_model_bundle(root, experiment)
    folder = root / spec.reports_dir
    data = root / spec.features_dir
    matrix = sparse.load_npz(data / 'X_test_tfidf.npz')
    labels = pd.read_csv(data / 'y_test.csv').sentiment.to_numpy()
    saved = pd.read_csv(folder / 'predictions.csv')
    membership = pd.read_csv(data / 'split_membership.csv')
    membership = membership[membership.split.eq('test')].sort_values('matrix_row')
    metrics_table = pd.read_csv(folder / 'metrics.csv').set_index('model')
    per_class = pd.read_csv(folder / 'per_class_metrics.csv').set_index(['model', 'class'])
    if len(saved) != len(labels) or matrix.shape[0] != len(labels) or len(membership) != len(labels):
        raise ValueError('Jumlah baris prediksi berbeda dari data uji')
    if not np.array_equal(membership.matrix_row, np.arange(len(labels))):
        raise ValueError('Urutan data uji tidak sesuai')
    identity_columns = ['matrix_row', 'row_index', 'review_id']
    if 'platform' in membership and 'platform' in saved:
        identity_columns.append('platform')
    for column in identity_columns:
        if not np.array_equal(saved[column], membership[column]):
            raise ValueError(f'Identitas prediksi berbeda: {column}')
    if not np.array_equal(saved.y_true, labels):
        raise ValueError('Label asli berbeda dari data uji')
    empty = matrix.getnnz(axis=1) == 0
    if not np.array_equal(saved.zero_vector, empty):
        raise ValueError('Penanda teks tanpa fitur tidak sesuai')
    result = bundle.evaluation
    if result['test_rows'] != len(labels) or result['zero_vector_test_rows'] != int(empty.sum()):
        raise ValueError('Jumlah data pada laporan berbeda')
    names = set(bundle.models)
    if metrics_table.index.has_duplicates or set(metrics_table.index) != names:
        raise ValueError('Daftar model pada tabel berbeda')
    if per_class.index.has_duplicates or set(per_class.index) != {(n, c) for n in names for c in CLASSES}:
        raise ValueError('Daftar kelas pada tabel berbeda')
    checked = {}
    for name, model in bundle.models.items():
        predicted = model.predict(matrix)
        if not np.array_equal(predicted, saved[name]):
            raise ValueError(f'Prediksi tersimpan berbeda: {name}')
        metrics, report, confusion = compute_metrics(labels, predicted)
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(matrix)
            if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
                    or not np.allclose(probabilities.sum(axis=1), 1)):
                raise ValueError(f'Skor model tidak valid: {name}')
            if 'log_loss' in result['models'][name]['metrics']:
                metrics['log_loss'] = float(log_loss(labels, probabilities, labels=CLASSES))
        elif not np.isfinite(model.decision_function(matrix)).all():
            raise ValueError(f'Margin SVM tidak valid: {name}')
        for key, value in metrics.items():
            if (not np.isclose(value, result['models'][name]['metrics'][key], rtol=0, atol=1e-12)
                    or not np.isclose(value, metrics_table.loc[name, key], rtol=0, atol=1e-12)):
                raise ValueError(f'Nilai evaluasi berbeda: {name}/{key}')
        stored_report = json.loads((folder / f'{name}_classification_report.json').read_text(encoding='utf-8'))
        if report != stored_report or report != result['models'][name]['classification_report']:
            raise ValueError(f'Laporan kelas berbeda: {name}')
        for label in CLASSES:
            for key in ['precision', 'recall', 'f1-score', 'support']:
                if not np.isclose(report[label][key], per_class.loc[(name, label), key], rtol=0, atol=1e-12):
                    raise ValueError(f'Tabel kelas berbeda: {name}/{label}/{key}')
        stored = pd.read_csv(folder / f'{name}_confusion_matrix.csv', index_col=0)
        if (list(stored.index) != CLASSES or list(stored.columns) != CLASSES
                or not np.array_equal(confusion, stored.to_numpy())
                or confusion.tolist() != result['models'][name]['confusion_matrix']):
            raise ValueError(f'Tabel benar/salah berbeda: {name}')
        checked[name] = {'predictions_match': True, 'metrics_match': True}
    majority = max(bundle.training_manifest['training_class_counts'],
                   key=bundle.training_manifest['training_class_counts'].get)
    baseline = compute_metrics(labels, np.repeat(majority, len(labels)))[0]
    baseline_class = result['majority_baseline'].get('class', result['majority_baseline'].get('class_selected_from_train'))
    if baseline_class != majority or baseline != result['majority_baseline']['metrics']:
        raise ValueError('Hasil pembanding kelas terbanyak berbeda')
    return {'experiment': experiment, 'test_rows': len(labels), 'models': checked, 'training_performed': False}


def verify_all(root=PROJECT_ROOT):
    root = Path(root).resolve()
    results = {}
    for key, spec in EXPERIMENTS.items():
        features = validate_artifacts(root / spec.dataset, root / spec.features_dir,
            root / Path(spec.vectorizer).parent, root=root,
            manifest_name=Path(spec.feature_manifest).name)
        results[key] = {'features': features, **verify_evaluation(root, key)}
    return {'experiments': results, 'verified_model_experiment_pairs': sum(len(r['models']) for r in results.values()),
            'training_performed': False}


def experiment_table(root=PROJECT_ROOT):
    """Tabel kombinasi model/eksperimen dari hasil tersimpan terverifikasi."""
    rows = []
    for key in EXPERIMENTS:
        result = load_model_bundle(root, key).evaluation
        for name, info in result['models'].items():
            rows.append({'Eksperimen': key, 'Model': MODEL_NAMES[name], 'Data uji': result['test_rows'],
                **{metric: info['metrics'][metric] for metric in
                   ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro', 'f1_weighted']}})
    return pd.DataFrame(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', choices=[*EXPERIMENTS, 'all'], default=DEFAULT_EXPERIMENT)
    args = parser.parse_args()
    print(json.dumps(verify_all() if args.experiment == 'all' else
                     verify_evaluation(experiment=args.experiment), indent=2))
