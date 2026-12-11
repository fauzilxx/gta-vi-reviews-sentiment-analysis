"""Reproduksi empat skenario laporan ke direktori baru.

Reproduksi penuh memakai
konfigurasi historis yang dibekukan, bukan pencarian parameter pada data uji.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion

from src.artifacts import environment, sha256
from src.experiments import EXPERIMENTS, PROJECT_ROOT, get_experiment
from src.modeling import CLASSES, compute_metrics, make_models, write_json
from src.preprocessing import assign_sentiment, clean_text

RAW_SNAPSHOT = 'data/raw/paper_snapshot.csv'


def prepare_dataset(raw, experiment, *, legacy_population=None):
    """Tabel IV: validasi, deduplikasi, cleaning, filter, label; urutan stabil."""
    spec = get_experiment(experiment)
    required = ['platform', 'review_id', 'published_date', 'score', 'review_text']
    if not set(required).issubset(raw):
        raise ValueError('Skema raw tidak lengkap')
    if raw[required].isna().any().any():
        raise ValueError('Raw memuat nilai kosong; perubahan populasi memerlukan penanganan eksplisit')
    raw.score.map(assign_sentiment)  # Validasi integer 0–10 sebelum astype(int).
    if experiment == 'v2_controlled':
        if legacy_population is None:
            raise ValueError('Controlled harus mempertahankan populasi V1')
        frame = legacy_population[required].copy()
        counts = {'raw': len(raw), 'retained_v1_population': len(frame)}
    else:
        frame = raw[required].copy()
        counts = {'raw': len(frame), 'validated': len(frame)}
        identity = ['review_id'] if experiment == 'v1' else ['platform', 'review_id']
        frame = frame.drop_duplicates(identity, keep='first')
        counts['after_identity'] = len(frame)
        frame = frame.drop_duplicates(['review_text'], keep='first')
        counts['after_exact_text'] = len(frame)
    frame['clean_text'] = frame.review_text.map(lambda text: clean_text(text, version=spec.cleaning))
    if experiment != 'v2_controlled':
        frame = frame[frame.clean_text.str.split().str.len().ge(2)].copy()
    frame['sentiment'] = frame.score.map(assign_sentiment)
    frame['score'] = frame.score.astype(int)
    counts['final'] = len(frame)
    if len(frame) != spec.rows:
        raise ValueError(f'Populasi {experiment} berubah: {len(frame)} != {spec.rows}')
    return frame.reset_index(drop=True), counts


def make_vectorizer(experiment):
    common = dict(ngram_range=(1, 2), min_df=2, max_df=.95, sublinear_tf=True,
                  smooth_idf=True, norm='l2', stop_words=None)
    if experiment == 'v1':
        return TfidfVectorizer(max_features=20000, **common)
    return FeatureUnion([
        ('word', TfidfVectorizer(max_features=25000, **common)),
        ('char', TfidfVectorizer(max_features=30000, analyzer='char_wb',
             ngram_range=(3, 5), min_df=3, max_df=.95, sublinear_tf=True,
             smooth_idf=True, norm='l2')),
    ])


def build_features(frame, experiment, *, frozen_membership=None):
    """Fit hanya pada train; controlled wajib memakai keanggotaan historis V1."""
    spec = get_experiment(experiment)
    if experiment == 'v2_controlled' and frozen_membership is None:
        raise ValueError('Controlled memerlukan split V1 yang dibekukan')
    if frozen_membership is None:
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        train, test = next(splitter.split(frame.clean_text, frame.sentiment, groups=frame.clean_text))
        membership = pd.concat([
            pd.DataFrame({'split': name, 'matrix_row': np.arange(len(indices)), 'row_index': indices,
                          'platform': frame.iloc[indices].platform.to_numpy(),
                          'review_id': frame.iloc[indices].review_id.to_numpy(),
                          'sentiment': frame.iloc[indices].sentiment.to_numpy()})
            for name, indices in [('train', train), ('test', test)]], ignore_index=True)
    else:
        membership = frozen_membership.copy()
    indices = {name: membership[membership.split.eq(name)].sort_values('matrix_row').row_index.to_numpy()
               for name in ('train', 'test')}
    if (len(membership) != len(frame) or membership.row_index.duplicated().any()
            or set(membership.row_index) != set(range(len(frame)))):
        raise ValueError('Membership tidak mencakup tepat satu baris per ulasan')
    if set(frame.iloc[indices['train']].clean_text) & set(frame.iloc[indices['test']].clean_text):
        raise ValueError('Teks identik melintasi train/test')
    vectorizer = make_vectorizer(experiment)
    matrices = {'train': vectorizer.fit_transform(frame.iloc[indices['train']].clean_text)}
    matrices['test'] = vectorizer.transform(frame.iloc[indices['test']].clean_text)
    if matrices['train'].shape != (spec.train_rows, spec.feature_count) or matrices['test'].shape != (spec.test_rows, spec.feature_count):
        raise ValueError('Dimensi split/fitur berbeda dari konfigurasi laporan')
    labels = {name: frame.iloc[indices[name]].sentiment.to_numpy() for name in indices}
    return vectorizer, matrices, labels, membership


def train_models(matrices, labels, experiment, output):
    """Latih konfigurasi laporan; tidak mencari parameter menggunakan test."""
    output = Path(output)
    spec = get_experiment(experiment)
    for split in ('train', 'test'):
        matrix, target = matrices[split], np.asarray(labels[split])
        if (matrix.shape[0] != len(target) or matrix.shape[1] != spec.feature_count
                or target.ndim != 1 or set(target) != set(CLASSES)
                or not np.isfinite(matrix.data).all() or (matrix.data < 0).any()):
            raise ValueError(f'Fitur/label {split} tidak valid sebelum training')
    models, metadata, predictions = {}, {}, {}
    for name, model in make_models(experiment).items():
        started = time.perf_counter()
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter('always')
            model.fit(matrices['train'], labels['train'])
        seconds = time.perf_counter() - started
        if any(issubclass(w.category, ConvergenceWarning) for w in captured):
            raise RuntimeError(f'{name} tidak konvergen; tidak menyesuaikan parameter dari test')
        path = output / f'{name}.pkl'
        joblib.dump(model, path)
        loaded = joblib.load(path)
        predicted = loaded.predict(matrices['test'])
        if not np.array_equal(predicted, model.predict(matrices['test'])):
            raise ValueError(f'Prediksi berubah setelah reload: {name}')
        metrics, report, cm = compute_metrics(labels['test'], predicted)
        models[name] = loaded
        metadata[name] = {'metrics': metrics, 'classification_report': report,
                          'confusion_matrix': cm.tolist(), 'training_seconds': seconds,
                          'model_sha256': sha256(path)}
        predictions[name] = predicted
    return metadata, predictions


def reproduce(experiment, output_root, root=PROJECT_ROOT):
    """Rekonstruksi raw→dataset→split→TF-IDF→model→evaluasi pada folder baru."""
    root, output_root = Path(root).resolve(), Path(output_root).resolve()
    if output_root == root or not output_root.is_relative_to(root):
        raise ValueError('Output reproduksi harus berada dalam subdirektori proyek')
    target = output_root / experiment
    if target.exists():
        raise FileExistsError(f'Output sudah ada; gunakan folder baru: {target}')
    raw = pd.read_csv(root / RAW_SNAPSHOT)
    legacy, _ = prepare_dataset(raw, 'v1')
    frame, counts = prepare_dataset(raw, experiment, legacy_population=legacy)
    spec = get_experiment(experiment)
    reference = pd.read_csv(root / spec.dataset)
    pd.testing.assert_frame_equal(frame, reference)
    # Controlled mempertahankan split V1; V3 mempertahankan split V2. Untuk
    # skenario lain, split dibangun dari aturan laporan dan diperiksa terhadap arsip.
    frozen = None
    if experiment in ('v2_controlled', 'v3'):
        source_spec = get_experiment('v1' if experiment == 'v2_controlled' else 'v2')
        frozen = pd.read_csv(root / source_spec.features_dir / 'split_membership.csv')
    vectorizer, matrices, labels, membership = build_features(frame, experiment, frozen_membership=frozen)
    old_mem = pd.read_csv(root / spec.features_dir / 'split_membership.csv')
    for column in ('row_index', 'split', 'matrix_row', 'review_id'):
        if not np.array_equal(membership[column], old_mem[column]):
            raise ValueError(f'Membership hasil rekonstruksi berbeda: {experiment}/{column}')
    old_vec = joblib.load(root / spec.vectorizer)
    for split in ('train', 'test'):
        indices = membership[membership.split.eq(split)].sort_values('matrix_row').row_index.to_numpy()
        delta = matrices[split] - old_vec.transform(frame.iloc[indices].clean_text)
        if delta.nnz and np.max(np.abs(delta.data)) > 1e-12:
            raise ValueError(f'Fitur hasil fit berbeda dari referensi: {experiment}/{split}')
    target.mkdir(parents=True)
    frame.to_csv(target / 'processed_reviews.csv', index=False, lineterminator='\n')
    membership.to_csv(target / 'split_membership.csv', index=False, lineterminator='\n')
    joblib.dump(vectorizer, target / 'tfidf_vectorizer.pkl')
    for split, matrix in matrices.items():
        sparse.save_npz(target / f'X_{split}_tfidf.npz', matrix)
        pd.DataFrame({'sentiment': labels[split]}).to_csv(target / f'y_{split}.csv', index=False)
    metadata, predictions = train_models(matrices, labels, experiment, target)
    saved = pd.read_csv(root / spec.reports_dir / 'predictions.csv')
    for name, predicted in predictions.items():
        if not np.array_equal(predicted, saved[name]):
            raise ValueError(f'Prediksi reproduksi berbeda: {experiment}/{name}; hasil baru tidak mengganti sejarah')
    pd.DataFrame({'y_true': labels['test'], **predictions}).to_csv(target / 'predictions.csv', index=False)
    receipt = {'experiment': experiment, 'configuration_source': 'PDF Tabel VIII/X/XI',
               'created_utc': datetime.now(timezone.utc).isoformat(), 'environment': environment(),
               'raw_sha256': sha256(root / RAW_SNAPSHOT), 'preprocessing_counts': counts,
               'dataset_values_match': True, 'membership_matches': True, 'features_match': True,
               'all_predictions_match': True, 'hyperparameter_search_performed': False,
               'cv_limitations': 'Rekonstruksi konfigurasi historis; bukan eksperimen baru bebas leakage.',
               'models': metadata}
    receipt['files'] = {p.name: sha256(p) for p in sorted(target.iterdir()) if p.is_file()}
    write_json(target / 'reproduction.json', receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run'])
    parser.add_argument('--experiment', choices=[*EXPERIMENTS, 'all'], default='all')
    parser.add_argument('--output-root', default='output/reproduction')
    args = parser.parse_args()
    keys = list(EXPERIMENTS) if args.experiment == 'all' else [args.experiment]
    for key in keys:
        result = reproduce(key, PROJECT_ROOT / args.output_root)
        print(json.dumps({'experiment': key, 'all_predictions_match': result['all_predictions_match']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
