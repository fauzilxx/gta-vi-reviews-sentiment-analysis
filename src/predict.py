"""Read-only model persistence and inference, independent of Streamlit and cwd."""

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import FeatureUnion

from src.artifacts import environment, sha256, json_safe_params
from src.modeling import CLASSES
from src.preprocessing import clean_text
from src.experiments import DEFAULT_EXPERIMENT, get_experiment

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ModelBundle:
    models: dict[str, Any]
    vectorizer: Any
    feature_manifest: dict
    training_manifest: dict
    evaluation: dict


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def resolve_project_file(root, filename):
    root = Path(root).resolve()
    path = (root / filename).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Path artifact berada di luar direktori proyek')
    return path


def artifact_signature(root=PROJECT_ROOT, experiment=DEFAULT_EXPERIMENT):
    """Cheap cache invalidation when a file used by the dashboard changes."""
    root = Path(root)
    spec = get_experiment(experiment)
    files = [root / spec.dataset, root / 'src/preprocessing.py', root / spec.vectorizer,
             *sorted((root / spec.features_dir).glob('*')),
             *sorted((root / spec.models_dir).glob('*')),
             *sorted((root / spec.reports_dir).rglob('*'))]
    return tuple((str(path), path.stat().st_mtime_ns, path.stat().st_size)
                 for path in files if path.is_file())


def _vectorizer_dim(vectorizer):
    if isinstance(vectorizer, FeatureUnion):
        return sum(len(t.vocabulary_) for _, t in vectorizer.transformer_list)
    return len(vectorizer.vocabulary_)


def load_model_bundle(root=PROJECT_ROOT, experiment=DEFAULT_EXPERIMENT):
    """Validate saved artifact checksums/versions and load; never fit or split."""
    root = Path(root).resolve()
    spec = get_experiment(experiment)
    features_path = root / spec.feature_manifest
    training_path = root / spec.training_manifest
    features = read_json(features_path)
    training = read_json(training_path)
    evaluation = read_json(root / spec.evaluation_path)
    verification = read_json(root / spec.verification_path)
    if environment() != features['environment'] or environment() != training['environment']:
        raise ValueError('Versi Python/paket tidak sesuai environment model tersimpan')
    if sha256(features_path) != training['feature_manifest_sha256'] or sha256(features_path) != evaluation['feature_manifest_sha256']:
        raise ValueError('Manifest fitur tidak sesuai eksperimen')
    if sha256(training_path) != evaluation['training_manifest_sha256']:
        raise ValueError('Manifest model tidak sesuai hasil evaluasi')
    for paths in [features['files'], verification['files']]:
        for filename, expected in paths.items():
            if sha256(resolve_project_file(root, filename)) != expected:
                raise ValueError(f'Checksum artifact tidak sesuai: {Path(filename).name}')
    if sha256(root / spec.dataset) != features['dataset_sha256']:
        raise ValueError('Dataset processed berbeda dari eksperimen')
    if features['cleaning_version'] not in {'legacy-v1', 'unicode-v2'}:
        raise ValueError('Versi cleaning artifact belum didukung untuk eksperimen ini')
    if sha256(root / 'src/preprocessing.py') != features['source_files']['src/preprocessing.py']:
        raise ValueError('Kode preprocessing berbeda dari versi yang membentuk dataset training')
    plan_path = resolve_project_file(root, training['plan_path'])
    if sha256(plan_path) != training['plan_sha256']:
        raise ValueError('Rencana training tidak sesuai model tersimpan')
    plan = read_json(plan_path)
    if set(training['models']) != set(spec.model_keys) or set(evaluation['models']) != set(spec.model_keys):
        raise ValueError('Daftar model tidak sesuai eksperimen')
    vector_path = root / spec.vectorizer
    if vector_path.resolve() not in {resolve_project_file(root, name) for name in features['files']}:
        raise ValueError('Vectorizer tidak terdaftar pada manifest')
    vectorizer = joblib.load(vector_path)
    expected_dim = _vectorizer_dim(vectorizer)
    models = {}
    for name, info in training['models'].items():
        path = resolve_project_file(root, info['path'])
        if sha256(path) != info['sha256']:
            raise ValueError(f'Checksum model tidak sesuai: {name}')
        model = joblib.load(path)
        if model.n_features_in_ != expected_dim or list(model.classes_) != CLASSES:
            raise ValueError(f'Dimensi/kelas model tidak sesuai vectorizer: {name}')
        if json_safe_params(model.get_params()) != info['parameters'] or json_safe_params(model.get_params()) != plan['models'][name]:
            raise ValueError(f'Konfigurasi model tidak sesuai rencana: {name}')
        models[name] = model
    if evaluation['classes'] != CLASSES:
        raise ValueError('Urutan kelas evaluasi tidak sesuai')
    ranking = sorted(evaluation['models'], key=lambda name: (-evaluation['models'][name]['metrics']['f1_macro'], name))
    if evaluation['ranking_macro_f1'] != ranking:
        raise ValueError('Peringkat Macro F1 tidak sesuai metrik')
    return ModelBundle(models, vectorizer, features, training, evaluation)


def predict_sentiment(text, model_name, bundle):
    if model_name not in bundle.models:
        raise ValueError('Algoritma tidak dikenal')
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Tuliskan ulasan terlebih dahulu.')
    cleaned = clean_text(text, version=bundle.feature_manifest['cleaning_version'])
    if not cleaned:
        raise ValueError('Ulasan tidak memiliki teks yang dapat dianalisis setelah pembersihan.')
    matrix = bundle.vectorizer.transform([cleaned])
    if matrix.nnz == 0:
        raise ValueError('Tidak ada kata atau frasa yang dikenali model. Coba ulasan yang lebih lengkap.')
    label = str(bundle.models[model_name].predict(matrix)[0])
    if label not in CLASSES:
        raise ValueError('Model menghasilkan kelas yang tidak dikenal')
    model = bundle.models[model_name]
    is_probability = hasattr(model, 'predict_proba')
    scores = model.predict_proba(matrix)[0] if is_probability else model.decision_function(matrix)[0]
    prob_map = {str(cls): float(p) for cls, p in zip(model.classes_, scores)}
    return {
        'label': label,
        'model': model_name,
        'clean_text': cleaned,
        'recognized_features': int(matrix.nnz),
        'confidence': float(max(prob_map.values())),
        'probabilities': prob_map if is_probability else {},
        'scores': prob_map,
        'score_kind': 'probability' if is_probability else 'margin',
    }


def load_reviews(root=PROJECT_ROOT, experiment=DEFAULT_EXPERIMENT):
    root = Path(root)
    spec = get_experiment(experiment)
    path = root / spec.dataset
    manifest = read_json(root / spec.feature_manifest)
    if sha256(path) != manifest['dataset_sha256']:
        raise ValueError('Dataset berubah dari eksperimen')
    frame = pd.read_csv(path, usecols=['platform', 'published_date', 'score', 'clean_text', 'sentiment'])
    if frame.isna().any().any() or set(frame.sentiment) != set(CLASSES):
        raise ValueError('Dataset tidak lengkap')
    expected = np.select([frame.score <= 4, frame.score <= 7], ['Negative', 'Neutral'], default='Positive')
    if (not frame.score.between(0, 10).all() or not frame.score.mod(1).eq(0).all()
            or not frame.sentiment.eq(expected).all()):
        raise ValueError('Label dataset tidak sesuai strategi rating')
    frame['text_length'] = frame.clean_text.str.len()
    return frame


def eda_summary(frame, vectorizer):
    """Descriptive counts only, with no fitting or changes to model vocabulary."""
    counts = Counter()
    word_vec = vectorizer.transformer_list[0][1] if isinstance(vectorizer, FeatureUnion) else vectorizer
    tokenize = word_vec.build_tokenizer()
    for text in frame.clean_text:
        counts.update(tokenize(text))
    lengths, edges = np.histogram(frame.text_length, bins=40)
    return {
        'words': pd.DataFrame(counts.most_common(30), columns=['Kata', 'Kemunculan']),
        'length_histogram': pd.DataFrame({'Awal': edges[:-1], 'Akhir': edges[1:], 'Ulasan': lengths}),
    }
