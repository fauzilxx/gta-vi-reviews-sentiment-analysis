"""Identitas empat eksperimen pada Tabel XI laporan; tidak melakukan I/O atau fit."""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENT = 'v3'


@dataclass(frozen=True)
class Experiment:
    key: str
    title: str
    dataset: str
    features_dir: str
    vectorizer: str
    models_dir: str
    reports_dir: str
    cleaning: str
    rows: int
    train_rows: int
    test_rows: int
    feature_count: int
    role: str

    @property
    def model_keys(self):
        base = ('naive_bayes', 'logistic_regression', 'linear_svm')
        return base + (('soft_voting_ensemble',) if self.key == 'v3' else ())

    @property
    def feature_manifest(self):
        return f'{self.features_dir}/manifest' + ('.release.json' if self.key == 'v1' else '.json')

    @property
    def training_manifest(self):
        return f'{self.models_dir}/training_manifest' + ('.release.json' if self.key == 'v1' else '.json')

    @property
    def evaluation_path(self):
        return f'{self.reports_dir}/evaluation' + ('.release.json' if self.key == 'v1' else '.json')

    @property
    def verification_path(self):
        return f'{self.reports_dir}/evaluation_verification.runtime.json'


EXPERIMENTS = {
    'v1': Experiment('v1', 'V1 · eksperimen awal',
        'data/processed/grouped_v1/processed_reviews.csv', 'data/processed/grouped_v1',
        'models/grouped_v1/tfidf_vectorizer.pkl', 'models/grouped_v1', 'reports/grouped_v1',
        'legacy-v1', 49981, 39985, 9996, 20000, 'Eksperimen awal; bukan konfigurasi utama.'),
    'v2_controlled': Experiment('v2_controlled', 'V2 Controlled · perbandingan utama',
        'data/processed/v2_controlled/processed_reviews_v2.csv', 'data/processed/v2_controlled',
        'models/v2_controlled/tfidf_vectorizer.pkl', 'models/v2_controlled', 'reports/v2_controlled',
        'unicode-v2', 49981, 39985, 9996, 55000,
        'Perbandingan utama retrospektif; populasi dan keanggotaan split V1 tetap.'),
    'v2': Experiment('v2', 'V2 · pengembangan populasi',
        'data/processed/v2/processed_reviews_v2.csv', 'data/processed/v2',
        'models/v2/tfidf_vectorizer.pkl', 'models/v2', 'reports/v2',
        'unicode-v2', 50589, 40471, 10118, 55000, 'Pengembangan eksploratif; test belum independen.'),
    'v3': Experiment('v3', 'V3 · kalibrasi dan ensemble',
        'data/processed/v2/processed_reviews_v2.csv', 'data/processed/v2',
        'models/v2/tfidf_vectorizer.pkl', 'models/v3', 'reports/v3',
        'unicode-v2', 50589, 40471, 10118, 55000,
        'Dashboard terbaru; eksploratif, test dan validasi internal memiliki keterbatasan.'),
}


def get_experiment(key=DEFAULT_EXPERIMENT):
    try:
        return EXPERIMENTS[key]
    except KeyError as exc:
        raise ValueError(f'Eksperimen tidak dikenal: {key}') from exc
