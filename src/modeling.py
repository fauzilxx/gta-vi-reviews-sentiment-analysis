"""Nama model, perhitungan evaluasi, dan model gabungan untuk aplikasi aktif."""

import json
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC


CLASSES = ['Negative', 'Neutral', 'Positive']
BASE_MODEL_NAMES = {
    'naive_bayes': 'Multinomial Naive Bayes',
    'logistic_regression': 'Logistic Regression',
    'linear_svm': 'LinearSVC',
}
MODEL_NAMES = {
    **BASE_MODEL_NAMES,
    'soft_voting_ensemble': 'Soft-Voting Ensemble (SVM+LR)',
}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def compute_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.ndim != 1 or y_pred.shape != y_true.shape or not len(y_true):
        raise ValueError('Label dan prediksi harus berupa vektor nonkosong berukuran sama')
    if not set(y_true).issubset(CLASSES) or not set(y_pred).issubset(CLASSES):
        raise ValueError('Label/prediksi mengandung kelas yang tidak dikenal')
    report = classification_report(y_true, y_pred, labels=CLASSES, output_dict=True, zero_division=0)
    metrics = {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision_macro': float(report['macro avg']['precision']),
        'recall_macro': float(report['macro avg']['recall']),
        'f1_macro': float(report['macro avg']['f1-score']),
        'precision_weighted': float(report['weighted avg']['precision']),
        'recall_weighted': float(report['weighted avg']['recall']),
        'f1_weighted': float(report['weighted avg']['f1-score']),
    }
    return metrics, report, confusion_matrix(y_true, y_pred, labels=CLASSES)


def make_models(experiment='v3'):
    """Konfigurasi beku Tabel X; perubahan metode harus menjadi eksperimen baru."""
    from src.experiments import get_experiment
    get_experiment(experiment)
    initial = experiment == 'v1'
    models = {
        'naive_bayes': MultinomialNB(alpha=1.0, fit_prior=True),
        'logistic_regression': LogisticRegression(
            C=1.0, class_weight='balanced' if initial else
            {'Negative': 1.0, 'Neutral': 4.0, 'Positive': 1.0},
            solver='lbfgs', max_iter=2000, tol=1e-4, random_state=42),
        'linear_svm': LinearSVC(C=1.0 if initial else .25, class_weight='balanced',
            dual='auto', max_iter=10000, tol=1e-4, random_state=42),
    }
    if experiment == 'v3':
        models['linear_svm'] = CalibratedClassifierCV(models['linear_svm'], method='sigmoid', cv=5)
        models['soft_voting_ensemble'] = ThresholdCalibratedEnsemble(weights=(1, 2), neutral_multiplier=1.3)
    return models


class ThresholdCalibratedEnsemble(BaseEstimator, ClassifierMixin):
    """Soft-voting ensemble of Calibrated LinearSVC + LogisticRegression with Neutral multiplier."""

    def __init__(self, weights=(1, 2), neutral_multiplier=1.3):
        self.weights = weights
        self.neutral_multiplier = neutral_multiplier

    def fit(self, X, y):
        self.svm_cal_ = CalibratedClassifierCV(
            LinearSVC(C=0.25, class_weight='balanced', dual='auto', max_iter=10000, tol=1e-4, random_state=42),
            method='sigmoid',
            cv=5,
        )
        self.logreg_ = LogisticRegression(
            C=1.0,
            class_weight={'Negative': 1.0, 'Neutral': 4.0, 'Positive': 1.0},
            solver='lbfgs',
            max_iter=2000,
            tol=1e-4,
            random_state=42,
        )
        self.svm_cal_.fit(X, y)
        self.logreg_.fit(X, y)
        self.classes_ = self.logreg_.classes_
        self.n_features_in_ = self.logreg_.n_features_in_
        return self

    def predict_proba(self, X):
        w_svm, w_lr = self.weights
        p_svm = self.svm_cal_.predict_proba(X)
        p_lr = self.logreg_.predict_proba(X)
        probs = (w_svm * p_svm + w_lr * p_lr) / (w_svm + w_lr)
        if self.neutral_multiplier != 1.0:
            neu_idx = list(self.classes_).index('Neutral')
            probs[:, neu_idx] *= self.neutral_multiplier
            probs = probs / probs.sum(axis=1, keepdims=True)
        return probs

    def predict(self, X):
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]
