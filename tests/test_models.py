"""Pemeriksaan hitungan dan deteksi prediksi yang berubah pada versi aktif."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.evaluate import verify_evaluation
from src.modeling import compute_metrics


class ModelTests(unittest.TestCase):
    def test_macro_and_weighted_metrics_with_unpredicted_minority(self):
        truth = ['Negative', 'Negative', 'Negative', 'Neutral', 'Positive']
        metrics, report, matrix = compute_metrics(truth, ['Negative'] * 5)
        self.assertAlmostEqual(metrics['accuracy'], .6)
        self.assertAlmostEqual(metrics['precision_macro'], .2)
        self.assertAlmostEqual(metrics['recall_macro'], 1 / 3)
        self.assertAlmostEqual(metrics['f1_macro'], .25)
        self.assertAlmostEqual(metrics['f1_weighted'], .45)
        self.assertEqual(report['Neutral']['f1-score'], 0)
        np.testing.assert_array_equal(matrix, [[3, 0, 0], [1, 0, 0], [1, 0, 0]])

    def test_changed_saved_prediction_is_rejected(self):
        original = pd.read_csv

        def changed(path, *args, **kwargs):
            frame = original(path, *args, **kwargs)
            if str(path).endswith('predictions.csv'):
                label = frame.loc[0, 'naive_bayes']
                frame.loc[0, 'naive_bayes'] = 'Neutral' if label != 'Neutral' else 'Positive'
            return frame

        with patch('src.evaluate.pd.read_csv', side_effect=changed):
            with self.assertRaisesRegex(ValueError, 'Prediksi tersimpan berbeda'):
                verify_evaluation()
