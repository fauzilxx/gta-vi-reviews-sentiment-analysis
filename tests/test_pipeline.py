"""Pemeriksaan persiapan data aktif tanpa membuat data atau model baru."""

import unittest
from unittest.mock import patch

import numpy as np

from src.artifacts import validate_artifacts
from src.predict import PROJECT_ROOT
from src.preprocessing import assign_sentiment, clean_text


class PipelineTests(unittest.TestCase):
    def test_rating_boundaries_and_invalid_inputs(self):
        for score, expected in [(0, 'Negative'), (4, 'Negative'), (5, 'Neutral'), (7, 'Neutral'),
                                (8, 'Positive'), (10, 'Positive'), (np.int64(6), 'Neutral')]:
            self.assertEqual(assign_sentiment(score), expected)
        for value in [-1, 11, 4.9, np.nan, np.inf, None, True, 'invalid']:
            with self.subTest(value=value), self.assertRaises(ValueError):
                assign_sentiment(value)

    def test_cleaning_preserves_negation_and_unicode(self):
        self.assertEqual(clean_text("I don't like it", version='unicode-v2'), 'i do not like it')
        self.assertEqual(clean_text('ไม่ดี', version='unicode-v2'), 'ไม่ดี')
        self.assertEqual(clean_text('cafe\u0301', version='unicode-v2'), 'café')
        self.assertEqual(clean_text('12345 !!! https://example.com', version='unicode-v2'), '')

    def test_active_saved_features_match_dataset_and_have_no_text_overlap(self):
        result = validate_artifacts(PROJECT_ROOT / 'data/processed/v2/processed_reviews_v2.csv',
                                    PROJECT_ROOT / 'data/processed/v2', PROJECT_ROOT / 'models/v2')
        self.assertEqual(result['train']['shape'], [40471, 55000])
        self.assertEqual(result['test']['shape'], [10118, 55000])
        self.assertEqual(result['overlap_clean_text'], 0)

    def test_changed_dataset_checksum_is_rejected(self):
        with patch('src.artifacts.sha256', return_value='changed'):
            with self.assertRaisesRegex(ValueError, 'Dataset berubah'):
                validate_artifacts(PROJECT_ROOT / 'data/processed/v2/processed_reviews_v2.csv',
                                   PROJECT_ROOT / 'data/processed/v2', PROJECT_ROOT / 'models/v2')
