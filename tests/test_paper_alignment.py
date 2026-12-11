"""Regresi kesesuaian lintas eksperimen dan isolasi tampilan hasil."""

import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.experiments import EXPERIMENTS, PROJECT_ROOT
from src.modeling import make_models
from src.predict import load_model_bundle, predict_sentiment
from src.reproduce import prepare_dataset, build_features


class PaperAlignmentTests(unittest.TestCase):
    def test_raw_reconstructs_each_report_population_exactly(self):
        raw = pd.read_csv(PROJECT_ROOT / 'data/raw/paper_snapshot.csv')
        legacy, _ = prepare_dataset(raw, 'v1')
        for key, spec in EXPERIMENTS.items():
            with self.subTest(experiment=key):
                frame, counts = prepare_dataset(raw, key, legacy_population=legacy)
                pd.testing.assert_frame_equal(frame, pd.read_csv(PROJECT_ROOT / spec.dataset))
                self.assertEqual(counts['final'], spec.rows)

    def test_controlled_cannot_silently_resplit(self):
        with self.assertRaisesRegex(ValueError, 'split V1'):
            build_features(pd.DataFrame(), 'v2_controlled')

    def test_models_follow_table_x_without_adding_calibration_to_baselines(self):
        initial = make_models('v1')
        controlled = make_models('v2_controlled')
        latest = make_models('v3')
        self.assertEqual(initial['linear_svm'].C, 1.0)
        self.assertFalse(hasattr(controlled['linear_svm'], 'predict_proba'))
        self.assertEqual(controlled['linear_svm'].C, .25)
        self.assertEqual(controlled['logistic_regression'].class_weight['Neutral'], 4)
        self.assertEqual(latest['linear_svm'].cv, 5)
        self.assertEqual(latest['soft_voting_ensemble'].weights, (1, 2))

    def test_uncalibrated_svm_returns_margin_not_fake_probability(self):
        bundle = load_model_bundle(experiment='v2_controlled')
        result = predict_sentiment('I really enjoy this excellent game.', 'linear_svm', bundle)
        self.assertEqual(result['score_kind'], 'margin')
        self.assertEqual(result['probabilities'], {})
        self.assertEqual(set(result['scores']), set(bundle.models['linear_svm'].classes_))

    def test_switching_experiments_updates_population_and_model_choices_without_fit(self):
        with patch('sklearn.feature_extraction.text.TfidfVectorizer.fit_transform', side_effect=AssertionError('No fit')):
            app = AppTest.from_file(str(PROJECT_ROOT / 'dashboard/app.py'), default_timeout=90).run()
            for key, spec in EXPERIMENTS.items():
                app.selectbox(key='experiment').set_value(key).run()
                self.assertFalse(list(app.exception))
                self.assertFalse(list(app.error))
                self.assertEqual(app.metric[0].value, f'{spec.rows:,}')
            app.selectbox(key='experiment').set_value('v2_controlled').run()
            app.switch_page('app_pages/prediction.py').run()
            app.selectbox(key='source_language').set_value('en')
            app.text_area(key='review_text').set_value('I really enjoy this excellent game.')
            app.button(key='translate_submit').click().run()
            self.assertEqual(len(app.segmented_control(key='prediction_model').options), 3)
            app.segmented_control(key='prediction_model').set_value('linear_svm')
            app.checkbox(key='meaning_confirmed').check()
            app.button(key='predict_submit').click().run()
            self.assertFalse(list(app.exception))
            self.assertTrue(any('bukan probabilitas' in item.value for item in app.caption))
            app.selectbox(key='experiment').set_value('v3').run()
            self.assertFalse(list(app.exception))
            self.assertIsNone(app.session_state.get('_review_analysis'))


if __name__ == '__main__':
    unittest.main()
