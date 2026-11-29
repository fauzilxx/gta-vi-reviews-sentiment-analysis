"""Uji penerimaan bahasa; layanan online diganti respons terkontrol pada unit test."""

import unittest
from unittest.mock import AsyncMock, Mock, patch

from src.translation import (MAX_REVIEW_CHARS, TranslationError, meaning_checks,
                             translate_to_english, translation_chunks, prepare_review, TranslationQuotaError)
from src.review_prediction import analyze_review_text


class TranslationTests(unittest.TestCase):
    def test_english_bypasses_online_service(self):
        with patch('src.translation._request_translation', new_callable=AsyncMock) as request:
            result = translate_to_english("This game isn't bad!", 'en')
        self.assertEqual(result.english_text, "This game isn't bad!")
        self.assertFalse(result.translated)
        request.assert_not_awaited()

    def test_original_unicode_and_negation_are_sent_without_cleaning(self):
        original = 'このゲームは悪くないです！'
        with patch('src.translation._request_translation', new_callable=AsyncMock,
                   return_value=('This game is not bad!', 'ja')) as request:
            result = translate_to_english(original)
        request.assert_awaited_once_with(original, 'auto')
        self.assertEqual(result.original_text, original)
        self.assertEqual(result.english_text, 'This game is not bad!')
        self.assertEqual(result.source_language, 'ja')

    def test_bad_input_does_not_call_translation(self):
        with patch('src.translation._request_translation', new_callable=AsyncMock) as request:
            for text in ['', '   ', '123 !!! https://example.com', 'a' * (MAX_REVIEW_CHARS + 1)]:
                with self.subTest(text=text[:20]), self.assertRaises(TranslationError):
                    translate_to_english(text)
            with self.assertRaises(TranslationError):
                translate_to_english('Game bagus', 'unsupported')
        request.assert_not_awaited()

    def test_failed_or_timed_out_service_never_falls_back_to_original(self):
        for error in [TimeoutError(), RuntimeError('service unavailable')]:
            with self.subTest(error=type(error).__name__), \
                 patch('src.translation._request_translation', new_callable=AsyncMock, side_effect=error):
                with self.assertRaises(TranslationError):
                    translate_to_english('Game ini tidak bagus.')

    def test_empty_unchanged_or_unrecognized_response_is_rejected(self):
        for response in [('', 'id'), ('Game ini bagus', 'id'), ('12345', 'id'), ('Good game', 'unknown')]:
            with self.subTest(response=response), \
                 patch('src.translation._request_translation', new_callable=AsyncMock, return_value=response):
                with self.assertRaises(TranslationError):
                    translate_to_english('Game ini bagus')

    def test_negation_and_mixed_opinions_are_flagged_for_review(self):
        self.assertTrue(meaning_checks('Game ini tidak bagus', 'This game is good', 'id'))
        self.assertFalse(meaning_checks('Game ini tidak bagus', 'This game is not good', 'id'))
        self.assertTrue(meaning_checks('Ceritanya bagus tetapi sering macet',
                                       'The story is good but it crashes often', 'id'))

    def test_auto_detected_english_is_preserved_without_rewording(self):
        with patch('src.translation._request_translation', new_callable=AsyncMock,
                   return_value=('This game is good.', 'en')):
            result = translate_to_english('This game is not bad.')
        self.assertEqual(result.english_text, 'This game is not bad.')
        self.assertFalse(result.translated)

    def test_official_api_sends_plain_original_and_reads_detected_language(self):
        response = Mock()
        response.json.return_value = {'data': {'translations': [
            {'translatedText': 'This game is not bad.', 'detectedSourceLanguage': 'id'}]}}
        with patch.dict('os.environ', {'GTA_TRANSLATION_GOOGLE_API_KEY': 'unit-test-only'}), \
             patch('src.translation.httpx.AsyncClient') as factory, \
             patch('src.translation._request_mymemory', new_callable=AsyncMock) as free_provider:
            client = factory.return_value.__aenter__.return_value
            client.post = AsyncMock(return_value=response)
            result = translate_to_english('Game ini tidak buruk.')
        payload = client.post.call_args.kwargs['json']
        self.assertEqual(payload, {'q': 'Game ini tidak buruk.', 'target': 'en', 'format': 'text'})
        self.assertEqual(result.english_text, 'This game is not bad.')
        self.assertEqual(result.source_language, 'id')
        self.assertEqual(result.provider, 'Google Cloud Translation')
        free_provider.assert_not_awaited()

    def test_chunks_preserve_whole_sentences_and_utf8_limit(self):
        sentences = ['Ini ulasan yang cukup panjang dan tidak boleh terpotong.'] * 15
        chunks = translation_chunks(' '.join(sentences))
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk.encode('utf-8')) <= 500 for chunk in chunks))
        self.assertEqual(' '.join(chunks), ' '.join(sentences))
        self.assertEqual(translation_chunks('Versi 3.5 bagus. Namun sering macet.'),
                         ['Versi 3.5 bagus. Namun sering macet.'])
        with self.assertRaises(TranslationError):
            translation_chunks('あ' * 170)

    def test_free_quota_exhausted_never_becomes_a_translation(self):
        response = Mock()
        response.json.return_value = {'responseStatus': 429, 'quotaFinished': True,
                                     'responseData': {'translatedText': 'QUOTA EXCEEDED'}}
        with patch('src.translation.httpx.AsyncClient') as factory, \
             patch.dict('os.environ', {'GTA_TRANSLATION_GOOGLE_API_KEY': ''}):
            client = factory.return_value.__aenter__.return_value
            client.get = AsyncMock(return_value=response)
            with self.assertRaisesRegex(TranslationError, 'Kuota'):
                translate_to_english('Game ini bagus.', 'id')

    def test_ambiguous_language_requires_manual_choice_before_online_request(self):
        with patch('src.translation.detect_langs', return_value=[]), \
             patch('src.translation.httpx.AsyncClient') as client:
            with self.assertRaisesRegex(TranslationError, 'ambigu'):
                translate_to_english('Some mixed words')
        client.assert_not_called()

    def test_mixed_indonesian_is_not_silently_passed_as_english(self):
        detected = Mock(lang='en', prob=0.99)
        with patch('src.translation.detect_langs', return_value=[detected]), \
             patch('src.translation.httpx.AsyncClient') as client, \
             patch.dict('os.environ', {'GTA_TRANSLATION_GOOGLE_API_KEY': ''}):
            with self.assertRaisesRegex(TranslationError, 'mencampur'):
                translate_to_english('Ceritanya bagus but the game keeps crashing.')
        client.assert_not_called()

    def test_model_disagreement_is_reported_without_changing_selected_label(self):
        class Bundle:
            models = {'logistic_regression': object(), 'linear_svm': object()}

        def prediction(text, name, bundle):
            return {'label': 'Positive' if name == 'logistic_regression' else 'Negative'}

        with patch('src.review_prediction.predict_sentiment', side_effect=prediction):
            result = analyze_review_text('The story is good but the game crashes.',
                                            'logistic_regression', Bundle())
        self.assertTrue(result['models_disagree'])
        self.assertEqual(result['prediction']['label'], 'Positive')

    def test_quota_fallback_preserves_original_and_labels_direct_mode(self):
        original = 'Game ini tidak bagus.'
        with patch('src.translation.translate_to_english', side_effect=TranslationQuotaError('Kuota habis')):
            result = prepare_review(original, 'id')
        self.assertEqual(result.original_text, original)
        self.assertEqual(result.english_text, original)
        self.assertEqual(result.analysis_mode, 'direct')
        self.assertFalse(result.translated)
        self.assertEqual(result.fallback_reason, 'translation_quota_exhausted')

    def test_other_translation_errors_do_not_silently_fall_back(self):
        with patch('src.translation.translate_to_english', side_effect=TranslationError('Bahasa ambigu')):
            with self.assertRaisesRegex(TranslationError, 'ambigu'):
                prepare_review('Some mixed words')
