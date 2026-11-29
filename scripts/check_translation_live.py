"""Coba terjemahan sungguhan pada contoh buatan; bukan benchmark akurasi semua bahasa."""

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.predict import load_model_bundle, predict_sentiment
from src.translation import TranslationError, meaning_checks, translate_to_english

SAMPLES = [
    ('Indonesia', 'id', 'Positive', 'Game ini sangat bagus, ceritanya menarik dan saya menikmati permainannya.'),
    ('Indonesia', 'id', 'Negative', 'Game ini mengecewakan, sering macet dan saya menyesal membelinya.'),
    ('Indonesia', 'id', 'Positive', 'Game ini tidak buruk, saya cukup menikmatinya.'),
    ('Indonesia', 'id', 'Negative', 'Game ini tidak sebagus harapan saya, performanya buruk.'),
    ('Inggris', 'en', 'Positive', 'This game is excellent and I enjoy playing it.'),
    ('Inggris', 'en', 'Negative', 'This game is terrible and keeps crashing.'),
    ('Spanyol', 'es', 'Positive', 'Este juego es excelente y me encanta jugarlo.'),
    ('Spanyol', 'es', 'Negative', 'Este juego es terrible y me arrepiento de comprarlo.'),
    ('Jepang', 'ja', 'Positive', 'このゲームは素晴らしいです。物語が面白くて、とても楽しいです。'),
    ('Jepang', 'ja', 'Negative', 'このゲームはひどいです。何度もクラッシュして、買って後悔しました。'),
    ('Arab', 'ar', 'Positive', 'هذه اللعبة رائعة والقصة جميلة وأنا أستمتع باللعب كثيرا'),
    ('Arab', 'ar', 'Negative', 'هذه اللعبة سيئة جدا وتتوقف باستمرار وأنا نادم على شرائها'),
    ('Thailand', 'th', 'Positive', 'เกมนี้ยอดเยี่ยมมาก เนื้อเรื่องสนุกและฉันชอบเล่นมาก'),
    ('Thailand', 'th', 'Negative', 'เกมนี้แย่มาก เกมค้างบ่อยและฉันเสียใจที่ซื้อมา'),
    ('Campuran', 'auto', None, 'Ceritanya bagus but the game keeps crashing and I cannot enjoy it.'),
    ('Indonesia', 'auto', None, 'Grafiknya bagus tetapi game ini sering macet.'),
]


def run():
    bundle = load_model_bundle()
    rows = []
    destination = Path('reports/v3/translation_live_examples.json')
    for language, code, intended, text in SAMPLES:
        row = {'language': language, 'source_option': code, 'original_text': text,
               'illustrative_intended_category': intended}
        try:
            translation = translate_to_english(text, code)
            row.update(english_text=translation.english_text, detected_language=translation.source_language,
                       review_notes=meaning_checks(text, translation.english_text, translation.source_language))
            row['model_labels'] = {name: predict_sentiment(translation.english_text, name, bundle)['label']
                                   for name in bundle.models}
            row['translation_request_completed'] = True
            print(language, intended, '->', row['model_labels']['soft_voting_ensemble'],
                  '|', translation.english_text, flush=True)
        except (TranslationError, ValueError) as error:
            row.update(translation_request_completed=False, error=str(error))
            print(language, 'ERROR', str(error), flush=True)
        rows.append(row)
        destination.write_text(json.dumps({'checked_utc': datetime.now(timezone.utc).isoformat(),
            'project_models_retrained': False, 'limit': 'Handwritten examples, not an independent accuracy benchmark. '
            'A completed translation request does not prove semantic equivalence.',
            'examples': rows}, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    run()
