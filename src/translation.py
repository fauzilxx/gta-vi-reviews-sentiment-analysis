"""Siapkan ulasan berbahasa Inggris tanpa mengubah data atau model training."""

import asyncio
from dataclasses import dataclass
import html
import os
import re
import unicodedata

from googletrans.constants import LANGUAGES
import httpx
from langdetect import DetectorFactory, detect_langs, LangDetectException

MAX_REVIEW_CHARS = 4500
TRANSLATION_TIMEOUT = 45
DetectorFactory.seed = 0
LANGUAGE_OPTIONS = {'auto': 'Deteksi otomatis', 'en': 'Inggris', 'id': 'Indonesia',
                    'es': 'Spanyol', 'ja': 'Jepang', 'ar': 'Arab', 'th': 'Thailand'}
LANGUAGE_OPTIONS.update({code: name.title() for code, name in sorted(LANGUAGES.items(), key=lambda item: item[1])
                         if code not in LANGUAGE_OPTIONS})


class TranslationError(ValueError):
    """Terjemahan belum tersedia; jangan melanjutkan analisis secara diam-diam."""


class TranslationQuotaError(TranslationError):
    """Kuota layanan habis; boleh memakai jalur model langsung sesuai pilihan pengguna."""


@dataclass(frozen=True)
class TranslationResult:
    original_text: str
    english_text: str
    source_language: str
    translated: bool
    provider: str = 'MyMemory'
    analysis_mode: str = 'translated'
    fallback_reason: str = ''


def translation_provider():
    return 'Google Cloud Translation' if os.environ.get('GTA_TRANSLATION_GOOGLE_API_KEY', '').strip() else 'MyMemory (gratis, dengan batas penggunaan)'


def validate_review(text):
    if not isinstance(text, str) or not text.strip():
        raise TranslationError('Tuliskan ulasan terlebih dahulu.')
    text = unicodedata.normalize('NFC', text).strip()
    if len(text) > MAX_REVIEW_CHARS:
        raise TranslationError(f'Ulasan terlalu panjang. Maksimal {MAX_REVIEW_CHARS:,} karakter.')
    without_urls = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    if not any(char.isalpha() for char in without_urls):
        raise TranslationError('Tuliskan ulasan berupa kata atau kalimat, bukan hanya angka atau simbol.')
    return text


def translation_chunks(text):
    """Hormati batas 500 byte tanpa memotong atau membuang bagian kalimat."""
    sentences = re.split(r'(?<=[.!?])\s+|(?<=[。！？])\s*|\n+', text)
    chunks, current = [], ''
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence.encode('utf-8')) > 500:
            raise TranslationError('Ada kalimat terlalu panjang untuk layanan gratis (maksimal 500 byte per kalimat). '
                                   'Pisahkan menjadi beberapa kalimat pendek atau gunakan API resmi.')
        combined = (current + ' ' + sentence).strip()
        if len(combined.encode('utf-8')) <= 500:
            current = combined
        else:
            chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)
    return chunks


async def _request_mymemory(text, source_language):
    source = source_language
    if source == 'auto':
        try:
            detected = detect_langs(text)
        except LangDetectException as exc:
            raise TranslationError('Bahasa belum dapat dikenali. Pilih bahasa asal secara manual.') from exc
        if not detected or detected[0].prob < 0.8:
            raise TranslationError('Bahasa masih ambigu atau bercampur. Pilih bahasa asal secara manual.')
        source = detected[0].lang
        if source == 'en' and re.search(r'\b(ceritanya|grafiknya|tidak|tetapi|bagus|buruk|macet|menikmatinya)\b', text, re.I):
            raise TranslationError('Teks tampak mencampur Indonesia dan Inggris. '
                                   'Pilih Indonesia sebagai bahasa asal, lalu periksa hasil Inggrisnya.')
    if source == 'en':
        return text, 'en'
    chunks = translation_chunks(text)
    translated = []
    async with httpx.AsyncClient(timeout=10.0) as client:
        for chunk in chunks:
            response = await client.get('https://api.mymemory.translated.net/get',
                                        params={'q': chunk, 'langpair': f'{source}|en', 'mt': '1'})
            response.raise_for_status()
            payload = response.json()
            if payload.get('quotaFinished') or str(payload.get('responseStatus')) == '429':
                raise TranslationQuotaError('Kuota penerjemah gratis sudah habis. Coba lagi setelah kuota pulih '
                                       'atau gunakan API resmi. Analisis belum dijalankan.')
            if str(payload.get('responseStatus')) != '200':
                raise TranslationError('Layanan belum dapat menerjemahkan bahasa ini. '
                                       'Periksa bahasa asal atau coba lagi nanti.')
            english = payload.get('responseData', {}).get('translatedText')
            if not isinstance(english, str) or not english.strip():
                raise TranslationError('Layanan tidak menghasilkan terjemahan yang valid.')
            translated.append(english.strip())
    return '\n'.join(translated), source


async def _request_translation(text, source_language):
    api_key = os.environ.get('GTA_TRANSLATION_GOOGLE_API_KEY', '').strip()
    if api_key:
        payload = {'q': text, 'target': 'en', 'format': 'text'}
        if source_language != 'auto':
            payload['source'] = source_language
        async with httpx.AsyncClient(timeout=8.0) as client:
            response = await client.post('https://translation.googleapis.com/language/translate/v2',
                                         params={'key': api_key}, json=payload)
            response.raise_for_status()
            item = response.json()['data']['translations'][0]
            return item['translatedText'], item.get('detectedSourceLanguage', source_language)
    return await _request_mymemory(text, source_language)


def translate_to_english(text, source_language='auto'):
    original = validate_review(text)
    if source_language not in LANGUAGE_OPTIONS:
        raise TranslationError('Bahasa belum tersedia pada layanan penerjemah. Pilih bahasa dari daftar.')
    if source_language == 'en':
        return TranslationResult(original, original, 'en', False, 'Tanpa layanan online', 'english')

    async def bounded_request():
        return await asyncio.wait_for(_request_translation(original, source_language), TRANSLATION_TIMEOUT)

    try:
        english, detected = asyncio.run(bounded_request())
    except TranslationError:
        raise
    except (TimeoutError, httpx.TimeoutException) as exc:
        raise TranslationError('Penerjemahan terlalu lama. Periksa internet lalu coba lagi.') from exc
    except Exception as exc:
        if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 429:
            raise TranslationQuotaError('Kuota atau batas permintaan penerjemah tercapai.') from exc
        if isinstance(exc, httpx.HTTPStatusError) or 'status code' in str(exc).lower():
            raise TranslationError('Layanan penerjemah menolak atau membatasi permintaan. '
                                   'Coba lagi nanti atau gunakan API resmi Google Cloud. '
                                   'Analisis belum dijalankan.') from exc
        raise TranslationError('Layanan penerjemah belum tersedia. Coba lagi; analisis belum dijalankan.') from exc
    if not isinstance(english, str) or not english.strip() or not isinstance(detected, str):
        raise TranslationError('Layanan tidak menghasilkan terjemahan yang valid. Coba pilih bahasa asal secara manual.')
    english = unicodedata.normalize('NFC', html.unescape(english)).strip()
    detected = detected.lower()
    if detected not in LANGUAGES:
        raise TranslationError('Bahasa asal belum dikenali. Coba pilih bahasa asal secara manual.')
    if detected == 'en':
        if source_language != 'auto':
            raise TranslationError('Hasil deteksi tidak sesuai bahasa pilihan. Periksa bahasa asal dan coba lagi.')
        return TranslationResult(original, original, 'en', False, translation_provider(), 'english')
    if english.casefold() == original.casefold() or not re.search(r'[A-Za-z]{2}', english):
        raise TranslationError('Teks belum berhasil diterjemahkan ke Inggris. Periksa bahasa asal dan coba lagi.')
    return TranslationResult(original, validate_review(english), detected, True, translation_provider())


def prepare_review(text, source_language='auto'):
    """Coba terjemahan; jika kuota habis, siapkan teks asli untuk model langsung."""
    original = validate_review(text)
    try:
        return translate_to_english(original, source_language)
    except TranslationQuotaError:
        return TranslationResult(original, original, source_language, False,
                                 translation_provider() + ' — kuota tercapai',
                                 'direct', 'translation_quota_exhausted')


def meaning_checks(original, english, source_language):
    """Petunjuk untuk peninjauan pengguna; bukan bukti kesetaraan makna."""
    notes = []
    negations = {'id': r'\b(tidak|tak|bukan|belum|jangan|nggak|enggak|gak)\b',
                 'es': r'\b(no|nunca|jamás|sin)\b',
                 'en': r"\b(no|not|never|without)\b|n['’]t\b"}
    source_pattern = negations.get(source_language)
    if source_pattern and re.search(source_pattern, original, re.I):
        if not re.search(negations['en'], english, re.I):
            notes.append('Teks asli memuat penyangkalan. Terjemahan dapat memakai ungkapan berbeda; '
                         'periksa agar makna seperti tidak/bukan/belum tidak terbalik.')
    if re.search(r'\b(tapi|tetapi|namun|but|however|although|pero)\b', original, re.I):
        notes.append('Ulasan memuat penilaian atau perbandingan yang bisa berbeda arah. '
                     'Pastikan kedua bagian kalimat tetap ada pada teks Inggris.')
    if len(original.split()) < 3:
        notes.append('Teks pendek atau bahasa tanpa spasi sulit diperiksa otomatis. '
                     'Pastikan konteks pada teks Inggris sesuai maksud Anda.')
    return notes
