import logging
from dataclasses import asdict
import streamlit as st

from dashboard.components import page_header
from dashboard.data import get_bundle, signature
from src.modeling import MODEL_NAMES
from src.review_prediction import analyze_review_text
from src.translation import (LANGUAGE_OPTIONS, MAX_REVIEW_CHARS, TranslationError,
                             meaning_checks, prepare_review, translation_provider)

page_header('Coba prediksi', 'Coba satu ulasan baru',
            'Siapkan teks Inggris, periksa maknanya, lalu analisis dengan model tersimpan. '
            'Bahasa yang tersedia mengikuti cakupan layanan penerjemah.')
bundle = get_bundle(signature())
with st.form('translation_form', border=True):
    st.subheader('1. Masukkan ulasan asli')
    language = st.selectbox('Bahasa asal', list(LANGUAGE_OPTIONS),
                           format_func=LANGUAGE_OPTIONS.__getitem__, key='source_language')
    review = st.text_area('Teks ulasan', height=160, key='review_text', max_chars=MAX_REVIEW_CHARS,
                          placeholder='Contoh: Ceritanya bagus, tetapi game ini sering macet.')
    st.caption('Deteksi otomatis dan bahasa selain Inggris memerlukan internet. '
               'Saat tombol ditekan, teks dikirim ke layanan penerjemah: ' + translation_provider() + '. '
               'Layanan gratis memiliki kuota harian dan batas panjang kalimat. '
               'Jika kuota habis, teks asli dapat dianalisis langsung dengan penanda khusus. '
               'Jika deteksi bahasa keliru atau teks bercampur, pilih bahasa asal secara manual. '
               'Pilih Inggris jika teks Anda sudah berbahasa Inggris agar tidak dikirim ke penerjemah.')
    prepare = st.form_submit_button('Siapkan teks Inggris', type='primary', key='translate_submit')

if prepare:
    st.session_state.pop('_prepared_translation', None)
    st.session_state.pop('_review_analysis', None)
    try:
        with st.spinner('Menyiapkan teks Inggris…'):
            prepared = prepare_review(review, language)
        st.session_state['_prepared_translation'] = asdict(prepared)
        st.session_state['english_review'] = prepared.english_text
        st.session_state['meaning_confirmed'] = False
        if prepared.analysis_mode == 'direct':
            model = st.session_state.get('prediction_model') or bundle.evaluation['ranking_macro_f1'][0]
            try:
                analysis = analyze_review_text(prepared.original_text, model, bundle)
                analysis['analysis_mode'] = 'direct'
                st.session_state['_review_analysis'] = analysis
            except ValueError as error:
                st.warning(str(error), title='Model belum dapat membaca teks asli')
            except Exception:
                logging.getLogger(__name__).exception('Kesalahan analisis langsung')
                st.error('Model belum dapat menganalisis teks asli. Coba ulasan lain.')
    except TranslationError as error:
        st.warning(str(error), title='Teks belum siap dianalisis')
    except Exception:
        logging.getLogger(__name__).exception('Kesalahan saat menyiapkan terjemahan')
        st.error('Terjemahan gagal diproses. Analisis belum dijalankan. Coba lagi.')

st.caption('Label training dibentuk dari rating: Negative 0–4, Neutral 5–7, Positive 8–10. '
           'Hasil merupakan prediksi kategori rating dari teks, bukan penilaian manusia atau kepastian sentimen.')

prepared = st.session_state.get('_prepared_translation')
if prepared:
    st.caption('Ulasan asli yang sedang diproses')
    st.text(prepared['original_text'])
    detected = prepared['source_language']
    direct = prepared.get('analysis_mode') == 'direct'
    st.caption('Bahasa asal: ' + LANGUAGE_OPTIONS.get(detected, detected)
               + (' · model langsung, tanpa terjemahan' if direct else
                  ' · diterjemahkan ke Inggris' if prepared['translated'] else ' · memakai teks Inggris asli'))
    st.caption('Layanan: ' + prepared['provider'])
    if direct:
        st.warning('Kuota penerjemah habis. Teks asli diteruskan ke model tanpa diterjemahkan. '
                   'Ketepatan untuk bahasa ini bisa lebih rendah; hasil perlu ditinjau.')
    else:
        for note in meaning_checks(prepared['original_text'],
                                   st.session_state.get('english_review', prepared['english_text']), detected):
            st.warning(note)
    with st.form('prediction_form', border=True):
        st.subheader('2. Periksa teks sebelum analisis' if direct else '2. Periksa makna sebelum analisis')
        english = st.text_area('Teks asli yang akan dianalisis' if direct else 'Teks Inggris yang akan dianalisis',
                               height=160, key='english_review',
                               max_chars=MAX_REVIEW_CHARS)
        st.caption('Tidak ada terjemahan pada jalur ini. Model membaca teks seperti yang ditampilkan.' if direct else
                   'Perbaiki terjemahan jika perlu. Periksa terutama tidak/bukan/belum, '
                   'perbandingan, istilah game, dan kalimat yang memuat pujian sekaligus kritik.')
        confirmed = True if direct else st.checkbox(
            'Saya sudah memeriksa bahwa teks Inggris sesuai maksud ulasan asli.', key='meaning_confirmed')
        selected = st.segmented_control('Algoritma prediksi', list(bundle.models),
                                        format_func=MODEL_NAMES.__getitem__,
                                        default=bundle.evaluation['ranking_macro_f1'][0],
                                        required=True, key='prediction_model')
        submitted = st.form_submit_button('Analisis sentimen', type='primary', icon=':material/analytics:',
                                         width='stretch', key='predict_submit')
    if submitted:
        st.session_state.pop('_review_analysis', None)
        if not confirmed:
            st.warning('Periksa teks yang akan dianalisis lalu centang konfirmasi.')
        else:
            try:
                st.session_state['_review_analysis'] = analyze_review_text(english, selected, bundle)
                st.session_state['_review_analysis']['analysis_mode'] = 'direct' if direct else prepared.get('analysis_mode', 'translated')
            except ValueError as error:
                st.warning(str(error), title='Ulasan belum dapat diprediksi')
            except Exception:
                logging.getLogger(__name__).exception('Kesalahan saat prediksi')
                st.error('Prediksi gagal diproses. Periksa model dan coba kembali.')
    analysis = st.session_state.get('_review_analysis')
    if analysis and 'analysis_text' not in analysis:
        st.session_state.pop('_review_analysis', None)
        analysis = None
    if analysis:
        prediction = analysis['prediction']
        if analysis['models_disagree']:
            st.warning('Model-model memberi jawaban berbeda. Hasil ini perlu ditinjau; '
                       'jangan menganggap satu prediksi sebagai kepastian.')
        with st.container(border=True):
            st.caption('HASIL PREDIKSI')
            st.subheader(prediction['label'])
            probability = prediction['score_kind'] == 'probability'
            st.caption(f"Skor model untuk kelas terpilih: {prediction['confidence']:.1%}" if probability else
                       f"Margin keputusan kelas terpilih: {prediction['confidence']:.4f} (bukan probabilitas)")
            st.markdown(f'Model: **{MODEL_NAMES[prediction["model"]]}**')
            cols = st.columns(3)
            for col, cls in zip(cols, ['Negative', 'Neutral', 'Positive']):
                score = prediction['scores'][cls]
                col.metric(cls, f'{score:.1%}' if probability else f'{score:.4f}')
            st.caption('Angka menunjukkan penilaian model untuk setiap kategori. '
                       'Nilai tinggi bukan jaminan jawaban benar. Model gabungan memakai '
                       'penilaian SVM dan Logistic Regression, lalu menyesuaikan perhatian pada Neutral.')
        st.caption('Teks asli yang dipakai pada hasil ini — tanpa terjemahan'
                   if analysis.get('analysis_mode') == 'direct' else 'Teks Inggris yang dipakai pada hasil ini')
        st.text(analysis['analysis_text'])
        st.dataframe([{'Model': MODEL_NAMES[name], 'Kategori': label}
                      for name, label in analysis['model_labels'].items()], hide_index=True)

st.markdown('Bahasa dan pola kata yang belum pernah dipelajari dapat sulit dikenali. '
            'Terjemahan dan perbandingan model membantu peninjauan, tetapi tidak menjamin makna '
            'atau hasil sentimen selalu benar. Model tidak dilatih ulang dan skor evaluasi lama '
            'belum mengukur ketepatan alur terjemahan ini.')
