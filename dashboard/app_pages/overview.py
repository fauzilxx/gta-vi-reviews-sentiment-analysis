import streamlit as st

from dashboard.components import count_chart, metric_row, page_header
from dashboard.data import get_bundle, get_reviews, signature
from src.modeling import CLASSES, MODEL_NAMES
from src.experiments import get_experiment

page_header('Ringkasan', 'Apa cerita di balik ulasan GTA VI?',
            'Eksplorasi ulasan pengguna dan bandingkan konfigurasi eksperimen dalam laporan untuk memprediksi '
            '**Negative**, **Neutral**, atau **Positive** dari teks.')
token = signature()
spec = get_experiment(token[0])
st.caption(spec.title + ' · ' + spec.role)
bundle = get_bundle(token)
reviews = get_reviews(token)
result = bundle.evaluation
metric_row([
    ('Ulasan dianalisis', f'{len(reviews):,}'),
    ('Data training', f'{sum(bundle.training_manifest["training_class_counts"].values()):,}'),
    ('Data testing', f'{result["test_rows"]:,}'),
    ('Kelas sentimen', len(CLASSES)),
])

with st.container(border=True):
    st.subheader('Distribusi sentimen')
    st.caption('Seluruh dataset processed; label dibentuk dari rating pengguna.')
    count_chart(reviews, 'sentiment', 'Jumlah ulasan Negative, Neutral, dan Positive pada dataset analisis', CLASSES)

with st.container(horizontal=True, gap='medium'):
    with st.container(border=True, width=440):
        st.subheader('Eksperimen yang dapat dibandingkan')
        st.markdown('Model dalam eksperimen terpilih memakai '
                    'fitur TF-IDF serta pembagian data yang sama. Teks bersih identik '
                    'dikelompokkan agar tidak melintasi training dan testing.')
        st.caption('Data ulasan: ' + str(reviews.published_date.min()) + ' sampai ' + str(reviews.published_date.max()))
    with st.container(border=True, width=440):
        best = result['ranking_macro_f1'][0]
        st.subheader('Terbaik pada Macro F1')
        st.markdown(f'### {MODEL_NAMES[best]}')
        st.metric('Macro F1 pada test', f'{result["models"][best]["metrics"]["f1_macro"]:.2%}')
        st.caption('Macro F1 menilai keseimbangan hasil pada tiga kategori. '
                   'Nilai tertinggi pada ujian ini belum berarti selalu terbaik pada data lain.')

st.subheader('Cara membaca label')
st.markdown('**Negative: rating 0–4** · **Neutral: rating 5–7** · **Positive: rating 8–10**. '
            'Model mempelajari hubungan teks dengan kategori rating tersebut, bukan penilaian sentimen manusia.')
st.caption('Sumber yang diberikan pemilik proyek: [Kaggle — GTA VI user reviews]'
           '(https://www.kaggle.com/datasets/ektarr/gta-vi-user-reviews/data). '
           'Versi unduhan, lisensi, dan arti review_id belum terverifikasi independen. '
           'Hasil pengembangan V2/V3 bersifat eksploratif; test belum independen dari riwayat '
           'pemilihan konfigurasi. Perbandingan utama laporan memakai V2 Controlled pada split V1.')

st.subheader('Perbandingan utama dalam laporan')
main = get_bundle(signature('v2_controlled')).evaluation
main_best = main['ranking_macro_f1'][0]
st.markdown(f'**{MODEL_NAMES[main_best]}** memperoleh Macro F1 tertinggi '
            f'**{main["models"][main_best]["metrics"]["f1_macro"]:.2%}** pada '
            f'**{main["test_rows"]:,}** ulasan uji V2 Controlled. '
            'Nilai ini berbeda dari hasil pengembangan V3 pada 10.118 ulasan uji.')
