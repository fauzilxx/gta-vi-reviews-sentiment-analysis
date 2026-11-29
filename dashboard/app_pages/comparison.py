import altair as alt
import streamlit as st

from dashboard.components import METRICS, comparison_frame, metric_row, page_header, score_table
from dashboard.data import get_bundle, signature
from src.modeling import MODEL_NAMES

page_header('Perbandingan model', 'Tiga model utama dan satu gabungan pada ujian yang sama',
            'Bandingkan performa dari prediksi aktual pada test set yang sama. '
            '**Macro F1** menjadi acuan utama karena setiap kelas mendapat bobot setara.')
result = get_bundle(signature()).evaluation
best = result['ranking_macro_f1'][0]
best_metrics = result['models'][best]['metrics']
st.badge(f'Terbaik pada Macro F1: {MODEL_NAMES[best]}', icon=':material/workspace_premium:', color='green')
metric_row([('Macro F1 terbaik', f'{best_metrics["f1_macro"]:.2%}'),
            ('Ulasan test', f'{result["test_rows"]:,}'),
            ('Macro F1 baseline mayoritas', f'{result["majority_baseline"]["metrics"]["f1_macro"]:.2%}')])
frame = comparison_frame(result)
score_table(frame, 'Perbandingan Accuracy, Precision macro, Recall macro, Macro F1, dan Weighted F1 seluruh model')
st.caption('Accuracy menunjukkan bagian jawaban yang benar. Macro F1 membantu menilai '
           'keseimbangan tiga kategori, bukan persentase jawaban benar. '
           'Precision dan Recall pada tabel adalah rata-rata ketiga kategori.')

long = frame.melt(id_vars='Model', value_vars=list(METRICS.values()), var_name='Metrik', value_name='Skor')
chart = alt.Chart(long).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
    x=alt.X('Metrik:N', sort=list(METRICS.values()), axis=alt.Axis(labelAngle=0), title=None),
    xOffset='Model:N', y=alt.Y('Skor:Q', scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format='%'), title='Skor'),
    color=alt.Color('Model:N', legend=alt.Legend(orient='bottom')),
    tooltip=['Model:N', 'Metrik:N', alt.Tooltip('Skor:Q', format='.2%')]).properties(height=340)
st.altair_chart(chart, width='stretch', alt='Perbandingan lima metrik seluruh model, seluruh sumbu skor dari nol sampai seratus persen')

with st.container(border=True):
    st.subheader('Mengapa tidak memilih dari Accuracy saja?')
    st.markdown('Accuracy dapat terlihat tinggi saat kelas mayoritas dikenali dengan baik, '
                'meskipun Neutral sering salah. Lihat performa setiap kelas pada halaman Model evaluation.')
    st.caption('Setiap model memakai pengaturannya masing-masing; LR dan SVM memberi perhatian '
               'tambahan pada kategori yang sedikit. Gabungan memakai penilaian SVM dan LR. '
               'Sebagian data ujian pernah terlibat dalam pemilihan pengaturan terdahulu. '
               'Karena itu, hasil ini belum membuktikan model pasti lebih baik pada data baru.')
