"""Local Streamlit dashboard entrypoint: streamlit run dashboard/app.py."""

import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st
from dashboard.data import get_bundle, signature, reset_experiment_state
from src.experiments import DEFAULT_EXPERIMENT, EXPERIMENTS

st.set_page_config(page_title='GTA VI · Sentiment lab', page_icon=':material/analytics:', layout='wide')

with st.sidebar:
    st.title('GTA VI')
    st.caption('SENTIMENT LAB')
    st.markdown('Baca pola ulasan, bandingkan model, dan coba prediksi baru.')
    st.selectbox('Eksperimen laporan', list(EXPERIMENTS),
                 index=list(EXPERIMENTS).index(DEFAULT_EXPERIMENT),
                 format_func=lambda key: EXPERIMENTS[key].title,
                 key='experiment', on_change=reset_experiment_state)

pages = st.navigation([
    st.Page('app_pages/overview.py', title='Ringkasan', icon=':material/dashboard:', default=True),
    st.Page('app_pages/eda.py', title='Jelajahi data', icon=':material/query_stats:', url_path='eda'),
    st.Page('app_pages/comparison.py', title='Perbandingan model', icon=':material/leaderboard:', url_path='comparison'),
    st.Page('app_pages/evaluation.py', title='Rincian hasil model', icon=':material/fact_check:', url_path='evaluation'),
    st.Page('app_pages/prediction.py', title='Coba prediksi', icon=':material/chat:', url_path='prediction'),
])

try:
    current_signature = signature()
    get_bundle(current_signature)
except Exception:
    logging.getLogger(__name__).exception('Gagal memuat artifact dashboard')
    st.error('File eksperimen tidak tersedia, berubah, atau versi paket tidak sesuai. '
             'Periksa artifact dan environment menggunakan petunjuk README.', title='Eksperimen belum dapat dimuat')
    st.stop()

with st.sidebar:
    st.caption('Label berasal dari rating 0–10, bukan anotasi sentimen manusia.')
    st.caption(EXPERIMENTS[st.session_state['experiment']].role)

pages.run()
