"""Streamlit cache wrappers; processing and inference live in src.predict."""

import streamlit as st

from src.predict import PROJECT_ROOT, artifact_signature, eda_summary, load_model_bundle, load_reviews
from src.experiments import DEFAULT_EXPERIMENT, get_experiment


@st.cache_resource(max_entries=4, show_spinner='Memeriksa dan memuat model eksperimen…')
def get_bundle(signature):
    return load_model_bundle(PROJECT_ROOT, signature[0])


@st.cache_data(max_entries=4, show_spinner='Memuat dataset analisis…')
def get_reviews(signature):
    return load_reviews(PROJECT_ROOT, signature[0])


@st.cache_data(max_entries=4, show_spinner='Menghitung ringkasan kata dan panjang ulasan…')
def get_eda(signature):
    return eda_summary(get_reviews(signature), get_bundle(signature).vectorizer)


def signature(experiment=None):
    key = experiment or st.session_state.get('experiment', DEFAULT_EXPERIMENT)
    return key, artifact_signature(PROJECT_ROOT, key)


def reset_experiment_state():
    for key in ('prediction_model', 'evaluation_model', '_prepared_translation', '_review_analysis',
                'english_review', 'meaning_confirmed'):
        st.session_state.pop(key, None)
