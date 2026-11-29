"""Bandingkan jawaban model pada teks analisis yang sudah diperiksa pengguna."""

from src.predict import predict_sentiment
from src.translation import validate_review


def analyze_review_text(text, selected_model, bundle):
    analysis_text = validate_review(text)
    selected = predict_sentiment(analysis_text, selected_model, bundle)
    alternatives = {name: predict_sentiment(analysis_text, name, bundle)['label'] for name in bundle.models}
    return {'prediction': selected, 'model_labels': alternatives,
            'models_disagree': len(set(alternatives.values())) > 1,
            'analysis_text': analysis_text}
