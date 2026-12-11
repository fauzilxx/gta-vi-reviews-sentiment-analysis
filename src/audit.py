"""Inspeksi dataset dan pemisahan eksperimen tanpa mengubah data atau model."""

import json
from pathlib import Path

import pandas as pd

from src.artifacts import sha256
from src.experiments import EXPERIMENTS, PROJECT_ROOT
from src.modeling import write_json


def inspect_dataset(path):
    frame = pd.read_csv(path)
    return {'path': str(path), 'sha256': sha256(path), 'rows': len(frame),
            'columns': list(frame.columns), 'dtypes': {c: str(t) for c, t in frame.dtypes.items()},
            'missing': frame.isna().sum().to_dict(), 'exact_duplicate_rows': int(frame.duplicated().sum()),
            'duplicate_review_ids': int(frame.review_id.duplicated().sum()),
            'duplicate_platform_review_ids': int(frame.duplicated(['platform', 'review_id']).sum()),
            'duplicate_review_texts': int(frame.review_text.duplicated().sum()),
            'score_distribution': frame.score.value_counts().sort_index().to_dict(),
            'platform_distribution': frame.platform.value_counts().to_dict(),
            'date_range': [str(frame.published_date.min()), str(frame.published_date.max())]}


def inspect_project(root=PROJECT_ROOT):
    root = Path(root)
    result = {'raw_snapshot': inspect_dataset(root / 'data/raw/paper_snapshot.csv'),
              'raw_workspace': inspect_dataset(root / 'data/raw/gta_vi_reviews.csv'), 'experiments': {}}
    for key, spec in EXPERIMENTS.items():
        frame = pd.read_csv(root / spec.dataset)
        membership = pd.read_csv(root / spec.features_dir / 'split_membership.csv')
        train = membership[membership.split.eq('train')].row_index.to_numpy()
        test = membership[membership.split.eq('test')].row_index.to_numpy()
        result['experiments'][key] = {
            'dataset_sha256': sha256(root / spec.dataset), 'rows': len(frame),
            'sentiment_counts': frame.sentiment.value_counts().to_dict(),
            'split_counts': membership.split.value_counts().to_dict(),
            'overlap_clean_text': len(set(frame.iloc[train].clean_text) & set(frame.iloc[test].clean_text)),
            'overlap_profile_ids': len(set(frame.iloc[train].review_id) & set(frame.iloc[test].review_id)),
            'role': spec.role}
    return result


if __name__ == '__main__':
    result = inspect_project()
    folder = PROJECT_ROOT / 'reports/paper'
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / 'dataset_inspection.json', result)
    print(json.dumps(result, indent=2))
