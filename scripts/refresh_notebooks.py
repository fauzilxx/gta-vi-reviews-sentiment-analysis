"""Perbarui lima notebook dari hasil v3 tersimpan, tanpa training ulang."""

import contextlib
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SETUP = '''from pathlib import Path
import sys
import json
import pandas as pd
ROOT = Path.cwd()
if not (ROOT / 'AGENTS.md').exists():
    ROOT = ROOT.parent
if not (ROOT / 'AGENTS.md').exists():
    raise RuntimeError('Buka notebook dari folder proyek atau notebooks')
sys.path.insert(0, str(ROOT))
'''


def refresh():
    sections = [
        ('01_eda.ipynb', '1. Mengenali dataset',
         'Kita memeriksa isi data sebelum mengolahnya. Angka berasal dari CSV yang tersedia.',
         "raw = pd.read_csv(ROOT / 'data/raw/gta_vi_reviews.csv')\n"
         "print('Jumlah ulasan:', len(raw))\nprint('Kolom:', list(raw.columns))\n"
         "print('Data kosong:')\nprint(raw.isna().sum().to_string())\n"
         "print('Distribusi rating:')\nprint(raw.score.value_counts().sort_index().to_string())\n"
         "print('Platform:')\nprint(raw.platform.value_counts().to_string())\n"),
        ('02_preprocessing.ipynb', '2. Membersihkan teks dan memberi kategori',
         'Rating 0–4 menjadi Negative, 5–7 Neutral, dan 8–10 Positive. '
         'Kategori ini mengikuti rating, bukan penilaian manusia satu per satu.',
         "from src.preprocessing import clean_text\n"
         "reviews = pd.read_csv(ROOT / 'data/processed/v2/processed_reviews_v2.csv')\n"
         "print('Ulasan siap analisis:', len(reviews))\nprint(reviews.sentiment.value_counts().to_string())\n"
         "print('Contoh cleaning:', clean_text(\"I don't like this game!\", version='unicode-v2'))\n"
         "print('Urutan jumlah data: 51.385 awal → 50.734 setelah teks berulang dibuang → 50.589 akhir')\n"),
        ('03_feature_extraction.ipynb', '3. Menyiapkan bahan belajar model',
         'Teks diubah menjadi angka menggunakan TF-IDF. Data belajar dan data ujian dipisahkan. '
         'Notebook membaca hasil persiapan yang sudah ada, tidak membuat pembagian baru.',
         "manifest = json.loads((ROOT / 'data/processed/v2/manifest.json').read_text())\n"
         "print('Data belajar:', manifest['train_shape'][0])\n"
         "print('Data ujian:', manifest['test_shape'][0])\n"
         "print('Jumlah ciri teks:', manifest['features']['total_dim'])\n"
         "print('Teks identik melintasi belajar/ujian:', manifest['overlap_clean_text'])\n"),
        ('04_model_training.ipynb', '4. Melihat model yang sudah dilatih',
         'Ada tiga model utama dan satu model gabungan. Notebook ini hanya membaca catatan '
         'pelatihan; membuka notebook tidak melatih ulang model.',
         "training = json.loads((ROOT / 'models/v3/training_manifest.json').read_text())\n"
         "for name, info in training['models'].items():\n"
         "    print(name, '| waktu belajar:', info['training_seconds'], 'detik')\n"
         "print('Model gabungan menggunakan SVM dan Logistic Regression; porsi LR lebih besar.')\n"),
        ('05_model_evaluation.ipynb', '5. Membaca hasil dan kesimpulan',
         'Accuracy menunjukkan banyaknya jawaban benar. Macro F1 membantu melihat keseimbangan '
         'tiga kategori. Nilai versi terbaru belum membuktikan peningkatan pada data baru yang independen.',
         "from src.evaluate import verify_evaluation\n"
         "print(pd.read_csv(ROOT / 'reports/v3/metrics.csv')[['model', 'accuracy', 'f1_macro']].to_string(index=False))\n"
         "print(json.dumps(verify_evaluation(ROOT), indent=2))\n"),
    ]
    for filename, title, explanation, body in sections:
        namespace = {'__name__': '__notebook__'}
        code = SETUP + body
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exec(compile(code, filename, 'exec'), namespace)
        notebook = {
            'cells': [
                {'cell_type': 'markdown', 'metadata': {},
                 'source': ('# ' + title + '\n\n' + explanation + '\n\n'
                            'Versi aktif: v3. Riwayat perkembangan dijelaskan dalam '
                            '`reports/PROGRES_PERKEMBANGAN_VERSI.md`.\n').splitlines(keepends=True)},
                {'cell_type': 'code', 'metadata': {}, 'source': code.splitlines(keepends=True),
                 'execution_count': 1, 'outputs': [{'output_type': 'stream', 'name': 'stdout',
                                                   'text': output.getvalue().splitlines(keepends=True)}]},
            ],
            'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                         'language_info': {'name': 'python', 'version': '3.13.0'}},
            'nbformat': 4, 'nbformat_minor': 5,
        }
        (ROOT / 'notebooks' / filename).write_text(json.dumps(notebook, indent=2, ensure_ascii=False), encoding='utf-8')
        print(filename, 'diperbarui dari hasil tersimpan')


if __name__ == '__main__':
    refresh()
