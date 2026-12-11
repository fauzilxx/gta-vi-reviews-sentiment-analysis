"""Catat hasil tes aktual; jumlah dan durasi tidak ditanam dalam dokumentasi."""

from datetime import datetime, timezone
import io
import sys
import time
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluate import verify_all, experiment_table
from src.modeling import write_json


if __name__ == '__main__':
    folder = ROOT / 'reports/paper'
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / 'evaluation_verification.json', verify_all())
    experiment_table().to_csv(folder / 'all_experiment_metrics.csv', index=False)
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.discover(str(ROOT / 'tests'))
    started = time.perf_counter()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    elapsed = time.perf_counter() - started
    log = stream.getvalue()
    (folder / 'test_log.txt').write_text(log, encoding='utf-8')
    write_json(folder / 'validation.json', {'created_utc': datetime.now(timezone.utc).isoformat(),
        'tests_run': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
        'skipped': len(result.skipped), 'elapsed_seconds': elapsed, 'successful': result.wasSuccessful()})
    print(log)
    if not result.wasSuccessful():
        raise SystemExit(1)
