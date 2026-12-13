"""Optional CPU cross-encoder; no gold labels or question-specific rules."""
import math
from functools import lru_cache
from threading import Lock
from importlib.metadata import version
from .config import ROOT

MODEL = 'BAAI/bge-reranker-v2-m3-int8'
CANDIDATE_K = 20
MINIMUM = 4
LOGIT_MARGIN = 0.5
THREADS = 2
BATCH_SIZE = 2
_LOCK = Lock()


@lru_cache(maxsize=1)
def model():
    try:
        from fastembed.rerank.cross_encoder import TextCrossEncoder
    except ImportError as exc:
        raise RuntimeError('Install requirements-reranker.txt for E2') from exc
    return TextCrossEncoder(model_name=MODEL, providers=['CPUExecutionProvider'],
                            threads=THREADS, cache_dir=str(ROOT / 'models/reranker'))


def document(row):
    # Include the same kinds of source metadata available to dense retrieval.
    return ' | '.join(str(row.get(k, '')) for k in
                      ('title', 'meeting_date', 'project', 'department', 'speaker')) + '\n' + row['content']


def score(question, rows):
    if not rows:
        return []
    with _LOCK:
        return list(model().rerank(question, [document(r) for r in rows], batch_size=BATCH_SIZE))


def rank(question, rows, *, score_fn=None):
    if not rows:
        return []
    scores = [float(x) for x in (score_fn or score)(question, rows)]
    if len(scores) != len(rows) or not all(math.isfinite(x) for x in scores):
        raise RuntimeError('Invalid cross-encoder scores; refusing silent fallback')
    order = sorted(range(len(rows)), key=lambda i: (-scores[i], i))
    # Preserve dense similarity separately; do not display logits as cosine scores.
    return [{**rows[i], 'rerank_score': scores[i]} for i in order]


def configuration():
    return dict(model=MODEL, provider='CPUExecutionProvider', candidate_k=CANDIDATE_K,
                minimum=MINIMUM, logit_margin=LOGIT_MARGIN, threads=THREADS,
                batch_size=BATCH_SIZE, fastembed=version('fastembed'),
                onnxruntime=version('onnxruntime'))
