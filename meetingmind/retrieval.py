"""Shared retrieval path for the application and live evaluator."""
import os
from .db import search


def strategy(value=None):
    if value is None:
        value = os.getenv('RAG_STRATEGY', 'basic')
    if not isinstance(value, str):
        raise ValueError('Invalid retrieval strategy')
    value = value.strip().lower()
    if value not in ('basic', 'adaptive', 'rerank', 'rerank_fixed'):
        raise ValueError('RAG_STRATEGY must be basic, adaptive, rerank or rerank_fixed')
    return value


def select_context(rows, *, minimum=4, margin=0.01, score_key='similarity'):
    """Keep the leading evidence and extend across near-ties at its boundary.

    Scores are cosine similarities for E1 or logits for E2, not calibrated probabilities. The margin
    is a predeclared exploratory heuristic, not a learned relevance threshold.
    Input rows must be ranked by descending similarity.
    """
    if len(rows) <= minimum:
        return rows
    cutoff = float(rows[minimum - 1][score_key]) - margin
    end = minimum
    while end < len(rows) and float(rows[end][score_key]) >= cutoff:
        end += 1
    return rows[:end]


def retrieve(settings, client, question, *, project=None, department=None, latest=False, search_fn=None, retrieval_strategy=None):
    vector = client.embed([question])[0]
    mode = strategy(retrieval_strategy)
    if mode in ('rerank', 'rerank_fixed'):
        from . import reranker
        candidates = (search_fn or search)(settings, vector, project=project,
                                          department=department, latest=latest,
                                          top_k=reranker.CANDIDATE_K)
        ranked = reranker.rank(question, candidates)[:settings.top_k]
        if mode == 'rerank_fixed':
            return ranked
        return select_context(ranked, minimum=reranker.MINIMUM,
                              margin=reranker.LOGIT_MARGIN, score_key='rerank_score')
    rows = (search_fn or search)(settings, vector, project=project, department=department, latest=latest)
    if mode == 'adaptive':
        return select_context(rows)
    return rows
