"""Shared retrieval path for the application and live evaluator."""
import os
from .db import search


def strategy():
    value = os.getenv('RAG_STRATEGY', 'basic').strip().lower()
    if value not in ('basic', 'adaptive'):
        raise ValueError('RAG_STRATEGY must be basic or adaptive')
    return value


def select_context(rows, *, minimum=4, margin=0.01):
    """Keep the leading evidence and extend across near-ties at its boundary.

    Scores are cosine similarities, not calibrated probabilities. The margin
    is a predeclared exploratory heuristic, not a learned relevance threshold.
    Input rows must be ranked by descending similarity.
    """
    if len(rows) <= minimum:
        return rows
    cutoff = float(rows[minimum - 1]['similarity']) - margin
    end = minimum
    while end < len(rows) and float(rows[end]['similarity']) >= cutoff:
        end += 1
    return rows[:end]


def retrieve(settings, client, question, *, project=None, department=None, latest=False, search_fn=None):
    vector = client.embed([question])[0]
    rows = (search_fn or search)(settings, vector, project=project, department=department, latest=latest)
    if strategy() == 'adaptive':
        return select_context(rows)
    return rows
