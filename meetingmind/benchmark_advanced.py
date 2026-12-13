"""Run the unchanged MeetingMind evaluator repeatedly and save raw JSON + Markdown.
Place in meetingmind/ and run: python -m meetingmind.benchmark_advanced --label E0
"""
import argparse
import hashlib
import json
import math
import platform
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

from .config import ROOT, Settings
from .dataset import load_meeting
from .db import connect, inventory
from .models import OllamaClient
from .retrieval import strategy

METRICS = ('recall_at_k', 'precision_at_k', 'hit_at_k', 'selected_precision')


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile(values, p):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p * len(ordered)) - 1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--label', default='E0')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--project-filter', action='store_true')
    a = parser.parse_args()
    if a.repeats < 2 or not a.label.isascii() or not a.label.replace('-', '').replace('_', '').isalnum():
        parser.error('Use at least 2 repeats and an ASCII alphanumeric label (hyphen/underscore allowed).')
    settings = Settings.load()
    if settings.top_k != 6:
        raise SystemExit(f'Expected TOP_K=6, got {settings.top_k}. Do not change the baseline budget silently.')
    questions = ROOT / 'evaluation/questions.json'
    cases = json.loads(questions.read_text(encoding='utf-8'))
    if len(cases) != 30 or sum(bool(c['evidence']) for c in cases) != 27:
        raise SystemExit('Unexpected benchmark size; inspect questions.json.')
    paths = sorted((ROOT / 'data').glob('*.json'))
    meetings = [load_meeting(p) for p in paths]
    expected = {c['id']: c['content'] for m in meetings for c in m['chunks']}
    counts, _ = inventory(settings)
    with connect(settings) as conn:
        rows = conn.execute('SELECT id, content FROM meeting_chunks WHERE embedding_model=%s', (settings.embed_model,)).fetchall()
    actual = {r['id']: r['content'] for r in rows}
    if actual != expected or counts['meetings'] != len(meetings):
        raise SystemExit('Indexed corpus differs from repository corpus. Inspect DB first; do not delete or reindex blindly.')
    if not all(set(c['evidence']) <= expected.keys() for c in cases):
        raise SystemExit('Gold evidence IDs are absent from the corpus.')
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out = ROOT / 'evaluation' / 'advanced' / f'{a.label}-{timestamp}'
    out.mkdir(parents=True, exist_ok=False)
    model_tags = {}
    try:
        with urlopen(settings.ollama_url + '/api/tags', timeout=10) as response:
            tags = json.load(response)['models']
        model_tags = {m['name']: m.get('digest') for m in tags}
    except Exception as exc:
        print('Model digest lookup unavailable:', type(exc).__name__)
    metadata = {
        'label': a.label, 'utc': timestamp, 'commit': git('rev-parse', 'HEAD'),
        'git_status': git('status', '--short'), 'python': sys.version,
        'platform': platform.platform(), 'embedding': settings.embed_model,
        'chat_model': settings.chat_model, 'model_digests': model_tags,
        'top_k': settings.top_k, 'project_filter': a.project_filter, 'strategy': strategy(),
        'questions_sha256': sha256(questions),
        'corpus_sha256': {p.name: sha256(p) for p in paths},
        'source_sha256': {str(p.relative_to(ROOT)): sha256(p) for p in sorted((ROOT/'meetingmind').glob('*.py'))},
        'meetings': counts['meetings'], 'chunks': counts['chunks'],
        'repeats': a.repeats, 'languages': ['ru', 'en'],
    }
    if strategy() in ('rerank', 'rerank_fixed'):
        from .reranker import configuration
        metadata['reranker'] = configuration()
        metadata['reranker_warmup'] = 'one dummy pair per language process, excluded from timings'
    (out/'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    runs = []
    client = OllamaClient(settings)
    for repeat in range(1, a.repeats + 1):
        for language in ('ru', 'en'):
            client.embed(['MeetingMind benchmark warm-up'])
            target = out/f'{language}-{repeat:02d}.json'
            cmd = [sys.executable, '-m', 'meetingmind.evaluate', '--language', language, '--output', str(target)]
            if a.project_filter:
                cmd.append('--project-filter')
            subprocess.run(cmd, cwd=ROOT, check=True)
            result = json.loads(target.read_text(encoding='utf-8'))
            if len(result['cases']) != 30 or sum(r['hit_at_k'] is not None for r in result['cases']) != 27:
                raise RuntimeError('Incomplete evaluation; do not report partial run as complete.')
            if not all(0 <= len(r['retrieved']) <= 6 and (strategy() not in ('basic', 'rerank_fixed') or len(r['retrieved']) == 6) for r in result['cases'] if r['hit_at_k'] is not None):
                raise RuntimeError('Some answerable queries returned fewer than six excerpts; investigate before comparison.')
            runs.append({'language': language, 'repeat': repeat, 'file': target.name, **result['summary'],
                         'latencies': [r['search_seconds'] for r in result['cases']], 'counts': [r['context_count'] for r in result['cases']]})
    summary = {}
    lines = [f'# {a.label} — retrieval measurements', '', f"Commit: `{metadata['commit']}`",
             f"Corpus: {counts['meetings']} meetings, {counts['chunks']} chunks; K=6; project filter: {a.project_filter}.",
             f"Embedding: `{settings.embed_model}`. Strategy: {strategy()}. Repeats: {a.repeats} per language.", '',
             '| Condition | Recall | Fixed Precision@6 | Hit | Selected precision | Mean chunks | Median search (s) | p95 search (s) |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for language in ('ru', 'en', 'pooled'):
        subset = [r for r in runs if language == 'pooled' or r['language'] == language]
        stats = {m: statistics.mean(r[m] for r in subset) for m in METRICS}
        # For pooled run variation, aggregate the paired RU/EN pass for each repeat.
        groups = [{m: statistics.mean(r[m] for r in subset if r['repeat']==i) for m in METRICS} for i in range(1,a.repeats+1)]
        stats['run_ranges'] = {m: [min(g[m] for g in groups), max(g[m] for g in groups)] for m in METRICS}
        timings = [t for r in subset for t in r['latencies']]
        stats['median_seconds'] = statistics.median(timings)
        stats['p95_seconds'] = percentile(timings, .95)
        stats['mean_chunks'] = statistics.mean(c for r in subset for c in r['counts'])
        summary[language] = stats
        lines.append(f"| {language} | {stats['recall_at_k']:.4f} | {stats['precision_at_k']:.4f} | {stats['hit_at_k']:.4f} | {stats['selected_precision']:.4f} | {stats['mean_chunks']:.2f} | {stats['median_seconds']:.3f} | {stats['p95_seconds']:.3f} |")
    lines.extend(['', 'Pooled per-repeat metric ranges:', ''])
    for metric, (low, high) in summary['pooled']['run_ranges'].items():
        lines.append(f'- {metric}: {low:.4f} to {high:.4f}')
    lines.extend(['', 'Metrics are against annotated evidence IDs. Unanswerable queries are excluded from retrieval quality aggregates but included in latency. No automatic answer accuracy is asserted.', '', 'Raw runs and metadata are stored alongside this report. Repetitions are not independent query samples.'])
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    (out/'SUMMARY.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n'+'\n'.join(lines)); print('\nArtifacts:', out)


if __name__ == '__main__':
    main()
