"""Offline diagnostic of frozen E0 raw results. No model calls or retrieval changes."""
import argparse
import json
import statistics
from pathlib import Path


def score(rows, k):
    recall, precision, hit = [], [], []
    for row in rows:
        gold = set(row['evidence'])
        if not gold:
            continue
        selected = row['retrieved'][:k]
        n = len(gold.intersection(selected))
        recall.append(n / len(gold))
        precision.append(n / len(selected) if selected else 0.)
        hit.append(float(n > 0))
    return tuple(statistics.mean(x) for x in (recall, precision, hit))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    args = parser.parse_args()
    root = args.run_dir
    metadata = json.loads((root / 'metadata.json').read_text(encoding='utf-8'))
    if metadata['label'] != 'E0' or metadata['top_k'] != 6 or metadata['project_filter']:
        raise SystemExit('Expected unrestricted E0, K=6.')
    data = {}
    for lang in ('ru', 'en'):
        runs = [json.loads((root / f'{lang}-{i:02d}.json').read_text(encoding='utf-8'))['cases']
                for i in range(1, metadata['repeats'] + 1)]
        for run in runs:
            if len(run) != 30 or sum(bool(r['evidence']) for r in run) != 27:
                raise ValueError('Incomplete benchmark run')
            if any(len(r['retrieved']) != 6 or len(set(r['retrieved'])) != 6 for r in run if r['evidence']):
                raise ValueError('Invalid fixed-K retrieval results')
        data[lang] = runs
    lines = ['# E0 ranking diagnostics', '', f"Baseline commit: `{metadata['commit']}`", '',
             'Retrospective prefix analysis of the original ranked results; not a new evaluation or proof of improvement.', '',
             '| Prefix | RU recall | EN recall | Pooled recall | Selected precision | Hit rate |',
             '|---:|---:|---:|---:|---:|---:|']
    pooled = [row for runs in data.values() for run in runs for row in run]
    for k in range(1, 7):
        ru, en = [score([row for run in data[lang] for row in run], k) for lang in ('ru', 'en')]
        rec, prec, hit = score(pooled, k)
        lines.append(f'| {k} | {ru[0]:.4f} | {en[0]:.4f} | {rec:.4f} | {prec:.4f} | {hit:.4f} |')
    lines += ['', '## Missing annotated evidence (first repeat per language)', '',
              '| Language | Case | Question | Gold | Retrieved (ordered) | Missing |',
              '|---|---|---|---|---|---|']
    for lang, runs in data.items():
        for row in runs[0]:
            missing = sorted(set(row['evidence']) - set(row['retrieved']))
            if missing:
                q = row.get('question', row[f'question_{lang}']).replace('|', r'\|')
                lines.append(f"| {lang} | {row['id']} | {q} | {', '.join(row['evidence'])} | {', '.join(row['retrieved'])} | {', '.join(missing)} |")
    lines += ['', '## Rank stability', '']
    for lang, runs in data.items():
        original = {r['id']: r['retrieved'] for r in runs[0]}
        changed = sorted({r['id'] for run in runs[1:] for r in run if r['retrieved'] != original[r['id']]})
        lines.append(f'- {lang}: {len(changed)} queries with ordered-ID changes across repeats: {", ".join(changed) or "none"}.')
    lines += ['', 'Gold labels are used only by this offline analysis, never as retrieval inputs.', '']
    report = '\n'.join(lines)
    (root / 'DIAGNOSTICS.md').write_text(report, encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
