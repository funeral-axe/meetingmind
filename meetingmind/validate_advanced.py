"""Post-development validation on a frozen set of new answerable questions.
Uses the application's actual retrieval path. Gold is used only for scoring.
Run from repository root: python -m meetingmind.validate_advanced
"""
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from urllib.request import urlopen
from .config import ROOT, Settings
from .db import connect
from .dataset import load_meeting
from .models import OllamaClient
from .retrieval import retrieve
from .rag import build_context

STRATEGIES = ('basic', 'adaptive', 'rerank')


def score(ids, gold, k):
    if not gold or len(ids) > k or len(set(ids)) != len(ids):
        raise ValueError('Invalid answerable case or retrieved context')
    hits = len(set(ids) & set(gold))
    return dict(recall=hits/len(gold), fixed_precision=hits/k,
                selected_precision=hits/len(ids) if ids else 0.0,
                hit=float(hits > 0), chunks=len(ids))


def main():
    settings = Settings.load()
    if settings.top_k != 6:
        raise SystemExit('Validation requires TOP_K=6')
    source = ROOT/'evaluation/validation_questions.json'
    cases = json.loads(source.read_text(encoding='utf-8'))
    if len(cases) != 12 or len({c['id'] for c in cases}) != 12:
        raise SystemExit('Expected 12 distinct validation cases')
    development = json.loads((ROOT/'evaluation/questions.json').read_text(encoding='utf-8'))
    for lang in ('ru','en'):
        if {c['question_'+lang] for c in cases} & {c['question_'+lang] for c in development}:
            raise SystemExit('Exact duplicate development question')
    corpus = {c['id']: c['content'] for p in sorted((ROOT/'data').glob('*.json'))
              for c in load_meeting(p)['chunks']}
    with connect(settings) as conn:
        actual = {r['id']: r['content'] for r in conn.execute(
            'SELECT id, content FROM meeting_chunks WHERE embedding_model=%s',
            (settings.embed_model,)).fetchall()}
    if len(corpus) != 132 or actual != corpus or any(not c['evidence'] or not set(c['evidence']) <= corpus.keys() for c in cases):
        raise SystemExit('Corpus or validation evidence does not match the expected snapshot')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out = ROOT/'evaluation'/'advanced'/('VALIDATION-'+stamp)
    out.mkdir(parents=True, exist_ok=False)
    def dump(name, data):
        (out/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    def git(*args):
        return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()
    meta = dict(commit=git('rev-parse','HEAD'), git_status=git('status','--short'),
                validation_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                corpus_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/'data').glob('*.json'))},
                embedding=settings.embed_model, chat_model=settings.chat_model, top_k=settings.top_k,
                project_filter=False, languages=['ru','en'], repeats=1, platform=platform.platform(), python=sys.version,
                note='New questions authored after E2 development, same synthetic corpus, partial relevance labels; not a fully independent external test.')
    try:
        with urlopen(settings.ollama_url+'/api/tags',timeout=10) as res:
            meta['model_digests']={m['name']:m.get('digest') for m in json.load(res)['models']}
    except Exception as e:
        meta['model_digest_lookup']=type(e).__name__
    dump('metadata.json',meta)
    client=OllamaClient(settings)
    previous=os.environ.get('RAG_STRATEGY')
    results={}
    try:
        for strategy in STRATEGIES:
            os.environ['RAG_STRATEGY']=strategy
            client.embed(['MeetingMind validation warm-up'])
            # Warm the actual reranker before measured questions, not a gold-labelled question.
            if strategy=='rerank':
                retrieve(settings,client,'MeetingMind validation warm-up')
            records=[]
            for lang in ('ru','en'):
                for case in cases:
                    question=case['question_'+lang]
                    start=time.monotonic()
                    rows=retrieve(settings,client,question)
                    elapsed=time.monotonic()-start
                    ids=[r['id'] for r in rows]
                    metrics=score(ids,case['evidence'],settings.top_k)
                    rec=dict(id=case['id'],language=lang,question=question,gold=case['evidence'],retrieved=ids,
                             **metrics,search_seconds=elapsed,context_chars=len(build_context(rows)))
                    records.append(rec)
                    print(strategy,lang,case['id'],f"{metrics['recall']:.3f} recall",f"{elapsed:.3f}s",flush=True)
            dump(strategy+'.json',records)
            results[strategy]=records
    finally:
        if previous is None: os.environ.pop('RAG_STRATEGY',None)
        else: os.environ['RAG_STRATEGY']=previous
    summary={}
    lines=['# New-question validation','',f"Commit: `{meta['commit']}`. 12 new bilingual answerable cases; 24 requests per strategy; one pass, same corpus, no project filter.",'',
           '| Strategy | Selected precision | Recall | Fixed Precision@6 | Hit | Mean chunks | Median search (s) | Mean serialized context chars | Relative selected precision gain vs basic |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s, rs in results.items():
        m={key:statistics.mean(r[key] for r in rs) for key in ('selected_precision','recall','fixed_precision','hit','chunks','context_chars')}
        m['median_seconds']=statistics.median(r['search_seconds'] for r in rs)
        base=summary.get('basic',m)['selected_precision']
        m['gain_pct']=100*(m['selected_precision']/base-1) if base else None
        summary[s]=m
        gain='n/a' if m['gain_pct'] is None else f"{m['gain_pct']:+.2f}%"
        lines.append(f"| {s} | {m['selected_precision']:.4f} | {m['recall']:.4f} | {m['fixed_precision']:.4f} | {m['hit']:.4f} | {m['chunks']:.2f} | {m['median_seconds']:.3f} | {m['context_chars']:.1f} | {gain} |")
    lines.extend(['','## Per-case evidence losses relative to basic','', '| Strategy | Language | Question | Basic recall | New recall |', '|---|---|---|---:|---:|'])
    base={(r['id'],r['language']):r for r in results['basic']}
    for s in STRATEGIES[1:]:
        for r in results[s]:
            before=base[r['id'],r['language']]['recall']
            if r['recall'] < before:
                lines.append(f"| {s} | {r['language']} | {r['id']} | {before:.4f} | {r['recall']:.4f} |")
    lines.extend(['','Labels are known supporting excerpts, not exhaustive relevance judgments. These are new questions on the same corpus, authored after development; not an independent external dataset. One pass estimates quality, not run-to-run stability. RU/EN are paired, not independent cases. Characters are a size proxy, not tokens. Answer accuracy and abstention are not measured here.'])
    dump('summary.json',summary)
    (out/'SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'+'\n'.join(lines));print('\nArtifacts:',out)

if __name__=='__main__': main()
