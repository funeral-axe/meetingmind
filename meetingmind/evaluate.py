"""Live retrieval benchmark; optionally record answers for human review, not automatic truth scoring."""
import argparse
import json
import time
from pathlib import Path
from .config import ROOT, Settings
from .models import OllamaClient
from .retrieval import retrieve, strategy
from .rag import stream_answer


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--language', choices=['ru','en'], default='ru')
    p.add_argument('--answers', action='store_true', help='Also generate answers for manual review')
    p.add_argument('--compare', action='store_true', help='Also record no-RAG answers; implies --answers')
    p.add_argument('--project-filter', action='store_true', help='Use known project scope; otherwise search all')
    p.add_argument('--limit', type=int, default=30)
    p.add_argument('--output', type=Path, default=ROOT/'evaluation/results.local.json')
    a=p.parse_args()
    settings=Settings.load(); client=OllamaClient(settings)
    cases=json.loads((ROOT/'evaluation/questions.json').read_text(encoding='utf-8'))[:max(1,a.limit)]
    if strategy() in ('rerank', 'rerank_fixed'):
        from .reranker import score
        # Warm cross-encoder once per process; initialization and this dummy pair
        # are excluded from per-query retrieval latency, just as embedding warm-up.
        score('warm up', [{'content': 'warm up'}])
    records=[]
    for case in cases:
        q=case['question_'+a.language]; scope=case['project'] if a.project_filter else None
        start=time.monotonic(); rows=retrieve(settings,client,q,project=scope)
        retrieved=[r['id'] for r in rows]; gold=set(case['evidence']); hits=len(gold.intersection(retrieved))
        record={**case,'question':q,'retrieved':retrieved,'search_seconds':round(time.monotonic()-start,3),
                'hit_at_k':bool(hits) if gold else None,'precision_at_k':hits/settings.top_k if gold else None,
                'selected_precision':hits/len(retrieved) if gold and retrieved else (0.0 if gold else None),
                'context_count':len(retrieved),
                'selected_scores':[{'id':r['id'], 'similarity':float(r['similarity']), **({'rerank_score':float(r['rerank_score'])} if 'rerank_score' in r else {})} for r in rows],
                'recall_at_k':hits/len(gold) if gold else None}
        if a.answers or a.compare:
            for mode in ([True,False] if a.compare else [True]):
                label='rag_on' if mode else 'rag_off'; answer=[]; done=None; sources=[]
                try:
                    for event in stream_answer(settings,q,project=scope,rag=mode):
                        if event['type']=='delta': answer.append(event['text'])
                        elif event['type']=='sources': sources=[r['id'] for r in event['sources']]
                        elif event['type']=='done': done=event
                    record[label]={'answer':''.join(answer),'sources':sources,'timings_and_warnings':done,'complete':done is not None,'human_correctness':None}
                except RuntimeError as exc:
                    record[label]={'answer':''.join(answer),'sources':sources,'complete':False,'error':str(exc),'human_correctness':None}
        records.append(record); print(case['id'], 'hits', hits, '/', len(gold), 'search', record['search_seconds'], 's', flush=True)
    eligible=[r for r in records if r['hit_at_k'] is not None]
    summary={k:sum(r[k] for r in eligible)/len(eligible) if eligible else None for k in ['hit_at_k','precision_at_k','recall_at_k','selected_precision']}
    output={'configuration':{'model':settings.chat_model,'embedding':settings.embed_model,'top_k':settings.top_k,'language':a.language,'project_filter':a.project_filter,'strategy':strategy()},'summary':summary,'cases':records}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
