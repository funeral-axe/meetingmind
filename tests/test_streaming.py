import io
import json
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from meetingmind.config import ROOT, DIMENSION
from meetingmind.dataset import load_meeting
from meetingmind.models import AnswerFilter, OllamaClient, GenerationError
from meetingmind.rag import stream_answer, ask

S = SimpleNamespace(chat_model='qwen3:4b',embed_model='bge-m3',ollama_url='http://localhost:11434',top_k=6)
R = {'id':'M12-001','meeting_date':date(2026,11,27),'title':'Atlas','project':'Atlas','department':'IT','speaker':'A','content':'7 декабря','similarity':0.8}
V = [1.0]+[0.0]*(DIMENSION-1)

def response(*events):
    return io.BytesIO(b''.join((json.dumps(x)+'\n').encode() for x in events))

class ModelStreamingTests(unittest.TestCase):
    def test_split_tags(self):
        g=AnswerFilter(); output=''.join(g.feed(x) for x in ['<thi','nk>private reasoning','</th','ink>','Ирина ','Ким.'])+g.feed('',final=True)
        self.assertEqual(output,'Ирина Ким.')
    def test_leaked_preamble(self):
        g=AnswerFilter(); out=g.feed('We are given a list of documents. ')+g.feed('We must analyze each item. ')+g.feed('</think> Answer [M12-001]')+g.feed('',final=True)
        self.assertEqual(out,'Answer [M12-001]')
    def test_untagged_preamble_truncated(self):
        g=AnswerFilter(); self.assertEqual(g.feed('Хорошо, мне нужно ответить на вопрос.')+g.feed('',final=True),'')
    def test_direct_answer_streams_immediately(self):
        g=AnswerFilter();self.assertEqual(g.feed("Ирина"),"Ирина")
        self.assertEqual(g.feed(" Ким.")," Ким.")
    def test_short_final(self):
        g=AnswerFilter(); self.assertEqual(g.feed('Ирина Ким')+g.feed('',final=True),'Ирина Ким')
    def test_thinking_field_ignored_and_request(self):
        with patch('meetingmind.models.urlopen',return_value=response({'message':{'thinking':'hidden'}},{'message':{'content':'Ирина Ким [M12-004]'}},{'done':True,'done_reason':'stop'})) as url:
            self.assertEqual(OllamaClient(S).chat('system','question'),'Ирина Ким [M12-004]')
            payload=json.loads(url.call_args.args[0].data)
            self.assertTrue(payload['stream']); self.assertFalse(payload['think']);self.assertTrue(payload['messages'][1]['content'].endswith('/no_think'))
    def test_length_is_error(self):
        with patch('meetingmind.models.urlopen',return_value=response({'message':{'content':'We are given a question and need to analyze it.'}},{'done':True,'done_reason':'length'})):
            with self.assertRaises(GenerationError): list(OllamaClient(S).chat_stream('system','question'))
    def test_truncated_transport(self):
        with patch('meetingmind.models.urlopen',return_value=response({'message':{'content':'short'}})):
            with self.assertRaises(GenerationError): list(OllamaClient(S).chat_stream('system','question'))
    def test_cancel_closes_http_response(self):
        res=response({'message':{'content':'A'*60}},{'message':{'content':'next'}},{'done':True}); flag=False
        with patch('meetingmind.models.urlopen',return_value=res):
            gen=OllamaClient(S).chat_stream('s','q',cancelled=lambda:flag)
            self.assertEqual(next(gen),'A'*60); flag=True
            self.assertEqual(list(gen),[]);self.assertTrue(res.closed)

class RagStreamingTests(unittest.TestCase):
    @patch('meetingmind.rag.search',return_value=[R])
    @patch('meetingmind.rag.OllamaClient')
    def test_sources_before_generation(self,client,retrieve):
        client.return_value.embed.return_value=[V]
        client.return_value.chat_stream.return_value=(x for x in ['7 декабря ','[M12-001]'])
        it=stream_answer(S,'Когда?',project='Atlas');sources=next(it)
        self.assertEqual(sources['type'],'sources');client.return_value.chat_stream.assert_not_called()
        events=list(it);self.assertEqual([e['type'] for e in events],['delta','delta','done']);self.assertEqual(events[-1]['warnings'],[])
        self.assertIn('retrieval',events[-1]);self.assertIn('generation',events[-1])
    @patch('meetingmind.rag.search')
    @patch('meetingmind.rag.OllamaClient')
    def test_rag_off_never_embeds_or_searches(self,client,retrieve):
        client.return_value.chat_stream.return_value=(x for x in ['No meeting data.'])
        events=list(stream_answer(S,'question',rag=False))
        client.return_value.embed.assert_not_called();retrieve.assert_not_called();self.assertEqual(events[0]['sources'],[]);self.assertEqual(events[-1]['retrieval'],0);self.assertFalse(events[-1]['rag'])
    @patch('meetingmind.rag.search',return_value=[])
    @patch('meetingmind.rag.OllamaClient')
    def test_empty_sources(self,client,retrieve):
        client.return_value.embed.return_value=[V];events=list(stream_answer(S,'Кто?'))
        client.return_value.chat_stream.assert_not_called();self.assertEqual(events[-1]['generation'],0)
    @patch('meetingmind.rag.search',return_value=[R])
    @patch('meetingmind.rag.OllamaClient')
    def test_cancel_after_sources(self,client,retrieve):
        client.return_value.embed.return_value=[V];flag=False
        it=stream_answer(S,'x',cancelled=lambda:flag);next(it);flag=True
        # generator must not open LLM after cancellation at a yield
        client.return_value.chat_stream.return_value=(x for x in ['not visible'])
        self.assertEqual(list(it),[])
    def test_benchmark_sources_exist(self):
        ids={c['id'] for p in (ROOT/'data').glob('*.json') for c in load_meeting(p)['chunks']}
        cases=json.loads((ROOT/'evaluation/questions.json').read_text(encoding='utf-8'))
        self.assertEqual(len(cases),30);self.assertEqual(len({q['id'] for q in cases}),30)
        for q in cases:
            self.assertTrue(set(q['evidence'])<=ids,q['id']);self.assertTrue(q['question_ru'] and q['question_en'] and q['expected'])
            self.assertEqual(not q['evidence'],q['category']=='unanswerable')

if __name__=='__main__': unittest.main()
