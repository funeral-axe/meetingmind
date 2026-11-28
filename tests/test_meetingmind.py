import json
import unittest
from datetime import date
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
from meetingmind.config import ROOT, DIMENSION
from meetingmind.dataset import split_text, load_meeting, parse_meeting, embedding_text
from meetingmind.models import OllamaClient, vector_literal
from meetingmind.rag import ask
from meetingmind.db import search

V = [1.0] + [0.0] * (DIMENSION - 1)
SETTINGS = SimpleNamespace(embed_model='bge-m3', chat_model='qwen3:4b', top_k=6)
SOURCE = {'id':'M12-001','meeting_date': date(2026,11,27), 'title':'Последний статус Atlas', 'project':'Atlas','department':'Разработка','speaker':'Анна Волкова','content':'Запуск 7 декабря.', 'similarity':0.8}

class DatasetTests(unittest.TestCase):
    def test_all_sources(self):
        meetings = [load_meeting(p) for p in sorted((ROOT/'data').glob('*.json'))]
        self.assertEqual(len(meetings),12)
        ids = [c['id'] for m in meetings for c in m['chunks']]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertGreaterEqual(len(ids), 30)
        self.assertIn('руководитель проекта', embedding_text(meetings[0], meetings[0]['chunks'][0]))
    def test_split(self):
        text = 'one two three four five'
        self.assertEqual(' '.join(split_text(text, 9)), text)
        self.assertTrue(all(len(c)<=9 for c in split_text(text,9)))
    def test_bad_id(self):
        d = json.loads((ROOT/'data/m01.json').read_text(encoding='utf-8'))
        d['id']='bad/id'
        with self.assertRaises(ValueError): parse_meeting(d,'test')

class ModelTests(unittest.TestCase):
    def test_dimension(self):
        self.assertTrue(vector_literal(V).startswith('[1.0,'))
        for v in ([1], [0.0]*DIMENSION, [float('nan')]*DIMENSION):
            with self.assertRaises(ValueError): vector_literal(v)
    def test_embed_request(self):
        client=OllamaClient(SETTINGS)
        with patch.object(client,'_post',return_value={'embeddings':[V]}) as post:
            self.assertEqual(client.embed(['question']),[V])
            self.assertEqual(post.call_args.args[0],'/api/embed')
            self.assertEqual(post.call_args.args[1]['model'],'bge-m3')

class SearchTests(unittest.TestCase):
    @patch('meetingmind.db.connect')
    def test_filters_and_parameter_order(self, conn):
        cursor=conn.return_value.__enter__.return_value
        search(SETTINGS,V,project='Atlas',department='Разработка',latest=True)
        sql,args=cursor.execute.call_args.args
        self.assertEqual(sql.count('%s'),len(args))
        self.assertEqual(args[1:7],['bge-m3','Atlas','Разработка','bge-m3','Atlas','Разработка'])
        self.assertIn('<=>',sql)
        self.assertNotIn('Atlas',sql)

class PipelineTests(unittest.TestCase):
    @patch('meetingmind.rag.search',return_value=[SOURCE])
    @patch('meetingmind.rag.OllamaClient')
    def test_grounding(self, client, retrieve):
        client.return_value.embed.return_value=[V]
        client.return_value.chat.return_value='7 декабря [M12-001]'
        answer, rows, warnings=ask(SETTINGS,'Когда запуск?',project='Atlas')
        self.assertEqual(warnings,[])
        self.assertEqual(rows,[SOURCE])
        user=json.loads(client.return_value.chat.call_args.args[1])
        self.assertEqual(user['question'],'Когда запуск?')
        self.assertEqual(user['sources'][0]['id'],'M12-001')
        self.assertEqual(retrieve.call_args.kwargs['project'],'Atlas')
    @patch('meetingmind.rag.search',return_value=[])
    @patch('meetingmind.rag.OllamaClient')
    def test_no_results(self,client,retrieve):
        client.return_value.embed.return_value=[V]
        answer,rows,warnings=ask(SETTINGS,'test')
        self.assertFalse(rows)
        client.return_value.chat.assert_not_called()
    @patch('meetingmind.rag.search',return_value=[SOURCE])
    @patch('meetingmind.rag.OllamaClient')
    def test_bad_citation(self,client,retrieve):
        client.return_value.embed.return_value=[V]
        client.return_value.chat.return_value='Claim [M99-001]'
        self.assertTrue(ask(SETTINGS,'test')[2])

if __name__=='__main__': unittest.main()
