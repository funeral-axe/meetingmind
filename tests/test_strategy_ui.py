import os
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
from meetingmind import retrieval
from app import app


class StrategyUITests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_selector_present(self):
        self.assertIn(b'id="retrieval-strategy"', self.client.get('/').data)

    def test_invalid_strategy(self):
        for value in ('unknown', None, 123, []):
            self.assertEqual(self.client.post('/api/ask', json={'question':'q','retrieval_strategy':value}).status_code,400)

    @patch('app.Settings.load')
    @patch('app.ask',return_value=('answer',[],[]))
    def test_json_strategy(self, ask, settings):
        self.assertEqual(self.client.post('/api/ask',json={'question':'q','retrieval_strategy':'rerank'}).status_code,200)
        self.assertEqual(ask.call_args.kwargs['retrieval_strategy'],'rerank')

    @patch('app.Settings.load')
    @patch('app.stream_answer')
    def test_stream_strategy(self, stream, settings):
        stream.return_value=(x for x in [{'type':'done','warnings':[]}])
        resp=self.client.post('/api/ask/stream',json={'question':'q','request_id':'12345678-1234-1234-1234-123456789abc','retrieval_strategy':'adaptive'})
        self.assertEqual(resp.status_code,200)
        resp.get_data()
        self.assertEqual(stream.call_args.kwargs['retrieval_strategy'],'adaptive')
        resp.close()

    @patch('meetingmind.reranker.score')
    def test_explicit_strategy_does_not_change_environment(self, score):
        client=Mock(); client.embed.return_value=[[1.0]]
        rows=[{'id':str(i),'similarity':.9-i*.1} for i in range(6)]
        with patch.dict(os.environ,{'RAG_STRATEGY':'rerank'}):
            result=retrieval.retrieve(SimpleNamespace(top_k=6),client,'q',search_fn=Mock(return_value=rows),retrieval_strategy='basic')
            self.assertEqual(result,rows)
            self.assertEqual(os.environ['RAG_STRATEGY'],'rerank')
            score.assert_not_called()
