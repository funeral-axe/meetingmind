"""HTTP tests with mocked local services. Run after installing requirements."""
import unittest
from unittest.mock import patch
from datetime import date
from meetingmind.config import Settings

try:
    from app import app
except ModuleNotFoundError as exc:
    if exc.name != 'flask':
        raise
    app = None

S = Settings('unused','http://127.0.0.1:11434','qwen3:4b','bge-m3',6)

@unittest.skipIf(app is None,'Flask is not installed')
class FlaskTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_index(self):
        response = self.client.get('/')
        self.assertEqual(response.status_code,200)
        self.assertIn(b'MeetingMind',response.data)
        self.assertIn(b'/static/app.js',response.data)

    def test_invalid_question(self):
        self.assertEqual(self.client.post('/api/ask',json={'question':'  '}).status_code,400)
        self.assertEqual(self.client.post('/api/ask',json={'question':'x','latest':'yes'}).status_code,400)

    def test_origin_guard(self):
        self.assertEqual(self.client.post('/api/ask',json={'question':'x'},headers={'Origin':'https://example.com'}).status_code,403)

    @patch('app.Settings.load',return_value=S)
    @patch('app.ask')
    def test_rag_response(self,ask,settings):
        ask.return_value=('Answer [M01-001]',[{'id':'M01-001','meeting_date':date(2026,11,2),'similarity':0.8}],[])
        r=self.client.post('/api/ask',json={'question':'When?','project':'Atlas','latest':True})
        self.assertEqual(r.status_code,200)
        self.assertEqual(r.json['sources'][0]['meeting_date'],'2026-11-02')
        self.assertEqual(ask.call_args.kwargs['project'],'Atlas')
        self.assertTrue(ask.call_args.kwargs['latest'])

    @patch('app.Settings.load',return_value=S)
    @patch('app.stream_answer')
    def test_stream_events(self, stream, settings):
        import json
        stream.return_value=(x for x in [{'type':'sources','sources':[],'retrieval':0.01},{'type':'delta','text':'Answer'},{'type':'done','warnings':[],'generation':0.2}])
        response=self.client.post('/api/ask/stream',json={'question':'When?','request_id':'12345678-1234-1234-1234-123456789abc','rag':False})
        self.assertEqual(response.status_code,200)
        events=[json.loads(l[6:]) for l in response.get_data(as_text=True).splitlines() if l.startswith('data: ')]
        self.assertEqual([e['type'] for e in events],['start','sources','delta','done'])
        self.assertFalse(stream.call_args.kwargs['rag'])
        response.close()

    def test_stream_validation(self):
        self.assertEqual(self.client.post('/api/ask/stream',json={'question':'x','request_id':'bad'}).status_code,400)
        self.assertEqual(self.client.post('/api/ask',json={'question':'x','rag':'false'}).status_code,400)

    @patch('app.Settings.load',return_value=S)
    @patch('app.stream_answer')
    def test_cancel_stream(self, stream, settings):
        from app import active
        token='12345678-1234-1234-1234-123456789abc'
        stream.return_value=(x for x in [{'type':'sources','sources':[]},{'type':'delta','text':'should not arrive'}])
        response=self.client.post('/api/ask/stream',json={'question':'x','request_id':token},buffered=False)
        # Stop while the server has yielded its first SSE frame.
        stopped=app.test_client().post('/api/ask/stop',json={'request_id':token})
        self.assertTrue(stopped.json['stopping'])
        self.assertNotIn('should not arrive',response.get_data(as_text=True))
        response.close()
        self.assertNotIn(token,active)

    def test_missing_upload(self):
        self.assertEqual(self.client.post('/api/upload').status_code,400)

if __name__=='__main__': unittest.main()
