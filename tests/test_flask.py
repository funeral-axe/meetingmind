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

    def test_missing_upload(self):
        self.assertEqual(self.client.post('/api/upload').status_code,400)

if __name__=='__main__': unittest.main()
