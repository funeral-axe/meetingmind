import unittest
from unittest.mock import Mock, patch
from datetime import date
from types import SimpleNamespace
from meetingmind.rag import has_requested_project, ask, stream_answer

S = SimpleNamespace(top_k=6)
ROW = {'id':'M08-001','project':'Orion','meeting_date':date(2026,11,1),
       'title':'Orion budget','department':'Finance','speaker':'A',
       'content':'Approved Orion budget: 4600000','similarity':0.8}

class GroundingGuardTests(unittest.TestCase):
    def test_explicit_unknown_project(self):
        for q in ('Какой бюджет проекта Vega?', 'What is the budget for project Vega?',
                  'Какой бюджет проекта Aurora?'):
            self.assertFalse(has_requested_project(q,[ROW]))

    def test_known_project(self):
        self.assertTrue(has_requested_project('Какой бюджет проекта Orion?', [ROW]))
        self.assertTrue(has_requested_project('What is the budget for project ORION?', [ROW]))

    def test_no_explicit_identifier(self):
        self.assertTrue(has_requested_project('What is the project budget?', [ROW]))
        self.assertTrue(has_requested_project('Кто отвечает за безопасность Atlas?', [ROW]))

    @patch('meetingmind.rag.retrieve', return_value=[ROW])
    @patch('meetingmind.rag.OllamaClient')
    def test_unknown_project_nonstream(self, client, retrieve):
        answer, rows, warnings = ask(S, 'Какой бюджет проекта Vega?', retrieval_strategy='rerank')
        self.assertIn('не найдены', answer)
        self.assertEqual(rows, [])
        client.return_value.chat.assert_not_called()

    @patch('meetingmind.rag.retrieve', return_value=[ROW])
    @patch('meetingmind.rag.OllamaClient')
    def test_unknown_project_stream(self, client, retrieve):
        events = list(stream_answer(S, 'What is the budget of project Aurora?', retrieval_strategy='rerank'))
        self.assertEqual(events[0]['sources'], [])
        self.assertIn('No matching', events[1]['text'])
        self.assertEqual(events[-1]['generation'], 0.0)
        client.return_value.chat_stream.assert_not_called()

    @patch('meetingmind.rag.retrieve', return_value=[ROW])
    @patch('meetingmind.rag.OllamaClient')
    def test_known_project_generates(self, client, retrieve):
        client.return_value.chat.return_value = '4600000 [M08-001]'
        answer, rows, warnings = ask(S, 'What is the budget for project Orion?', retrieval_strategy='rerank')
        self.assertEqual(rows, [ROW])
        client.return_value.chat.assert_called_once()
