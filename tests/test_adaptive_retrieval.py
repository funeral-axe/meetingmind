import unittest
from unittest.mock import Mock, patch
from meetingmind import retrieval


def rows(*scores):
    return [{'id': str(i), 'similarity': score} for i, score in enumerate(scores)]


class AdaptiveRetrievalTests(unittest.TestCase):
    def test_four_when_tail_is_far(self):
        self.assertEqual(len(retrieval.select_context(rows(.9,.8,.7,.6,.58,.55))), 4)

    def test_five_when_near_tie(self):
        self.assertEqual(len(retrieval.select_context(rows(.9,.8,.7,.6,.595,.57))), 5)

    def test_six_when_near_ties(self):
        self.assertEqual(len(retrieval.select_context(rows(.9,.8,.7,.6,.595,.592))), 6)

    def test_empty_and_short(self):
        for r in ([], rows(.9), rows(.9,.8,.7,.6)):
            self.assertEqual(retrieval.select_context(r), r)

    def test_boundary_is_anchored_not_chained(self):
        self.assertEqual(len(retrieval.select_context(rows(.9,.8,.7,.6,.593,.586))), 5)

    @patch('meetingmind.retrieval.search')
    def test_shared_retrieval_preserves_filters(self, search):
        search.return_value = rows(.9,.8,.7,.6,.58,.55)
        client = Mock(); client.embed.return_value = [[1.0]]
        settings = object()
        with patch.dict('os.environ', {'RAG_STRATEGY':'adaptive'}):
            got = retrieval.retrieve(settings, client, 'question', project='Atlas', department='IT', latest=True)
        self.assertEqual(len(got), 4)
        search.assert_called_once_with(settings, [1.0], project='Atlas', department='IT', latest=True)
        client.embed.assert_called_once_with(['question'])

    @patch('meetingmind.retrieval.search')
    def test_basic_is_unchanged(self, search):
        search.return_value = rows(.9,.8,.7,.6,.58,.55)
        client = Mock(); client.embed.return_value = [[1.0]]
        with patch.dict('os.environ', {'RAG_STRATEGY':'basic'}):
            got = retrieval.retrieve(object(), client, 'question')
        self.assertEqual(got, search.return_value)
