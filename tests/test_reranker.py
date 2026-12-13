import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from meetingmind import retrieval, reranker


def rows(n=20):
    return [{'id': str(i), 'content': 'excerpt '+str(i), 'similarity': 1-i/30} for i in range(n)]


class RerankTests(unittest.TestCase):
    def test_rank_promotes_candidate_and_preserves_similarity(self):
        original = rows(3)
        result = reranker.rank('q', original, score_fn=lambda q,r: [-3, 0, 2])
        self.assertEqual([r['id'] for r in result], ['2','1','0'])
        self.assertEqual(result[0]['similarity'], original[2]['similarity'])
        self.assertEqual(result[0]['rerank_score'], 2)
        self.assertNotIn('rerank_score', original[2])

    def test_stable_ties(self):
        self.assertEqual([r['id'] for r in reranker.rank('q',rows(3),score_fn=lambda q,r:[1,1,1])], ['0','1','2'])

    def test_invalid_scores_fail_closed(self):
        for scores in ([1], [1, float('nan')]):
            with self.assertRaises(RuntimeError):
                reranker.rank('q', rows(2), score_fn=lambda q,r:scores)

    def test_empty_no_model(self):
        scorer = Mock()
        self.assertEqual(reranker.rank('q', [], score_fn=scorer), [])
        scorer.assert_not_called()

    def test_logit_boundary(self):
        r = [{'rerank_score': x} for x in (5,4,3,2,1.6,1.2)]
        self.assertEqual(len(retrieval.select_context(r, margin=.5, score_key='rerank_score')),5)

    @patch('meetingmind.reranker.score')
    def test_shared_rerank_filters_and_budget(self, score):
        score.return_value = list(range(20))
        db = Mock(return_value=rows()); client=Mock(); client.embed.return_value=[[1.0]]
        settings=SimpleNamespace(top_k=6)
        with patch.dict('os.environ', {'RAG_STRATEGY':'rerank'}):
            result=retrieval.retrieve(settings,client,'q',project='Atlas',department='IT',latest=True,search_fn=db)
        db.assert_called_once_with(settings,[1.0],project='Atlas',department='IT',latest=True,top_k=20)
        self.assertEqual([r['id'] for r in result], ['19','18','17','16'])
        score.assert_called_once()

    @patch('meetingmind.reranker.score')
    def test_fixed_ablation(self, score):
        score.return_value=list(range(20))
        client=Mock(); client.embed.return_value=[[1.0]]
        with patch.dict('os.environ', {'RAG_STRATEGY':'rerank_fixed'}):
            result=retrieval.retrieve(SimpleNamespace(top_k=6),client,'q',search_fn=Mock(return_value=rows()))
        self.assertEqual(len(result),6)

    @patch('meetingmind.reranker.score')
    def test_basic_does_not_invoke_reranker(self, score):
        client=Mock(); client.embed.return_value=[[1.0]]
        with patch.dict('os.environ', {'RAG_STRATEGY':'basic'}):
            result=retrieval.retrieve(SimpleNamespace(top_k=6),client,'q',search_fn=Mock(return_value=rows(6)))
        score.assert_not_called()
        self.assertEqual(result,rows(6))
