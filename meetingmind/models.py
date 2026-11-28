import json
import math
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from .config import DIMENSION

class OllamaClient:
    def __init__(self, settings):
        self.settings = settings

    def _post(self, endpoint, payload):
        req = Request(self.settings.ollama_url + endpoint,
                      data=json.dumps(payload).encode('utf-8'),
                      headers={'Content-Type': 'application/json'}, method='POST')
        try:
            with urlopen(req, timeout=300) as res:
                return json.load(res)
        except HTTPError as exc:
            detail = exc.read(1000).decode('utf-8', errors='replace')
            raise RuntimeError(f'Ollama HTTP {exc.code}: {detail}') from exc
        except (URLError, TimeoutError) as exc:
            raise RuntimeError('Ollama unavailable. Start Ollama and pull the configured models.') from exc

    def embed(self, texts):
        if not texts:
            return []
        vectors = self._post('/api/embed', {'model': self.settings.embed_model,
                                           'input': texts, 'truncate': False}).get('embeddings', [])
        if len(vectors) != len(texts):
            raise ValueError('Embedding count mismatch')
        for v in vectors:
            vector_literal(v)
        return vectors

    def chat(self, system, user):
        result = self._post('/api/chat', {
            'model': self.settings.chat_model, 'stream': False, 'think': False,
            'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
            'options': {'temperature': 0.1, 'num_ctx': 8192, 'num_predict': 1000},
        })
        answer = result.get('message', {}).get('content', '').strip()
        if not answer:
            raise RuntimeError('LLM returned an empty answer')
        return answer


def vector_literal(values):
    if len(values) != DIMENSION or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
        raise ValueError(f'Expected {DIMENSION} finite embedding values; check model and schema')
    if not any(values):
        raise ValueError('Zero embedding cannot be used for cosine search')
    return '[' + ','.join(str(float(v)) for v in values) + ']'
