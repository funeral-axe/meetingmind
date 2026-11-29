import json
import math
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from .config import DIMENSION


class GenerationError(RuntimeError):
    pass


class AnswerFilter:
    """Remove tagged reasoning across token boundaries; fail closed on common leaked preambles.

    Untagged arbitrary reasoning cannot be detected perfectly. The API think switch
    and Qwen soft switch are the primary controls.
    """
    suspect_prefixes = (
        'okay,', 'okay ', 'ok,', 'alright', 'hmm', 'let me', "let's", 'we are given',
        'we need to', 'we must', 'we should', 'i need to', 'i must', 'i should',
        'i have to', 'i think', 'the user asks', 'the user wants', 'thinking:',
        'analysis:', 'reasoning:', 'хорошо,', 'хорошо!', 'так,', 'мне нужно',
        'нам нужно', 'сначала я', 'сначала посмотр', 'давайте разбер', 'давайте посмотр',
    )

    def __init__(self):
        self.pending = ''
        self.mode = 'initial'

    def feed(self, text, *, final=False):
        self.pending += text
        out = []
        while self.pending:
            if self.mode == 'initial':
                self.pending = self.pending.lstrip()
                if self.pending.startswith('<think>'):
                    self.pending = self.pending[7:]
                    self.mode = 'hidden'
                    continue
                if '</think>' in self.pending:
                    self.pending = self.pending.split('</think>', 1)[1].lstrip()
                    self.mode = 'visible'
                    continue
                prefix = self.pending.casefold()
                if any(prefix.startswith(p) for p in self.suspect_prefixes):
                    self.mode = 'hidden'
                    continue
                # Hold only ambiguous prefixes; ordinary answer tokens flow immediately.
                if not final and any(p.startswith(prefix) for p in (*self.suspect_prefixes, "<think>", "</think>")):
                    break
                self.mode = 'visible'
            if self.mode == 'hidden':
                pos = self.pending.find('</think>')
                if pos >= 0:
                    self.pending = self.pending[pos+8:].lstrip()
                    self.mode = 'visible'
                    continue
                self.pending = self.pending[-7:] if not final else ''
                break
            # Visible content: suppress any subsequent explicitly tagged reasoning.
            pos = self.pending.find('<think>')
            if pos >= 0:
                out.append(self.pending[:pos])
                self.pending = self.pending[pos+7:]
                self.mode = 'hidden'
                continue
            if final:
                out.append(self.pending.replace('</think>', ''))
                self.pending = ''
                break
            keep = 0
            for tag in ('<think>', '</think>'):
                for n in range(1, len(tag)):
                    if self.pending.endswith(tag[:n]):
                        keep = max(keep, n)
            out.append(self.pending[:-keep] if keep else self.pending)
            self.pending = self.pending[-keep:] if keep else ''
            break
        return ''.join(out).replace('</think>', '')


class OllamaClient:
    def __init__(self, settings):
        self.settings = settings

    def _request(self, endpoint, payload):
        return Request(self.settings.ollama_url + endpoint,
                       data=json.dumps(payload).encode('utf-8'),
                       headers={'Content-Type': 'application/json'}, method='POST')

    def _post(self, endpoint, payload):
        try:
            with urlopen(self._request(endpoint, payload), timeout=300) as res:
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

    def chat_stream(self, system, user, *, cancelled=lambda: False):
        # Qwen3 supports both the Ollama API switch and the model's /no_think switch.
        if self.settings.chat_model.lower().split(':')[0] == 'qwen3':
            user += '\n/no_think'
        payload = {'model': self.settings.chat_model, 'stream': True, 'think': False,
                   'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
                   'options': {'temperature': 0.1, 'num_ctx': 8192, 'num_predict': 1536}}
        guard = AnswerFilter()
        seen = False
        done = False
        try:
            if cancelled():
                return
            with urlopen(self._request('/api/chat', payload), timeout=300) as res:
                for line in res:
                    if cancelled():
                        return
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    if obj.get('error'):
                        raise GenerationError('Ollama returned a generation error.')
                    # Never emit message.thinking. Older templates can leak tagged text in content.
                    part = guard.feed(obj.get('message', {}).get('content', ''))
                    if part:
                        seen = seen or bool(part.strip())
                        yield part
                    if obj.get('done'):
                        done = True
                        tail = guard.feed('', final=True)
                        if tail:
                            seen = seen or bool(tail.strip())
                            yield tail
                        if obj.get('done_reason') == 'length':
                            raise GenerationError('Generation reached its token limit; answer may be incomplete.')
                        break
            if not cancelled() and (not done or not seen):
                raise GenerationError('No complete final answer received. Check the Ollama/Qwen template and try again.')
        except (URLError, TimeoutError) as exc:
            raise GenerationError('Ollama unavailable or timed out.') from exc

    def chat(self, system, user):
        return ''.join(self.chat_stream(system, user)).strip()


def vector_literal(values):
    if len(values) != DIMENSION or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
        raise ValueError(f'Expected {DIMENSION} finite embedding values; check model and schema')
    if not any(values):
        raise ValueError('Zero embedding cannot be used for cosine search')
    return '[' + ','.join(str(float(v)) for v in values) + ']'
