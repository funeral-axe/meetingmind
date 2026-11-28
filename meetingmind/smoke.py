"""Live smoke test; requires running PostgreSQL, indexed data and Ollama models."""
from .config import Settings
from .db import inventory, search
from .models import OllamaClient
from .rag import ask


def main():
    s = Settings.load()
    counts, _ = inventory(s)
    assert counts['meetings'] >= 12, 'Index demo dataset first'
    q = 'Когда актуальный запуск Atlas и кто отвечает за проверку безопасности?'
    vector = OllamaClient(s).embed([q])[0]
    rows = search(s, vector, project='Atlas', latest=True)
    assert rows and all(r['id'].startswith('M12-') for r in rows), 'Latest meeting retrieval failed'
    assert any('7 декабря' in r['content'] for r in rows), 'Expected release evidence missing'
    answer, sources, warnings = ask(s, q, project='Atlas', latest=True)
    print(answer)
    print('Sources:', ', '.join(r['id'] for r in sources))
    print('Citation warnings:', warnings or 'none')
    print('Smoke test passed for connectivity and retrieval. Manually verify answer accuracy against source text.')

if __name__=='__main__': main()
