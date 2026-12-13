"""Local Flask web interface. The existing RAG engine and schema are unchanged."""
from datetime import date
import json
from pathlib import Path
import time
import re
from threading import Event, Lock
from urllib.request import urlopen

from flask import Flask, jsonify, render_template, request, Response, stream_with_context
from meetingmind.config import Settings
from meetingmind.db import connect, save_meeting
from meetingmind.dataset import parse_meeting, embedding_text
from meetingmind.models import OllamaClient
from meetingmind.rag import ask, stream_answer
from meetingmind.models import GenerationError

app = Flask(__name__)
app.config.update(MAX_CONTENT_LENGTH=1024 * 1024, TRUSTED_HOSTS=['127.0.0.1', 'localhost', '[::1]'])


@app.before_request
def local_write_only():
    if request.method == 'POST' and request.headers.get('Origin'):
        if request.headers['Origin'] != request.host_url.rstrip('/'):
            return jsonify(error='Cross-origin requests are not permitted.'), 403


@app.errorhandler(413)
def too_large(_exc):
    return jsonify(error='File or request exceeds 1 MB.'), 413


@app.get('/')
def index():
    return render_template('index.html')


def failure(exc):
    app.logger.exception('MeetingMind operation failed')
    # Do not expose connection strings or credentials to the browser.
    return jsonify(error='Operation failed. Check the Flask terminal, PostgreSQL and Ollama.'), 503


@app.get('/api/state')
def state():
    s = Settings.load()
    try:
        with connect(s) as conn:
            rows = conn.execute('''SELECT m.id, m.title, m.meeting_date, m.project, m.department,
                m.participants, m.source_file, count(c.id) AS chunks FROM meetings m
                JOIN meeting_chunks c ON m.id=c.meeting_id AND c.embedding_model=%s
                GROUP BY m.id ORDER BY m.meeting_date DESC, m.id''', (s.embed_model,)).fetchall()
        for row in rows:
            row['meeting_date'] = str(row['meeting_date'])
        return jsonify(meetings=rows, count=len(rows), chunks=sum(r['chunks'] for r in rows),
                       chat_model=s.chat_model, embed_model=s.embed_model, top_k=s.top_k)
    except Exception as exc:
        return failure(exc)


@app.get('/api/health')
def health():
    s = Settings.load()
    db_ok = False
    names = []
    try:
        with connect(s) as conn:
            db_ok = bool(conn.execute("SELECT EXISTS(SELECT 1 FROM pg_extension WHERE extname='vector') AS ok").fetchone()['ok'])
    except Exception:
        pass
    try:
        with urlopen(s.ollama_url + '/api/tags', timeout=3) as res:
            names = [m['name'] for m in json.load(res).get('models', [])]
    except Exception:
        pass
    def installed(name):
        return name in names or (':' not in name and name + ':latest' in names)
    return jsonify(database=db_ok, chat=installed(s.chat_model), embedding=installed(s.embed_model),
                   chat_model=s.chat_model, embed_model=s.embed_model)


@app.get('/api/meetings/<meeting_id>')
def meeting(meeting_id):
    s = Settings.load()
    try:
        with connect(s) as conn:
            row = conn.execute('SELECT * FROM meetings WHERE id=%s', (meeting_id,)).fetchone()
            if not row:
                return jsonify(error='Meeting not found.'), 404
            chunks = conn.execute('''SELECT id,speaker,content,ordinal FROM meeting_chunks
                WHERE meeting_id=%s AND embedding_model=%s ORDER BY ordinal''', (meeting_id,s.embed_model)).fetchall()
        row['meeting_date'] = str(row['meeting_date'])
        return jsonify(meeting=row, chunks=chunks)
    except Exception as exc:
        return failure(exc)


def parse_question(body):
    if not isinstance(body, dict):
        raise ValueError('Expected JSON object.')
    q = body.get('question')
    if not isinstance(q, str) or not 1 <= len(q.strip()) <= 2000:
        raise ValueError('Question must contain 1–2000 characters.')
    filters = {}
    for name in ('project', 'department'):
        value = body.get(name)
        if value is not None and (not isinstance(value, str) or len(value) > 200):
            raise ValueError('Invalid filter.')
        filters[name] = value or None
    for name, default in [('latest', False), ('rag', True)]:
        value = body.get(name, default)
        if not isinstance(value, bool):
            raise ValueError('Invalid boolean option.')
        filters[name] = value
    if 'retrieval_strategy' in body:
        mode = body['retrieval_strategy']
        if not isinstance(mode, str) or mode not in ('basic', 'adaptive', 'rerank'):
            raise ValueError('Invalid retrieval strategy.')
        filters['retrieval_strategy'] = mode
    return q, filters


@app.post('/api/ask')
def answer():
    try:
        q, filters = parse_question(request.get_json(silent=True))
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    start = time.monotonic()
    try:
        text, rows, warnings = ask(Settings.load(), q, **filters)
        sources = [{**r, 'meeting_date': str(r['meeting_date']), 'similarity': float(r['similarity'])} for r in rows]
        return jsonify(answer=text, sources=sources, warnings=warnings, elapsed=round(time.monotonic()-start,1))
    except Exception as exc:
        return failure(exc)


active = {}
active_lock = Lock()


def event_line(data):
    return 'data: ' + json.dumps(data, ensure_ascii=False) + '\n\n'


@app.post('/api/ask/stream')
def answer_stream():
    body = request.get_json(silent=True)
    try:
        q, filters = parse_question(body)
        token = body.get('request_id')
        if not isinstance(token, str) or not re.fullmatch(r'[a-f0-9-]{36}', token):
            raise ValueError('Invalid request ID.')
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    cancel = Event()
    with active_lock:
        if token in active:
            return jsonify(error='Request already active.'), 409
        active[token] = cancel

    def release():
        cancel.set()
        with active_lock:
            if active.get(token) is cancel:
                active.pop(token, None)

    @stream_with_context
    def generate():
        iterator = None
        try:
            yield event_line({'type':'start'})
            if cancel.is_set():
                yield event_line({'type':'stopped'})
                return
            iterator = stream_answer(Settings.load(), q, cancelled=cancel.is_set, **filters)
            for event in iterator:
                if cancel.is_set():
                    break
                yield event_line(event)
            if cancel.is_set():
                yield event_line({'type':'stopped'})
        except GenerationError as exc:
            yield event_line({'type':'error', 'error':str(exc)})
        except Exception:
            app.logger.exception('Streaming generation failed')
            yield event_line({'type':'error', 'error':'Operation failed. Check PostgreSQL and Ollama.'})
        finally:
            if iterator is not None:
                iterator.close()
            release()

    response = Response(generate(), mimetype='text/event-stream', headers={'Cache-Control':'no-cache, no-transform', 'X-Accel-Buffering':'no'})
    response.call_on_close(release)
    return response


@app.post('/api/ask/stop')
def stop():
    body = request.get_json(silent=True)
    token = body.get('request_id') if isinstance(body, dict) else None
    if not isinstance(token, str):
        return jsonify(error='Invalid request ID.'), 400
    with active_lock:
        cancel = active.get(token)
        if cancel is not None:
            cancel.set()
    return jsonify(stopping=cancel is not None)


@app.post('/api/upload')
def upload():
    f = request.files.get('file')
    if not f or not f.filename or not f.filename.lower().endswith('.json'):
        return jsonify(error='Select an annotated meeting JSON file.'), 400
    try:
        raw = json.loads(f.read().decode('utf-8-sig'))
        if not isinstance(raw, dict):
            raise ValueError('Expected a JSON object.')
        # Use a basename only; no file is written to disk.
        source = Path(f.filename.replace('\\','/')).name
        m = parse_meeting(raw, source)
        if len(m['chunks']) > 100:
            raise ValueError('Maximum 100 chunks per uploaded meeting.')
    except (ValueError, TypeError, AttributeError) as exc:
        return jsonify(error=str(exc)), 400
    s = Settings.load()
    try:
        with connect(s) as conn:
            if conn.execute('SELECT id FROM meetings WHERE id=%s',(m['id'],)).fetchone():
                return jsonify(error='Meeting ID already exists. Use a new ID.'), 409
        client = OllamaClient(s)
        texts = [embedding_text(m,c) for c in m['chunks']]
        vectors = []
        for i in range(0,len(texts),8):
            vectors.extend(client.embed(texts[i:i+8]))
        save_meeting(s,m,vectors,replace=False)
        return jsonify(id=m['id'], chunks=len(vectors)), 201
    except Exception as exc:
        # Concurrent duplicate uploads are rejected by the primary key.
        if getattr(exc, 'sqlstate', None) == '23505':
            return jsonify(error='Meeting ID already exists.'), 409
        return failure(exc)


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=False)
