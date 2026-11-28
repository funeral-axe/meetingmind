import json
import re
from datetime import date
from pathlib import Path

MAX_CHARS = 1400

def split_text(text, max_chars=MAX_CHARS):
    """Bound each segment by characters, preferring word boundaries; preserve every word."""
    if max_chars < 1:
        raise ValueError('max_chars must be positive')
    text = text.strip()
    while len(text) > max_chars:
        cut = text.rfind(' ', 0, max_chars + 1)
        if cut < max_chars // 2:
            cut = max_chars
        yield text[:cut].strip()
        text = text[cut:].strip()
    if text:
        yield text


def parse_meeting(raw, source):
    for field in ('id', 'title', 'meeting_date', 'project', 'department'):
        if not isinstance(raw.get(field), str) or not raw[field].strip():
            raise ValueError(f'{source}: missing {field}')
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', raw['id']):
        raise ValueError(f'{source}: invalid meeting id')
    date.fromisoformat(raw['meeting_date'])
    participants = raw.get('participants')
    if not isinstance(participants, list) or not all(isinstance(p, dict) and all(isinstance(p.get(k), str) and p[k].strip() for k in ('name', 'role')) for p in participants):
        raise ValueError(f'{source}: participants must contain name and role')
    segments = raw.get('segments')
    if not isinstance(segments, list) or not segments:
        raise ValueError(f'{source}: missing segments')
    chunks = []
    for segment in segments:
        if not isinstance(segment, dict) or not all(isinstance(segment.get(k), str) and segment[k].strip() for k in ('speaker', 'text')):
            raise ValueError(f'{source}: invalid segment')
        for content in split_text(segment['text']):
            ordinal = len(chunks) + 1
            chunks.append({'id': f"{raw['id']}-{ordinal:03d}", 'ordinal': ordinal,
                           'speaker': segment['speaker'], 'content': content})
    return {**raw, 'source_file': source, 'chunks': chunks}


def load_meeting(path: Path):
    return parse_meeting(json.loads(path.read_text(encoding='utf-8-sig')), path.name)


def embedding_text(meeting, chunk):
    return (f"{meeting['title']} | {meeting['meeting_date']} | {meeting['project']} | "
            f"{meeting['department']} | {chunk['speaker']} | "
            f"{'; '.join(p['name'] + ': ' + p['role'] for p in meeting['participants'] if p['name'] == chunk['speaker'])}\n{chunk['content']}")
